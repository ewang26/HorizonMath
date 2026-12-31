"""Optional Harbor agents for provider parity and replay of responses.jsonl."""

import asyncio
import json
import tomllib
from abc import abstractmethod
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

from harbor.agents.base import BaseAgent
from harbor.agents.capabilities import AgentCapabilities
from harbor.agents.options import AgentOptions
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

from harbor_adapter import instruction_prefix


class ResponseAgent(BaseAgent):
    """Send only response text to the verifier, retaining the full record on host."""

    generates_response = False

    def version(self):
        return "1.0.0"

    async def setup(self, environment: BaseEnvironment):
        pass

    @abstractmethod
    def respond(self, problem: dict, index: int) -> dict:
        """Return one original-format generation record."""

    async def run(
        self, instruction: str, environment: BaseEnvironment, context: AgentContext
    ):
        config = environment.environment_dir.parent / "task.toml"
        metadata = tomllib.loads(config.read_text())["metadata"]
        mode = metadata["evaluation_mode"]
        prefix = instruction_prefix(mode)
        if not instruction.startswith(prefix):
            raise ValueError(
                "Unexpected instruction format. Re-export the HorizonMath tasks."
            )
        problem = {
            "id": metadata["problem_id"],
            "evaluation_mode": mode,
            "prompt": instruction.removeprefix(prefix),
        }
        record = await asyncio.to_thread(
            self.respond, problem, metadata["problem_index"]
        )
        response = record["response"]
        if response is None:
            # Providers can return null after retries. Grade the empty answer
            # and retain the original record for later inspection.
            response = ""
        if not isinstance(response, str):
            raise TypeError(f"Expected a text response for {problem['id']}")
        (self.logs_dir / "response.json").write_text(json.dumps(record) + "\n")
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "response.txt"
            path.write_text(response, encoding="utf-8")
            await environment.upload_file(path, "/logs/artifacts/response.txt")
        context.metadata = {
            k: record[k]
            for k in ("problem_id", "provider", "model", "reasoning_effort", "tools")
            if k in record
        }
        context.metadata["dataset"] = metadata["dataset"]
        if self.generates_response and (usage := record.get("usage")):
            context.n_input_tokens = usage.get("input_tokens")
            context.n_output_tokens = usage.get("output_tokens")


class DirectAgent(ResponseAgent):
    """Use the original system/user split and the same four provider backends."""

    generates_response = True
    options_model = AgentOptions
    capabilities = AgentCapabilities(reasoning_effort=True)

    @staticmethod
    def name():
        return "horizonmath-direct"

    def respond(self, problem, index):
        from run_benchmark import (
            DEFAULT_REASONING_EFFORT,
            REASONING_EFFORTS,
            run_single_problem,
        )

        provider, _, model = (self.model_name or "").partition("/")
        if provider not in {"gemini", "openai", "openrouter", "anthropic"} or not model:
            raise ValueError(
                "Expected -m provider/model, e.g. openrouter/openai/gpt-5.2"
            )
        effort = self.options.reasoning_effort or DEFAULT_REASONING_EFFORT
        if effort not in REASONING_EFFORTS:
            raise ValueError(f"Unsupported reasoning effort: {effort}")
        return run_single_problem(
            problem, index, provider, model, reasoning_effort=effort
        )


class ReplayOptions(AgentOptions):
    responses: Path


@lru_cache(maxsize=1)
def response_offsets(path: Path, version: tuple[int, ...]) -> dict[str, int | None]:
    """Index byte offsets once per file, including for very large runs."""
    offsets = {}
    with path.open("rb") as stream:
        while True:
            offset = stream.tell()
            line = stream.readline()
            if not line:
                break
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError):
                # An interrupted write must not invalidate completed answers.
                continue
            if not isinstance(record, dict) or not isinstance(
                record.get("problem_id"), str
            ):
                continue
            pid = record["problem_id"]
            # Only duplicates for tasks included in this job are errors.
            offsets[pid] = None if pid in offsets else offset
    return offsets


class ReplayAgent(ResponseAgent):
    """Grade an existing run without calling a solver or executing it on host."""

    options_model = ReplayOptions

    @staticmethod
    def name():
        return "horizonmath-replay"

    def respond(self, problem, index):
        path = self.options.responses.resolve()
        # Appends and atomic replacements can preserve the modification time.
        stat = path.stat()
        version = (stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        offsets = response_offsets(path, version)
        pid = problem["id"]
        if pid not in offsets:
            raise ValueError(f"No saved response for {pid} in {path}")
        offset = offsets[pid]
        if offset is None:
            raise ValueError(f"Ambiguous responses for {pid} in {path}")
        with path.open("rb") as stream:
            stream.seek(offset)
            record = json.loads(stream.readline())
            if record["problem_id"] != pid:
                raise ValueError(f"Responses file changed during replay: {path}")
            return record
