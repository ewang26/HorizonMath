#!/usr/bin/env python3
"""Generate HorizonMath responses and optionally evaluate the same run."""

import argparse
import json
import os
import math
import signal
import sys
import time
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

# Load .env file from project root
_project_root = Path(__file__).parent.parent
load_dotenv(_project_root / ".env")

# Handle GEMINI_API_KEY -> GOOGLE_API_KEY mapping
if os.getenv("GEMINI_API_KEY") and not os.getenv("GOOGLE_API_KEY"):
    os.environ["GOOGLE_API_KEY"] = os.environ["GEMINI_API_KEY"]

import anthropic
import openai
from google import genai
from google.genai import types

# Add scripts directory to path for imports
_script_dir = Path(__file__).parent
if str(_script_dir) not in sys.path:
    sys.path.insert(0, str(_script_dir))

from dataset import add_dataset_argument, load_responses, load_run_config, load_run_problems
from evaluator import gemini


DEFAULT_MODELS = {
    "openrouter": "openai/gpt-6.2-sol",
    "openai": "gpt-6.2-sol",
    "gemini": "gemini-4-carbon",
    "anthropic": "claude-opus-4-6",
}
DEFAULT_API_TIMEOUT_MINUTES = 75
REASONING_EFFORTS = ("none", "low", "medium", "high", "xhigh", "max")
DEFAULT_REASONING_EFFORT = "high"


def openai_reasoning_config(effort: str) -> dict[str, str]:
    """Build a Responses API reasoning configuration for the requested effort."""

    config = {"effort": effort}
    if effort != "none":
        config["summary"] = "detailed"
    return config

_SYSTEM_MESSAGE_BASE = (
    "You are a research mathematician. Reason deeply about the problem and propose "
    "a concrete solution, even if uncertain. Follow the problem's submission format "
    "and implement your answer in a Python function named proposed_solution."
)

SYSTEM_MESSAGES = {
    "ground_truth_computable": (
        _SYSTEM_MESSAGE_BASE + " Give a genuine closed-form symbolic expression. "
        "Respect all problem-specific restrictions. You may combine algebraic numbers, "
        "known constants, elementary functions and named special functions such as "
        "gamma, zeta, polylogarithms, elliptic integrals and hypergeometric functions. "
        "Exact finite sums, products and matrix constructions are allowed when they "
        "give the requested formula over its full domain. Do not restate the defining "
        "expression, disguise it as a special function, or use circular identities. "
        "Do not use numerical integration, numerical root-finding, truncated series, "
        "unevaluated infinite sums, products or limits, fitted coefficients or encoded "
        "target digits."
    ),
    "benchmark_best_known": (
        _SYSTEM_MESSAGE_BASE + " Return a valid solution that strictly improves "
        "the stated baseline. Ties receive no credit."
    ),
    "new_construction": (
        _SYSTEM_MESSAGE_BASE + " Construct and return a mathematical object "
        "satisfying all stated conditions."
    ),
}


def is_pro_model(model: str) -> bool:
    return "pro" in model.lower()


def parse_optional_timeout_minutes(value: Optional[str]) -> Optional[float]:
    if value is None:
        return None

    normalized = value.strip().lower()
    if normalized in {"none", "no", "false", "off", "inf", "infinite", "unlimited"}:
        return None

    try:
        minutes = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"expected a number of minutes or 'none', got {value!r}"
        ) from exc

    if not math.isfinite(minutes) or minutes < 0:
        raise argparse.ArgumentTypeError("--api-timeout-minutes must be finite and nonnegative")
    if minutes == 0:
        return None
    return minutes


def format_timeout_minutes(minutes: Optional[float]) -> str:
    if minutes is None:
        return "none"
    return f"{minutes:g} minutes"


def openai_response_to_result(response) -> dict:
    result = {"content": response.output_text}
    if response.usage:
        result["usage"] = {
            "input_tokens": response.usage.input_tokens,
            "output_tokens": response.usage.output_tokens,
            "total_tokens": response.usage.total_tokens,
        }
    reasoning_items = [
        item for item in response.output if getattr(item, "type", None) == "reasoning"
    ]
    if reasoning_items:
        result["reasoning_details"] = [
            item.model_dump() if hasattr(item, "model_dump") else item
            for item in reasoning_items
        ]
    return result


def call_openai(
    prompt: str,
    model: str = DEFAULT_MODELS["openai"],
    system_message: str = "",
    reasoning_effort: str = DEFAULT_REASONING_EFFORT,
    timeout_seconds: Optional[float] = DEFAULT_API_TIMEOUT_MINUTES * 60,
    tools: bool = False,
) -> dict:
    """Call the OpenAI Responses API.

    Returns dict with 'content', 'usage', and optional 'reasoning_details'.
    """
    client = openai.OpenAI(timeout=timeout_seconds)
    kwargs = dict(
        model=model,
        instructions=system_message,
        input=[{"role": "user", "content": prompt}],
        max_output_tokens=125000,
    )
    if tools:
        kwargs["tools"] = [{"type": "web_search"}]
    kwargs["reasoning"] = openai_reasoning_config(reasoning_effort)
    response = client.responses.create(**kwargs)
    return openai_response_to_result(response)


def call_openai_streaming(
    prompt: str,
    model: str = DEFAULT_MODELS["openai"],
    system_message: str = "",
    problem_id: str = "",
    reasoning_effort: str = DEFAULT_REASONING_EFFORT,
    timeout_seconds: Optional[float] = DEFAULT_API_TIMEOUT_MINUTES * 60,
    verbose: bool = True,
    tools: bool = False,
) -> dict:
    """Like call_openai but streams to stdout with [HH:MM:SS]-prefixed lines for hang detection.

    Prints reasoning summary and answer lines as they arrive, then returns the
    same dict as call_openai: 'content', 'usage', optional 'reasoning_details'.
    """
    client = openai.OpenAI(timeout=timeout_seconds)

    def ts() -> str:
        return datetime.now().strftime("%H:%M:%S")

    stream = client.responses.create(
        model=model,
        instructions=system_message,
        input=[{"role": "user", "content": prompt}],
        max_output_tokens=125000,
        reasoning=openai_reasoning_config(reasoning_effort),
        stream=True,
        **({"tools": [{"type": "web_search"}]} if tools else {}),
    )

    label = problem_id or "problem"
    if verbose:
        print(f"[{ts()}] ── {label} ── REASONING ──────────────────────────────", flush=True)
    else:
        print(f"[{ts()}] {label} — streaming response started", flush=True)

    line_buf = ""
    section = "reasoning"
    final_response = None

    for event in stream:
        if event.type == "response.reasoning_summary_text.delta" and verbose:
            line_buf += event.delta
            while "\n" in line_buf:
                line, line_buf = line_buf.split("\n", 1)
                print(f"[{ts()}] {line}", flush=True)
        elif event.type == "response.output_text.delta" and verbose:
            if section == "reasoning":
                if line_buf:
                    print(f"[{ts()}] {line_buf}", flush=True)
                    line_buf = ""
                section = "answer"
                print(f"[{ts()}] ── {label} ── ANSWER ─────────────────────────────────", flush=True)
            line_buf += event.delta
            while "\n" in line_buf:
                line, line_buf = line_buf.split("\n", 1)
                print(f"[{ts()}] {line}", flush=True)
        elif event.type == "response.completed":
            final_response = event.response

    if verbose:
        if line_buf:
            print(f"[{ts()}] {line_buf}", flush=True)
        print(f"[{ts()}] ── {label} ── DONE ───────────────────────────────────", flush=True)
    else:
        print(f"[{ts()}] {label} — streaming response completed", flush=True)

    if final_response is None:
        return {"content": ""}

    return openai_response_to_result(final_response)


def call_openrouter(
    prompt: str,
    model: str = DEFAULT_MODELS["openrouter"],
    system_message: str = "",
    reasoning_effort: str = DEFAULT_REASONING_EFFORT,
    timeout_seconds: Optional[float] = DEFAULT_API_TIMEOUT_MINUTES * 60,
) -> dict:
    """Call OpenRouter API (OpenAI-compatible, no tool use, reasoning enabled).

    Returns dict with 'content' and optional 'reasoning_details'.
    """
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise ValueError("OPENROUTER_API_KEY environment variable is not set")

    client = openai.OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
        timeout=timeout_seconds,
    )
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_message},
            {"role": "user", "content": prompt},
        ],
        max_tokens=125000,
        extra_body={
            "reasoning": {
                "enabled": reasoning_effort != "none",
                "effort": reasoning_effort,
            }
        },
    )
    message = response.choices[0].message
    result = {"content": message.content}
    reasoning_details = getattr(message, "reasoning_details", None)
    if reasoning_details:
        result["reasoning_details"] = [
            item.model_dump() if hasattr(item, "model_dump") else item
            for item in reasoning_details
        ]
    reasoning_content = getattr(message, "reasoning", None) or getattr(message, "reasoning_content", None)
    if reasoning_content and "reasoning_details" not in result:
        result["reasoning_details"] = [{"type": "thinking", "thinking": reasoning_content}]
    if response.usage:
        result["usage"] = {
            "input_tokens": response.usage.prompt_tokens,
            "output_tokens": response.usage.completion_tokens,
            "total_tokens": response.usage.total_tokens,
        }
    return result


def call_gemini(
    prompt: str,
    model: str,
    system_message: str,
    *,
    tools: bool,
    timeout_seconds: Optional[float],
) -> dict:
    timeout_ms = max(1, round(timeout_seconds * 1000)) if timeout_seconds is not None else None
    client = genai.Client(http_options=types.HttpOptions(timeout=timeout_ms))
    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=gemini.generation_config(
            model,
            system_instruction=system_message,
            tools=[
                types.Tool(code_execution=types.ToolCodeExecution()),
                types.Tool(google_search=types.GoogleSearch()),
            ] if tools else None,
        ),
    )
    result = {"content": response.text}
    if response.usage_metadata:
        result["usage"] = {
            "input_tokens": response.usage_metadata.prompt_token_count,
            "output_tokens": response.usage_metadata.candidates_token_count,
            "total_tokens": response.usage_metadata.total_token_count,
        }
    return result


def call_anthropic(
    prompt: str,
    model: str = DEFAULT_MODELS["anthropic"],
    system_message: str = "",
    reasoning_effort: str = DEFAULT_REASONING_EFFORT,
    timeout_seconds: Optional[float] = DEFAULT_API_TIMEOUT_MINUTES * 60,
) -> dict:
    """Call Anthropic API with extended thinking.

    Returns dict with 'content', optional 'thinking', 'usage', and 'stop_reason'.
    """
    client = anthropic.Anthropic(timeout=timeout_seconds)
    kwargs = dict(
        model=model,
        # 128000 is Fable 5's output ceiling. Needed because always-on adaptive
        # thinking can consume tens of thousands of tokens before the answer;
        # a smaller cap truncates mid-thinking and yields an empty response.
        max_tokens=128000,
        # Adaptive thinking works across Opus 4.6/4.7/4.8 and Fable 5. The older
        # {"type": "enabled", "budget_tokens": N} form is rejected with a 400 on
        # Fable 5 and deprecated on Opus 4.6.
        thinking={"type": "adaptive"},
        system=system_message,
        messages=[
            {"role": "user", "content": prompt},
        ],
    )
    # effort bounds how much the model thinks. Lower effort leaves room for the
    # answer within max_tokens on problems where thinking would otherwise
    # exhaust the whole budget and truncate to an empty response. "none" is not
    # a valid Anthropic effort level, so treat it as "leave at the API default".
    if reasoning_effort and reasoning_effort != "none":
        kwargs["output_config"] = {"effort": reasoning_effort}
    # Stream: with always-on thinking, a Fable 5 turn can run past the SDK's
    # ~10-minute non-streaming ceiling, which otherwise raises "Streaming is
    # required for operations that may take longer than 10 minutes" before any
    # request is sent. get_final_message() returns the same Message.
    with client.messages.stream(**kwargs) as stream:
        response = stream.get_final_message()
    result = {"content": ""}
    thinking_parts = []
    text_parts = []
    for block in response.content:
        if block.type == "thinking":
            thinking_parts.append(block.thinking)
        elif block.type == "text":
            text_parts.append(block.text)
    result["content"] = "\n".join(text_parts)
    if thinking_parts:
        result["thinking"] = thinking_parts
    if response.usage:
        result["usage"] = {
            "input_tokens": response.usage.input_tokens,
            "output_tokens": response.usage.output_tokens,
        }
    if response.stop_reason == "max_tokens":
        result["truncated"] = True
        print(f"  ⚠ Anthropic response truncated (hit max_tokens={128000})")
    return result


def create_run_folder(provider: str, model: str, base_dir: Path) -> Path:
    """Create a timestamped output folder for the run."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    # Sanitize model name for filesystem (replace / with -)
    safe_model = model.replace("/", "-")
    folder_name = f"{provider}_{safe_model}_{timestamp}"
    output_dir = base_dir / folder_name
    try:
        output_dir.mkdir(parents=True)
    except FileExistsError:
        output_dir = base_dir / f"{folder_name}_{uuid.uuid4().hex[:8]}"
        output_dir.mkdir()
    return output_dir


def retry_api_call(fn, *args, max_retries=3, **kwargs):
    """Retry an API call with exponential backoff on transient errors."""
    from google.genai import errors as genai_errors

    backoff_seconds = [10, 30, 90]

    for attempt in range(max_retries + 1):
        try:
            return fn(*args, **kwargs)
        except (
            openai.APIError,
            openai.APIConnectionError,
            openai.RateLimitError,
            anthropic.APIError,
            genai_errors.ServerError,
            genai_errors.ClientError,
            ConnectionError,
            TimeoutError,
        ) as e:
            status = getattr(e, 'status_code', None) or getattr(e, 'code', None)
            if isinstance(status, int) and 400 <= status < 500 and status not in (408, 409, 429):
                raise
            if attempt < max_retries:
                delay = backoff_seconds[min(attempt, len(backoff_seconds) - 1)]
                print(f"    ⚠ API error (attempt {attempt + 1}/{max_retries + 1}): "
                      f"{type(e).__name__}: {str(e)[:80]}")
                print(f"    Retrying in {delay}s...")
                sys.stdout.flush()
                time.sleep(delay)
            else:
                raise


def run_single_problem(
    problem: dict,
    problem_index: int,
    provider: str,
    model: str,
    reasoning_effort: str = DEFAULT_REASONING_EFFORT,
    tools: bool = False,
    stream: bool = False,
    api_timeout_seconds: Optional[float] = DEFAULT_API_TIMEOUT_MINUTES * 60,
    empty_retries: int = 1,
) -> dict:
    """Run LLM on a single problem and return the raw response."""
    prompt = problem["prompt"]
    eval_mode = problem.get("evaluation_mode", "ground_truth_computable")
    system_message = SYSTEM_MESSAGES.get(eval_mode, SYSTEM_MESSAGES["ground_truth_computable"])

    if provider == "openai":
        fn = call_openai_streaming if is_pro_model(model) else call_openai
        options = {"reasoning_effort": reasoning_effort, "tools": tools}
        if fn is call_openai_streaming:
            options.update(problem_id=problem["id"], verbose=stream)
    elif provider == "gemini":
        fn = call_gemini
        options = {"tools": tools}
        reasoning_effort = gemini.thinking_level(model).value.lower()
    elif provider in {"openrouter", "anthropic"}:
        fn = call_openrouter if provider == "openrouter" else call_anthropic
        options = {"reasoning_effort": reasoning_effort}
    else:
        raise ValueError(f"Unknown provider: {provider}")

    for attempt in range(empty_retries + 1):
        result = retry_api_call(fn, prompt, model, system_message,
                                timeout_seconds=api_timeout_seconds, **options)
        response = result.get("content")
        if response and response.strip():
            break
        if attempt < empty_retries:
            print(f"Empty response for {problem['id']}, retrying...", flush=True)
    else:
        raise ValueError(f"Empty response after {empty_retries + 1} attempts")

    data = {
        "problem_id": problem["id"],
        "problem_index": problem_index,
        "title": problem["id"],
        "provider": provider,
        "model": model,
        "response": response,
        "timestamp": datetime.now().isoformat(),
    }
    data["reasoning_effort"] = reasoning_effort
    data["tools"] = tools
    details = result.get("reasoning_details") or result.get("thinking")
    if details:
        data["reasoning_details"] = details
    if result.get("usage"):
        data["usage"] = result["usage"]
    return data


def select_problems(args, indexed, saved_ids):
    ids = list(indexed)
    if args.problem is not None:
        ids = [pid.strip() for pid in args.problem.split(",")]
    elif args.range is not None:
        try:
            start, end = map(int, args.range.split("-"))
        except ValueError:
            raise ValueError("--range requires two indices, e.g. 0-9") from None
        if not 0 <= start <= end < len(ids):
            raise ValueError(f"--range must be within 0-{len(ids) - 1}")
        ids = ids[start:end + 1]
    elif not args.all and args.resume:
        if not saved_ids:
            raise ValueError("Older run without saved selection. Specify --problem, --range or --all.")
        ids = saved_ids
    if saved_ids and ids != saved_ids:
        raise ValueError("Selection conflicts with saved problem IDs")
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Select each problem once")
    unknown = set(ids) - indexed.keys()
    if unknown:
        raise ValueError(f"Unknown problem IDs: {sorted(unknown)}")
    return ids


def prepare_run(args):
    config = {}
    if args.resume:
        directory = args.resume
        if not directory.is_dir():
            raise ValueError(f"Resume directory not found: {directory}")
        config = load_run_config(directory)
        for key in ("provider", "model", "reasoning_effort", "tools", "parallel", "empty_retries"):
            value = getattr(args, key)
            if value is None:
                setattr(args, key, config.get(key))
            elif key in config and key not in ("parallel", "empty_retries") and value != config[key]:
                raise ValueError(f"--{key.replace('_', '-')} conflicts with saved {key}")
        if not args.provider or not args.model:
            raise ValueError("Missing run settings. Specify --provider and --model.")

    args.provider = args.provider or "openrouter"
    args.model = args.model or DEFAULT_MODELS[args.provider]
    pro = args.provider == "openai" and is_pro_model(args.model)
    args.tools = bool(args.tools)
    if args.tools and args.provider not in ("openai", "gemini"):
        raise ValueError("--tools requires direct OpenAI or Gemini")
    if args.provider == "gemini":
        effort = gemini.thinking_level(args.model).value.lower()
        if args.reasoning_effort and args.reasoning_effort != effort:
            raise ValueError(f"{args.model} uses --reasoning-effort {effort}")
        args.reasoning_effort = effort
    args.reasoning_effort = args.reasoning_effort or DEFAULT_REASONING_EFFORT
    if args.model.removeprefix("openai/") == "gpt-6.2-sol" and args.reasoning_effort == "none":
        raise ValueError("GPT-6.2 Sol requires reasoning")
    args.parallel = 1 if args.parallel is None else args.parallel
    args.empty_retries = 1 if args.empty_retries is None else args.empty_retries
    if args.parallel < 1 or args.empty_retries < 0:
        raise ValueError("--parallel must be positive and --empty-retries nonnegative")
    timeout = args.api_timeout_minutes
    if timeout is None:
        default = None if pro else DEFAULT_API_TIMEOUT_MINUTES
        timeout = config.get("api_timeout_minutes", os.getenv("OPENMATH_API_TIMEOUT_MINUTES", default))
    minutes = parse_optional_timeout_minutes(str(timeout))

    indexed = load_run_problems(_project_root, config, args.dataset, args.data_file)
    # Old tmux runs sometimes scored a partial run and recorded failed requests
    # alongside the scores. A finished summary identifies the attempted selection.
    prior = []
    saved_ids = config.get("problem_ids")
    if args.resume and not saved_ids and (directory / "evaluation.jsonl").exists():
        with (directory / "evaluation.jsonl").open() as f:
            prior = [json.loads(line) for line in f if line.strip()]
        if (directory / "summary.json").exists():
            attempted = {row.get("problem_id") for row in prior}
            if attempted - indexed.keys():
                raise ValueError("Prior evaluation contains unknown problem IDs")
            saved_ids = [pid for pid in indexed if pid in attempted]
    ids = select_problems(args, indexed, saved_ids)
    if not args.resume:
        directory = create_run_folder(args.provider, args.model, _project_root / "results")
    config.setdefault("run_id", uuid.uuid4().hex[:8])
    config.setdefault("timestamp", datetime.now().isoformat())
    config.update(provider=args.provider, model=args.model, reasoning_effort=args.reasoning_effort,
                  tools=args.tools, parallel=args.parallel, empty_retries=args.empty_retries,
                  api_timeout_minutes=minutes, output_dir=str(directory), problem_ids=ids)
    path = directory / "responses.jsonl"
    completed, empty = load_responses(path, config) if path.exists() else ({}, set())
    if (completed.keys() | empty) - set(ids):
        raise ValueError("Saved responses include problems outside the selected set")
    pending = [indexed[pid] for pid in ids if pid not in completed]
    if not args.debug and (pending or args.evaluate):
        scores = directory / "evaluation.jsonl"
        summary = directory / "summary.json"
        if scores.exists() or summary.exists():
            failed = {
                row.get("problem_id") for row in prior
                if row.get("error_type") == "runtime" or row.get("problem_id") in empty
            }
            scored = {row.get("problem_id") for row in prior} - failed
            if not failed or failed - set(ids) or scored - completed.keys():
                raise ValueError("Run already evaluated. To rescore, use evaluate_responses.py with --force.")
            backup = directory / f"previous_evaluation_{uuid.uuid4().hex[:8]}"
            backup.mkdir()
            for path in (scores, summary):
                if path.exists():
                    path.rename(backup / path.name)
            print(f"Preserved previous results in {backup}")
    if not (args.resume and args.debug):
        staged = directory / "config.json.tmp"
        staged.write_text(json.dumps(config, indent=2) + "\n")
        staged.replace(directory / "config.json")
    return directory, pending, minutes


def generate(args, directory, pending, minutes):
    lock = threading.Lock()

    def append(filename, row):
        with lock, (directory / filename).open("a+b") as f:
            if f.tell():
                f.seek(-1, os.SEEK_END)
                if f.read(1) != b"\n":
                    f.write(b"\n")
            f.write((json.dumps(row) + "\n").encode())

    def process(index, problem):
        mode = problem.get("evaluation_mode")
        append("prompts.jsonl", {
            "problem_id": problem["id"],
            "system_message": SYSTEM_MESSAGES.get(mode, SYSTEM_MESSAGES["ground_truth_computable"]),
            "prompt": problem["prompt"],
        })
        if not args.debug:
            row = run_single_problem(
                problem, index, args.provider, args.model, reasoning_effort=args.reasoning_effort,
                tools=args.tools, stream=args.parallel == 1, empty_retries=args.empty_retries,
                api_timeout_seconds=None if minutes is None else minutes * 60,
            )
            append("responses.jsonl", row)

    failures = 0
    with ThreadPoolExecutor(max_workers=args.parallel) as pool:
        jobs = {pool.submit(process, i, p): p["id"] for i, p in pending}
        try:
            for n, job in enumerate(as_completed(jobs), 1):
                label = f"[{n}/{len(jobs)}] {jobs[job]}"
                try:
                    job.result()
                except Exception as exc:
                    failures += 1
                    print(f"{label} failed: {exc}", file=sys.stderr, flush=True)
                else:
                    print(f"{label} {'prompt' if args.debug else 'response'} saved", flush=True)
        except KeyboardInterrupt:
            for job in jobs:
                job.cancel()
            raise
    return failures


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=DEFAULT_MODELS, help="Default: openrouter")
    parser.add_argument("--model", help="Defaults: " + ", ".join(f"{k}={v}" for k, v in DEFAULT_MODELS.items()))
    parser.add_argument("--reasoning-effort", choices=REASONING_EFFORTS, help="Default: high, model-specific for Gemini")
    parser.add_argument("--tools", action="store_true", default=None,
                        help="Enable web search on direct OpenAI or code execution and search on Gemini")
    add_dataset_argument(parser, default=None)
    parser.add_argument("--data-file", help="Custom problems JSON file")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--problem", "--problems", help="Exact problem ID or comma-separated IDs")
    selection.add_argument("--range", help="Inclusive zero-based indices, e.g. 0-9")
    selection.add_argument("--all", action="store_true", help="Select the full dataset when resuming older runs")
    parser.add_argument("--resume", type=Path, metavar="DIR", help="Generate missing responses for a saved run")
    parser.add_argument("--parallel", type=int, help="Concurrent generation requests (default: 1)")
    parser.add_argument("--api-timeout-minutes", help="Minutes per request or none (default: 75, none for OpenAI Pro)")
    parser.add_argument("--empty-retries", type=int, help="Retries for empty responses (default: 1)")
    parser.add_argument("--debug", action="store_true", help="Only save prompts, without making API calls")
    parser.add_argument("--evaluate", action="store_true", help="Score this run after successful generation")
    args = parser.parse_args(argv)
    try:
        directory, pending, minutes = prepare_run(args)
    except (OSError, ValueError, argparse.ArgumentTypeError) as exc:
        parser.error(str(exc))

    print(f"{args.provider} / {args.model} | effort {args.reasoning_effort} | tools {args.tools} | "
          f"{len(pending)} pending | parallel {args.parallel} | timeout {format_timeout_minutes(minutes)}")
    print(f"Run directory: {directory}", flush=True)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        failures = generate(args, directory, pending, minutes)
    except KeyboardInterrupt:
        print(f"Interrupted. Resume with --resume {directory}", file=sys.stderr)
        sys.exit(130)
    if failures:
        print(f"{failures} generation failure(s). Resume with --resume {directory}", file=sys.stderr)
        sys.exit(1)
    if args.evaluate and not args.debug:
        from evaluate_responses import main as evaluate_main
        evaluate_main([str(directory)])
    sys.exit(0)


if __name__ == "__main__":
    main()
