"""Harbor verifier entry point, copied into each task's tests/scripts directory."""

import json
import os
from pathlib import Path

from evaluate_responses import _sanitize_for_json, evaluate_response
from evaluator.code_extraction import PythonSource
from run_summary import passed


def read_submission(artifacts: Path) -> str:
    # Direct and replay agents provide the unmodified model response.
    source = artifacts / "solution.py"
    raw = artifacts / "response.txt"
    if source.is_file() and not source.is_symlink():
        return PythonSource(source.read_text(encoding="utf-8-sig"))
    if raw.is_file() and not raw.is_symlink():
        return raw.read_text(encoding="utf-8")
    return ""


def verify(case: dict, artifacts: Path, logs: Path) -> None:
    logs.mkdir(exist_ok=True, parents=True)
    problem = case["problem"]
    if (
        problem.get("evaluation_mode", "ground_truth_computable")
        != "ground_truth_computable"
    ):
        from validator_registry import get_validator

        if not callable(get_validator(problem["id"])):
            raise RuntimeError(f"Cannot load validator for {problem['id']}")

    try:
        response = read_submission(artifacts)
    except UnicodeDecodeError:
        response = ""
    result = evaluate_response(problem, case["index"], response, case["baselines"])
    result = _sanitize_for_json(result)
    reward = int(passed(result))
    (logs / "evaluation.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"{problem['id']} reward={reward} error={result.get('error_type')}")
    (logs / "reward.txt").write_text(f"{reward}\n")


if __name__ == "__main__":
    # Harbor resolves an unset optional setting to the empty string. Preserve
    # the provider-specific model defaults from evaluator.compliance.
    if not os.environ.get("COMPLIANCE_MODEL"):
        os.environ.pop("COMPLIANCE_MODEL", None)
    case = json.loads((Path(__file__).resolve().parents[1] / "case.json").read_text())
    verify(case, Path("/logs/artifacts"), Path("/logs/verifier"))
