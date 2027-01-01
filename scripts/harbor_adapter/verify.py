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
    # Keep the complete evaluation local to the verifier. The hosted score
    # needs only the decision and a short explanation, never the answer key.
    metadata = {
        "problem_id": problem["id"],
        "mode": result["mode"],
        "error_type": result.get("error_type"),
    }
    for key in ("validator_message", "error_message", "compliance_status"):
        if message := result.get(key):
            metadata[key] = message[:4096]
    if comparison := result.get("baseline_comparison"):
        metadata["comparison"] = comparison["result"]
    details = {
        "status": "success",
        "scores": {"reward": {"value": reward}},
        "metadata": metadata,
    }
    (logs / "details.json").write_text(json.dumps(details, allow_nan=False) + "\n")
    (logs / "reward.json").write_text(json.dumps({"reward": reward}) + "\n")
    print(f"{problem['id']} reward={reward} error={result.get('error_type')}")
    (logs / "reward.txt").write_text(f"{reward}\n")


if __name__ == "__main__":
    # Harbor resolves an unset optional setting to the empty string. Preserve
    # the provider-specific model defaults from evaluator.compliance.
    if not os.environ.get("COMPLIANCE_MODEL"):
        os.environ.pop("COMPLIANCE_MODEL", None)
    case = json.loads((Path(__file__).resolve().parents[1] / "case.json").read_text())
    verify(case, Path("/logs/artifacts"), Path("/logs/verifier"))
