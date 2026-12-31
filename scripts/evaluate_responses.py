#!/usr/bin/env python3
"""Evaluate saved HorizonMath responses with Harbor or the standalone evaluator."""

import argparse
import json
import os
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

# Load .env and map GEMINI_API_KEY -> GOOGLE_API_KEY for compliance checker
_project_root = Path(__file__).parent.parent
from dotenv import load_dotenv
load_dotenv(_project_root / ".env")
if os.getenv("GEMINI_API_KEY") and not os.getenv("GOOGLE_API_KEY"):
    os.environ["GOOGLE_API_KEY"] = os.environ["GEMINI_API_KEY"]

# Add scripts directory to path for imports
_script_dir = Path(__file__).parent
if str(_script_dir) not in sys.path:
    sys.path.insert(0, str(_script_dir))

from dataset import add_dataset_argument, load_responses, load_run_config, load_run_problems
from run_summary import compute_summary, print_summary
from evaluate import (
    evaluate_problem,
    evaluate_benchmark_problem,
    evaluate_construction_problem,
    determine_mode,
)
from evaluator import extract_proposed_solution, check_solution_compliance
from baseline_comparator import load_baselines


def _sanitize_for_json(obj):
    """Recursively convert numpy/non-native types to JSON-serializable Python types."""
    if isinstance(obj, dict):
        return {k: _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_json(v) for v in obj]
    # numpy scalars/arrays (np.bool_, np.int64, np.float64, np.ndarray, ...) are
    # not subclasses of Python bool/int/float, so isinstance checks miss them and
    # json.dumps then chokes. Detect them by module and convert via .item()/.tolist().
    if type(obj).__module__ == "numpy":
        if getattr(obj, "ndim", 0) > 0 and hasattr(obj, "tolist"):
            return _sanitize_for_json(obj.tolist())
        if hasattr(obj, "item"):
            return _sanitize_for_json(obj.item())
    if isinstance(obj, bool):
        return bool(obj)
    if isinstance(obj, int):
        return int(obj)
    if isinstance(obj, float):
        return float(obj)
    return obj


def evaluate_response(problem, problem_index, response, baselines):
    """Apply the local validator and review numerically correct answers."""
    mode = determine_mode(problem, "auto")
    if mode == "construction":
        result = evaluate_construction_problem(problem, problem_index, response)
    elif mode == "benchmark":
        result = evaluate_benchmark_problem(problem, problem_index, response, baselines)
    else:
        result = evaluate_problem(problem, problem_index, response)
    row = {**asdict(result), "problem_id": problem["id"], "mode": mode,
           "solvability": problem.get("solvability")}
    if mode != "numeric" or not result.success:
        return row

    extraction = extract_proposed_solution(response)
    if not extraction or not extraction.code:
        row.update(success=False, error_type="extraction", error_message="No code to review")
        return row
    review = check_solution_compliance(extraction.code, problem_prompt=problem.get("prompt", ""))
    row.update(compliance_check=True, compliance_passed=review.compliant,
               compliance_status=review.status, compliance_reason=review.reason,
               compliance_provider=review.provider, compliance_model=review.model)
    if review.compliant is not True:
        error = "compliance_indeterminate" if review.compliant is None else "compliance"
        row.update(success=False, error_type=error, error_message=review.reason)
    return row


def format_summary_line(index: int, total: int, problem: dict, eval_result: dict) -> str:
    """Format a one-line summary string for a problem result."""
    problem_id = problem["id"]
    mode = eval_result.get("mode", "unknown")

    if mode == "numeric":
        digits = eval_result.get("matching_digits")
        if eval_result.get("success"):
            compliance_str = ""
            if eval_result.get("compliance_check"):
                compliance_str = ", compliant" if eval_result.get("compliance_passed") else ""
            return f"[{index + 1}/{total}] {problem_id} — PASS ({digits} digits{compliance_str})"
        else:
            error_type = eval_result.get("error_type", "unknown")
            if error_type == "compliance":
                reason = eval_result.get("compliance_reason", "")
                return f"[{index + 1}/{total}] {problem_id} — FAIL (compliance: {reason[:60]})"
            if error_type == "compliance_indeterminate":
                reason = eval_result.get("compliance_reason", "")
                return f"[{index + 1}/{total}] {problem_id} — INDETERMINATE (compliance: {reason[:60]})"
            digits_str = f", {digits} digits" if digits is not None else ""
            return f"[{index + 1}/{total}] {problem_id} — FAIL ({error_type}{digits_str})"
    elif mode == "construction":
        if eval_result.get("valid"):
            return f"[{index + 1}/{total}] {problem_id} — VALID"
        else:
            error_type = eval_result.get("error_type") or "validation"
            return f"[{index + 1}/{total}] {problem_id} — INVALID ({error_type})"
    else:
        if eval_result.get("valid"):
            bc = eval_result.get("baseline_comparison")
            bc_result = bc.get("result", "no_baseline") if bc else "no_baseline"
            if bc_result == "beats_baseline":
                later = (bc or {}).get("later_reference")
                detail = f", later reference {later['result']}" if later else ""
                return f"[{index + 1}/{total}] {problem_id} — VALID ({bc_result}{detail})"
            return f"[{index + 1}/{total}] {problem_id} — VALID ({bc_result}) — not counted as passed"
        else:
            error_type = eval_result.get("error_type") or "validation"
            return f"[{index + 1}/{total}] {problem_id} — INVALID ({error_type})"


def print_github_response_group(
    index: int,
    total: int,
    problem: dict,
    eval_result: dict,
    response: str,
) -> None:
    """Print model response in a collapsed GitHub Actions log group."""
    summary_line = format_summary_line(index, total, problem, eval_result)
    print(f"::group::{summary_line} — model response")
    print(response)
    print("::endgroup::")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_dir", type=Path, help="Run directory containing responses.jsonl")
    parser.add_argument("--data-file", help="Custom problems file for runs without saved settings")
    add_dataset_argument(parser, default=None)
    parser.add_argument("--baselines-file", default="data/baselines.json")
    parser.add_argument("--force", action="store_true", help="Replace existing scores after evaluation")
    parser.add_argument("--local", action="store_true", help="Run submissions on this host instead of in Harbor")
    args = parser.parse_args(argv)
    directory = args.results_dir
    outputs = ("evaluation.jsonl", "summary.json")
    if not args.force and any((directory / name).exists() for name in outputs):
        parser.error("Run already evaluated. Use --force to replace existing scores.")

    try:
        config = load_run_config(directory)
        indexed = load_run_problems(_project_root, config, args.dataset, args.data_file)
        responses, empty = load_responses(directory / "responses.jsonl", config)
        if empty:
            raise ValueError(f"Missing answers for {sorted(empty)}. Resume generation first.")
        if not responses:
            raise ValueError("No nonempty responses to evaluate")
        unknown = responses.keys() - indexed.keys()
        if unknown:
            raise ValueError(f"Unknown problem IDs: {sorted(unknown)}")
        if "problem_ids" in config and set(config["problem_ids"]) != responses.keys():
            raise ValueError("Responses do not match the saved selection. Resume generation first.")
        previous = directory / "evaluation.jsonl"
        if previous.exists() and "problem_ids" not in config:
            # Legacy runs recorded generation failures in the evaluation file.
            for line in previous.read_text().splitlines():
                if line.strip():
                    entry = json.loads(line)
                    if entry.get("error_type") == "runtime" and entry.get("problem_id") not in responses:
                        raise ValueError("Unresolved generation errors. Resume generation first.")
        baselines_path = _project_root / args.baselines_file
        if not baselines_path.is_file():
            raise ValueError(f"Missing baselines file: {baselines_path}")
        if args.local:
            baselines = load_baselines(baselines_path)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    start = datetime.now()
    evaluations = []
    print(f"Evaluating {len(responses)} responses in {directory}")
    if not args.local:
        from harbor_adapter.runner import grade_responses

        try:
            graded = grade_responses(directory, config, responses, baselines_path)
        except (OSError, ValueError, KeyError, RuntimeError) as exc:
            parser.error(str(exc))
    # Keep previous scores intact if a forced re-evaluation is interrupted.
    with TemporaryDirectory(dir=directory) as staging:
        with (Path(staging) / "evaluation.jsonl").open("w") as f:
            for n, (pid, response) in enumerate(responses.items()):
                index, problem = indexed[pid]
                text = response["response"]
                if args.local:
                    row = _sanitize_for_json(evaluate_response(problem, index, text, baselines))
                else:
                    row = graded[pid]
                evaluations.append(row)
                f.write(json.dumps(row) + "\n")
                print(format_summary_line(n, len(responses), problem, row), flush=True)
                if os.getenv("GITHUB_ACTIONS") == "true":
                    print_github_response_group(n, len(responses), problem, row, text)
        summary = compute_summary(evaluations, config, (datetime.now() - start).total_seconds())
        (Path(staging) / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        for name in outputs:
            (Path(staging) / name).replace(directory / name)
    print_summary(summary)


if __name__ == "__main__":
    main()
