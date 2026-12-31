"""Scoring summaries shared by individual runs and combined results."""

from collections import Counter


MODES = {
    "numeric": "ground_truth_computable",
    "benchmark": "benchmark_best_known",
    "construction": "new_construction",
}


def passed(row):
    if row.get("mode") == "numeric":
        return bool(row.get("success"))
    if row.get("mode") == "construction":
        return bool(row.get("valid"))
    comparison = row.get("baseline_comparison") or {}
    return bool(row.get("mode") == "benchmark" and row.get("valid")
                and comparison.get("result") == "beats_baseline")


def compute_summary(evaluations, config=None, duration_seconds=0):
    config = config or {}
    total = len(evaluations)
    successes = 0
    by_mode = {name: {"total": 0, "passed": 0} for name in MODES.values()}
    by_solvability = {}
    errors = Counter()
    comparisons = dict.fromkeys(("beats_baseline", "matches_baseline", "below_baseline",
                                 "no_baseline", "invalid_metric"), 0)
    digits = []
    for row in evaluations:
        mode = row.get("mode")
        ok = passed(row)
        successes += ok
        if mode in MODES:
            group = by_mode[MODES[mode]]
            group["total"] += 1
            group["passed"] += ok
        level = row.get("solvability")
        if level is not None:
            group = by_solvability.setdefault(level, {"total": 0, "passed": 0})
            group["total"] += 1
            group["passed"] += ok
        if mode == "numeric" and row.get("matching_digits") is not None:
            digits.append(row["matching_digits"])
        if mode == "benchmark" and row.get("valid"):
            result = (row.get("baseline_comparison") or {}).get("result", "no_baseline")
            if result in comparisons:
                comparisons[result] += 1
        elif not ok:
            fallback = "validation" if mode in ("construction", "benchmark") else "unknown"
            errors[row.get("error_type") or fallback] += 1

    for group in (*by_mode.values(), *by_solvability.values()):
        group["pass_rate"] = f"{100 * group['passed'] / (group['total'] or 1):.1f}%"
    uncertain = errors["compliance_indeterminate"]
    return {
        **{k: config.get(k, "") for k in ("run_id", "timestamp", "provider", "model", "dataset")},
        "total_problems": total,
        "passed": successes,
        "failed": total - successes - uncertain,
        "indeterminate": uncertain,
        "pass_rate": f"{100 * successes / (total or 1):.1f}%",
        "by_evaluation_mode": by_mode,
        "by_error_type": dict(errors),
        "by_solvability": dict(sorted(by_solvability.items())),
        "benchmark_results": comparisons,
        "numeric_results": {
            "avg_matching_digits": round(sum(digits) / (len(digits) or 1), 1),
            "total_scored": len(digits),
        },
        "duration_seconds": round(duration_seconds, 1),
    }


def print_summary(summary):
    print(f"\nPassed {summary['passed']}/{summary['total_problems']} ({summary['pass_rate']})"
          f" | Failed {summary['failed']} | Indeterminate {summary['indeterminate']}")
    for name, counts in summary["by_evaluation_mode"].items():
        if counts["total"]:
            print(f"  {name}: {counts['passed']}/{counts['total']} ({counts['pass_rate']})")
    for name in ("benchmark_results", "by_error_type"):
        counts = [f"{key}={value}" for key, value in summary[name].items() if value]
        if counts:
            print(f"  {name}: {', '.join(counts)}")
