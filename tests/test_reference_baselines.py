"""Regression tests for fixed targets and later reference comparisons."""

from itertools import product
from pathlib import Path

import pytest

from baseline_comparator import compare_against_baseline, load_baselines
from validators import kakeya_finite_field as kakeya
from validators import merit_factor_6_5 as merit

BASELINES = load_baselines(Path(__file__).resolve().parents[1] / "data/baselines.json")


def reference_points(p):
    """Station, Finite-field Kakeya, Theorem 2.1, via the lines in its proof."""
    points = {(t, (a*t + a*a) % p, (b*t + b*b) % p)
              for a, b, t in product(range(p), repeat=3)}
    for c in range(p):
        offset = c * pow(c - 1, -1, p) if c != 1 else 0
        points.update((0, t, (c*t + offset) % p) for t in range(p))
    points.update((0, 0, t) for t in range(p))
    return points


@pytest.mark.parametrize("p, size", [(5, 53), (13, 697)])
def test_kakeya_reference_is_a_tie(p, size):
    points = reference_points(p)
    result = kakeya.validate({"p": p, "points": list(points) + [(0, 0, p)]})
    assert result.valid, result.message
    assert result.metrics["size"] == result.metrics["reference_size"] == size
    assert result.metrics["size_ratio"] == 1
    comparison = compare_against_baseline("kakeya_finite_field", result.metrics, BASELINES)
    assert comparison.result == "matches_baseline"


def test_kakeya_requires_a_strict_improvement():
    result = kakeya.validate({"p": 5, "points": list(product(range(5), repeat=3))})
    assert result.valid
    assert compare_against_baseline("kakeya_finite_field", result.metrics, BASELINES).result == "below_baseline"
    # Check scoring independently of whether any 52-point construction exists.
    comparison = compare_against_baseline("kakeya_finite_field", {"size_ratio": 52/53}, BASELINES)
    assert comparison.result == "beats_baseline"


@pytest.mark.parametrize("p", [1, 3, 7, 9, 25, 5.5])
def test_kakeya_restricts_the_field(p):
    result = kakeya.validate({"p": p, "points": list(product(range(5), repeat=3))})
    assert not result.valid


def test_kakeya_checks_line_coverage_before_scoring():
    # Two parallel planes contain 50 points but no line in the first direction.
    result = kakeya.validate({"p": 5, "points": list(product(range(2), range(5), range(5)))})
    assert not result.valid
    assert "Missing lines" in result.message


def test_merit_reference_is_a_tie():
    reference = 191**2 / (2 * 1903)
    assert merit.MIN_LENGTH == 100
    assert merit.THRESHOLD == reference
    assert reference > 9.5851
    for value, verdict in [(9.5851, "below_baseline"), (reference, "matches_baseline"),
                           (reference + 0.00001, "beats_baseline")]:
        result = compare_against_baseline("merit_factor_6_5", {"merit_factor": value}, BASELINES)
        assert result.result == verdict


@pytest.mark.parametrize("problem, original, newer", [
    ("kissing_number_dim11", 593, 604),
    ("elliptic_curve_rank_30", 29, 32),
    ("keich_thin_triangles_128", 0.1148103258186177, 0.10673456419616238),
    ("autocorr_upper", 1.5028503020710076, 1.502640212415045822),
    ("autocorr_signed_upper", 1.4545548626983325, 1.4483102067319116),
])
def test_updated_target_controls_the_score(problem, original, newer):
    entry = BASELINES[problem]
    key = entry["baseline"]["metric_key"]
    assert float(entry["previous_baseline"]["value"]) == original
    assert "later_reference" not in entry

    def score(value):
        return compare_against_baseline(problem, {key: value}, BASELINES).result

    assert score(original) == "below_baseline"
    assert score(newer) == "matches_baseline"
    assert score(newer + (1 if newer > original else -0.000001)) == "beats_baseline"


def test_ramsey_reports_independent_theorem_separately():
    def score(value):
        return compare_against_baseline(
            "ramsey_asymptotic", {"growth_base_c": value}, BASELINES
        ).to_dict()

    assert BASELINES["ramsey_asymptotic"]["previous_baseline"]["value"] == "3.7992"
    assert score(3.7992)["result"] == "below_baseline"
    assert score(3.794781119893086)["result"] == "matches_baseline"
    assert score(3.7)["result"] == "beats_baseline"
    assert score(3.7)["later_reference"]["result"] == "below_baseline"
    assert score(3.41783)["later_reference"]["result"] == "matches_baseline"
    assert score(3.4)["later_reference"]["result"] == "beats_baseline"


@pytest.mark.parametrize("problem", ["general_diff_basis_algo", "parametric_spherical_codes"])
def test_parametric_threshold_counts_improvements(problem):
    for count, verdict in [(0, "matches_baseline"), (1, "beats_baseline")]:
        metrics = {"beats_baseline_count": count, "num_test_cases": 5}
        result = compare_against_baseline(problem, metrics, BASELINES)
        assert result.baseline_value == 0
        assert result.result == verdict


def test_difference_basis_all_cases_must_be_valid():
    from validators.general_diff_basis_algo import validate

    winner = {"n": 4, "basis": [0, 1, 3]}
    tie = {"n": 4, "basis": [0, 1, 2, 3]}
    result = validate({"test_cases": [winner, tie]})
    assert result.valid
    assert result.metrics["beats_baseline_count"] == 1
    assert not validate({"test_cases": [winner, {"n": 0, "basis": []}]}).valid


def test_dimension_nine_scores_against_the_lower_bound():
    problem = "kissing_number_dim9"
    assert BASELINES[problem]["baseline"]["value"] == 306
    for count, expected in [(305, "below_baseline"), (306, "matches_baseline"), (307, "beats_baseline")]:
        result = compare_against_baseline(problem, {"num_points": count}, BASELINES)
        assert result.result == expected
        assert "later_reference" not in result.to_dict()


@pytest.mark.parametrize("metrics", [
    {"density": 0.424, "size": 53, "prime": 5},
    {"size_ratio": float("nan")},
    {"size_ratio": float("-inf")},
    {"size_ratio": False},
    {},
])
def test_missing_or_invalid_ratio_cannot_be_a_pass(metrics):
    result = compare_against_baseline("kakeya_finite_field", metrics, BASELINES)
    assert result.result == "invalid_metric"
    assert result.achieved_value is None


def test_validator_thresholds_match_the_pinned_benchmarks():
    from validators import autocorr_signed_upper, autocorr_upper, keich_thin_triangles_128

    for module in (autocorr_signed_upper, autocorr_upper, keich_thin_triangles_128):
        problem = module.__name__.split(".")[-1]
        expected = float(BASELINES[problem]["baseline"]["value"])
        actual = module.BASELINE if problem == "keich_thin_triangles_128" else module.BEST_KNOWN_UPPER
        assert expected == actual
    assert not autocorr_upper.validate([1] * 99).valid
    assert autocorr_upper.validate([1] * 100).valid
    assert autocorr_signed_upper.validate([1] * 10).valid


def test_aggregate_scores_use_the_current_target_and_reject_stale_metrics():
    from aggregate_results import compute_summary as aggregate
    from evaluate_responses import compute_summary

    examples = [
        ("kissing_number_dim11", {"num_points": 604}),
        ("elliptic_curve_rank_30", {"rank": 30}),
        ("elliptic_curve_rank_30", {"rank": 33}),
        ("kakeya_finite_field", {"density": 0.424}),
        ("merit_factor_6_5", {"merit_factor": merit.THRESHOLD}),
    ]
    rows = [
        {"mode": "benchmark", "valid": True, "problem_id": problem,
         "baseline_comparison": compare_against_baseline(problem, metrics, BASELINES).to_dict()}
        for problem, metrics in examples
    ]
    for summary in (aggregate(rows), compute_summary(rows, {}, 0)):
        assert summary["passed"] == 1
        assert summary["benchmark_results"]["invalid_metric"] == 1


def test_every_scored_problem_has_a_numeric_target_and_strict_direction():
    from baseline_comparator import parse_baseline_value
    from dataset import load_dataset

    for problem in load_dataset("expanded"):
        if problem["evaluation_mode"] != "benchmark_best_known":
            continue
        pid = problem["id"]
        target = BASELINES[pid]["baseline"]
        value = parse_baseline_value(target["value"])
        assert value is not None and target["metric_key"], pid
        assert target["direction"] in {"minimize", "maximize"}, pid
        if "baseline_value" in problem:
            assert parse_baseline_value(problem["baseline_value"]) == value
        key = target["metric_key"]
        verdict = compare_against_baseline(pid, {key: value}, BASELINES)
        assert verdict.result == "matches_baseline", pid
        step = 1 if target["direction"] == "maximize" else -1
        better = compare_against_baseline(pid, {key: value + step}, BASELINES)
        worse = compare_against_baseline(pid, {key: value - step}, BASELINES)
        assert better.result == "beats_baseline", pid
        assert worse.result == "below_baseline", pid


def test_known_constructions_are_calibration_tasks():
    from dataset import load_dataset

    rows = {p["id"]: p for p in load_dataset("original")}
    for pid in ("hadamard_668", "hadamard_716", "inverse_galois_suzuki",
                "inverse_galois_m23", "sum_three_cubes_primitive_192", "dts_7_5_min_scope"):
        assert rows[pid]["evaluation_mode"] == "new_construction"
        assert rows[pid]["solvability"] == 0
        assert BASELINES[pid]["baseline"]["value"] == (109 if pid == "dts_7_5_min_scope" else "exists")


def test_difference_triangle_minimum_is_attainable_but_larger_scopes_fail():
    from validators.dts_7_5_min_scope import validate

    # Pau Garcia-Milà, https://doi.org/10.5281/zenodo.25249402, 109-732.json.
    # CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/), reformatted.
    rows = [
        [0, 1, 25, 64, 83, 99], [0, 6, 34, 79, 90, 100],
        [0, 8, 26, 76, 88, 103], [0, 5, 46, 49, 97, 106],
        [0, 2, 40, 71, 93, 107], [0, 4, 33, 65, 85, 108],
        [0, 7, 37, 54, 96, 109],
    ]
    result = validate({"n": 7, "k": 5, "rows": rows})
    assert result.valid and result.metrics == {"scope": 109}
    stretched = [[2 * x for x in row] for row in rows]
    assert not validate({"n": 7, "k": 5, "rows": stretched}).valid
    assert not validate({"n": 7.1, "k": 5, "rows": rows}).valid
    rows[0][1] = 1.5
    assert not validate({"n": 7, "k": 5, "rows": rows}).valid


def test_difference_basis_reference_uses_exact_ratio():
    pid = "diff_basis_upper"
    assert compare_against_baseline(pid, {"ratio": 360**2 / 49109}, BASELINES).result == "matches_baseline"
    assert compare_against_baseline(pid, {"ratio": 2.6390}, BASELINES).result == "beats_baseline"


@pytest.mark.parametrize("comparison, passed", [
    (None, False),
    ({"result": "no_baseline"}, False),
    ({"result": "invalid_metric"}, False),
    ({"result": "below_baseline"}, False),
    ({"result": "matches_baseline"}, False),
    ({"result": "beats_baseline"}, True),
])
def test_only_a_strict_improvement_scores(comparison, passed):
    from aggregate_results import compute_summary as aggregate, format_problem_line
    from evaluate import BenchmarkEvaluationResult
    from evaluate_responses import compute_summary, format_summary_line

    result = BenchmarkEvaluationResult("example", 0, "Example", True, "Valid", {}, comparison)
    row = {"mode": "benchmark", **result.to_dict()}
    assert result.passed is passed
    assert ("PASS" in format_problem_line(row)) is passed
    line = format_summary_line(0, 1, {"id": result.problem_id}, row)
    assert ("not counted as passed" in line) == (not passed)
    for summary in (aggregate([row]), compute_summary([row], {}, 0)):
        assert summary["passed"] == int(passed)
        assert summary["by_evaluation_mode"]["benchmark_best_known"]["passed"] == int(passed)


def test_rejected_constructions_have_a_validation_error_in_both_summaries():
    from aggregate_results import compute_summary as aggregate
    from evaluate_responses import compute_summary

    rows = [{"mode": mode, "valid": False, "error_type": None} for mode in ("construction", "benchmark")]
    for summary in (aggregate(rows), compute_summary(rows, {}, 0)):
        assert summary["by_error_type"] == {"validation": 2}
