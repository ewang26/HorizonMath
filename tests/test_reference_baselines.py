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
    ("ramsey_asymptotic", 3.7992, 3.69507),
    ("keich_thin_triangles_128", 0.1148103258186177, 0.10673456419616238),
    ("autocorr_upper", 1.5028503020710076, 1.5026681854204647),
    ("autocorr_signed_upper", 1.4545548626983325, 1.4483102067319116),
])
def test_later_reference_is_independent_of_the_benchmark(problem, original, newer):
    key = BASELINES[problem]["baseline"]["metric_key"]

    def score(value):
        return compare_against_baseline(problem, {key: value}, BASELINES).to_dict()

    assert score(original)["result"] == "matches_baseline"
    assert score(original)["later_reference"]["result"] == "below_baseline"
    assert score(newer)["result"] == "beats_baseline"
    assert score(newer)["later_reference"]["result"] == "matches_baseline"
    assert score(newer)["later_reference"]["value"] == newer
    assert score(newer)["later_reference"]["url"].startswith("https://")
    step = 1 if newer > original else -0.000001
    assert score(newer + step)["later_reference"]["result"] == "beats_baseline"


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


def test_aggregate_scores_use_the_fixed_target_and_reject_stale_metrics():
    from aggregate_results import compute_summary as aggregate
    from evaluate_responses import compute_summary

    examples = [
        ("kissing_number_dim11", {"num_points": 604}),
        ("elliptic_curve_rank_30", {"rank": 30}),
        ("kakeya_finite_field", {"density": 0.424}),
        ("merit_factor_6_5", {"merit_factor": merit.THRESHOLD}),
    ]
    rows = [
        {"mode": "benchmark", "valid": True, "problem_id": problem,
         "baseline_comparison": compare_against_baseline(problem, metrics, BASELINES).to_dict()}
        for problem, metrics in examples
    ]
    for summary in (aggregate(rows), compute_summary(rows, {}, 0)):
        assert summary["passed"] == 2
        assert summary["benchmark_results"]["invalid_metric"] == 1
