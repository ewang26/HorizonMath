from mpmath import mp

from tests._dataset import load_compute, problem

SLUG = "gauss_kuzmin_wirsing_constant"
OEIS_PREFIX = "0.3036630028987326585974481219015562331108773522536578951882454814672269952942469109843408119343636368"


def test_problem_schema():
    p = problem(SLUG)
    expected_keys = {
        "id", "prompt", "output_type", "domain", "evaluation_mode",
        "solvability", "numeric_value", "source_url", "source_note",
    }
    assert set(p.keys()) == expected_keys
    assert p["id"] == SLUG
    assert p["output_type"] == "constant"
    assert p["evaluation_mode"] == "ground_truth_computable"
    assert p["solvability"] >= 1
    assert len(p["numeric_value"].split(".")[1]) >= 105


def test_numeric_value_matches_oeis_100_digits():
    p = problem(SLUG)
    assert p["numeric_value"].startswith(OEIS_PREFIX), (
        f"numeric_value {p['numeric_value'][:105]} does not start with OEIS prefix {OEIS_PREFIX}"
    )


def test_numerics_compute_matches_problem_json():
    p = problem(SLUG)
    val = load_compute(SLUG)()
    mp.dps = 120
    ref = mp.mpf(p["numeric_value"])
    assert abs(val - ref) < mp.mpf("1e-105")
