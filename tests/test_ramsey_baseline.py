"""Regression checks for the corrected Ramsey certificate acceptance condition."""

import json
from pathlib import Path

import pytest

from validators import ramsey_asymptotic as ramsey


@pytest.fixture
def certificate():
    path = Path(__file__).parent / "fixtures/research/ramsey_asymptotic.json"
    return json.loads(path.read_text())


def test_continuous_reference(certificate):
    result = ramsey.validate(certificate)
    assert result.valid, result.message
    assert result.metrics["growth_base_c"] == 3.794781119893086


@pytest.mark.parametrize("key, value", [
    ("format", "step"),
    ("interior_knots", [0.001]),
    ("interior_knots", [1.0]),
    ("interior_knots", [0.2, 0.2]),
    ("interior_knots", [0.3, 0.2]),
    ("interior_knots", [float("nan")]),
    ("interior_knots", [i / 1000 for i in range(2, 503)]),
    ("M_right", [0.1]),
    ("Y_right", [0.1, 1.0, 0.2]),
])
def test_rejects_malformed_witness(key, value):
    knots = value if key == "interior_knots" else [0.2, 0.3]
    solution = {
        "format": "linear-v1",
        "interior_knots": knots,
        "M_right": [0.1] * (len(knots) + 1),
        "Y_right": [0.2] * (len(knots) + 1),
    }
    solution[key] = value
    with pytest.raises(ValueError):
        ramsey.parse_witness(solution)


def test_linear_intervals_cover_both_endpoints_and_interior():
    args = map(ramsey.iv.mpf, ["0.25", "0.5", "0.125", "0.25", "0.75", "0.5"])
    panels = list(ramsey.linear_intervals(*args))
    for i, (lam, m, y) in enumerate(panels):
        for u in (i / len(panels), (i + 0.5) / len(panels), (i + 1) / len(panels)):
            assert 0.25 + 0.25 * u in lam
            assert 0.125 + 0.125 * u in m
            assert 0.75 - 0.25 * u in y


def test_rejects_bad_first_segment(certificate):
    # This first endpoint is too large to satisfy the rate bound near the split.
    certificate["Y_right"][0] = 0.1
    result = ramsey.validate(certificate)
    assert not result.valid
    assert "R_0 check failed" in result.message


def test_one_sided_rate_bound_is_not_a_certificate():
    # a+mu*b passes at mu=1 but fails for smaller mu; the swapped
    # orientation alone was sufficient for the old validator to accept.
    a = ramsey.mp.mpf("0.02")
    b = ramsey.mp.mpf("1.5")
    mu = ramsey.mp.mpf("0.1")
    assert b + mu * a > ramsey.U(mu)
    assert a + mu * b < ramsey.U(mu)
    assert b < ramsey.B_of_a(a)


def test_erdos_szekeres_boundary_is_accepted():
    x = ramsey.mp.mpf("0.3")
    y = 1 - x
    assert -ramsey.mp.log(y) > ramsey.B_of_a(-ramsey.mp.log(x))


def test_extreme_boundary_inputs_fail_closed():
    assert ramsey.B_of_a(ramsey.mp.mpf("1e-100")) == ramsey.mp.inf
    assert ramsey.B_of_a(ramsey.mp.mpf("1000")) == ramsey.mp.inf


def test_published_quintic_fails_corrected_large_lambda_check():
    # These witness values lie in the appendix submission's step functions
    # at lambda=0.01. A point interval suffices to show failure.
    coeffs = [ramsey.mp.mpf(v) for v in ("-0.25", "0.033", "0.08", "0", "-0.0778")]
    lam = ramsey.mp.mpf("0.01")
    m = ramsey.mp.mpf("0.00946661126307717")
    y = ramsey.mp.mpf("0.26840254945178316")
    ok, reason, _, _ = ramsey.check_large_interval(lam, lam, coeffs, m, y)
    assert not ok
    assert "R_0 check failed" in reason


def test_small_lambda_uses_proved_erdos_szekeres_boundary():
    coeffs = [ramsey.mp.mpf(v) for v in ("-0.25", "0.033", "0.08", "0", "-0.0778")]
    ok, _, tail = ramsey.validate_analytic_small_tail(coeffs)
    assert ok
    assert tail == ramsey.LAMBDA_SPLIT
