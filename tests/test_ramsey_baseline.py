"""Regression checks for the corrected Ramsey certificate acceptance condition."""

from validators import ramsey_asymptotic as ramsey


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
