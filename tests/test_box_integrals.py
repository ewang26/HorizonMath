"""Check the six-dimensional box integral against independent quadrature."""

from mpmath import mp

from tests._dataset import load_compute, problem


def test_box_integral_b6_reference():
    # Simulate a caller using default precision. The script must still
    # compute all 110 promised digits without changing the caller's context.
    with mp.workdps(15):
        computed = load_compute("box_integral_b6_1")()
        assert mp.dps == 15

    with mp.workdps(125):
        # Integrate directly in u, without the reference script's series
        # or tangent substitution. Beyond 22, erfc(u) < 10^-210, so we
        # can replace erf(u) by 1 and integrate the remaining tail exactly.
        c = mp.sqrt(mp.pi) / 2

        def integrand(u):
            return -mp.expm1(6 * mp.log(c * mp.erf(u) / u)) / u**2

        end = mp.mpf(22)
        tail = 1 / end - c**6 / (7 * end**7)
        integral = mp.quadgl(integrand, [0, 1, 3, 6, 12, end])
        expected = (integral + tail) / mp.sqrt(mp.pi)
        assert mp.nstr(computed, 110) == mp.nstr(expected, 110)
        # The benchmark stores a truncated prefix of the full value.
        stored = problem("box_integral_b6_1")["numeric_value"]
        assert mp.nstr(expected, 120).startswith(stored)
