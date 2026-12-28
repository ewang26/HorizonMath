"""Check box references without relying on candidate closed forms."""

import pytest
from mpmath import mp

from tests._dataset import load_compute, problem


def test_five_dimensional_import_preserves_precision():
    with mp.workdps(15):
        load_compute("box_integral_b5_neg2")
        assert mp.dps == 15


@pytest.mark.parametrize("n", [6, 7])
def test_first_moment_reference(n):
    slug = f"box_integral_b{n}_1"
    row = problem(slug)
    assert "candidate" in row["source_note"].lower()
    assert "remains open" not in row["prompt"]
    assert "No closed-form expression is currently known" not in row["prompt"]

    # Import and compute at default precision. The script must still
    # compute all 110 promised digits without changing the caller's context.
    with mp.workdps(15):
        compute = load_compute(slug)
        assert mp.dps == 15
        computed = compute()
        assert mp.dps == 15

    with mp.workdps(125):
        # Integrate directly in u, without the reference script's series
        # or tangent substitution. Beyond 22, erfc(u) < 10^-210, so we
        # can replace erf(u) by 1 and integrate the remaining tail exactly.
        c = mp.sqrt(mp.pi) / 2

        def integrand(u):
            return -mp.expm1(n * mp.log(c * mp.erf(u) / u)) / u**2

        end = mp.mpf(22)
        tail = 1 / end - c**n / ((n + 1) * end**(n + 1))
        integral = mp.quadgl(integrand, [0, 1, 3, 6, 12, end])
        expected = (integral + tail) / mp.sqrt(mp.pi)
        assert mp.nstr(computed, 110) == mp.nstr(expected, 110)
        assert mp.nstr(expected, 120).startswith(row["numeric_value"])
