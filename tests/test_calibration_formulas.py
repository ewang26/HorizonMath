"""Independent evaluations of the three closed-form calibration prompts."""

import pytest
from mpmath import mp

from tests._dataset import load_compute, problem


@pytest.mark.parametrize("slug", [
    "central_binomial_s5", "elliptic_k_moment_3", "w4_watson_integral",
])
def test_known_evaluations_are_calibration(slug):
    row = problem(slug)
    assert row["solvability"] == 0
    for claim in ("unsolved", "is open", "no known symbolic expression"):
        assert claim not in row["prompt"].lower()


def check_reference(slug, value):
    # Compare within one unit of the last stored decimal place.
    stored = problem(slug)["numeric_value"]
    places = len(stored.split(".")[1])
    assert places >= 109
    assert abs(value - mp.mpf(stored)) < mp.mpf(10)**(-places)


def test_central_binomial_s5():
    # Borwein, Broadhurst and Kamnitzer, Theorem 1.
    with mp.workdps(125):
        cl4 = mp.im(mp.polylog(4, mp.exp(mp.j * mp.pi / 3)))
        value = 2 * mp.pi * cl4 + (2 * mp.zeta(3) * mp.zeta(2) - 19 * mp.zeta(5)) / 3
        check_reference("central_binomial_s5", value)


def test_third_elliptic_moment():
    # Rogers, Wan and Zucker (1) evaluates the complementary moment.
    # Equation (2) converts to the modulus convention in the prompt.
    with mp.workdps(125):
        complementary = mp.gamma(mp.mpf(1) / 4)**8 / (128 * mp.pi**2)
        check_reference("elliptic_k_moment_3", 3 * complementary / 10)


def test_watson_normalization():
    with mp.workdps(15):
        computed = load_compute("w4_watson_integral")()
        assert mp.dps == 15

    # Zhou (2.2.1) gives the sunrise amplitude. Equations (2.1.1)
    # and (2.1.2) fix the scale relative to the Watson integral.
    with mp.workdps(125):
        a, b, c = mp.mpf(1) / 6, mp.mpf(1) / 3, mp.mpf(1) / 2
        ratio = (mp.gamma(b) / mp.sqrt(mp.pi))**9
        f = mp.hyper([a, b, b, c], [2*b, 5*a, 5*a], 1)
        g = mp.hyper([c, 2*b, 2*b, 5*a], [7*a, 7*a, 4*b], 1)
        amplitude = 4 * mp.pi**(5*c) / mp.sqrt(3) * (
            mp.sqrt(3) * ratio * f / 64 - 16 * g / (3 * ratio)
        )
        value = 3 * amplitude / (4 * mp.pi**4)
        check_reference("w4_watson_integral", value)
        assert mp.nstr(computed, 110) == mp.nstr(value, 110)
