import subprocess
import sys

from mpmath import mp

from tests._dataset import numerics_path, problem

SLUG = "kepler_bouwkamp_closed_form"


def _ref():
    return problem(SLUG)["numeric_value"]


def test_numerics_script_reproduces_numeric_value():
    out = subprocess.run(
        [sys.executable, str(numerics_path(SLUG))],
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == _ref()


def test_reference_has_100_plus_digits():
    assert len(_ref().split(".")[1]) >= 100


def test_independent_direct_product_agrees_to_8_digits():
    # crude independent check: direct product to k = 10^5 with Euler-Maclaurin-free tail estimate exp(-pi^2/2 * sum_{k>N} 1/k^2)
    mp.dps = 30
    N = 100000
    P = mp.mpf(1)
    for k in range(3, N + 1):
        P *= mp.cos(mp.pi / k)
    P *= mp.exp(-mp.pi ** 2 / 2 * (mp.zeta(2, N + 1)))
    assert abs(P - mp.mpf(_ref())) < mp.mpf("1e-9")
