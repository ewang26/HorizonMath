import math
import subprocess
import sys
from fractions import Fraction

from mpmath import mp

from tests._dataset import numerics_path, problem

SLUG = "golomb_dickman_closed_form"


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


def test_independent_permutation_definition_agrees():
    # lambda = lim a_n / n, a_n = expected longest cycle; exact a_n via the recurrence for
    # P(longest cycle <= m): count permutations with all cycles <= m (EGF), then a_n = sum_m P(L > m).
    n = 200

    def count_all_cycles_le(m):
        # c[j] = number of permutations of j elements with all cycles <= m; c[j] = sum_{i=1..min(j,m)} (j-1)!/(j-i)! c[j-i]
        c = [1] + [0] * n
        for j in range(1, n + 1):
            s = 0
            f = 1  # (j-1)!/(j-i)!
            for i in range(1, min(j, m) + 1):
                s += f * c[j - i]
                f *= (j - i)
            c[j] = s
        return c[n]

    nf = math.factorial(n)
    a_n = sum(Fraction(nf - count_all_cycles_le(m), nf) for m in range(0, n))
    lam = mp.mpf(_ref())
    # Gourdon: a_n = lambda n + lambda/2 + O(1/n)
    approx = (a_n.numerator / mp.mpf(a_n.denominator) - lam / 2) / n
    assert abs(approx - lam) < mp.mpf("1e-4")
