"""Four-dimensional Watson integral for the simple hypercubic lattice."""

from mpmath import mp

REFERENCE_DIGITS = 110


def compute():
    """Integrate the Laplace representation of 1/(4 - sum(cos(x_i)))."""
    with mp.workdps(max(mp.dps, REFERENCE_DIGITS) + 15):
        def integrand(t):
            return mp.exp(-4*t) * mp.besseli(0, t)**4

        return mp.quad(integrand, [0, mp.inf])


if __name__ == "__main__":
    print(mp.nstr(compute(), REFERENCE_DIGITS))
