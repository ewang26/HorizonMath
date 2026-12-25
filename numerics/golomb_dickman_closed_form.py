from mpmath import mp

mp.dps = 110


def compute():
    # Golomb-Dickman constant lambda (OEIS A084945):
    #   lambda = int_0^infty exp(-x - E_1(x)) dx        (Golomb 1964; Finch, Mathematical Constants, Sec. 5.4)
    # E_1 is mpmath's e1. The integrand is smooth on (0, inf), ~ x*e^{gamma} near 0 and ~ e^{-x} at infinity;
    # tanh-sinh quadrature with interval splitting gives full working precision.
    with mp.extradps(30):
        f = lambda x: mp.exp(-x - mp.e1(x))
        return mp.quad(f, [0, mp.mpf(1) / 4, 1, 4, 16, 64, mp.inf])


if __name__ == "__main__":
    print(str(compute()))
