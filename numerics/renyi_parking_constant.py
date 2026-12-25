from mpmath import mp

mp.dps = 110


def _ein(x):
    """Entire exponential integral Ein(x) = int_0^x (1 - exp(-t))/t dt."""
    s = mp.mpf(0)
    term = x
    k = 1
    eps = mp.mpf(10) ** (-(mp.dps + 5))
    while abs(term) > eps * k:
        s += term / k
        k += 1
        term = -term * x / k
    return s


def compute():
    # Renyi's parking constant (OEIS A050996):
    #   m = int_0^infty exp(-2 * int_0^x (1 - e^{-t})/t dt) dx
    # On [0, 1] we use the power series for Ein(x) to avoid cancellation near 0;
    # on [1, inf) we use Ein(x) = gamma + ln(x) + E_1(x) and substitute u = 1/x:
    #   int_1^infty exp(-2 Ein(x)) dx = exp(-2*gamma) * int_0^1 exp(-2 * E_1(1/u)) du.
    with mp.extradps(30):
        i1 = mp.quad(lambda x: mp.exp(-2 * _ein(x)), [0, mp.mpf("0.5"), 1])
        i2 = mp.exp(-2 * mp.euler) * mp.quad(
            lambda u: mp.exp(-2 * mp.e1(1 / u)),
            [0, mp.mpf("0.1"), mp.mpf("0.5"), 1],
        )
        return +(i1 + i2)


if __name__ == "__main__":
    print(str(compute()))
