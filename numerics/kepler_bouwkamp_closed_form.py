from mpmath import mp

mp.dps = 110


def compute():
    # Kepler-Bouwkamp constant K = prod_{k>=3} cos(pi/k)  (OEIS A085365)
    # Using ln cos x = -sum_{n>=1} (2^{2n}-1) zeta(2n) x^{2n} / (n pi^{2n}) with x = pi/k and summing over k:
    #   ln K = -sum_{n>=1} (2^{2n}-1)/n * zeta(2n) * (zeta(2n) - 1 - 2^{-2n}).
    # To speed convergence, the first N-1 factors (k = 3..N) are taken exactly and the tail k > N is
    # summed with Hurwitz zeta: sum_{k>N} k^{-2n} = zeta(2n, N+1); terms then decay like (2/(N+1))^{2n}.
    N = 20
    with mp.extradps(30):
        head = mp.fsum(mp.log(mp.cos(mp.pi / k)) for k in range(3, N + 1))
        tail = mp.mpf(0)
        n = 1
        eps = mp.mpf(10) ** (-(mp.dps + 5))
        while True:
            t = (mp.mpf(4) ** n - 1) / n * mp.zeta(2 * n) * mp.zeta(2 * n, N + 1)
            tail += t
            if abs(t) < eps:
                break
            n += 1
        return mp.exp(head - tail)


if __name__ == "__main__":
    print(str(compute()))
