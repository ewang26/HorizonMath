from mpmath import mp

mp.dps = 110


def _primes_up_to(n):
    sieve = bytearray(b"\x01") * (n + 1)
    sieve[0] = sieve[1] = 0
    for i in range(2, int(n ** 0.5) + 1):
        if sieve[i]:
            sieve[i * i : n + 1 : i] = b"\x00" * len(sieve[i * i : n + 1 : i])
    return [i for i, v in enumerate(sieve) if v]


def compute():
    # Artin's constant (OEIS A005596):
    #   C_Artin = prod_{p prime} (1 - 1/(p(p-1))).
    # Since log(1 - 1/(p(p-1))) = -sum_{n>=2} ((L_n - 1)/n) * p^{-n} where L_n are
    # the Lucas numbers (L_0 = 2, L_1 = 1, L_n = L_{n-1} + L_{n-2}), we take the exact
    # head over primes p <= N and sum the tail using P_N(n) = primezeta(n) - sum_{p<=N} p^{-n}.
    N = 200
    ps = _primes_up_to(N)
    with mp.extradps(30):
        head = mp.mpf(1)
        for p in ps:
            head *= 1 - mp.mpf(1) / (p * (p - 1))
        L_prev, L_curr = 2, 1
        tail = mp.mpf(0)
        eps = mp.mpf(10) ** (-(mp.dps + 5))
        n = 2
        while True:
            L_prev, L_curr = L_curr, L_prev + L_curr
            pn_head = mp.fsum(mp.mpf(p) ** (-n) for p in ps)
            pn_tail = mp.primezeta(n) - pn_head
            term = mp.mpf(L_curr - 1) / n * pn_tail
            tail += term
            if abs(term) < eps:
                break
            n += 1
        return +(head * mp.exp(-tail))


if __name__ == "__main__":
    print(str(compute()))
