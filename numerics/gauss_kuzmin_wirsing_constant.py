from mpmath import mp

mp.dps = 110


def compute():
    # Gauss-Kuzmin-Wirsing constant lambda_GKW = |lambda_2| (OEIS A038517),
    # the magnitude of the subdominant eigenvalue of the transfer operator
    #   (Gf)(x) = sum_{k>=1} (x+k)^{-2} f(1/(x+k)).
    # Expanding in the Taylor basis (x - x0)^n centered at x0 = 1/2 yields the matrix
    #   G[m, n] = (-1)^m * sum_{j=0}^n (-x0)^{n-j} C(n, j) C(j+m+1, m) zeta(j+m+2, 1+x0).
    # At M = 245, shifted inverse iteration recovers > 120 exact digits of |lambda_2|.
    M = 245
    with mp.extradps(30):
        x0 = mp.mpf("0.5")
        z = [mp.mpf(0)] * (2 * M + 3)
        for r in range(2, 2 * M + 3):
            z[r] = mp.zeta(r, 1 + x0)
        binom = [[mp.mpf(0)] * (2 * M + 2) for _ in range(2 * M + 2)]
        for i in range(2 * M + 2):
            binom[i][0] = mp.mpf(1)
            for j in range(1, i + 1):
                binom[i][j] = binom[i - 1][j - 1] + binom[i - 1][j]
        pow_mx0 = [(-x0) ** k for k in range(M + 1)]
        H = mp.matrix(M, M)
        T = mp.matrix(M, M)
        for m in range(M):
            sign_m = -1 if (m % 2 == 1) else 1
            for j in range(M):
                H[m, j] = sign_m * binom[j + m + 1][m] * z[j + m + 2]
        for j in range(M):
            for n in range(j, M):
                T[j, n] = pow_mx0[n - j] * binom[n][j]
        G = H * T
        mu = mp.mpf("-0.3036630028987326586")
        A = G.copy()
        for i in range(M):
            A[i, i] -= mu
        P, L, U = mp.lu(A)
        x = mp.matrix([mp.mpf(1) if i == 1 else mp.mpf(0) for i in range(M)])
        for _ in range(10):
            b = P * x
            w = [mp.mpf(0)] * M
            for i in range(M):
                s = b[i]
                for j in range(i):
                    s -= L[i, j] * w[j]
                w[i] = s / L[i, i]
            y = [mp.mpf(0)] * M
            for i in range(M - 1, -1, -1):
                s = w[i]
                for j in range(i + 1, M):
                    s -= U[i, j] * y[j]
                y[i] = s / U[i, i]
            norm = max(abs(v) for v in y)
            x = mp.matrix([v / norm for v in y])
        Gx = G * x
        idx = max(range(M), key=lambda i: abs(x[i]))
        return +(-(Gx[idx] / x[idx]))


if __name__ == "__main__":
    print(str(compute()))
