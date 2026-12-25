from mpmath import mp

mp.dps = 110


def compute():
    # Blasius boundary-layer constant sigma = f''(0) (OEIS A256522):
    #   2 f^(3) + f f'' = 0,  f(0) = f'(0) = 0,  f'(inf) = 1.
    # By Topfer's scaling transformation, let g satisfy the IVP
    #   g^(3) + (1/2) g g'' = 0,  g(0) = g'(0) = 0,  g''(0) = 1.
    # Then f(eta) = a * g(a * eta) with a = (g'(inf))^{-1/2}, so sigma = (g'(inf))^{-3/2}.
    # We march the IVP with exact local Taylor series of order 115, step h = 0.2, to eta = 36.
    with mp.extradps(30):
        g, gp, gpp = mp.mpf(0), mp.mpf(0), mp.mpf(1)
        h = mp.mpf("0.2")
        order = 115
        steps = 180  # eta_max = 36.0; tail error < 10^{-140}
        half = mp.mpf("0.5")
        for _ in range(steps):
            c = [mp.mpf(0)] * (order + 1)
            c[0] = g
            c[1] = gp
            c[2] = gpp * half
            for n in range(order - 2):
                s = mp.mpf(0)
                for j in range(n + 1):
                    s += (j + 2) * (j + 1) * c[j + 2] * c[n - j]
                c[n + 3] = -half * s / ((n + 3) * (n + 2) * (n + 1))
            g_new = c[order]
            gp_new = order * c[order]
            gpp_new = order * (order - 1) * c[order]
            for k in range(order - 1, -1, -1):
                g_new = g_new * h + c[k]
                if k >= 1:
                    gp_new = gp_new * h + k * c[k]
                if k >= 2:
                    gpp_new = gpp_new * h + k * (k - 1) * c[k]
            g, gp, gpp = g_new, gp_new, gpp_new
        return +(gp ** (mp.mpf(-3) / 2))


if __name__ == "__main__":
    print(str(compute()))
