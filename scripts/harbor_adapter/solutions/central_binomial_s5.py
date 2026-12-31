def proposed_solution():
    from mpmath import mp

    # Borwein, Broadhurst and Kamnitzer, Theorem 1.
    cl4 = mp.im(mp.polylog(4, mp.exp(mp.j * mp.pi / 3)))
    return 2 * mp.pi * cl4 + (2 * mp.zeta(3) * mp.zeta(2) - 19 * mp.zeta(5)) / 3
