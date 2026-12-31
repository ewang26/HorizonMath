def proposed_solution():
    from mpmath import mp

    # Rogers, Wan and Zucker, complementary moment and modulus conversion.
    return 3 * mp.gamma(mp.mpf(1) / 4) ** 8 / (1280 * mp.pi**2)
