"""Common exact root-field comparison for published Galois realizations."""


def parse_coefficients(solution, degree):
    values = solution.get("coefficients") if isinstance(solution, dict) else solution
    if not isinstance(values, (list, tuple)) or len(values) != degree + 1:
        raise ValueError(f"Expected {degree + 1} coefficients [a0..a{degree}]")
    if any(type(c) not in (int, str) for c in values):
        raise ValueError("Expected integer coefficients")
    coeffs = [int(c) for c in values]
    if not coeffs[-1]:
        raise ValueError(f"Leading coefficient a{degree} must be nonzero")
    return coeffs


def field_check(models):
    """Sage code for the case in which the input defines a known field.

    Isomorphic root fields have isomorphic normal closures. Require an exact
    embedding of equal-degree fields, never just matching numerical invariants.
    """
    return f"""
if not f.discriminant().is_square():
    # Both target groups are nonabelian simple and hence consist of even permutations.
    print("RESULT: FAIL")
    print("MESSAGE: The discriminant must be a square")
    quit()

def matches_reference(f):
    R = f.parent()
    x = R.gen()
    n = f.degree()
    f = f.monic()
    references = [R(list(coeffs)) for coeffs in {models}]
    # Try rational translations of both models before general isomorphism.
    for g in references:
        shift = (g[n-1] - f[n-1]) / n
        if f(x + shift) == g:
            return True
    for g in references:
        try:
            maps = pari(f).nfisisom(pari(g))
            if maps:
                for a in maps:
                    root = R(a) % g
                    residue = R.zero()
                    for c in reversed(f.list()):
                        residue = (residue * root + c) % g
                    if not residue:
                        return True
        except (ArithmeticError, TypeError, ValueError, RuntimeError):
            # An unsupported input or PARI failure proves nothing.
            continue
    return False

if matches_reference(f):
    print("RESULT: SUCCESS")
    print("MESSAGE: Root field is isomorphic to a published realization")
    quit()
"""
