"""Shared input and independence checks for the two rational rank tasks."""

import re
from fractions import Fraction


def rational_vector(values, length):
    """Canonical strings survive Sage's automatic conversion of integer literals."""
    if not isinstance(values, (list, tuple)) or len(values) != length:
        raise ValueError(f"Expected a vector with {length} entries")
    result = []
    for value in values:
        if type(value) is int:
            result.append(str(value))
        elif isinstance(value, str) and re.fullmatch(r"[+-]?[0-9]+(?:/[0-9]+)?", value):
            result.append(str(Fraction(value)))
        else:
            raise ValueError("Expected integers or ratio strings 'p/q'")
    return result


# Insert into the .sage subprocess. Full saturation can be prohibitive at
# rank 32. First try the standard local 2-descent maps at good odd primes.
RANK_CHECK = """
def independent_mod_two(E, points):
    if not points:
        return True
    f = E.division_polynomial(2)
    # Include generators of torsion modulo 2 so they cannot contribute to rank.
    if f.roots(QQ):
        points = points + [t.element() for t in E.torsion_subgroup().gens() if t.order() % 2 == 0]
    # Each root r of f at a good odd prime gives a homomorphism to square
    # classes via x(P)-r, using f'(r) at the corresponding 2-torsion point.
    # Full column rank proves independence in E(Q)/2E(Q), hence in the
    # free quotient once torsion is accounted for.
    rows = []
    for p in prime_range(3, 1000):
        if any(c.denominator() % p == 0 for c in E.a_invariants()):
            continue
        if E.discriminant() % p == 0 or any(P[0].denominator() % p == 0 for P in points):
            continue
        fp = f.change_ring(GF(p))
        for r in fp.roots(multiplicities=False):
            values = [(GF(p)(P[0]) - r) or fp.derivative()(r) for P in points]
            rows.append([int(not v.is_square()) for v in values])
        if len(rows) >= len(points) and matrix(GF(2), rows).rank() == len(points):
            return True
    return False

def independent_count(E, points):
    if independent_mod_two(E, points):
        return len(points)
    # A deficient matrix is inconclusive (e.g., a point may be twice another).
    # Saturating at 2 preserves rank. Recheck the basis independently.
    basis, _, _ = E.saturation(points, max_prime=2)
    if len(basis) > len(points) or not independent_mod_two(E, basis):
        raise ValueError("Could not certify the independent point count")
    return len(basis)
"""
