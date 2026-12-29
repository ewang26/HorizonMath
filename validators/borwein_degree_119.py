"""The first unresolved degree for Borwein multiples of Lehmer's cube."""

from . import success
from ._witness import certificate, require, vector

# Ascending powers, as in the certificate.
LEHMER = (1, 1, 0, -1, -1, -1, -1, -1, 0, 1, 1)


def cube_divides(coefficients):
    current = list(coefficients)
    d = len(LEHMER) - 1
    # Each monic division leaves its quotient above the low d coefficients.
    for _ in range(3):
        for i in range(len(current) - 1, d - 1, -1):
            for j, b in enumerate(LEHMER[:-1]):
                current[i - d + j] -= b * current[i]
        if any(current[:d]):
            return False
        current = current[d:]
    return True


@certificate
def validate(solution):
    coeffs = vector(solution["coefficients"], 120, -1, 1)
    require(coeffs[0] and coeffs[-1], "Both endpoint coefficients must be nonzero")
    require(cube_divides(coeffs), "The polynomial is not divisible by L(x)^3")
    return success("Degree 119 and all three monic divisions have zero remainder")
