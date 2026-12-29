"""Every nonconstant coefficient of the product of (1 + x_i t) is a square."""

from math import isqrt

from . import success
from ._witness import certificate, require, vector


def elementary(values):
    coefficients = [1]
    for value in values:
        coefficients.append(0)
        for k in range(len(coefficients) - 1, 0, -1):
            coefficients[k] += value * coefficients[k - 1]
    return coefficients[1:]


@certificate
def validate(solution):
    values = vector(solution["values"], 5, 1)
    require(len(set(values)) == 5, "Repeated value")
    for k, s in enumerate(elementary(values), 1):
        require(isqrt(s)**2 == s, f"Elementary symmetric sum {k} is not square")
    return success("All five elementary symmetric sums are squares")
