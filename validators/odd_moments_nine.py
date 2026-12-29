"""Check a primitive integer set against its reflection through zero."""

from math import gcd

from . import success
from ._witness import certificate, require, vector


@certificate
def validate(solution):
    values = vector(solution["values"], 9)
    require(0 not in values and len(set(map(abs, values))) == 9,
            "Expected nine nonzero numbers with distinct absolute values")
    for k in (1, 3, 5, 7):
        require(sum(x**k for x in values) == 0, f"Power sum {k} does not vanish")
    # Mossinghoff, arXiv:2612.08505, Theorem 1. The gcd condition prevents
    # scaling either of Letac’s examples past the verified search range.
    require(gcd(*values) == 1, "Expected a primitive tuple")
    require(max(map(abs, values)) > 10000, "Height must exceed 10000")
    return success("Primitive reflected sets beyond height 10000 match through degree eight")
