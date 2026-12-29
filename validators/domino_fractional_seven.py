"""Exact orbit sums for fractional biclique partitions of the seventh Domino power."""

from collections import Counter
from itertools import product
from math import comb

from . import success
from ._witness import array, certificate, integer, require

# A vertex is a seven-digit ternary word. Pack the positions of its 0s,
# 1s and 2s into three separate seven-bit masks.
WORDS = [
    tuple(sum(1 << i for i, digit in enumerate(word) if digit == t) for t in range(3))
    for word in product(range(3), repeat=7)
]


def side(values):
    values = array(values, 1, len(WORDS))
    seen = set()
    zero = two = 0
    centers = Counter()
    for v in values:
        v = integer(v, 0, len(WORDS) - 1)
        require(v not in seen, "Repeated vertex on one side of a biclique")
        seen.add(v)
        low, middle, high = WORDS[v]
        zero |= low
        two |= high
        centers[middle] += 1
    return zero, two, centers


def orbit_sizes():
    # Counts of positions centered only on the left, only on the right,
    # and on both sides. All other positions have opposite outer digits.
    sizes = {}
    for a in range(8):
        for b in range(8 - a):
            for c in range(8 - a - b):
                choices = comb(7, a) * comb(7 - a, b) * comb(7 - a - b, c)
                sizes[a, b, c] = choices * 2 ** (7 - c)
    return sizes


@certificate
def validate(solution):
    denominator = integer(solution["denominator"], 1, 10**800)
    coverage = Counter()
    total = 0
    for block in array(solution["blocks"], 1, 120):
        numerator, rows, columns = array(block, 3)
        numerator = integer(numerator, 1, 10**800)
        l0, l2, left = side(rows)
        r0, r2, right = side(columns)
        require(not (l0 & r0 or l2 & r2), "Biclique contains a nonedge")
        total += numerator
        for x, nx in left.items():
            for y, ny in right.items():
                key = ((x & ~y).bit_count(), (y & ~x).bit_count(), (x & y).bit_count())
                coverage[key] += numerator * nx * ny

    # Averaging a rectangle over the group spreads its edges in an
    # orbit uniformly. Thus every edge has weight one precisely when
    # the aggregate mass in every orbit equals its cardinality.
    for key, size in orbit_sizes().items():
        require(coverage[key] == denominator * size, "Incorrect edge weight")
    score = (total * 10**9 + denominator - 1) // denominator
    return success("Exact fractional biclique partition", weight_nanounits=score)
