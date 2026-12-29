"""Bicolored point sets off every cubic, with no monochromatic conic."""

from itertools import combinations
from math import gcd

from . import success
from ._witness import array, certificate, require, vector


def evaluation(x, y):
    return (1, x, y, x*x, x*y, y*y, x**3, x*x*y, x*y*y, y**3)


def reduce_row(row, basis):
    """Integer elimination in pivot creation order, preserving the rational span."""
    for pivot, other in basis:
        if row[pivot]:
            a, b = other[pivot], row[pivot]
            row = tuple(a*x - b*y for x, y in zip(row, other))
            divisor = gcd(*row)
            if divisor > 1:
                row = tuple(x // divisor for x in row)
    return row


def echelon(rows):
    basis = []
    for row in rows:
        reduced = reduce_row(row, basis)
        if any(reduced):
            pivot = next(i for i, x in enumerate(reduced) if x)
            basis.append((pivot, reduced))
    return basis


def blocked(rows, opposite):
    # Conic coefficients annihilate the five evaluation rows. One opposite
    # row in their span forces every such conic to hit the opposite color.
    # Conversely, finitely many proper subspaces cannot cover a real vector
    # space, so if none is forced, a conic avoids every opposite point.
    basis = echelon(rows)
    return any(not any(reduce_row(row, basis)) for row in opposite)


@certificate
def validate(solution):
    points = [vector(p, 2, -10**12, 10**12)
              for p in array(solution["points"], 10, 26)]
    require(len(set(points)) == len(points), "Points must be distinct")
    red = 0
    blue = 1
    colors = vector(solution["colors"], len(points), red, blue)
    require(len(set(colors)) == 2, "Use both colors")
    rows = [evaluation(*p) for p in points]
    require(len(echelon(rows)) == 10, "The set lies on a cubic")
    groups = [[r[:6] for r, c in zip(rows, colors) if c == color] for color in (red, blue)]
    for own, other in (groups, reversed(groups)):
        for five in combinations(own, 5):
            require(blocked(five, other), "Found a monochromatic conic")
    return success("No monochromatic conic and no containing cubic", points=len(points))
