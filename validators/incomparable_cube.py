"""Nontrivial tilings of a cube by incomparable integer cuboids."""

from itertools import combinations, product
from math import prod

from . import success
from ._witness import array, certificate, integer, require, vector


@certificate
def validate(solution):
    side = integer(solution["side"], 2, 10)
    cells = set()
    shapes = []
    for box in array(solution["boxes"], 2, side**3):
        coords = vector(box, 6, 0, side)
        intervals = [range(a, b) for a, b in zip(coords[:3], coords[3:])]
        shape = sorted(map(len, intervals))
        require(shape[0] > 0, "Expected strictly positive extents")
        shapes.append(shape)
        old_size = len(cells)
        cells.update(product(*intervals))
        require(len(cells) == old_size + prod(shape), "Box interiors overlap")
    require(len(cells) == side**3, "Some cells remain uncovered")
    require(any(c < side for a, b, c in shapes), "Each box has a full-length edge")
    # Fitting after an axis permutation is coordinatewise domination
    # of sorted lengths. Only the lexicographically smaller can fit.
    for small, large in combinations(sorted(shapes), 2):
        require(any(a > b for a, b in zip(small, large)), "Comparable pair of boxes")
    return success("Nontrivial incomparable tiling", side=side, pieces=len(shapes))
