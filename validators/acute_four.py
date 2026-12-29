"""Acute sets in Euclidean four-space."""

from itertools import combinations

from . import success
from ._witness import array, certificate, require, vector


@certificate
def validate(solution):
    points = [vector(p, 4, -10**100, 10**100)
              for p in array(solution["points"], 3, 16)]
    require(len(set(points)) == len(points), "Points must be distinct")
    for triple in combinations(points, 3):
        # The angle opposite the longest side must be strictly acute.
        a, b, c = sorted(sum((x - y)**2 for x, y in zip(p, q))
                         for p, q in combinations(triple, 2))
        require(a + b > c, "A triple has a right or obtuse angle")
    return success("All triangles are acute", points=len(points))
