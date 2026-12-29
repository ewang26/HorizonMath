"""A coloring of binary projective points with no single-colored line."""

from itertools import combinations

from . import success
from ._witness import certificate, require, word


def proper(colors):
    # The prefix reserves index 0, which is never a projective point.
    points = " " + colors
    return all(not (points[x] == points[y] == points[x ^ y])
               for x, y in combinations(range(1, len(points)), 2))


@certificate
def validate(solution):
    colors = word(solution["colors"], "01234", 255)
    require(proper(colors), "Monochromatic line")
    return success("All 10795 lines checked")
