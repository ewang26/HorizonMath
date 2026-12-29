"""Simple Euclidean wiring diagrams with monochromatic triangular faces."""

from itertools import combinations, pairwise

from . import success
from ._witness import array, certificate, integer, require, word


def triangles(n, swaps):
    order = list(range(n))
    crossings = [[] for _ in order]
    for entry in array(swaps, n * (n - 1) // 2):
        i = integer(entry, 1, n - 1) - 1
        u, v = order[i:i+2]
        # Starting from the identity, a descent would repeat a crossing.
        require(u < v, "Two wires crossed more than once")
        crossings[u].append(v)
        crossings[v].append(u)
        order[i:i+2] = v, u

    # Every pair now crosses exactly once. A bounded triangle is facial iff
    # no fourth wire crosses any of its three sides. No wrap at infinity.
    adjacent = [{tuple(sorted(pair)) for pair in pairwise(row)} for row in crossings]
    return [(i, j, k) for i, j, k in combinations(range(n), 3)
            if (j, k) in adjacent[i] and (i, k) in adjacent[j] and (i, j) in adjacent[k]]


@certificate
def validate(solution):
    colors = word(solution["colors"], "RB", 3, 64)
    require(len(set(colors)) == 2, "Both colors are required")
    faces = triangles(len(colors), solution["swaps"])
    for i, j, k in faces:
        require(colors[i] == colors[j] == colors[k], "Found a bichromatic triangular face")
    return success("No mixed triangular faces", wires=len(colors), triangles=len(faces))
