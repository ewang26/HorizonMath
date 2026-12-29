"""A decomposition into resolved Steiner triple systems on the same points."""

from itertools import combinations

from . import success
from ._witness import array, certificate, require, vector


def check_system(system, order, triples):
    pairs = set()
    for row in array(system, (order - 1) // 2):
        points = vector(row, order, 0, order - 1)
        require(len(set(points)) == order, "A parallel class must partition the points")
        for j in range(0, order, 3):
            block = tuple(sorted(points[j:j + 3]))
            require(block not in triples, f"Repeated triple {block}")
            triples.add(block)
            for pair in combinations(block, 2):
                require(pair not in pairs, f"Repeated pair {pair} within a system")
                pairs.add(pair)
    # Each system already contains (order - 1)/2 * order pair occurrences.


def check_large_set(systems, order):
    triples = set()
    for system in array(systems, order - 2):
        check_system(system, order, triples)
    # (order - 2) systems of order*(order - 1)/6 triples exhaust all triples.


@certificate
def validate(solution):
    check_large_set(solution["systems"], 57)
    return success("All triples partitioned into 55 resolved systems")
