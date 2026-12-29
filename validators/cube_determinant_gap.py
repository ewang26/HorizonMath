"""Simultaneous determinant one for A and its entrywise cube."""

from . import success
from ._witness import array, certificate, require, vector


def determinant(rows):
    """Expand the Leibniz sum by subsets of columns already used."""
    partial = {0: 1}
    for row in rows:
        current = {}
        for mask, total in partial.items():
            for j, value in enumerate(row):
                bit = 1 << j
                if mask & bit:
                    continue
                # Previously chosen columns above j form the new inversions.
                term = total * value
                if (mask >> (j + 1)).bit_count() % 2:
                    term = -term
                key = mask | bit
                current[key] = current.get(key, 0) + term
        partial = current
    return partial[(1 << len(rows)) - 1]


@certificate
def validate(solution):
    raw = array(solution["matrix"], 3, 9)
    rows = [vector(row, len(raw), 2) for row in raw]
    require(determinant(rows) == 1, "The matrix determinant must be one")
    cubes = [[x**3 for x in row] for row in rows]
    require(determinant(cubes) == 1, "The entrywise cube determinant must be one")
    return success("Both determinants are exactly one")
