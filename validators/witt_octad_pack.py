"""Check for shared octads among relabeled extended binary Golay designs."""

from functools import cache

from . import success
from ._witness import array, certificate, require, vector


@cache
def octads():
    # Bits are polynomial coefficients in ascending degree over F_2.
    generator = sum(1 << j for j in (0, 1, 5, 6, 7, 9, 11))
    words = [0]
    for i in range(12):
        words.extend([w ^ (generator << i) for w in words])
    extended = (w | ((w.bit_count() % 2) << 23) for w in words)
    return tuple(tuple(i for i in range(24) if w & (1 << i))
                 for w in extended if w.bit_count() == 8)


@certificate
def validate(solution):
    rows = array(solution["permutations"], 1, 150)
    used = set()
    for row in rows:
        permutation = vector(row, 24, 0, 23)
        require(len(set(permutation)) == 24, "Expected a permutation of 0 through 23")
        bits = [1 << i for i in permutation]
        for block in octads():
            image = sum(bits[j] for j in block)
            require(image not in used, "Two designs share an eight-element block")
            used.add(image)
    return success("All octad families are disjoint", systems=len(rows))
