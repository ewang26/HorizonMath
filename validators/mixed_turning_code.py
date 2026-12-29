"""Compare two turning-code frequencies on oriented spanning paths."""

from collections import defaultdict
from itertools import permutations

from . import success
from ._witness import array, certificate, require, vector, word


def left_masks(points):
    left = defaultdict(int)
    for i, j, k in permutations(range(len(points)), 3):
        x, y = points[i]
        a, b = points[j]
        u, v = points[k]
        det = (a - x) * (v - y) - (b - y) * (u - x)
        require(det != 0, "Coincident or collinear points")
        if det > 0:
            left[i, j] |= 1 << k
    return left


def count(n, left, code):
    # States with the same unused set and last directed edge have
    # identical continuations, even if their paths crossed themselves.
    full = (1 << n) - 1
    states = {(full ^ (1 << i) ^ (1 << j), i, j): 1
              for i, j in permutations(range(n), 2)}
    for turn in code:
        counts = defaultdict(int)
        for (unused, i, j), ways in states.items():
            mask = left.get((i, j), 0)
            choices = unused & (mask if turn == "L" else ~mask)
            while choices:
                bit = choices & -choices
                counts[unused ^ bit, j, bit.bit_length() - 1] += ways
                choices ^= bit
        states = counts
    return sum(states.values())


@certificate
def validate(solution):
    points = [vector(p, 2, -10**100, 10**100)
              for p in array(solution["points"], 5, 15)]
    n = len(points)
    code = word(solution["code"], "LR", n - 2)
    require(len(set(code)) == 2, "Both turns must occur in the submitted code")
    left = left_masks(points)
    mixed = count(n, left, code)
    constant = count(n, left, "L" * (n - 2))
    require(mixed >= constant, f"Mixed count {mixed} below constant count {constant}")
    return success("Mixed code ties or beats all-left", mixed=mixed, constant=constant)
