"""Unlabeled positions, oriented local views and public symbol counts."""

from itertools import permutations

from . import success
from ._witness import array, certificate, require, vector


def decodable(rules, alphabet):
    n = len(rules)
    transcripts = set()
    for order in permutations(range(n)):
        padded = (n,) + order + (n,)
        views = list(zip(padded, order, padded[2:]))
        counts = [0] * alphabet
        for left, player, right in views:
            counts[rules[player][left][right]] += 1
        for view in views:
            key = (view, tuple(counts))
            if key in transcripts:
                return False
            transcripts.add(key)
    return True


@certificate
def validate(solution):
    rules = [[vector(row, 6, 0, 2) for row in array(table, 6)]
             for table in array(solution["rules"], 5)]
    require(decodable(rules, 3), "Two seatings look identical to at least one player")
    return success("All 600 individual observations distinguish the seating")
