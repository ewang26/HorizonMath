"""Adjacent-bin exchanges with two distinguishable positions in each bin."""

from . import success
from ._witness import array, certificate, integer


def reverses(n, moves):
    piles = [[i, i] for i in range(n)]
    for move in moves:
        i, a, b = array(move, 3)
        integer(i, 0, n - 2)
        integer(a, 0, 1)
        integer(b, 0, 1)
        piles[i][a], piles[i+1][b] = piles[i+1][b], piles[i][a]
    return piles == [[i, i] for i in reversed(range(n))]


@certificate
def validate(solution):
    moves = array(solution["moves"], 1, 376)
    if not reverses(24, moves):
        raise ValueError("Final piles are not in reverse order")
    return success("Reversed the 24 piles", swaps=len(moves))
