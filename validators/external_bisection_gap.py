"""Exact search for a weakly external bisection in a regular graph."""

from . import success
from ._witness import certificate, graph, integer, require


def bisectable(adj, degree):
    n = len(adj)
    upper = (n + 1) // 2
    limit = (degree + 1) // 2  # maximum same-side neighbors
    masks = [sum(1 << w for w in row) for row in adj]
    full = (1 << n) - 1
    twins = [sum(1 << j for j in range(n) if masks[j] == row) for row in masks]

    def search(a, b):
        while True:
            free = full ^ (a | b)
            if max(a.bit_count(), b.bit_count()) > upper:
                return False
            force_a = free if b.bit_count() == upper else 0
            force_b = free if a.bit_count() == upper else 0
            best = -1
            for i, neighbors in enumerate(masks):
                bit = 1 << i
                ca = (neighbors & a).bit_count()
                cb = (neighbors & b).bit_count()
                if ca > limit:
                    force_b |= bit
                if cb > limit:
                    force_a |= bit
                if bit & a and ca == limit:
                    force_b |= neighbors & free
                if bit & b and cb == limit:
                    force_a |= neighbors & free
                if bit & free and ca + cb > best:
                    best, choice = ca + cb, i
            if force_a & (b | force_b) or force_b & a:
                return False
            if not free:
                return True
            if not free & (force_a | force_b):
                # Free vertices with identical neighborhoods are interchangeable.
                # If any of these twins goes in A, we can make it the chosen one.
                return search(a | (1 << choice), b) or search(a, b | (twins[choice] & free))
            a |= force_a
            b |= force_b

    # Class labels are interchangeable, even at odd orders.
    return search(1, 0)


@certificate
def validate(solution):
    n = integer(solution["n"], 13, 38)
    adj = graph(n, solution["edges"])
    d = len(adj[0])
    require(6 <= d <= 9 and all(len(row) == d for row in adj), "Expected regular degree 6 to 9")
    require(not bisectable(adj, d), "A weakly external bisection exists")
    return success("Regular graph without a weakly external bisection")
