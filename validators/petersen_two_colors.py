"""Detect an ordinary Petersen subgraph in either edge color."""

from itertools import combinations

from . import success
from ._witness import certificate, graph, integer, require


def _vertices(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


def _disjoint_edges(adj, left, right, other_left, other_right):
    """Find one edge across each pair of masks, with four distinct endpoints."""
    for b in _vertices(left):
        for c in _vertices(right & adj[b]):
            available = ~((1 << b) | (1 << c))
            for d in _vertices(other_left & available):
                if adj[d] & other_right & available:
                    return True
    return False


def has_petersen(graph_adj):
    """A center, three spokes, and a six-cycle labeled A B C A B C.

    Each spoke joins the center to both cycle vertices of its label. Take
    the smallest embedded vertex as center (Petersen is vertex-transitive).
    Permuting the three labels only rotates or reflects the six-cycle.
    Extra edges are unrestricted, including chords of the cycle.
    """
    n = len(graph_adj)
    adj = [sum(1 << v for v in neighbors) for neighbors in graph_adj]
    for center in range(n - 9):
        larger = ~((1 << (center + 1)) - 1)
        spokes = _vertices(adj[center] & larger)
        for a, b, c in combinations(spokes, 3):
            free = larger & ~((1 << a) | (1 << b) | (1 << c))
            for x, y in combinations(_vertices(adj[a] & free), 2):
                # The two paths from opposite endpoints x,y must have
                # distinct internal vertices, one B and one C on each.
                inner = free & ~((1 << x) | (1 << y))
                bx, by = adj[b] & inner & adj[x], adj[b] & inner & adj[y]
                cx, cy = adj[c] & inner & adj[x], adj[c] & inner & adj[y]
                if bx and by and cx and cy and _disjoint_edges(adj, bx, cy, by, cx):
                    return True
    return False


@certificate
def validate(solution):
    n = integer(solution["n"], 1, 24)
    red = graph(n, solution["edges"])
    blue = [set(range(n)) - neighbors - {v} for v, neighbors in enumerate(red)]
    require(not has_petersen(red), "Red Petersen subgraph")
    require(not has_petersen(blue), "Blue Petersen subgraph")
    return success("Both colors avoid the Petersen graph", vertices=n)
