"""Vertex arrowing of (2,3,3) with K5 minus an edge forbidden."""

from itertools import combinations

from . import success
from ._witness import certificate, graph, integer, require


def contains_j5(adj):
    # In the forbidden (not necessarily induced) graph, three vertices
    # form a triangle and have the two other vertices as common neighbors.
    for u, v, w in combinations(range(len(adj)), 3):
        if v in adj[u] and w in adj[u] and w in adj[v]:
            if len(adj[u] & adj[v] & adj[w]) >= 2:
                return True
    return False


def arrows(adj):
    order = sorted(range(len(adj)), key=lambda v: -len(adj[v]))
    classes = [set(), set(), set()]

    def avoids(i):
        if i == len(order):
            return True
        v = order[i]
        for color, group in enumerate(classes):
            neighbors = adj[v] & group
            if color == 0 and neighbors:
                continue
            if color != 0 and any(adj[w] & neighbors for w in neighbors):
                continue
            group.add(v)
            if avoids(i + 1):
                return True
            group.remove(v)
        return False

    return not avoids(0)


@certificate
def validate(solution):
    n = integer(solution["n"], 15, 17)
    adj = graph(n, solution["edges"])
    require(not contains_j5(adj), "Five vertices span at least nine edges")
    require(arrows(adj), "A vertex coloring avoids all three targets")
    return success("J5-free and arrows (2,3,3)")
