"""Balanced (11,14)-degree graphs with girth exactly five."""

from . import success
from ._witness import certificate, check_connected, graph, integer, require


def check_girth(adj):
    has_five = False
    for u, first in enumerate(adj):
        second = set()
        for v in first:
            children = adj[v] - {u}
            require(children.isdisjoint(first), "Triangle")
            require(children.isdisjoint(second), "Four-cycle")
            second.update(children)
        # An edge within layer two closes a pentagon once all triangles
        # and four-cycles are excluded. Every pentagon has such an edge
        # between layer-two vertices when rooted at one of its vertices.
        if not has_five:
            has_five = any(not adj[v].isdisjoint(second) for v in second)
    require(has_five, "No five-cycle")


@certificate
def validate(solution):
    n = integer(solution["n"], 152, 240)
    adj = graph(n, solution["edges"])
    require(sorted(map(len, adj)) == [11] * (n // 2) + [14] * (n // 2),
            "Need equal numbers of vertices of degrees 11 and 14")
    check_connected(adj)
    check_girth(adj)
    return success("Balanced graph of girth five", vertices=n)
