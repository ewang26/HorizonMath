"""BFS certificates for girth and stepwise transmission irregularity."""

from collections import deque

from . import success
from ._witness import certificate, graph, integer, require


def transmissions(adj):
    totals = []
    for root in range(len(adj)):
        dist = [-1] * len(adj)
        parent = [-1] * len(adj)
        dist[root] = 0
        queue = deque([root])
        while queue:
            v = queue.popleft()
            for u in adj[v]:
                if dist[u] == -1:
                    parent[u] = v
                    dist[u] = dist[v] + 1
                    queue.append(u)
                elif parent[v] != u:
                    # A non-tree edge closes a cycle of length at most this sum.
                    # Rooting on a shortest cycle attains equality for some edge.
                    require(dist[u] + dist[v] + 1 >= 8, "Cycle shorter than eight")
        require(-1 not in dist, "Disconnected graph")
        totals.append(sum(dist))
    return totals


@certificate
def validate(solution):
    n = integer(solution["n"], 8, 399)
    adj = graph(n, solution["edges"])
    require(len(solution["edges"]) >= n, "A connected graph with a cycle needs at least n edges")
    totals = transmissions(adj)
    for u, neighbors in enumerate(adj):
        for v in neighbors:
            require(abs(totals[u] - totals[v]) == 1, "Adjacent transmissions must differ by one")
    return success("Stepwise transmission irregular with girth at least eight", vertices=n)
