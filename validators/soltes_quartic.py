"""Measure the fraction of Wiener-index-preserving vertex deletions."""

from collections import Counter

from . import success
from ._witness import array, certificate, graph, integer, require, vector


def wiener(adj, removed=None):
    """Return the unordered distance sum, or None if disconnected."""
    n = len(adj)
    total = 0
    for start in range(n):
        if start == removed:
            continue
        dist = [-1] * n
        dist[start] = 0
        if removed is not None:
            dist[removed] = 0  # mark visited so no path uses this vertex
        queue = [start]
        for u in queue:
            for v in adj[u]:
                if dist[v] == -1:
                    dist[v] = dist[u] + 1
                    queue.append(v)
        if len(queue) != n - (removed is not None):
            return None
        total += sum(dist[start + 1:])
    return total


def orbit_sizes(adj, permutations):
    """Verify every generator and group the equivalent deletions."""
    n = len(adj)
    parent = list(range(n))

    def root(v):
        while parent[v] != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        return v

    for row in array(permutations, 0, 16):
        p = vector(row, n, 0, n - 1)
        require(len(set(p)) == n, "Expected a permutation of the vertices")
        for u, neighbors in enumerate(adj):
            require(all(p[v] in adj[p[u]] for v in neighbors), "Permutation changes an edge")
            parent[root(u)] = root(p[u])
    return Counter(root(v) for v in range(n))


@certificate
def validate(solution):
    n = integer(solution["n"], 5, 4000)
    adj = graph(n, array(solution["edges"], 2 * n))
    require(all(len(neighbors) == 4 for neighbors in adj), "Expected degree four everywhere")
    sizes = orbit_sizes(adj, solution.get("automorphisms", []))
    require(n*n * (1 + len(sizes)) <= 32_000_000, "Too many orbits for the graph order")
    original = wiener(adj)
    require(original is not None, "The original graph is disconnected")
    count = sum(size for v, size in sizes.items() if wiener(adj, v) == original)
    return success(f"{count} of {n} deletions preserve the Wiener index", fraction=count / n)
