"""Search for forbidden simple cycles, counting chords as allowed edges."""

from . import success
from ._witness import certificate, check_connected, graph, integer, require


def forbidden_length(adj):
    def extend(start, u, visited, length):
        if length in (4, 8, 16) and start in adj[u]:
            return length
        if length < 16:
            for v in adj[u]:
                # Every simple cycle has a unique minimum vertex.
                if v > start and not visited & (1 << v):
                    found = extend(start, v, visited | (1 << v), length + 1)
                    if found:
                        return found
        return None

    for v in range(len(adj)):
        found = extend(v, v, 1 << v, 1)
        if found:
            return found
    return None


@certificate
def validate(solution):
    n = integer(solution["n"], 4, 76)
    adj = graph(n, solution["edges"])
    require(all(len(row) == 3 for row in adj), "Each vertex must have degree three")
    check_connected(adj)
    length = forbidden_length(adj)
    require(length is None, f"Found a cycle of length {length}")
    return success("Connected cubic graph avoiding lengths 4, 8 and 16")
