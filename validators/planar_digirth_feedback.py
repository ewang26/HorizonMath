"""Check the digirth-sensitive feedback vertex set conjecture by cycle branching."""

from collections import deque
from functools import lru_cache

import networkx as nx

from . import success
from ._witness import certificate, graph, integer, require


def shortest_cycle(adj):
    best = None
    for root in range(len(adj)):
        parent = {root: None}
        queue = deque([root])
        while queue:
            v = queue.popleft()
            if root in adj[v]:
                cycle = []
                while v is not None:
                    cycle.append(v)
                    v = parent[v]
                if best is None or len(cycle) < len(best):
                    best = cycle
                break
            for w in adj[v]:
                if w not in parent:
                    parent[w] = v
                    queue.append(w)
    return best


def has_feedback_set(adj, budget):
    full = (1 << len(adj)) - 1
    masks = [sum(1 << v for v in row) for row in adj]

    def find_cycle(active):
        # Repeatedly walk along an available arc. When the walk stalls,
        # its last vertex is a sink and can be discarded. A repeated vertex
        # identifies a cycle which every feedback set must meet.
        path = []
        seen = 0
        while active:
            choices = masks[path[-1]] & active if path else active
            if not choices:
                bit = 1 << path.pop()
                seen ^= bit
                active ^= bit
                continue
            bit = choices & -choices
            v = bit.bit_length() - 1
            if bit & seen:
                return path[path.index(v):]
            path.append(v)
            seen |= bit
        return []

    @lru_cache(maxsize=100000)
    def search(active):
        cycle = find_cycle(active)
        if not cycle:
            return True
        if len(adj) - active.bit_count() >= budget:
            return False
        return any(search(active ^ (1 << v)) for v in cycle)

    return search(full)


@certificate
def validate(solution):
    n = integer(solution["n"], 4, 26)
    arcs = solution["arcs"]
    graph(n, arcs)  # also forbids antiparallel arcs
    require(nx.check_planarity(nx.Graph(arcs))[0], "Nonplanar underlying graph")
    adj = [set() for _ in range(n)]
    for u, v in arcs:
        adj[u].add(v)
    cycle = shortest_cycle(adj)
    require(cycle is not None and len(cycle) >= 4, "Expected finite digirth at least four")
    budget = (2 * n + len(arcs)) // (3 * len(cycle))
    require(not has_feedback_set(adj, budget), "A feedback vertex set meets the bound")
    return success("Feedback vertex number exceeds the digirth bound")
