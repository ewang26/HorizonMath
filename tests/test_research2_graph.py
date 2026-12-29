"""Published examples, small independent enumerations and malformed certificates."""

from fractions import Fraction
from itertools import combinations
from random import Random

import networkx as nx
import pytest

from validators import (
    external_bisection_gap, folkman_j5_233, planar_digirth_feedback,
    resistance_irregular, stepwise_girth_eight,
)
from validators._witness import graph


def cycle(n):
    return [[v, (v + 1) % n] for v in range(n)]


@pytest.mark.parametrize("module,size,field", [
    (resistance_irregular, 16, "edges"), (external_bisection_gap, 13, "edges"),
    (folkman_j5_233, 17, "edges"), (stepwise_girth_eight, 20, "edges"),
    (planar_digirth_feedback, 8, "arcs"),
])
def test_graph_format(module, size, field):
    for bad in ([[0, 1], [1, 0]], [[0, 0]], [[1, size]], [[True, 2]], [[1.0, 2]], [[]]):
        result = module.validate({"n": size, field: bad})
        assert not result.valid
    assert not module.validate({"n": float(size), field: []}).valid


def test_resistance_regular():
    # Khan and Haidar, Definition 4.3. Blocks Q0,Q1,X0,X1 have four vertices each.
    edges = []
    for b in (0, 1):
        q = range(4 * b, 4 * b + 4)
        edges.extend([u, v] for u, v in combinations(q, 2))
        edges.extend([u, v + 8] for u in q for v in q)
    for c in (0, 1):
        y = [8 + 4 * b + 2 * c + t for b in (0, 1) for t in (0, 1)]
        edges.extend([u, v] for u, v in combinations(y, 2) if v - u != 4)
    assert resistance_irregular.resistance_sums(graph(16, edges)) == [Fraction(25, 4)] * 16
    check = resistance_irregular.validate
    verdict = check({"n": 16, "edges": edges, "vertices": 13})
    assert verdict.valid and verdict.metrics == {"vertices": 16}
    assert not check({"n": 16, "edges": edges[:-1]}).valid
    assert not check({"n": 16, "edges": cycle(16)}).valid
    assert "Disconnected" in check({"n": 16, "edges": cycle(15)}).message


def test_stepwise_transmissions():
    # Dobrynin's P399. Glue subdivisions of equal-color matchings
    # of K3,3 blocks across each of the 57 edges of F038.
    edges = []
    for i in range(19):
        for c, offset in enumerate((0, 1, 12)):
            for t in range(3):
                center = 228 + 9 * i + 3 * c + t
                for block in (i, 19 + (i + offset) % 19):
                    edges.extend([[6 * block + t, center], [6 * block + 3 + (t + c) % 3, center]])
    sums = stepwise_girth_eight.transmissions(graph(399, edges))
    assert sums == [2711] * 228 + [2712] * 171
    check = stepwise_girth_eight.validate
    verdict = check({"n": 399, "edges": edges})
    assert verdict.valid and verdict.metrics == {"vertices": 399}
    assert "Adjacent" in check({"n": 8, "edges": cycle(8)}).message
    assert "shorter" in check({"n": 8, "edges": cycle(7) + [[0, 7]]}).message
    assert not check({"n": 8, "edges": cycle(8)[:-1]}).valid
    assert "Disconnected" in check({"n": 16, "edges": cycle(8) + [
        [u + 8, v + 8] for u, v in cycle(8)]}).message


def test_bisection_obstruction_and_odd_order_controls():
    # Shapko et al., Appendix A, the 38-vertex example of Remark 4.5.
    g = nx.from_graph6_bytes(
        b"e????????????????????~_B}?F{?V{?J~o?~{?F~_?^}??~{??~{???N{??"
        b"B~???B{???No???^_???^_???No?N?B{?Bo?^_?]?@}?@w?[FoK??[FoK??")
    assert len(g) == 38 and set(dict(g.degree).values()) == {10}
    assert not external_bisection_gap.bisectable([set(g[v]) for v in range(38)], 10)
    assert not external_bisection_gap.validate(
        {"n": 38, "edges": [list(e) for e in g.edges]}).valid
    for n, d in ((9, 4), (10, 7), (13, 6), (14, 9)):
        g = nx.random_regular_graph(d, n, seed=104)
        adj = [set(g[v]) for v in range(n)]
        exact = any(all(sum((w in a) != (v in a) for w in adj[v]) >= d // 2
                        for v in range(n)) for a in combinations(range(n), n // 2))
        assert external_bisection_gap.bisectable(adj, d) == exact
        if n >= 13:
            result = external_bisection_gap.validate({"n": n, "edges": [list(e) for e in g.edges]})
            assert not result.valid and "bisection exists" in result.message


def test_vertex_folkman_arrowing():
    complete = [list(e) for e in combinations(range(5), 2)]
    assert not folkman_j5_233.arrows(graph(5, complete))  # classes of sizes 1,2,2
    assert folkman_j5_233.arrows(graph(6, complete + [[v, 5] for v in range(5)]))
    assert not folkman_j5_233.contains_j5(graph(5, complete[:-2]))
    for edges in (complete, complete[:-1]):
        result = folkman_j5_233.validate({"n": 15, "edges": edges})
        assert not result.valid and "nine edges" in result.message
    assert not folkman_j5_233.validate({"n": 17, "edges": cycle(17)}).valid


def test_feedback_sets_and_digirth():
    rng = Random(2026)
    for _ in range(12):
        g = nx.DiGraph()
        g.add_nodes_from(range(7))
        for u, v in combinations(g, 2):
            if rng.randrange(4):
                g.add_edge(*(rng.choice([(u, v), (v, u)])))
        adj = [set(g[v]) for v in g]
        girth = min(map(len, nx.simple_cycles(g)), default=0)
        assert len(planar_digirth_feedback.shortest_cycle(adj) or []) == girth
        for k in range(3):
            exact = any(nx.is_directed_acyclic_graph(g.subgraph(set(g) - set(removed)))
                        for removed in combinations(g, k))
            assert planar_digirth_feedback.has_feedback_set(adj, k) == exact
    check = planar_digirth_feedback.validate
    # Equality, a directed triangle, an acyclic graph and nonplanarity all fail.
    assert "meets the bound" in check({"n": 4, "arcs": cycle(4)}).message
    for arcs in (cycle(3), cycle(4)[:-1]):
        assert "digirth" in check({"n": 4, "arcs": arcs}).message
    k33 = [[a, b] for a in range(3) for b in range(3, 6)]
    assert "Nonplanar" in check({"n": 6, "arcs": k33}).message
