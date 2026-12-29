"""Graph and design record validators, with published reference constructions."""

import json
from fractions import Fraction
from itertools import combinations, product
from math import comb
from pathlib import Path

import pytest

from validators import (
    avoid_regular_six, balanced_girth_five, domino_fractional_seven,
    petersen_two_colors, soltes_quartic, witt_octad_pack,
)
from validators._witness import graph

FIXTURES = Path(__file__).parent / "fixtures" / "research"


def test_witt_published_permutations():
    # Araya and Harada, arXiv:2612.23473, Table 4. Each cycle is expanded
    # to a zero-based image list, with omitted points fixed.
    solution = json.loads((FIXTURES / "witt_octad_pack.json").read_text())
    result = witt_octad_pack.validate(solution)
    assert result.valid and result.metrics == {"systems": 100}


def test_octads_partition_the_five_subsets():
    blocks = witt_octad_pack.octads()
    assert len(blocks) == 759
    assert all(len(block) == 8 for block in blocks)
    covered = {subset for block in blocks for subset in combinations(block, 5)}
    assert len(covered) == comb(24, 5) == 759 * comb(8, 5)


def test_pack_validity_requires_disjoint_blocks_even_for_distinct_permutations():
    first = list(range(24))
    # Independent random permutation found by sampling with a fixed seed.
    second = [2, 0, 10, 14, 3, 1, 23, 4, 16, 12, 22, 15, 6, 9, 7, 20, 21, 11, 13, 17, 8, 19, 18, 5]
    check = witt_octad_pack.validate
    verdict = check({"permutations": [first, second], "systems": 500})
    assert verdict.valid and verdict.metrics == {"systems": 2}
    assert not check({"permutations": [first, [1, 0] + first[2:]]}).valid
    for bad in ([], [first] * 151, [[False] + first[1:]], [[0] + first[:-1]]):
        assert not check({"permutations": bad}).valid


@pytest.mark.parametrize("module", [avoid_regular_six, petersen_two_colors, soltes_quartic])
def test_simple_graph_input(module):
    for bad in ([[0, 0]], [[0, 1], [1, 0]], [[True, 2]], [[1, 5]], [[1, 2.0]]):
        assert not module.validate({"n": 5, "edges": bad}).valid
    assert not module.validate({"n": 5.0, "edges": []}).valid


def test_regular_six_checks_induced_degrees_and_ignores_outside_neighbors():
    check = avoid_regular_six.validate
    cycle = [[i, (i + 1) % 6] for i in range(6)]
    for edges in ([], cycle, cycle + [[6, 1]], [[0, 1], [2, 3], [4, 5]]):
        assert not check({"n": 7, "edges": edges}).valid
    # An additional chord breaks regularity, though a spanning 6-cycle remains.
    verdict = check({"n": 6, "edges": cycle + [[0, 3]]})
    assert verdict.valid and verdict.metrics == {"vertices": 6}
    assert not check({"n": 33, "edges": []}).valid


def test_wiener_exact_sum_and_deletion_connectivity():
    cycle = graph(11, [[i, (i + 1) % 11] for i in range(11)])
    assert soltes_quartic.wiener(cycle) == 165
    assert all(soltes_quartic.wiener(cycle, v) == 165 for v in range(11))
    assert soltes_quartic.wiener(graph(3, [[0, 1], [1, 2]]), 1) is None
    clique = [list(edge) for edge in combinations(range(5), 2)]
    verdict = soltes_quartic.validate({"n": 5, "edges": clique})
    assert verdict.valid and verdict.metrics == {"fraction": 0}
    assert not soltes_quartic.validate({"n": 5, "edges": clique[:-1]}).valid
    disconnected = clique + [[a + 5, b + 5] for a, b in clique]
    assert not soltes_quartic.validate({"n": 10, "edges": disconnected}).valid


def test_petersen_noninduced_in_either_color():
    # The Kneser graph on pairs from five symbols is Petersen.
    pairs = [set(pair) for pair in combinations(range(5), 2)]
    complete = [list(pair) for pair in combinations(range(10), 2)]
    red = [[i, j] for i, j in complete if pairs[i].isdisjoint(pairs[j])]
    assert petersen_two_colors.has_petersen(graph(10, red))
    assert not petersen_two_colors.has_petersen(graph(10, red[:-1]))
    red.append([0, 1])  # an extra edge is allowed inside an embedding
    check = petersen_two_colors.validate
    assert not check({"n": 10, "edges": red}).valid
    assert not check({"n": 10, "edges": [e for e in complete if e not in red]}).valid
    # Large minimum degree does not suffice. A bipartite host has no pentagon.
    assert not petersen_two_colors.has_petersen(
        graph(24, [[a, b] for a in range(12) for b in range(12, 24)]))


def test_petersen_published_bound_reconstructed_from_four_groups():
    # Blow up P4 with a clique at either end and independent interior groups.
    # The final vertex sees all members of the two endpoint groups.
    edges = []
    for i, j in combinations(range(21), 2):
        a, b = i // 5, j // 5
        if (a in (0, 3) and b in (a, 4)) or (b < 4 and b == a + 1):
            edges.append([i, j])
    result = petersen_two_colors.validate({"n": 21, "edges": edges})
    assert result.valid and result.metrics == {"vertices": 21}


def test_regular_six_reference_graph():
    # Dyson and McKay §5. Replace the vertices of a pentagon by pentagons,
    # join a universal vertex, then add one isolated vertex.
    edges = [[x, y] for x, y in combinations(range(25), 2)
             if (x // 5 - y // 5) % 5 in (1, 4)
             or (x // 5 == y // 5 and (x - y) % 5 in (1, 4))]
    edges.extend([x, 25] for x in range(25))
    verdict = avoid_regular_six.validate({"n": 27, "edges": edges})
    assert verdict.valid and verdict.metrics == {"vertices": 27}


def soltes_reference():
    # Dobrynin, arXiv:2611.09416, Figure 1 and §2. The fixture contains
    # three automorphisms of the 480-vertex graph recovered by identifying
    # segment endpoints in Figure 1. They generate a transitive action on
    # its directed edges. At vertex 0 the cyclic neighbor order is 1,2,3,4.
    generators = json.loads((FIXTURES / "soltes_generators.json").read_text())
    # Each directed edge (v,u) has two neighbor choices w for which
    # u-v-w belongs to a unique 8-cycle. For (0,1), w is 2 or 4.
    # Transport these choices to every arc by applying the generators.
    neighbors = {(0, 1): (2, 4)}
    arcs = [(0, 1)]
    for v, u in arcs:
        for p in generators:
            image = (p[v], p[u])
            if image not in neighbors:
                arcs.append(image)
                neighbors[image] = tuple(p[w] for w in neighbors[v, u])
    assert len(arcs) == 1920
    # Each arc (v,u) gives one vertex. The diagonal (v,v) encodes its hub.
    vertices = arcs + [(v, v) for v in range(480)]
    index = {vertex: i for i, vertex in enumerate(vertices)}
    edges = []
    for v, u in arcs:
        a = index[v, u]
        edges.append([a, index[v, v]])
        for w in neighbors[v, u]:
            if u < w:
                edges.append([a, index[v, w]])
        if v < u:
            edges.append([a, index[u, v]])
    lifted = [[index[p[v], p[u]] for v, u in vertices] for p in generators]
    return {"n": len(vertices), "edges": edges, "automorphisms": lifted}


def test_soltes_reference():
    sol = soltes_reference()
    result = soltes_quartic.validate(sol)
    assert result.valid and result.metrics == {"fraction": 1920 / 2400}


def test_soltes_generator_and_work_limits():
    n = 360
    instance = {"n": n, "edges": [[i, (i + step) % n] for i in range(n) for step in (1, 2)]}
    check = soltes_quartic.validate
    # The singleton-orbit cost exceeds the public work bound.
    assert not check(instance).valid
    rotation = [(v + 1) % n for v in range(n)]
    assert check({**instance, "automorphisms": [rotation]}).valid
    for invalid in ([0] * n, [1, 0] + list(range(2, n)), [False] + list(range(1, n))):
        assert not check({**instance, "automorphisms": [rotation, invalid]}).valid
    assert not check({**instance, "automorphisms": [rotation] * 17}).valid


def balanced_reference():
    # Araujo-Pardo and Kiss, Corollary 5.8. In the punctured affine
    # plane the 120 nonorigin lines are ax+by=1, (a,b) nonzero.
    coords = list(product(range(11), repeat=2))[1:]
    edges = [[i, 120 + j] for i, (x, y) in enumerate(coords)
             for j, (a, b) in enumerate(coords) if (a*x + b*y) % 11 == 1]
    for x, y in [(0, 1)] + [(1, i) for i in range(11)]:
        # On each line through the origin insert a Petersen graph.
        v = [coords.index((x*i % 11, y*i % 11)) for i in range(1, 11)]
        for i in range(5):
            edges.extend([[v[i], v[(i+1) % 5]], [v[i], v[i+5]],
                          [v[i+5], v[5 + (i+2) % 5]]])
    return {"n": 240, "edges": edges}


def test_balanced_reference():
    sol = balanced_reference()
    validate = balanced_girth_five.validate
    result = validate({**sol, "vertices": 152})
    assert result.valid and result.metrics == {"vertices": 240}
    edges = sol["edges"]
    for invalid in (edges[:-1], edges + [edges[0][::-1]], [[False, 120]] + edges[1:]):
        assert not validate({"n": 240, "edges": invalid}).valid
    # Swap two spokes of a Petersen graph to preserve all degrees.
    altered = [e[:] for e in edges]
    altered[-14][1], altered[-11][1] = altered[-11][1], altered[-14][1]
    assert not validate({"n": 240, "edges": altered}).valid


@pytest.mark.parametrize("n", [3, 4, 5, 6])
def test_exact_girth(n):
    adj = graph(n, [[i, (i+1) % n] for i in range(n)])
    if n == 5:
        balanced_girth_five.check_girth(adj)
    else:
        with pytest.raises(ValueError):
            balanced_girth_five.check_girth(adj)


def domino_reference():
    # Herrmann & Karrenbauer, Table 2 and numerical supplement [10].
    # https://github.com/Katharina003/Asymptotic-Fractional-Biclique-Partition-Number-of-Bipartite-Graphs/blob/f4154418b98519032a874e4285624a7bd49991dd/resultK7.txt
    # The fixture stores the common denominator and 119 positive triples of
    # transformed weight numerator and two bitsets of center patterns.
    fixture = FIXTURES / "domino_fractional_seven.txt"
    denominator, *lines = fixture.read_text().splitlines()
    blocks = []
    for line in lines:
        w, left, right = line.split()
        left, right = int(left, 16), int(right, 16)
        # Select vertices by positions of ternary 1s. Where both sides
        # can be outer, choose canonical digits 0 on left, 2 on right.
        sides = [[], []]
        for i, (mask, opposite) in enumerate(((left, right), (right, left))):
            fixed = [all(k & (1 << j) for k in range(128) if opposite >> k & 1)
                     for j in range(7)]
            for k in range(128):
                if mask >> k & 1:
                    digits = [[1] if k >> j & 1 else ([0, 2] if fixed[j] else [2*i])
                              for j in range(7)]
                    for word in product(*digits):
                        sides[i].append(sum(t*3**j for j, t in enumerate(word)))
        blocks.append([int(w), *sides])
    return {"denominator": int(denominator), "blocks": blocks}


def test_domino_reference():
    sol = domino_reference()
    validate = domino_fractional_seven.validate
    result = validate({**sol, "weight_nanounits": 1})
    assert result.valid and result.metrics == {"weight_nanounits": 407854645321}
    weight = Fraction(sum(block[0] for block in sol["blocks"]), sol["denominator"])
    assert 407854645320 < 10**9 * weight <= 407854645321
    sol["blocks"][0][0] += 1
    assert "weight" in validate(sol).message


@pytest.mark.parametrize("block", [
    [1, [0], [0]], [1, [2186], [2186]], [1, [0, 0], [2186]], [1, [], [1]],
    [1, [0], [2187]], [True, [0], [2186]], [1, [False], [2186]], [1, [0], [2186.0]],
    [0, [0], [2186]], [1, [0], [2186]],
])
def test_domino_invalid(block):
    assert not domino_fractional_seven.validate({"denominator": 1, "blocks": [block]}).valid


def test_single_edge_representatives():
    # Count the four types in each of the seven coordinates directly.
    # Representative edges use 12, 01, 11 and 02, respectively.
    sizes = {}
    for types in product(range(4), repeat=7):
        key = tuple(types.count(t) for t in range(3))
        sizes[key] = sizes.get(key, 0) + 2 ** (7 - types.count(2))
    assert len(sizes) == 120 and sum(sizes.values()) == 7**7
    blocks = []
    for (a, b, c), size in sizes.items():
        d = 7 - a - b - c
        x = int("1"*a + "0"*b + "1"*c + "0"*d, 3)
        y = int("2"*a + "1"*(b+c) + "2"*d, 3)
        blocks.append([size, [x], [y]])
    check = domino_fractional_seven.validate
    result = check({"denominator": 1, "blocks": blocks})
    assert result.valid and result.metrics == {"weight_nanounits": 7**7 * 10**9}
    for denominator in (True, 1.0, 0, 10**800 + 1):
        assert not check({"denominator": denominator, "blocks": blocks}).valid
    # Total mass still correct, distribution on individual orbits incorrect.
    blocks[0][0] -= 1
    blocks[1][0] += 1
    assert not check({"denominator": 1, "blocks": blocks}).valid
