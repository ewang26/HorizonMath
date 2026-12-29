"""Finite controls for graph, permutation, coloring and integer witnesses."""

from itertools import combinations
from math import isqrt, prod

import pytest

from validators import (
    adjacent_piles_24, anonymous_row_five, binary_lines_8, cubic_cycle_gap,
    elementary_squares_five, odd_moments_nine,
)
from validators._witness import graph


def test_cycle_lengths_with_and_without_chords():
    for n in (3, 4, 5, 8, 10, 16, 32):
        edges = [[i, (i+1) % n] for i in range(n)]
        expected = n if n in (4, 8, 16) else None
        assert cubic_cycle_gap.forbidden_length(graph(n, edges)) == expected
    k4 = [list(e) for e in combinations(range(4), 2)]
    assert "cycle" in cubic_cycle_gap.validate({"n": 4, "edges": k4}).message
    doubled = k4 + [[u+4, v+4] for u, v in k4]
    assert "Disconnected" in cubic_cycle_gap.validate({"n": 8, "edges": doubled}).message
    assert not cubic_cycle_gap.validate({"n": 78, "edges": []}).valid


def test_card_slots_and_move_budget():
    assert adjacent_piles_24.reverses(2, [[0, 0, 1], [0, 1, 0]])
    assert not adjacent_piles_24.reverses(2, [[0, 0, 1]] * 2)
    for moves in ([[0, 0, 1]] * 377, [[23, 0, 0]], [[1, True, 1]], [[0, 2, 1]], [[0, 1, 0]]):
        assert not adjacent_piles_24.validate({"moves": moves}).valid


def test_binary_line_colors():
    # Partition by highest nonzero bit. The xor of two same-color vectors
    # loses this bit, so the smaller instance is line-free.
    assert binary_lines_8.proper("".join(str(x.bit_length()-1) for x in range(1, 32)))
    assert not binary_lines_8.proper("0101100")
    for word in ("1" * 255, "4" * 254 + "5", "000", [0] * 255):
        assert not binary_lines_8.validate({"colors": word}).valid


def test_seating_reconstruction_uses_only_observable_data():
    # With three people each view determines the whole row. Four people
    # require a clue. The left endpoint can announce its interior neighbor
    # and the right endpoint its neighbor using separate alphabets.
    def constant(n):
        return [[[0] * (n + 1) for _ in range(n + 1)] for _ in range(n)]
    assert anonymous_row_five.decodable(constant(3), 1)
    rules = constant(4)
    assert not anonymous_row_five.decodable(rules, 1)
    for table in rules:
        for j in range(4):
            table[4][j] = j + 1
            table[j][4] = j + 5
    assert anonymous_row_five.decodable(rules, 9)
    assert not anonymous_row_five.validate({"rules": constant(5)}).valid
    bad = constant(5)
    bad[4][5][5] = 3
    assert "integer" in anonymous_row_five.validate({"rules": bad}).message


def test_elementary_sums_include_product_and_all_intermediate_degrees():
    example = [32, 81, 1568]
    assert all(isqrt(s)**2 == s for s in elementary_squares_five.elementary(example))
    values = example + [17, 10**100 + 7]
    assert elementary_squares_five.elementary(values) == [
        sum(prod(c) for c in combinations(values, k)) for k in range(1, 6)
    ]
    for bad in (example, values, [1, 1, 2, 3, 4], [0, 1, 2, 3, 4], [True, 2, 3, 4, 5]):
        assert not elementary_squares_five.validate({"values": bad}).valid


def test_reflections_must_be_disjoint_and_match_higher_moments():
    trivial = [0, 1, -1, 2, -2, 3, -3, 4, -4]
    assert not odd_moments_nine.validate({"values": trivial}).valid
    values = [1, 2, 3, 10, 14, -4, -5, -6, -15]
    assert sum(values) == sum(v**3 for v in values) == 0
    assert sum(v**5 for v in values) != 0
    verdict = odd_moments_nine.validate({"values": values})
    assert not verdict.valid and "sum 5" in verdict.message


# Letac (1942), printed in Mossinghoff, arXiv:2612.08505, equation (1).
@pytest.mark.parametrize("values", [
    [-98, -82, -58, -34, 13, 16, 69, 75, 99],
    [-174, -148, -132, -50, -8, 63, 119, 161, 169],
])
def test_known_ideal_solutions_and_their_dilations_are_ineligible(values):
    assert all(sum(v**k for v in values) == 0 for k in (1, 3, 5, 7))
    original = odd_moments_nine.validate({"values": values})
    assert not original.valid and "Height" in original.message
    scaled = odd_moments_nine.validate({"values": [-1000 * v for v in reversed(values)]})
    assert not scaled.valid and "primitive" in scaled.message
