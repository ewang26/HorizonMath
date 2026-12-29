"""Small and near-boundary controls for the arithmetic certificates."""

from itertools import permutations, product

import pytest

from validators import (
    borwein_degree_119, box_zero_sum, cube_determinant_gap, dominant_transversal_11,
    eliahou_depth_four,
)


def test_exact_signed_determinants_and_entrywise_power():
    det = cube_determinant_gap.determinant
    # A permuted unit triangular matrix and its entrywise cube have the
    # same sign. Such examples fail the mandatory lower entry bound.
    for order in permutations(range(4)):
        matrix = [[0 if i > j else 1 if i == j else 5 for j in range(4)] for i in order]
        sign = (-1)**sum(x > y for i, x in enumerate(order) for y in order[i+1:])
        assert det(matrix) == det([[x**3 for x in row] for row in matrix]) == sign
        assert not cube_determinant_gap.validate({"matrix": matrix}).valid
    # Dense positive determinant-one example, via elementary row additions.
    matrix = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    for i, j in [(0, 1), (1, 2), (2, 0)] * 3:
        matrix[i] = [x + 10**20 * y for x, y in zip(matrix[i], matrix[j])]
    assert min(map(min, matrix)) >= 2
    assert det(matrix) == 1
    result = cube_determinant_gap.validate({"matrix": matrix})
    assert not result.valid and "cube" in result.message
    assert not cube_determinant_gap.validate({"matrix": [[2.0] * 3] * 3}).valid


def test_depth_four_examples_and_closure():
    def generated(c, *generators):
        members = {0}
        for x in range(c):
            if x in members:
                members.update(x + y for y in generators)
        return "".join("1" if x in members else "0" for x in range(c))

    # Section 6, Marashdeh. Negative W0 alone is insufficient.
    left = generated(56, 14, 22, 23)
    assert eliahou_depth_four.invariants(left) == (-1, 4)
    assert not eliahou_depth_four.validate({"left": left}).valid
    tie = generated(12, 3, 7)
    assert eliahou_depth_four.invariants(tie) == (0, 0)
    assert not eliahou_depth_four.validate({"left": tie}).valid
    assert eliahou_depth_four.invariants(generated(27, 7, 9, 11)) == (9, 0)
    for invalid in (left[:28] + "0" + left[29:], left + "1", left[1:],
                    "10000000", "101010", "1010101010", "1010101a", [1, 0]):
        assert not eliahou_depth_four.validate({"left": invalid}).valid


def test_latin_transversal_control_and_failures():
    # Ghafari and Wanless, Theorem 14, order-eight example.
    square = [[int(c) for c in s] for s in (
        "37604521", "72145360", "61452703", "05761234",
        "43270156", "54316072", "26037415", "10523647",
    )]
    marked = [7, 0, 2, 5, 6, 4, 3, 1]
    assert dominant_transversal_11.dominant(square, marked)
    assert not dominant_transversal_11.validate({"square": square, "columns": marked}).valid
    square = [[(i+j) % 11 for j in range(11)] for i in range(11)]
    marked = list(range(11))
    assert not dominant_transversal_11.dominant(square, marked)
    for selected in (marked, [0]*11, [(-i) % 11 for i in marked], [False] + marked[1:]):
        assert not dominant_transversal_11.validate({"square": square, "columns": selected}).valid
    with pytest.raises(ValueError, match="column"):
        dominant_transversal_11.dominant([square[0]] * 11, marked)


def test_borwein_uses_exact_degree_and_multiplicity():
    # El Otmani, Idris and Sac-Épée, Table 4. Mirror the first half of Q115.
    half = [int(x) for x in (
        "1 -1 -1 0 1 0 0 0 1 0 -1 -1 1 -1 0 1 0 0 1 0 0 -1 0 0 1 0 1 0 -1 "
        "0 1 -1 0 0 0 -1 -1 -1 0 0 -1 0 0 0 -1 -1 -1 -1 0 -1 1 0 0 1 0 0 -1 1"
    ).split()]
    known = half + half[::-1]
    assert len(known) == 116 and borwein_degree_119.cube_divides(known)
    assert not borwein_degree_119.cube_divides(known[:-1] + [0])
    ell = borwein_degree_119.LEHMER
    square = [sum(x*y for i, x in enumerate(ell) for j, y in enumerate(ell) if i+j == k)
              for k in range(21)]
    assert not borwein_degree_119.cube_divides(square)
    for coeffs in (known, known + [0]*4, [0]*4 + known, [1]*120, [True]*120, [2]*120):
        assert not borwein_degree_119.validate({"coefficients": coeffs}).valid


def test_box_encoding_against_explicit_subset_sums():
    # Prefixes can have both signs. The last point forces total zero.
    alphabet = [(0, 0), (-1, 1), (1, -1), (2, 0), (1, 2), (-2, 1)]
    for prefix in product(alphabet, repeat=4):
        last = tuple(-sum(col) for col in zip(*prefix))
        sums = {(0, 0)}
        minimal = True
        for x, y in prefix:
            new = {(x+a, y+b) for a, b in sums}
            minimal &= (0, 0) not in new
            sums |= new
        assert box_zero_sum.minimal_zero_sum(prefix + (last,)) == minimal
    assert not box_zero_sum.minimal_zero_sum([(1, 1), (1, -1)])


def test_three_point_extremizers_and_spurious_fourth_point():
    for m, q in [(3, 2), (4, 3), (6, 5), (10, 3)]:
        # Girard and Plagne, Theorem 1.
        points = ([[m, m]] * (q*(m-1) + m)
                  + [[-m, m-1]] * (2*m*m - m*q)
                  + [[m-q, -m]] * (2*m*m - m))
        assert len(points) == 4*m*m - q
        assert box_zero_sum.minimal_zero_sum(points)
        assert not box_zero_sum.validate({"m": m, "points": points}).valid
        for fake in ([[0, 0]], [[1, -1], [-1, 1]], [[1, 1]], [[1, False]], [[m+1, m]]):
            assert not box_zero_sum.validate({"m": m, "points": fake + points}).valid
