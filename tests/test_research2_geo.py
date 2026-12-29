"""Reference constructions and independent checks for five geometry tasks."""

from collections import Counter
from itertools import permutations, product

from validators import (
    acute_four, blocked_conics, incomparable_cube, mixed_turning_code,
    short_bicolored_wiring,
)


def test_nine_acute_points_and_strictness():
    points = [
        [1297, 382, -879, 402], [292, -1383, 1083, 4], [501, 753, 778, -1402],
        [-1224, -520, 980, -470], [414, -246, 506, 1568], [-821, 861, 782, 816],
        [787, -1079, -810, -766], [-131, 1335, -864, -174], [-999, -531, -1249, -503],
    ]
    assert all(sum((a-b)*(c-b) for a, b, c in zip(p, q, r)) > 0
               for p, q, r in permutations(points, 3))
    check = acute_four.validate
    assert check({"points": points, "score": 16}).metrics == {"points": 9}
    for extra in (points[0], [0, 0, 0, 0], [0, False, 1, 1], [10**101]*4):
        assert not check({"points": points + [extra]}).valid
    # A unit change around orthogonality, lost by floating-point arithmetic.
    b = 10**90
    for delta in (-1, 0, 1):
        triple = [[0]*4, [b, 1, 0, 0], [-1, b + delta, 0, 0]]
        assert check({"points": triple}).valid == (delta > 0)


def test_incomparable_cube_checks():
    boxes = [
        [0, 0, 0, 10, 10, 1], [0, 0, 1, 10, 4, 5], [0, 0, 5, 8, 4, 10],
        [8, 0, 5, 10, 10, 10], [0, 4, 1, 3, 10, 10], [3, 4, 1, 10, 10, 5],
        [3, 4, 5, 8, 10, 10],
    ]
    check = incomparable_cube.validate
    assert check({"side": 10, "boxes": boxes}).metrics == {"side": 10, "pieces": 7}
    for last in ([], [[3, 4, 4, 8, 10, 9]], [[3, 4, 5, 8, 10, 11]],
                 [[3, 4, 5, 8, 10, 8], [3, 4, 8, 8, 10, 10]]):
        assert not check({"side": 10, "boxes": boxes[:-1] + last}).valid
    # The last box split into two on different axes: a 2x3x5 fits
    # a 5x3x3 after permutation, although the supplied orientations differ.
    split = [[3, 4, 5, 8, 7, 7], [3, 4, 7, 8, 7, 10], [3, 7, 5, 8, 10, 10]]
    assert "Comparable" in check({"side": 10, "boxes": boxes[:-1]+split}).message
    assert not check({"side": 10, "boxes": [boxes[0], [0, 0, 1, 10, 10, 10]]}).valid


def test_bhowmick_euclidean_example():
    # Bhowmick, arXiv:2612.33727v1, §2 and Figure 1.
    colors = "RRBBBBBBBRRBBBRBBBBR"
    swaps = [
        1, 2, 5, 4, 3, 6, 5, 4, 7, 11, 10, 9, 8, 7, 6, 5, 9, 8, 7,
        6, 10, 9, 8, 7, 11, 10, 9, 8, 7, 6, 12, 11, 10, 9, 8, 7, 13, 12,
        11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 3, 2, 4, 5, 6, 7, 8, 9,
        12, 11, 10, 15, 14, 13, 12, 11, 14, 13, 12, 15, 16, 17, 16, 15, 14, 13, 12,
        11, 10, 9, 8, 7, 6, 5, 4, 3, 5, 4, 6, 5, 19, 18, 17, 16, 15, 14,
        13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 16, 15, 14, 17, 16, 15,
        18, 17, 19, 18, 17, 16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3,
        2, 4, 3, 9, 8, 7, 6, 5, 6, 7, 10, 9, 8, 11, 12, 13, 12, 11, 10,
        9, 14, 13, 12, 11, 10, 12, 11, 13, 12, 14, 13, 15, 14, 13, 12, 11, 10, 9,
        8, 7, 6, 5, 4, 9, 8, 7, 6, 5, 10, 9, 8, 7, 6, 11, 16, 17, 18,
    ]
    check = short_bicolored_wiring.validate
    assert check({"colors": colors, "swaps": swaps}).metrics == {"wires": 20, "triangles": 21}
    faces = short_bicolored_wiring.triangles(20, swaps)
    assert Counter(colors[i] for i, j, k in faces) == {"R": 4, "B": 17}
    for bad in (swaps[:-1], [1]+swaps[:-1], [True]+swaps[1:], [20]+swaps[1:]):
        assert not check({"colors": colors, "swaps": bad}).valid
    for bad in ("R"*20, "B"+colors[1:]):
        assert not check({"colors": bad, "swaps": swaps}).valid
    assert not check({"colors": "RBR", "swaps": [2, 1, 2]}).valid


def test_turning_codes_against_all_permutations():
    points = [[0, 0], [1, 3], [5, 2], [7, -1], [8, 6], [11, 4]]
    def letter(p, q, r):
        return "L" if ((q[0]-p[0])*(r[1]-q[1]) > (q[1]-p[1])*(r[0]-q[0])) else "R"

    freq = Counter("".join(letter(*p[i:i+3]) for i in range(4)) for p in permutations(points))
    left = mixed_turning_code.left_masks(points)
    for s in product("LR", repeat=4):
        code = "".join(s)
        assert mixed_turning_code.count(6, left, code) == freq[code]
    check = mixed_turning_code.validate
    for bad in ("LRLR", "LLLL", "RRRR", "LL", "LRRX"):
        assert not check({"points": points, "code": bad}).valid
    assert not check({"points": [[i, i] for i in range(6)], "code": "LRLR"}).valid


def test_conic_spans_and_degeneracies():
    def lift(x, y):
        return blocked_conics.evaluation(x, y)[:6]

    line = [lift(i, 0) for i in range(5)]
    assert blocked_conics.blocked(line, [lift(7, 0)])
    assert not blocked_conics.blocked(line, [lift(0, 1), lift(1, 2)])
    curve = [lift(i, i*i) for i in range(5)]
    assert blocked_conics.blocked(curve, [lift(-4, 16)])
    assert not blocked_conics.blocked(curve, [lift(-4, 17)])
    axes = [lift(0, 0), lift(1, 0), lift(2, 0), lift(0, 1), lift(0, 2)]
    assert blocked_conics.blocked(axes, [lift(-1, 0)])
    assert not blocked_conics.blocked(axes, [lift(-1, 1)])
    check = blocked_conics.validate
    colors = [0, 1]*5
    cubic = [[i, i**3] for i in range(10)]
    assert "cubic" in check({"points": cubic, "colors": colors}).message
    nodes = [[i, j] for i in range(4) for j in range(4-i)]
    assert "monochromatic" in check({"points": nodes, "colors": colors}).message
    for bad in (colors[:-1], [False, 1]*5, [0]*10):
        assert not check({"points": nodes, "colors": bad}).valid
