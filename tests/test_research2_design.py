"""Small resolved Steiner triple systems and invalid partitions."""

import pytest

from validators import kirkman_large_57


def affine_plane():
    return [list(range(9))] + [
        [3 * x + (m * x + b) % 3 for b in range(3) for x in range(3)] for m in range(3)
    ]


def test_large_set_of_order_nine():
    # Seven relabelings of the affine plane cover all 84 triples exactly once.
    permutations = [
        [0, 1, 2, 3, 4, 5, 6, 7, 8],
        [0, 1, 3, 2, 4, 7, 6, 8, 5],
        [0, 1, 4, 2, 6, 5, 8, 3, 7],
        [0, 1, 5, 2, 6, 3, 7, 4, 8],
        [0, 1, 6, 2, 7, 5, 3, 8, 4],
        [0, 1, 7, 2, 8, 4, 5, 6, 3],
        [0, 1, 8, 2, 5, 3, 4, 7, 6],
    ]
    systems = [[[p[v] for v in row] for row in affine_plane()] for p in permutations]
    kirkman_large_57.check_large_set(systems, 9)
    assert not kirkman_large_57.validate({"systems": systems}).valid


def test_kirkman_classes_and_cross_system_duplicates():
    classes = affine_plane()
    triples = set()
    kirkman_large_57.check_system(classes, 9, triples)
    assert len(triples) == 12
    with pytest.raises(ValueError, match="triple"):
        kirkman_large_57.check_large_set([classes] * 7, 9)
    classes[1] = [0, 1, 3, 4, 5, 6, 7, 8, 2]
    with pytest.raises(ValueError, match="pair"):
        kirkman_large_57.check_system(classes, 9, set())
    with pytest.raises(ValueError, match="partition"):
        kirkman_large_57.check_system([[0, 1, 1]], 3, set())
    repeated = [[list(range(57))] * 28] * 55
    result = kirkman_large_57.validate({"systems": repeated})
    assert not result.valid and "Repeated triple" in result.message
