"""Certificate formats and score boundaries for combinatorial constructions."""

from math import comb
from pathlib import Path

import pytest

from baseline_comparator import compare_against_baseline, load_baselines
from validators import crossing_number_kn as crossing
from validators import hadamard_668, hadamard_716, ramsey_coloring_k5, schur_6, vdw_W72_ap7
from validators._hadamard import validate_rows


@pytest.mark.parametrize("problem, metric, reference, step", [
    ("crossing_number_kn", "crossing_count", 1404338, -1),
    ("schur_6", "N", 545, 1),
    ("ramsey_coloring_k5", "num_vertices", 42, 1),
    ("vdw_W72_ap7", "length", 3703, 1),
])
def test_record_requires_strict_improvement(problem, metric, reference, step):
    records = load_baselines(Path(__file__).resolve().parents[1] / "data/baselines.json")
    for diff, expected in [(0, "matches_baseline"), (step, "beats_baseline"), (-step, "below_baseline")]:
        result = compare_against_baseline(problem, {metric: reference + diff}, records)
        assert result.result == expected


def test_coloring_formats_and_metrics():
    for colors in ([0, 0, 1], {"coloring": [0, 0, 1]}):
        assert schur_6.validate(colors).metrics["N"] == 2
        assert vdw_W72_ap7.validate(colors).metrics["length"] == 3
    assert not schur_6.validate({"coloring": [0, 1, 1]}).valid  # 1 + 1 = 2
    assert not vdw_W72_ap7.validate([0] * 7).valid
    assert ramsey_coloring_k5.validate({"n": 5, "red_edges": [[0, 1]]}).metrics["num_vertices"] == 5
    assert not ramsey_coloring_k5.validate({"n": 5, "red_edges": []}).valid


def test_large_integer_crossings_preserve_precision():
    # Distinct integer abscissas here collapse in binary64. Every four
    # points on the parabola form a convex quadrilateral.
    points = [(2**60 + i, i * i) for i in range(99)]
    drawing = {"n": 99, "points": points}
    result = crossing.validate({"drawings": [drawing]})
    assert result.valid, result.message
    assert result.metrics["baseline"] == 1404338
    assert result.metrics["crossing_count"] == comb(99, 4)
    assert not result.metrics["improves_baseline"]
    points[2] = (2**60 + 2, 2)
    assert not crossing.validate({"drawings": [drawing]}).valid


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), 2**63, True, "0"])
def test_crossing_coordinate_bounds(bad):
    with pytest.raises(ValueError):
        crossing._integer_points([(bad, 0)])


def test_crossing_count_interior_point_and_dyadic_scale():
    points = crossing._integer_points([(0, 0), (1, 0), (0, 1), (0.25, 0.25)])
    assert crossing.count_crossings(points) == 0
    assert crossing.count_crossings(points[:3] + [(4, 4)]) == 1


def test_hadamard_certificates_at_small_order():
    # Both constructions exist at order 12.
    rows = [[1, 1, 1]] + [[1, 1, -1]] * 3
    bordered = [[1, 1]] + [[1, -1]] * 3
    for solution in (rows, {"rows": rows}, {"bordered_rows": bordered}):
        assert validate_rows(solution, 12).valid
    assert not validate_rows({"rows": bordered}, 12).valid
    assert not validate_rows({"bordered_rows": rows}, 12).valid
    assert not validate_rows({"rows": rows, "bordered_rows": bordered}, 12).valid
    bordered[0][0] = 1.5
    assert not validate_rows({"bordered_rows": bordered}, 12).valid
    rows[0][0] = -1
    assert not validate_rows(rows, 12).valid


@pytest.mark.parametrize("module", [hadamard_668, hadamard_716])
def test_bordered_rows_need_more_than_correct_sums(module):
    m = module.BLOCK_ORDER - 1
    rows = [[1] * (m // 2 + 1) + [-1] * (m // 2 - 1)] + [[1, -1] * (m // 2)] * 3
    result = module.validate({"bordered_rows": rows})
    assert not result.valid and "H·Hᵀ" in result.message
