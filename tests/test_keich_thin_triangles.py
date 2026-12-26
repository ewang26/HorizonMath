from pathlib import Path

from baseline_comparator import compare_against_baseline, load_baselines
from validators.keich_thin_triangles_128 import N, validate


def test_large_translation_cannot_turn_a_worse_construction_into_a_solve():
    baselines = load_baselines(Path(__file__).resolve().parents[1] / "data" / "baselines.json")

    for offset in (0, 2**53, float(2**53)):
        result = validate({"intercepts": [offset] * N})
        assert result.valid, result.message
        assert result.metrics["area"] == 129 / 512
        comparison = compare_against_baseline(
            "keich_thin_triangles_128", result.metrics, baselines
        )
        assert comparison.result == "below_baseline"
