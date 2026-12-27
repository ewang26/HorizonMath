"""Regression checks for geometric scores and the two convolution conventions."""

import math
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from baseline_comparator import compare_against_baseline, load_baselines
from validators import (
    autocorr_signed_upper,
    autocorr_upper,
    heilbronn_n12,
    lattice_packing_dim12,
    parametric_spherical_codes,
    tammes_n15,
)

BASELINES = load_baselines(Path(__file__).resolve().parents[1] / "data/baselines.json")


def test_pantano_upward_rounding_and_fft_tie():
    # Pantano's c1a_live_dec26_989586.u64le.gz, peak at index 922962.
    n = 989586
    total = 8913398255101964381833
    peak = 60319549812696102033456478950271738216
    exact = Fraction(2 * n * peak, total**2)
    upper = Fraction(BASELINES["autocorr_upper"]["baseline"]["value"])
    assert autocorr_upper.MIN_INTERVALS <= n <= autocorr_upper.MAX_INTERVALS
    assert 0 < upper - exact < Fraction(1, 10**18)
    metrics = {"autoconvolution_ratio": 1.5026402124150458}
    assert compare_against_baseline("autocorr_upper", metrics, BASELINES).result == "matches_baseline"


def test_signed_score_uses_one_sided_maximum():
    # Use unequal heights with the negative cross term larger in magnitude.
    values = [3, -2] + [0] * 8
    result = autocorr_signed_upper.validate(values)
    assert result.valid
    assert result.metrics["autoconvolution_ratio"] == pytest.approx(20 * 9)
    assert not autocorr_upper.validate(values + [0] * 90).valid


def test_chord_length_uses_unit_sphere_even_inside_norm_tolerance():
    a = 2 * np.pi * np.arange(15) / 15
    points = np.column_stack((np.cos(a), np.sin(a), np.zeros(15)))
    result = tammes_n15.validate((points * (1 + 5e-10)).tolist())
    assert result.valid
    assert math.isclose(result.metrics["angular_separation_degrees"], 24, rel_tol=1e-13)


def test_kerdock_rejects_shortened_vectors():
    points = np.eye(16) * (1 - 5e-6)
    valid, _, _ = parametric_spherical_codes.validate_spherical_code(points, 16, 16)
    assert not valid


def test_rounded_boundary_cannot_enlarge_heilbronn_square():
    # Symmetric form of the Comellas–Yebra configuration, n=12.
    a, b = 0.11535382288068429, 0.1805515402643237
    points = [(x, y) for x in (0, 1) for y in (a, 1-a)]
    points += [(y, x) for x, y in points]
    points += [(b, 0.5), (1-b, 0.5), (0.5, b), (0.5, 1-b)]
    for stretch in (1, 1 + 1e-9):
        coords = (np.array(points) - 0.5) * stretch + 0.5
        result = heilbronn_n12.validate(coords.tolist())
        assert result.valid
        comparison = compare_against_baseline("heilbronn_n12", result.metrics, BASELINES)
        assert comparison.result == ("matches_baseline" if stretch == 1 else "below_baseline")


def test_coxeter_todd_cholesky_basis_is_a_tie():
    # Cohn's recordpackings.toml, 12D Gram matrix, MIT DSpace 1721.1/153311.
    gram = np.array([
        [4, -2, 2, 2, -2, -1, -1, -1, 1, 1, -2, -1],
        [-2, 4, -1, -1, 1, 2, -1, 2, 1, 1, 1, -1],
        [2, -1, 4, 0, 0, 0, -1, -2, 2, 2, -2, 0],
        [2, -1, 0, 4, 0, -2, 1, 0, 1, 1, -1, -2],
        [-2, 1, 0, 0, 4, 1, 2, 0, 1, 1, 1, 1],
        [-1, 2, 0, -2, 1, 4, -1, 0, 0, 1, 0, 0],
        [-1, -1, -1, 1, 2, -1, 4, -1, 0, -1, 0, 0],
        [-1, 2, -2, 0, 0, 0, -1, 4, -1, -1, 1, 0],
        [1, 1, 2, 1, 1, 0, 0, -1, 4, 2, -1, -1],
        [1, 1, 2, 1, 1, 1, -1, -1, 2, 4, -1, -1],
        [-2, 1, -2, -1, 1, 0, 0, 1, -1, -1, 4, 1],
        [-1, -1, 0, -2, 1, 0, 0, 0, -1, -1, 1, 4],
    ])
    result = lattice_packing_dim12.validate(np.linalg.cholesky(gram).tolist())
    assert result.valid, result.message
    assert result.metrics["packing_density"] == pytest.approx(math.pi**6 / 19440, rel=1e-12)
    comparison = compare_against_baseline("lattice_packing_dim12", result.metrics, BASELINES)
    assert comparison.result == "matches_baseline"


@pytest.mark.parametrize("module", [autocorr_upper, autocorr_signed_upper])
@pytest.mark.parametrize("height", [3.2e-162, 5e-324, 1e308])
def test_constant_step_function_is_scale_invariant(module, height):
    result = module.validate([height] * 100)
    assert result.valid, result.message
    assert result.metrics["autoconvolution_ratio"] == pytest.approx(2)
    assert not result.metrics["improves_bound"]


def test_signed_zero_integral_rejected_even_at_large_scale():
    assert not autocorr_signed_upper.validate([1e308] * 5 + [-1e308] * 5).valid


def test_lattice_extreme_binary_denominator_preserves_length_and_volume():
    basis = np.eye(12)
    basis[0, 1] = 5e-324
    result = lattice_packing_dim12.validate(basis.tolist())
    assert result.valid, result.message
    assert result.metrics["min_vector_length"] == result.metrics["covolume"] == 1


def test_shortest_vector_can_be_a_combination_of_rows():
    # Norm form 5(x²+y²) + 6xy has minimum 4, attained at (1,-1).
    basis = np.array([[2., 1.], [2., -1.]])
    # Row difference is (0,2), shorter than either row.
    assert lattice_packing_dim12.shortest_vector_length(basis) == 2
