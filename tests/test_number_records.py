"""Regression checks for current rank and inverse Galois targets."""

import hashlib
import os
import shutil

import pytest

from validators import elliptic_curve_rank_30 as rank
from validators import elliptic_curve_rank_torsion_z7z as torsion
from validators import inverse_galois_m23 as m23
from validators import inverse_galois_suzuki as sz8
from validators._galois_models import M23_MODELS, SZ8_MODELS

requires_sage = pytest.mark.skipif(
    not (os.getenv("SAGE_CMD") or shutil.which("sage")), reason="requires SageMath"
)


def test_published_polynomial_coefficients():
    # Independent pins on the trusted inputs, in the source order documented
    # in _galois_models.py. A change here would affect the isomorphism test.
    assert [hashlib.sha256(",".join(map(str, p)).encode("ascii")).hexdigest()
            for p in M23_MODELS + SZ8_MODELS] == [
        "dcbaf910420a7bcb3a6fb827a11934bff69d8f015e25c5bb9930f1e0b8fb0d60",
        "07a5574dc93d0958be0c095fd82b28d4e5d85d51db84f935955fb91958feba7f",
        "a3ab109e790bf80c94bb8745cbe18e608260166ac9a80b4f344035ab4fb43260",
        "e49dbff38015d45dc367a45b04aa24711166273341fbd00485a0132e501ea0d0",
    ]


@pytest.mark.parametrize("validator, model", [(m23, M23_MODELS[0]), (sz8, SZ8_MODELS[0])])
def test_galois_requires_exact_degree_and_integers(validator, model):
    assert not validator.validate([*model[:-1], 0]).valid
    assert not validator.validate([*model[:-1], 1.9]).valid
    assert not validator.validate([*model[:-1], True]).valid


@pytest.mark.parametrize("bad", [0.0, False, "0.0", "1/0", "1+1", 1j])
def test_rank_requires_exact_rationals(bad):
    curve = [0, 0, 1, -1, 0]
    assert not rank.validate({"curve": curve, "points": [[bad, 0]]}).valid
    assert not rank.validate({"curve": [0, bad, 1, -1, 0], "points": []}).valid
    assert not torsion.validate({"curve": curve, "torsion_point": [bad, 0]}).valid


@requires_sage
@pytest.mark.parametrize("validator, model, order", [
    (m23, M23_MODELS[0], 10200960),
    (m23, M23_MODELS[1], 10200960),
    (sz8, SZ8_MODELS[0], 29120),
    (sz8, SZ8_MODELS[1], 29120),
    # f(-x) defines the same field but requires the general isomorphism check.
    (m23, [c * (-1)**i for i, c in enumerate(M23_MODELS[0])], 10200960),
])
def test_published_galois_fields(validator, model, order):
    result = validator.validate({"coefficients": list(model)})
    assert result.valid, result.message
    assert result.metrics["galois_group_order"] == order


@requires_sage
@pytest.mark.parametrize("validator, degree", [(m23, 23), (sz8, 65)])
def test_wrong_group(validator, degree):
    # x^n - 2 is irreducible, but the discriminant is not a square.
    assert not validator.validate([-2] + [0] * (degree - 1) + [1]).valid


@requires_sage
@pytest.mark.parametrize("curve, points, expected", [
    ([0, 0, 1, -1, 0], [[0, 0], [1, 0]], 1),  # P and 2P
    ([0, 0, 1, -1, 0], [[0, 0], [0, 0], [0, -1]], 1),
    ([0, 0, 1, -7, 6], [[-2, 3], ["-7/4", "25/8"], [4, -7]], 2),  # P, Q, P+Q
    ([0, 0, 0, -1, 0], [[-1, 0]], 0),  # rational 2-torsion
    ([0, 0, 1, -1, 0], [[1, 0]], 1),  # generator doubled
])
def test_rank_counts_only_independent_points(curve, points, expected):
    result = rank.validate({"curve": curve, "points": points})
    assert result.valid, result.message
    assert result.metrics["rank"] == expected


def test_primitive_192():
    from validators.sum_three_cubes_primitive_192 import validate

    result = validate([2642071652785051, -2641770614653715, -184725770857094])
    assert result.valid and result.metrics["sum"] == 192 and result.metrics["gcd"] == 1
    assert not validate([4, 4, 4]).valid
