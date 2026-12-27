#!/usr/bin/env python3
"""
Validator for problem 048: Dense Lattice Packing in Dimension 12

The sphere packing problem in ℝ¹² asks for the lattice with highest
packing density. Current best: K₁₂ with density π⁶/19440 ≈ 0.049454176624244055.

This validator:
1. Verifies the basis matrix defines a valid lattice
2. Computes the exact shortest nonzero vector length via LLL reduction and exact enumeration
3. Computes the packing density

Uses fpylll for reduction and rational arithmetic for the enumeration bounds.

Expected input format:
    {"basis": [[b₁₁, ...], [b₂₁, ...], ...]}  12×12 basis matrix (rows are basis vectors)

Metric key: "packing_density" (maximize).
"""

import argparse
import math
from fractions import Fraction
from typing import Any

import numpy as np
from fpylll import IntegerMatrix, LLL
from sympy import Matrix

from . import ValidationResult, load_solution, output_result, success, failure


DIMENSION = 12
TOL_DET = 1e-12
MAX_ABS_ENTRY = 1e6
MAX_COND = 1e12


def sphere_volume(r: float, n: int) -> float:
    """Volume of n-dimensional ball of radius r."""
    return (math.pi ** (n / 2.0)) * (r ** n) / math.gamma(n / 2.0 + 1.0)


def basis_to_integer_matrix(B: np.ndarray) -> tuple[IntegerMatrix, int]:
    """Encode the same binary64 basis used for the covolume, up to scaling.

    The denominators of finite binary floats are powers of two, so the
    largest is already a common denominator. Approximating entries by
    unrelated small fractions can overflow even on a Coxeter–Todd basis.
    """
    n = B.shape[0]
    ratios = [float(x).as_integer_ratio() for x in B.flat]
    scale = max(denominator for _, denominator in ratios)
    A = IntegerMatrix(n, n)
    for index, (numerator, denominator) in enumerate(ratios):
        A[index // n, index % n] = numerator * (scale // denominator)
    return A, scale


def _shortest_squared(A: IntegerMatrix) -> int:
    """Enumerate shorter vectors in the reduced basis, with exact pruning."""
    LLL.reduction(A)
    n = A.nrows
    basis = Matrix([list(row) for row in A])
    gram = basis * basis.T
    best = min(int(gram[i, i]) for i in range(n))
    if best == 0:
        raise ValueError("Singular basis")
    # For G = L D Lᵀ the squared norm of z B is sum_i D_ii (z L)_i².
    # L is unit lower triangular, so fix the coefficients from right to left.
    lower, diagonal = gram.LDLdecomposition(hermitian=False)
    weights = [Fraction(diagonal[i, i]) for i in range(n)]
    offsets = [[Fraction(lower[j, i]) for j in range(i + 1, n)] for i in range(n)]
    z = [0] * n

    def search(i, partial):
        nonlocal best
        if partial >= best:
            return
        if i < 0:
            if partial > 0:
                best = int(partial)  # Integral Gram matrix
            return
        shift = sum((c * k for c, k in zip(offsets[i], z[i + 1:])), Fraction())
        # Test the nearest integer first, then walk outward on each side.
        mid = round(-shift)
        for start, step in ((mid, 1), (mid - 1, -1)):
            k = start
            while (cost := partial + weights[i] * (k + shift)**2) < best:
                z[i] = k
                search(i - 1, cost)
                k += step

    search(n - 1, Fraction())
    return best


def shortest_vector_length(B: np.ndarray) -> float:
    A, scale = basis_to_integer_matrix(B)
    return math.sqrt(_shortest_squared(A) / (scale * scale))


def validate(solution: Any) -> ValidationResult:
    """
    Validate a lattice packing in dimension 12.

    Args:
        solution: Dict with 'basis' key (12×12 matrix)

    Returns:
        ValidationResult with packing density
    """
    try:
        if isinstance(solution, dict) and 'basis' in solution:
            basis_data = solution['basis']
        elif isinstance(solution, list):
            basis_data = solution
        else:
            return failure("Invalid format: expected dict with 'basis' or 2D list")

        B = np.array(basis_data, dtype=np.float64)
    except (ValueError, TypeError, OverflowError) as e:
        return failure(f"Failed to parse basis: {e}")

    if B.ndim != 2:
        return failure(f"Basis must be 2D array, got {B.ndim}D")

    n, m = B.shape
    if n != DIMENSION or m != DIMENSION:
        return failure(f"Basis must be {DIMENSION}×{DIMENSION}, got {n}×{m}")

    if not np.all(np.isfinite(B)):
        return failure("Basis contains non-finite entries")

    if float(np.max(np.abs(B))) > MAX_ABS_ENTRY:
        return failure(f"Basis entries too large (>|{MAX_ABS_ENTRY:g}|)")

    # Use the same exact binary coordinates for both volume and length.
    # A common denominator can exceed the largest representable float.
    det = float(Matrix([[Fraction(x) for x in row] for row in B]).det())
    if not np.isfinite(det) or abs(det) < TOL_DET:
        return failure("Basis is singular (determinant ≈ 0)")
    covolume = abs(det)

    cond = float(np.linalg.cond(B))
    if not np.isfinite(cond) or cond > MAX_COND:
        return failure(f"Basis is ill-conditioned (cond={cond:.3e} > {MAX_COND:g})")

    try:
        min_length = shortest_vector_length(B)
    except Exception as e:
        return failure(f"SVP computation failed: {e}")

    if not np.isfinite(min_length) or min_length <= 0:
        return failure("Failed to compute a valid shortest vector length")

    packing_radius = min_length / 2.0
    density = sphere_volume(packing_radius, DIMENSION) / covolume

    return success(
        f"Lattice in ℝ¹²: shortest vector ≈ {min_length:.8f}, "
        f"packing density ≈ {density:.12f}",
        dimension=DIMENSION,
        determinant=det,
        covolume=covolume,
        min_vector_length=min_length,
        packing_radius=packing_radius,
        packing_density=density,
        metric_key="packing_density",
    )


def main():
    parser = argparse.ArgumentParser(description='Validate lattice packing in dimension 12')
    parser.add_argument('solution', help='Solution as JSON string or path to JSON file')
    args = parser.parse_args()

    solution = load_solution(args.solution)
    result = validate(solution)
    output_result(result)


if __name__ == '__main__':
    main()
