"""Exact Goethals–Seidel and bordered Spence certificate checks."""

from typing import Any

import numpy as np
from scipy.linalg import circulant, hadamard

from . import ValidationResult, failure, success


def _goethals_seidel(rows):
    # scipy circulant takes a first column. Right multiplication by the
    # back-identity simply reverses columns.
    a, b, c, d = (circulant(row).T for row in rows)
    br, cr, dr = (x[:, ::-1] for x in (b, c, d))
    bt, ct, dt = (x.T[:, ::-1] for x in (b, c, d))
    return np.block([
        [a, br, cr, dr],
        [-br, a, dt, -ct],
        [-cr, -dt, a, bt],
        [-dr, ct, -bt, a],
    ])


def _border(core, m):
    """Complete a four-block core with block row sums 2I to order 4m+4.

    For a valid Spence seed the core's Gram matrix is (4m+4)I − 4(I₄ ⊗ Jₘ).
    Repeating rows of Z supplies the missing 4(I₄ ⊗ Jₘ). The upper-right
    block uses Y = −XZᵀ/2 to cancel the cross terms with the core.
    """
    x = hadamard(4, dtype=np.int64)
    z = x * [1, 1, 1, -1]
    y = -(x @ z.T) // 2
    return np.block([[x, y.repeat(m, axis=1)], [z.repeat(m, axis=0), core]])


def validate_rows(solution: Any, order: int) -> ValidationResult:
    """Accept legacy 'rows' or 'bordered_rows', never infer the method by truncation."""
    bordered = isinstance(solution, dict) and "bordered_rows" in solution
    if isinstance(solution, dict):
        if bordered and "rows" in solution:
            return failure("Provide only one of 'rows' or 'bordered_rows'")
        solution = solution.get("bordered_rows" if bordered else "rows")

    m = order // 4 - int(bordered)
    try:
        raw = np.asarray(solution)
        if raw.shape != (4, m):
            return failure(f"Expected four sequences of length {m}")
        # Validate before integer conversion. In particular, do not round
        # fractional values or wrap large unsigned integers into signs.
        if raw.dtype.kind not in "iuf" or not np.all((raw == 1) | (raw == -1)):
            return failure("Each entry must equal +1 or -1")
        rows = raw.astype(np.int64)
    except (ValueError, TypeError, OverflowError) as exc:
        return failure(f"Invalid sequences: {exc}")

    if bordered and rows.sum(axis=1).tolist() != [2, 0, 0, 0]:
        return failure("Bordered row sums must be (2, 0, 0, 0)")

    matrix = _goethals_seidel(rows)
    if bordered:
        matrix = _border(matrix, m)
    if not np.array_equal(matrix @ matrix.T, order * np.eye(order, dtype=np.int64)):
        return failure(f"Assembled matrix does not satisfy H·Hᵀ = {order}·I")

    return success(
        f"Verified Hadamard matrix of order {order}",
        order=order,
        block_order=m,
        construction="bordered_spence" if bordered else "goethals_seidel",
    )
