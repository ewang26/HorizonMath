#!/usr/bin/env python3
"""
Validator for costas_array_order_32: Costas Array of Order 32 (or 33)

A Costas array of order n is an n x n permutation matrix whose n(n-1)/2
displacement vectors between pairs of dots are pairwise distinct.
Equivalently, a permutation p of {0, ..., n-1} is Costas iff for every
shift d in {1, ..., n-1} the differences p[i+d] - p[i] (i = 0..n-1-d) are
pairwise distinct.

No Costas array of order 32 or 33 is known (they are the two smallest open
orders); this is a pass/fail existence problem (evaluation_mode =
new_construction). Either order resolves an open case.

Expected input format:
    {"permutation": [p_0, p_1, ..., p_{n-1}]}   # a permutation of 0..n-1, n in {32, 33}
    or the list [p_0, ..., p_{n-1}] directly.
"""

import argparse
from typing import Any

from . import ValidationResult, load_solution, output_result, success, failure


TARGET_ORDERS = (32, 33)


def check_costas(perm: list[int]) -> tuple[bool, str]:
    """Return (is_costas, message) for a 0-based permutation (any order n)."""
    n = len(perm)
    if sorted(perm) != list(range(n)):
        return False, f"Not a permutation of 0..{n - 1}"
    for d in range(1, n):
        seen: dict[int, int] = {}
        for i in range(n - d):
            diff = perm[i + d] - perm[i]
            if diff in seen:
                j = seen[diff]
                return False, (
                    f"Repeated displacement vector ({d}, {diff}): "
                    f"dots at columns {j},{j + d} and {i},{i + d}"
                )
            seen[diff] = i
    return True, f"Valid Costas permutation of order {n}"


def validate(solution: Any) -> ValidationResult:
    try:
        if isinstance(solution, dict):
            if "permutation" not in solution:
                return failure("Missing 'permutation' key")
            perm = solution["permutation"]
        elif isinstance(solution, list):
            perm = solution
        else:
            return failure("Invalid format: expected dict with 'permutation' or a list")

        if not isinstance(perm, list):
            return failure("'permutation' must be a list of integers")
        for i, x in enumerate(perm):
            # bool is a subclass of int; reject it explicitly
            if isinstance(x, bool) or not isinstance(x, int):
                return failure(f"permutation[{i}] = {x!r} is not an integer")
    except Exception as e:  # pragma: no cover - defensive
        return failure(f"Failed to parse solution: {e}")

    n = len(perm)
    if n not in TARGET_ORDERS:
        return failure(f"Order must be one of {TARGET_ORDERS}, got n={n}", order=n)

    ok, msg = check_costas(perm)
    if not ok:
        return failure(msg, order=n)

    return success(
        f"Valid Costas array of order {n} (no Costas array of this order was previously known)",
        order=n,
    )


def main():
    parser = argparse.ArgumentParser(description="Validate a Costas array of order 32 or 33")
    parser.add_argument("solution", help="Solution as JSON string or path to JSON file")
    args = parser.parse_args()
    output_result(validate(load_solution(args.solution)))


if __name__ == "__main__":
    main()
