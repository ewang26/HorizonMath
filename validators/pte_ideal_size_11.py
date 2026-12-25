#!/usr/bin/env python3
"""
Validator for pte_ideal_size_11: Ideal Prouhet-Tarry-Escott Solution of Size 11

An ideal PTE solution of size n is a pair of distinct multisets of integers
A = {a_1..a_n}, B = {b_1..b_n} with
    sum a_i^k = sum b_i^k   for every k = 1, ..., n-1.
Ideal solutions are known for 3 <= n <= 10 and n = 12; none is known for
n = 11 (or n >= 13). Pass/fail existence problem (new_construction).

Expected input format:
    {"A": [a_1, ..., a_11], "B": [b_1, ..., b_11]}   # Python integers, at most 2000 digits each
"""

import argparse
from collections import Counter
from typing import Any

from . import ValidationResult, load_solution, output_result, success, failure


SIZE = 11
MAX_DIGITS = 2000  # safety cap on the size of each integer
_LIMIT = 10 ** MAX_DIGITS  # |x| < _LIMIT  <=>  x has at most MAX_DIGITS decimal digits


def _is_int(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def check_pte(A: list[int], B: list[int], degree: int) -> tuple[bool, str]:
    if len(A) != len(B):
        return False, "A and B must have the same size"
    if Counter(A) == Counter(B):
        return False, "A and B are equal as multisets (trivial solution)"
    for k in range(1, degree + 1):
        sa = sum(a ** k for a in A)
        sb = sum(b ** k for b in B)
        if sa != sb:
            return False, f"Power sums differ at k={k}"
    return True, "Valid"


def validate(solution: Any) -> ValidationResult:
    try:
        if not isinstance(solution, dict) or "A" not in solution or "B" not in solution:
            return failure("Invalid format: expected dict with 'A' and 'B'")
        A, B = solution["A"], solution["B"]
        for name, S in (("A", A), ("B", B)):
            if not isinstance(S, list) or not all(_is_int(x) for x in S):
                return failure(f"'{name}' must be a list of integers")
            if len(S) != SIZE:
                return failure(f"'{name}' must have exactly {SIZE} elements, got {len(S)}")
            # numeric comparison, not str(): str() of ints > 4300 digits raises in Python >= 3.11
            if any(abs(x) >= _LIMIT for x in S):
                return failure(f"'{name}' contains an integer with more than {MAX_DIGITS} digits")
    except Exception as e:  # pragma: no cover - defensive
        return failure(f"Failed to parse solution: {e}")

    ok, msg = check_pte(A, B, SIZE - 1)
    if not ok:
        return failure(msg)
    return success(f"Valid ideal PTE solution of size {SIZE} (degree {SIZE - 1})",
                   size=SIZE, degree=SIZE - 1, max_abs=max(abs(x) for x in A + B))


def main():
    parser = argparse.ArgumentParser(description="Validate an ideal PTE solution of size 11")
    parser.add_argument("solution", help="Solution as JSON string or path to JSON file")
    args = parser.parse_args()
    output_result(validate(load_solution(args.solution)))


if __name__ == "__main__":
    main()
