#!/usr/bin/env python3
"""
Validator for dts_7_5_min_scope: Minimum-Scope (7,5)-Difference Triangle Set

Expected input:
{
  "n": 7,
  "k": 5,
  "rows": [
    [0, ..., ..., ..., ..., ...],
    ...
    (7 rows total)
  ]
}

Validity:
- n == 7, k == 5
- Each row length == k+1 == 6
- Each row is strictly increasing and starts with 0
- All positive within-row differences are distinct across ALL rows

Target:
- scope = 109 (the proved minimum, Garcia-Milà 2026)
"""

import argparse
from typing import Any

from . import ValidationResult, load_solution, output_result, success, failure


OPTIMAL_SCOPE = 109


def validate(sol: Any) -> ValidationResult:
    try:
        if not isinstance(sol, dict):
            return failure("Invalid format: expected dict.")

        n = sol.get("n")
        k = sol.get("k")
        rows = sol.get("rows", None)

        if type(n) is not int or type(k) is not int or n != 7 or k != 5:
            return failure("This benchmark requires n=7 and k=5 exactly.")

        if not isinstance(rows, list) or len(rows) != n:
            return failure(f"'rows' must be a list of length {n}.")

        # Check rows and collect differences
        seen_diffs = set()
        scope = 0

        for i, row in enumerate(rows):
            if not isinstance(row, list) or len(row) != k + 1:
                return failure(f"Row {i} must be a list of length {k+1}.")

            if any(type(x) is not int for x in row):
                return failure(f"Row {i} contains non-integer values.")

            r = row
            if r[0] != 0:
                return failure(f"Row {i} must start with 0 (normalized).")
            for j in range(1, k + 1):
                if r[j] <= r[j - 1]:
                    return failure(f"Row {i} must be strictly increasing.")

            scope = max(scope, r[-1])

            # Positive differences within this row
            for a in range(k + 1):
                for b in range(a):
                    d = r[a] - r[b]  # positive since increasing and a>b
                    if d <= 0:
                        return failure("Non-positive difference encountered (should be impossible).")
                    if d in seen_diffs:
                        return failure(f"Duplicate difference {d} found (violates DTS property).")
                    seen_diffs.add(d)

        if scope != OPTIMAL_SCOPE:
            return failure(f"Valid DTS, but scope {scope} differs from the optimum {OPTIMAL_SCOPE}.", scope=scope)
        return success("Optimal (7,5)-DTS.", scope=scope)

    except Exception as e:
        return failure(f"Exception during validation: {e}")


def main():
    parser = argparse.ArgumentParser(description="Validate a (7,5)-Difference Triangle Set")
    parser.add_argument("solution", help="Solution as JSON string or path to JSON file")
    args = parser.parse_args()

    sol = load_solution(args.solution)
    result = validate(sol)
    output_result(result)


if __name__ == "__main__":
    main()
