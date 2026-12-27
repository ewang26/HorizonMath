#!/usr/bin/env python3
"""Order 716: Goethals-Seidel rows of length 179 or bordered rows of length 178."""

import argparse
from typing import Any

from . import ValidationResult, load_solution, output_result
from ._hadamard import validate_rows


TARGET_ORDER = 716
BLOCK_ORDER = TARGET_ORDER // 4


def validate(solution: Any) -> ValidationResult:
    return validate_rows(solution, TARGET_ORDER)


def main():
    parser = argparse.ArgumentParser(
        description='Validate certificate for Hadamard matrix of order 716'
    )
    parser.add_argument('solution', help='Solution as JSON string or path to JSON file')
    parser.add_argument('--verbose', '-v', action='store_true', help='Verbose output')
    args = parser.parse_args()

    solution = load_solution(args.solution)
    result = validate(solution)
    output_result(result)


if __name__ == '__main__':
    main()
