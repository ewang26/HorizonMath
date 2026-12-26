#!/usr/bin/env python3
"""
Validator for problem 052: Smaller Kakeya Set in 𝔽_p³

A Kakeya set in 𝔽_p³ contains a line in every direction.
The goal is to find a smaller such set.

Expected input format:
    {
        "p": prime,
        "points": [[x, y, z], ...]  # Points in F_p³
    }
"""

import argparse
from math import isqrt
from typing import Any

from . import ValidationResult, load_solution, output_result, parse_integer, success, failure


def validate(solution: Any) -> ValidationResult:
    """
    Validate a Kakeya set in F_p³.

    Args:
        solution: Dict with prime p and list of points

    Returns:
        ValidationResult with size and coverage verification
    """
    try:
        if not isinstance(solution, dict):
            return failure("Invalid format: expected dict with 'p' and 'points'")

        p = parse_integer(solution['p'])
        points = solution['points']

        if p < 5 or p % 4 != 1:
            return failure("p must be a prime congruent to 1 modulo 4")
        if not isinstance(points, (list, tuple)):
            return failure("Expected a list of points")
        # Even one full line needs p distinct points.
        if len(points) < p:
            return failure("Too few points to contain a line")
        if any(p % d == 0 for d in range(3, isqrt(p) + 1, 2)):
            return failure("p must be prime")

        # Convert points to tuples for set operations
        point_set = set()
        for pt in points:
            if not isinstance(pt, (list, tuple)) or len(pt) != 3:
                return failure("Points must be triples of integers")
            point_set.add(tuple(parse_integer(c) % p for c in pt))

    except (KeyError, ValueError, TypeError) as e:
        return failure(f"Failed to parse solution: {e}")

    # Check that set contains a line in every direction
    # Directions in P²(F_p) have p² + p + 1 elements
    # Represented as [a:b:c] with normalization

    def get_directions(p):
        """Generate all projective directions in P²(F_p)."""
        directions = []
        # [1:b:c] for all b,c
        for b in range(p):
            for c in range(p):
                directions.append((1, b, c))
        # [0:1:c] for all c
        for c in range(p):
            directions.append((0, 1, c))
        # [0:0:1]
        directions.append((0, 0, 1))
        return directions

    # Bukh and Chao (2021) prove density >= 1/4 in dimension three.
    if 4 * len(point_set) < p ** 3:
        return failure("Too few distinct points for a Kakeya set in dimension three")

    directions = get_directions(p)
    num_directions = len(directions)  # Should be p² + p + 1

    missing_directions = []
    for d in directions:
        a, b, c = d
        # Find a line in direction (a, b, c) contained in point_set
        # A line is {(x₀ + t*a, y₀ + t*b, z₀ + t*c) : t ∈ F_p}
        found_line = False

        for pt in point_set:
            x0, y0, z0 = pt
            # Check if entire line through pt in direction d is in set
            line_in_set = True
            for t in range(p):
                line_pt = (
                    (x0 + t * a) % p,
                    (y0 + t * b) % p,
                    (z0 + t * c) % p
                )
                if line_pt not in point_set:
                    line_in_set = False
                    break
            if line_in_set:
                found_line = True
                break

        if not found_line:
            missing_directions.append(d)

    if missing_directions:
        sample = missing_directions[:3]
        return failure(
            f"Missing lines in {len(missing_directions)} directions. Examples: {sample}",
            missing_count=len(missing_directions),
            total_directions=num_directions
        )

    size = len(point_set)
    density = size / (p ** 3)
    # Station, Finite-field Kakeya, Theorem 2.1 for p = 1 (mod 4).
    reference_size = (2 * p**3 + 7 * p**2 - 1) // 8

    return success(
        f"Valid Kakeya set in F_{p}³: {size} points ({density*100:.2f}% density), "
        f"contains line in all {num_directions} directions",
        prime=p,
        size=size,
        reference_size=reference_size,
        size_ratio=size / reference_size,
        density=density,
        num_directions=num_directions
    )


def main():
    parser = argparse.ArgumentParser(description='Validate Kakeya set in F_p^3')
    parser.add_argument('solution', help='Solution as JSON string or path to JSON file')
    parser.add_argument('--verbose', '-v', action='store_true', help='Verbose output')
    args = parser.parse_args()

    solution = load_solution(args.solution)
    result = validate(solution)
    output_result(result)


if __name__ == '__main__':
    main()
