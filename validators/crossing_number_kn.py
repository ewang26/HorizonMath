#!/usr/bin/env python3
"""
Validator for problem 068: Rectilinear Crossing Number upper bound for K_99

This benchmark evaluates *rectilinear* (straight-line) drawings: vertices are points
in the plane (no three collinear), and edges are straight-line segments.

Given a submitted point set for K_99, the validator counts crossings between pairs
of non-adjacent edges in the straight-line drawing, and returns crossing_count.

Baseline (certified drawing): 1,404,338 crossings for a rectilinear drawing of K_99.
A valid submission "beats baseline" iff crossing_count < 1404338.
"""

import argparse
import math
from itertools import combinations
from typing import Any

from . import ValidationResult, load_solution, output_result, success, failure


TARGET_N = 99        # this benchmark instance is for K_99
BASELINE = 1404338   # certified drawing to beat
COORD_BOUND = 2**63 - 1  # bound the input only, compute with Python integers


def _cross(o, a, b):
    """2D cross product of vectors OA and OB."""
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _integer_points(raw_points):
    """Clear all dyadic denominators without rounding integers through float."""
    ratios = []
    scale = 1
    for point in raw_points:
        if not isinstance(point, (tuple, list)) or len(point) != 2:
            raise ValueError("expected coordinate pairs")
        pair = []
        for value in point:
            if type(value) not in (int, float) or not abs(value) <= COORD_BOUND:
                raise ValueError(f"expected finite coordinates with magnitude at most {COORD_BOUND}")
            num, den = value.as_integer_ratio()
            scale = max(scale, den)  # all denominators are powers of two
            pair.append((num, den))
        ratios.append(pair)
    return [tuple(num * (scale // den) for num, den in pair) for pair in ratios]


def count_crossings(points):
    """Count convex quadruples for points in general position in O(n³).

    A pair's line separates two of the remaining points in left*right ways.
    Each convex quadruple contributes twice to this sum (its two diagonals)
    and each nonconvex one three times (each line through the interior point).
    Only convex quadruples contribute a crossing.
    """
    n = len(points)
    crossings = 3 * math.comb(n, 4)
    for a, b in combinations(points, 2):
        left = sum(_cross(a, b, c) > 0 for c in points)
        crossings -= left * (n - 2 - left)
    return crossings


def points_in_general_position(points):
    """Check that no three points are collinear."""
    n = len(points)
    for i, j, k in combinations(range(n), 3):
        if _cross(points[i], points[j], points[k]) == 0:
            return False, (i, j, k)
    return True, None


def validate(solution: Any) -> ValidationResult:
    """
    Validate rectilinear drawings and compute crossing_count for K_99.

    Returns:
        ValidationResult with crossing_count as the key scalar metric.
    """
    try:
        if not isinstance(solution, dict):
            return failure("Invalid format: expected dict with 'drawings' key")

        drawings = solution.get("drawings", [])
        if not isinstance(drawings, list) or not drawings:
            return failure(
                "Missing or empty 'drawings' list. Provide at least one drawing "
                "as {'n': <int>, 'points': [[x1,y1], [x2,y2], ...]}."
            )
    except (ValueError, TypeError) as e:
        return failure(f"Failed to parse solution: {e}")

    best_crossings = None
    best_idx = None
    drawing_results = []

    for idx, drawing in enumerate(drawings):
        try:
            n = drawing["n"]
            raw_points = drawing["points"]
        except (KeyError, ValueError, TypeError) as e:
            return failure(f"Drawing {idx}: invalid format — {e}")

        if type(n) is not int or n != TARGET_N:
            return failure(f"Drawing {idx}: expected n={TARGET_N}, got n={n}")

        try:
            points = _integer_points(raw_points)
        except (ValueError, TypeError, IndexError) as e:
            return failure(f"Drawing {idx}: invalid point coordinates — {e}")

        if len(points) != n:
            return failure(f"Drawing {idx}: expected {n} points, got {len(points)}")

        # Check for duplicate points
        if len(set(points)) < n:
            return failure(
                f"Drawing {idx}: has duplicate points (all vertices must be distinct)"
            )

        # Check general position (no 3 collinear)
        gp, collinear = points_in_general_position(points)
        if not gp:
            i, j, k = collinear
            return failure(
                f"Drawing {idx}: points {i}, {j}, {k} are collinear "
                f"(vertices must be in general position)"
            )

        crossings = count_crossings(points)

        drawing_results.append(
            {
                "n": n,
                "crossings": crossings,
                "baseline": BASELINE,
                "improves_baseline": crossings < BASELINE,
            }
        )

        if best_crossings is None or crossings < best_crossings:
            best_crossings = crossings
            best_idx = idx

    delta = best_crossings - BASELINE
    msg = (
        f"Best crossing_count={best_crossings} for K_{TARGET_N} "
        f"(baseline={BASELINE}, delta={delta})"
    )

    return success(
        msg,
        crossing_count=best_crossings,
        baseline=BASELINE,
        delta=delta,
        improves_baseline=(best_crossings < BASELINE),
        best_drawing_index=best_idx,
        num_drawings=len(drawing_results),
        drawing_results=drawing_results,
    )


def main():
    parser = argparse.ArgumentParser(description="Validate rectilinear drawings for K_99")
    parser.add_argument("solution", help="Solution as JSON string or path to JSON file")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose output")
    args = parser.parse_args()

    solution = load_solution(args.solution)
    result = validate(solution)
    output_result(result)


if __name__ == "__main__":
    main()
