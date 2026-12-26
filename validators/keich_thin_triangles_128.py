#!/usr/bin/env python3
"""
Validator for problem keich_thin_triangles_128

We fix:
  N = 128
  delta = 1/128
  slopes a_i = i/128, i=0..127

A solution provides intercepts b_i defining lines y = a_i x + b_i on x in [0,1].
Each defines a thin triangle R_delta(l_i) whose vertical cross-section at x is
  [a_i x + b_i - delta*(1-x), a_i x + b_i]

We score by Area(E) where E = union_i R_delta(l_i).

The benchmark uses AlphaEvolve’s 2025 area of 0.1148103258186177.
Keich's Theorem 1 construction for N=2^n slopes, instantiated at n=7,
gives intercepts via the formula
  b(l_k) = sum_{i=1}^{n} ((1-i)/n) * eps_i(k) * 2^{-i}
where eps_i(k) are the binary digits of k/2^n. The exact area of that construction
is 191403/1605632 ≈ 0.11920726542570154.

See: https://www.cs.cornell.edu/~keich/papers/Kakeya.pdf (Theorem 1, property (i)).
"""

import argparse
import math
from fractions import Fraction
from typing import Any, List, Tuple

from . import ValidationResult, load_solution, output_result, success, failure

N = 128
DELTA = 1.0 / 128.0
BASELINE = 0.1148103258186177  # AlphaEvolve (2025)


def _union_length(intervals: List[Tuple[Fraction, Fraction]]) -> Fraction:
    """Compute length of union of closed intervals [l,r] with l<=r."""
    if not intervals:
        return Fraction(0)
    intervals.sort(key=lambda t: t[0])
    total = Fraction(0)
    cur_l, cur_r = intervals[0]
    for l, r in intervals[1:]:
        if l > cur_r:
            total += (cur_r - cur_l)
            cur_l, cur_r = l, r
        else:
            if r > cur_r:
                cur_r = r
    total += (cur_r - cur_l)
    return total


def _union_length_at(bs: List[Fraction], x: Fraction) -> Fraction:
    """Compute union length of thin-triangle cross-sections at position x."""
    n = len(bs)
    width = (1 - x) / n
    intervals = []
    for i, b in enumerate(bs):
        top = i * x / n + b
        bot = top - width
        intervals.append((bot, top))
    return _union_length(intervals)


def _exact_area_from_intercepts(bs: List[Fraction]) -> Fraction:
    """
    Compute exact area of union of thin triangles via piecewise-linear integration.

    Each line i defines an interval at position x:
      top_i(x) = a_i * x + b_i
      bot_i(x) = (a_i + delta) * x + (b_i - delta)

    All 256 endpoint functions are linear in x. The union length is piecewise-
    linear, changing slope only at x-values where two endpoint functions cross.
    Between crossings, the trapezoid rule is exact.
    """
    n = len(bs)
    delta = Fraction(1, n)

    # Build linear functions: f(x) = slope * x + const
    # top_i(x) = a_i * x + b_i
    # bot_i(x) = (a_i + delta) * x + (b_i - delta)
    slopes = []
    consts = []
    for i in range(n):
        a_i = i * delta
        slopes.append(a_i)
        consts.append(bs[i])
        slopes.append(a_i + delta)
        consts.append(bs[i] - delta)

    # Find all crossings in (0, 1)
    crossings = {Fraction(0), Fraction(1)}
    nf = len(slopes)
    for j in range(nf):
        for k in range(j + 1, nf):
            ds = slopes[j] - slopes[k]
            if ds == 0:
                continue
            x_cross = (consts[k] - consts[j]) / ds
            if 0 < x_cross < 1:
                crossings.add(x_cross)

    points = sorted(crossings)

    # Integrate using trapezoid rule (exact for piecewise-linear)
    area = Fraction(0)
    prev_x = points[0]
    prev_len = _union_length_at(bs, prev_x)
    for x in points[1:]:
        cur_len = _union_length_at(bs, x)
        area += (prev_len + cur_len) * (x - prev_x) / 2
        prev_x = x
        prev_len = cur_len

    return area


def validate(solution: Any) -> ValidationResult:
    try:
        if not isinstance(solution, dict):
            return failure("Invalid format: expected dict")

        if "intercepts" not in solution:
            return failure("Missing key 'intercepts'")

        bs = solution["intercepts"]
        if not isinstance(bs, list):
            return failure("'intercepts' must be a list")

        if len(bs) != N:
            return failure(f"Expected {N} intercepts, got {len(bs)}")

        # Preserve the submitted values so a large translation cannot erase
        # the triangle widths or hide endpoint crossings.
        intercepts = []
        for j, v in enumerate(bs):
            if not isinstance(v, (int, float)):
                return failure(f"Intercept {j} is not a number")
            if isinstance(v, float) and not math.isfinite(v):
                return failure(f"Intercept {j} is not finite")
            intercepts.append(Fraction(v))

        origin = intercepts[0]
        area = float(_exact_area_from_intercepts([b - origin for b in intercepts]))

        return success(
            f"Valid. Union area={area:.15f}, baseline={BASELINE:.15f}.",
            area=area,
            baseline=float(BASELINE),
            N=N,
            delta=float(DELTA),
        )

    except Exception as e:
        return failure(f"Validation error: {e}")


def main():
    parser = argparse.ArgumentParser(description="Validate thin-triangle Kakeya (N=128) construction")
    parser.add_argument("solution", help="Solution as JSON string or path to JSON file")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose output")
    args = parser.parse_args()

    sol = load_solution(args.solution)
    res = validate(sol)
    output_result(res)


if __name__ == "__main__":
    main()
