"""Seek a minimal zero-sum sequence outside the three-point extremizers."""

from . import success
from ._witness import array, certificate, integer, require, vector


def minimal_zero_sum(points):
    if sum(x for x, _ in points) or sum(y for _, y in points):
        return False
    # With total zero, a proper nonempty zero-sum subset exists iff one
    # exists omitting the last point (take complements if necessary).
    # Encode (x,y) as x + stride*y. All subset x-coordinates have absolute
    # value below stride, so encoded zero is equivalent to (0,0).
    stride = 1 + sum(max(0, x) for x, _ in points)
    values = [x + stride*y for x, y in points[:-1]]
    zero = 1 << -sum(min(0, v) for v in values)
    reachable = zero
    for v in values:
        added = reachable << v if v >= 0 else reachable >> -v
        if added & zero:
            return False
        reachable |= added
    return True


@certificate
def validate(solution):
    m = integer(solution["m"], 3, 10)
    q = next(d for d in (2, 3, 5) if m % d)
    raw = array(solution["points"], 4*m*m - q, 400)
    points = [vector(row, 2, -m, m) for row in raw]
    require(len(set(points)) >= 4, "At least four distinct points are required")
    require(minimal_zero_sum(points), "Expected total zero and no proper nonempty zero subsum")
    return success("Minimal zero-sum sequence reaching the threshold on at least four points")
