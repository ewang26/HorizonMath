"""Exact pairwise contact test for four-dimensional simplices."""

from itertools import combinations, product
from math import gcd, lcm

from . import success
from ._witness import array, certificate, require, vector


def _det(rows):
    if len(rows) == 1:
        return rows[0][0]
    return sum((-1)**i * a * _det([r[:i] + r[i+1:] for r in rows[1:]])
               for i, a in enumerate(rows[0]) if a)


def _facets(simplex):
    vertices = [vector(v, 5, -10**50, 10**50) for v in array(simplex, 5)]
    require(all(v[4] > 0 for v in vertices), "Denominators must be positive")
    facets = {}
    for i, apex in enumerate(vertices):
        face = vertices[:i] + vertices[i+1:]
        # A cofactor vector gives an affine form vanishing on the facet.
        normal = [(-1)**j * _det([p[:j] + p[j+1:] for p in face]) for j in range(5)]
        height = sum(a*b for a, b in zip(normal, apex))
        require(height, "Affinely dependent vertices")
        divisor = gcd(*normal) * (1 if height > 0 else -1)
        facets[tuple(a // divisor for a in normal)] = face
    return facets


def _edges(points):
    return [tuple(x-y for x, y in zip(u, v)) for u, v in combinations(points, 2)]


def _overlap(face, other, normal):
    # Dropping one coordinate with nonzero coefficient projects the common
    # 3-flat bijectively to R³. Clear all denominators with one scale.
    drop = next(j for j in range(4) if normal[j])
    scale = lcm(*(p[4] for p in face + other))
    points = [tuple(p[j] * (scale // p[4]) for j in range(4) if j != drop)
              for p in face + other]
    left, right = points[:4], points[4:]
    # Tetrahedra overlap in positive volume iff zero is interior to their
    # Minkowski difference. Every facet normal there comes from a face of
    # one tetrahedron or a pair of edges, one in each tetrahedron.
    axes = [edge for points in (left, right)
            for edge in combinations(_edges(points), 2)]
    axes.extend(product(_edges(left), _edges(right)))
    for (a, b, c), (d, e, f) in axes:
        u, v, w = b*f - c*e, c*d - a*f, a*e - b*d
        if u or v or w:
            proj = [u*x + v*y + w*z for x, y, z in points]
            if max(proj[:4]) <= min(proj[4:]) or max(proj[4:]) <= min(proj[:4]):
                return False
    return True


@certificate
def validate(solution):
    family = [_facets(s) for s in array(solution["simplices"], 2, 23)]
    for left, right in combinations(family, 2):
        # A 3D intersection forces opposite supporting facets in its hull.
        opposite = {tuple(-a for a in h): face for h, face in right.items()}
        common = left.keys() & opposite.keys()
        require(len(common) == 1, "Expected exactly one separating facet plane")
        h = common.pop()
        require(_overlap(left[h], opposite[h], h), "Facet interiors are disjoint")
    return success("Pairwise neighbourly 4-simplices", simplices=len(family))
