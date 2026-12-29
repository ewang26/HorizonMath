"""Published geometric and probabilistic constructions and negative controls."""

from itertools import combinations, product
from math import lcm

from sympy import Matrix

from validators import coin_cycle_seven as races
from validators import neighbourly_simplices_four as geometry


def geometry_reference():
    # Grytczuk, Kisielewicz and Przesławski, arXiv:2611.35194v2, Tables 1–2.
    forms = [(1, p, q, v, -h) for p, q, v, h in zip(
        [14, 5, -212, 40, -89, -47, -27, -71, -52, 26, -187],
        [143, 171, 236, -54, -31, -21, 10, -44, -31, -29, -77],
        [0, -103, 0, -38, -13, 2, 0, -71, -76, -95, -41],
        [38, 4, 18, 24, 41, 39, 37, -1, 1, 3, 5],
    )]
    planes = [[8, 9, 10, 11], [5, 6, 7, 11], [3, 4, 7, 11], [2, 4, 7, 10],
              [2, 3, 7, 11], [1, 6, 7, 9], [1, 9, 10, 11], [1, 2, 10, 11], [1, 6, 7, 11]]
    family = []
    for indices in planes:
        rows = [(0, 0, 0, 1, 0)] + [forms[i-1] for i in indices]
        vertices = []
        for face in combinations(rows, 4):
            v, = Matrix(face).nullspace()
            den = lcm(*(int(z.q) for z in v))
            vertices.append([int(z*den) for z in v])
        # Two affine images from Remark 4.5.
        family.append([[x, 100000*y, z, t, w] for x, y, z, t, w in vertices])
        family.append([[100000*y, x, z, -t, w] for x, y, z, t, w in vertices])
    return {"simplices": family}


def test_geometry_reference():
    result = geometry.validate({**geometry_reference(), "count": 23})
    assert result.valid and result.metrics == {"simplices": 18}


def test_facet_dimension():
    def simplex(offset, side):
        return [[x+offset, y, z, t*side, 1] for x, y, z, t in
                [(0, 0, 0, 0), (2, 0, 0, 0), (0, 2, 0, 0), (0, 0, 2, 0), (0, 0, 1, 1)]]

    def check(second):
        return geometry.validate({"simplices": [simplex(0, 1), second]}).valid

    assert check(simplex(0, -1))  # Entire shared facet
    assert check(simplex(1, -1))  # Proper overlap
    assert not check(simplex(0, 1))  # Identical
    assert not check(simplex(1, 1))  # Positive four-volume
    assert not check(simplex(2, -1))  # Single point
    assert not check(simplex(3, -1))  # Disjoint, coplanar facets
    assert not check(simplex(0, 0))  # Degenerate
    for bad in (0, -1, True, 1.0, 10**50+1):
        malformed = simplex(0, -1)
        malformed[0][-1] = bad
        assert not check(malformed)


def coin_reference():
    # Riis, arXiv:2612.33153v1, §4. Extend Figure 6 with the seventh
    # long border, with 12 zeros and 2 ones. Bias chosen between estimated ties.
    return {"numerator": 26911630300958394, "denominator": 70455562823511689, "words": [
        "011001101100000000000000000110011011",
        "000100000000011111111100010000000001",
        "000100001000111100001110001000010001",
        "000100110001000000001111000100110001",
        "011000000011000000001111011000000011",
        "000111100010000000000001100011110001",
        "011000010110000000000001101100001011",
    ]}


def test_seven_profiles():
    sample = coin_reference()
    words = sample["words"]
    result = races.validate({**sample, "length": 1})
    assert result.valid and result.metrics == {"length": 36}
    for bad in [words[::-1], words[:-1], words[1:] + [words[1][::-1]],
                words[1:] + [words[0][1:]], words[1:] + ["2"*36]]:
        assert not races.validate({**sample, "words": bad}).valid
    for a, b in [(True, 2), (1, 2.0), (1, 101), (100, 101), (0, 1), (1, 2),
                 (sample["numerator"]+1, sample["denominator"])]:
        assert not races.validate({**sample, "numerator": a, "denominator": b}).valid


def test_riis_triangle_and_ties():
    # Figure 2. All three margins are below 2e-16.
    triangle = ["0111000000000111", "0000011111000001", "0001100001100011"]
    laws = [races._polynomial(races._profile(s), 1722331, 4509172) for s in triangle]
    for u, v in zip(laws, laws[1:]+laws[:1]):
        assert races._wins(u, v)
        assert not races._wins(v, u)
        assert not races._wins(u, u)
    a, b = [races._polynomial(races._profile(s), 1, 2) for s in ["001", "011"]]
    assert not races._wins(a, b) and not races._wins(b, a)


def test_short_races_independent_enumeration():
    # Enumerate streams up to t=8 for p=1/3. Scores contributed later
    # have absolute difference at most the mass still jointly alive.
    streams = [("".join(t), 2**t.count("0")) for t in product("01", repeat=8)]
    counts = {}
    for target in ["00", "01", "10", "11"]:
        hits = [0]*8
        for stream, weight in streams:
            i = stream.find(target)
            hits[i] += weight  # Index -1 stores the no-hit mass.
        counts[target] = hits
    certified = 0
    for u, v in combinations(counts, 2):
        a, b = counts[u], counts[v]
        diff = sum(x*y*((i < j)-(i > j)) for i, x in enumerate(a) for j, y in enumerate(b))
        if abs(diff) > a[-1]*b[-1]:
            left, right = [races._polynomial(races._profile(s), 1, 3) for s in (u, v)]
            assert races._wins(left, right) == (diff > 0)
            assert races._wins(right, left) == (diff < 0)
            certified += 1
    assert certified == 5
