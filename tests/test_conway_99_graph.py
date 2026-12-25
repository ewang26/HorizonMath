import pytest
import itertools
import numpy as np
import validators.conway_99_graph as M


def paley9_edges(offset=0):
    # Paley graph on F_9 = F_3[i]/(i^2+1); x ~ y iff x - y is a nonzero square. srg(9,4,1,2)
    els = [(a, b) for a in range(3) for b in range(3)]
    mul = lambda x, y: ((x[0] * y[0] - x[1] * y[1]) % 3, (x[0] * y[1] + x[1] * y[0]) % 3)
    squares = {mul(x, x) for x in els if x != (0, 0)}
    E = []
    for i, j in itertools.combinations(range(9), 2):
        d = ((els[i][0] - els[j][0]) % 3, (els[i][1] - els[j][1]) % 3)
        if d in squares:
            E.append([i + offset, j + offset])
    return E


def petersen_edges():
    return [[i, (i + 1) % 5] for i in range(5)] + [[i, i + 5] for i in range(5)] + [[5 + i, 5 + (i + 2) % 5] for i in range(5)]


def test_core_check_accepts_paley9():
    A = np.zeros((9, 9), dtype=np.int64)
    for u, v in paley9_edges():
        A[u, v] = A[v, u] = 1
    ok, msg = M.check_srg(A, 4, 1, 2)
    assert ok, msg


def test_core_check_accepts_petersen_as_srg_10_3_0_1():
    A = np.zeros((10, 10), dtype=np.int64)
    for u, v in petersen_edges():
        A[u, v] = A[v, u] = 1
    assert M.check_srg(A, 3, 0, 1)[0]
    assert not M.check_srg(A, 3, 1, 2)[0]


def test_validate_accept_path_with_patched_params(monkeypatch):
    monkeypatch.setattr(M, "V", 9); monkeypatch.setattr(M, "K", 4)
    r = M.validate({"edges": paley9_edges()})
    assert r.valid, r.message
    A = [[0] * 9 for _ in range(9)]
    for u, v in paley9_edges():
        A[u][v] = A[v][u] = 1
    assert M.validate({"adjacency_matrix": A}).valid
    adj = [[j for j in range(9) if A[i][j]] for i in range(9)]
    assert M.validate({"adjacency": adj}).valid


def test_eleven_disjoint_paley9_rejected():
    # locally linear, 99 vertices, every edge in one triangle -- but 4-regular and non-edges across copies share 0 neighbours
    E = [e for c in range(11) for e in paley9_edges(9 * c)]
    r = M.validate({"edges": E})
    assert not r.valid and "degree" in r.message


def test_random_14_regular_like_rejected():
    rng = np.random.default_rng(0)
    # circulant 14-regular graph on Z_99 (random connection set): regular but not srg
    S = set()
    while len(S) < 7:
        s = int(rng.integers(1, 50)); S.add(s)
    E = [[i, (i + s) % 99] for i in range(99) for s in sorted(S)]
    r = M.validate({"edges": E})
    assert not r.valid and "common neighbours" in r.message


def test_malformed_rejected():
    for bad in ({"edges": [[0, 0]]}, {"edges": [[0, 1], [1, 0]]}, {"edges": [[0, 99]]},
                {"adjacency_matrix": [[0] * 99] * 98}, {"adjacency_matrix": [[2] * 99] * 99},
                {"adjacency_matrix": [[True] * 99] * 99}, {"foo": 1}, [1, 2]):
        assert not M.validate(bad).valid


def test_asymmetric_rejected():
    A = [[0] * 99 for _ in range(99)]
    A[0][1] = 1
    assert "symmetric" in M.validate({"adjacency_matrix": A}).message


# ---- adversarial inputs (review, Dec 2026) ----
import numpy as np

N = 99


def _zeros(val=0):
    return [[val] * N for _ in range(N)]


@pytest.mark.parametrize("bad", [
    {},
    {"adjacency": [[(u + 1) % N] for u in range(N)]},      # asymmetric neighbour lists
    {"adjacency": [[u] for u in range(N)]},                # loops via neighbour lists
    {"adjacency": [[]] * 100},
    {"adjacency_matrix": _zeros(0.0)},
    {"adjacency_matrix": _zeros(2)},
    {"adjacency_matrix": np.zeros((N, N), dtype=int)},
    {"edges": [[0, 10 ** 30]]},
    {"edges": [[-1, 5]]},
    {"edges": [[0, 1, 2]]},
    {"edges": [[0, 1], [1, 0]]},
    {"edges": [[0, 0]]},
    {"edges": [[0.0, 1.0]]},
    "edges",
    None,
])
def test_rejects_malformed(bad):
    assert not M.validate(bad).valid


def test_rejects_bool_matrix_entries():
    A = _zeros(0)
    A[0][1] = A[1][0] = True
    assert not M.validate({"adjacency_matrix": A}).valid


def test_formats_agree_on_petersen(monkeypatch):
    # same graph through all three input formats gives the same verdict (Petersen = srg(10,3,0,1))
    monkeypatch.setattr(M, "V", 10); monkeypatch.setattr(M, "K", 3)
    monkeypatch.setattr(M, "LAMBDA", 0); monkeypatch.setattr(M, "MU", 1)
    outer = [(i, (i + 1) % 5) for i in range(5)]
    inner = [(5 + i, 5 + (i + 2) % 5) for i in range(5)]
    spokes = [(i, i + 5) for i in range(5)]
    E = [list(e) for e in outer + inner + spokes]
    A = [[0] * 10 for _ in range(10)]
    for u, v in E:
        A[u][v] = A[v][u] = 1
    adj = [[v for v in range(10) if A[u][v]] for u in range(10)]
    for sol in ({"edges": E}, {"adjacency_matrix": A}, {"adjacency": adj}):
        assert M.validate(sol).valid
