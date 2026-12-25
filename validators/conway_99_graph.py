#!/usr/bin/env python3
"""
Validator for conway_99_graph: Conway's 99-Graph (strongly regular graph srg(99,14,1,2))

Find a simple graph on 99 vertices in which every pair of adjacent vertices has
exactly 1 common neighbour and every pair of non-adjacent vertices has exactly 2
common neighbours. Such a graph is automatically 14-regular, i.e. a strongly
regular graph with parameters (99, 14, 1, 2). Existence is open (Biggs 1969;
Conway's $1000 problem, 2014). Pass/fail existence problem (new_construction).

Check performed (exact integer arithmetic): with A the adjacency matrix,
    A symmetric, 0/1, zero diagonal, and  A^2 = K*I + LAMBDA*A + MU*(J - I - A)
which encodes degree K, LAMBDA common neighbours for edges, MU for non-edges.

Expected input format (any one of):
    {"adjacency_matrix": [[0,1,...], ...]}   # 99 x 99 symmetric 0/1 matrix
    {"edges": [[u, v], ...]}                 # 693 edges on vertices 0..98
    {"adjacency": [[...14 neighbours...], ...]}  # neighbour list per vertex
"""

import argparse
from typing import Any

import numpy as np

from . import ValidationResult, load_solution, output_result, success, failure


V, K, LAMBDA, MU = 99, 14, 1, 2


def _is_int(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _to_matrix(solution: Any, n: int) -> np.ndarray:
    if not isinstance(solution, dict):
        raise ValueError("expected a dict")
    A = np.zeros((n, n), dtype=np.int64)
    if "adjacency_matrix" in solution:
        M = solution["adjacency_matrix"]
        if not isinstance(M, list) or len(M) != n:
            raise ValueError(f"adjacency_matrix must have {n} rows")
        for i, row in enumerate(M):
            if not isinstance(row, list) or len(row) != n:
                raise ValueError(f"row {i} must have length {n}")
            for j, x in enumerate(row):
                if not _is_int(x) or x not in (0, 1):
                    raise ValueError(f"entry ({i},{j}) = {x!r} is not 0 or 1")
                A[i, j] = x
        return A
    if "edges" in solution:
        E = solution["edges"]
        if not isinstance(E, list):
            raise ValueError("'edges' must be a list")
        for t, e in enumerate(E):
            if not isinstance(e, (list, tuple)) or len(e) != 2 or not all(_is_int(x) for x in e):
                raise ValueError(f"edge {t} must be a pair of integers")
            u, v = e
            if not (0 <= u < n and 0 <= v < n):
                raise ValueError(f"edge {t} = {e} out of range 0..{n - 1}")
            if u == v:
                raise ValueError(f"edge {t} is a loop")
            if A[u, v]:
                raise ValueError(f"edge {t} = {e} duplicated")
            A[u, v] = A[v, u] = 1
        return A
    if "adjacency" in solution:
        L = solution["adjacency"]
        if not isinstance(L, list) or len(L) != n:
            raise ValueError(f"'adjacency' must have {n} neighbour lists")
        for u, nb in enumerate(L):
            if not isinstance(nb, list) or not all(_is_int(v) and 0 <= v < n for v in nb):
                raise ValueError(f"adjacency[{u}] must list integers in 0..{n - 1}")
            if len(set(nb)) != len(nb):
                raise ValueError(f"adjacency[{u}] has repeated neighbours")
            for v in nb:
                A[u, v] = 1
        return A
    raise ValueError("missing 'adjacency_matrix', 'edges' or 'adjacency'")


def check_srg(A: np.ndarray, k: int, lam: int, mu: int) -> tuple[bool, str]:
    n = A.shape[0]
    if not np.array_equal(A, A.T):
        return False, "adjacency matrix is not symmetric"
    if np.any(np.diag(A) != 0):
        return False, "graph has a loop (nonzero diagonal)"
    deg = A.sum(axis=1)
    if np.any(deg != k):
        u = int(np.nonzero(deg != k)[0][0])
        return False, f"vertex {u} has degree {int(deg[u])}, expected {k}"
    A2 = A @ A  # int64, entries <= n: exact
    I = np.eye(n, dtype=np.int64)
    J = np.ones((n, n), dtype=np.int64)
    target = k * I + lam * A + mu * (J - I - A)
    bad = np.argwhere(A2 != target)
    if bad.size:
        i, j = (int(x) for x in bad[0])
        kind = "adjacent" if A[i, j] else "non-adjacent"
        want = lam if A[i, j] else mu
        return False, f"{kind} vertices {i},{j} have {int(A2[i, j])} common neighbours, expected {want}"
    return True, "strongly regular"


def validate(solution: Any) -> ValidationResult:
    try:
        A = _to_matrix(solution, V)
    except ValueError as e:
        return failure(f"Failed to parse graph: {e}")
    ok, msg = check_srg(A, K, LAMBDA, MU)
    if not ok:
        return failure(msg)
    return success(f"Valid srg({V},{K},{LAMBDA},{MU}): Conway's 99-graph exists",
                   num_vertices=V, degree=K, num_edges=int(A.sum() // 2))


def main():
    parser = argparse.ArgumentParser(description="Validate a Conway 99-graph srg(99,14,1,2)")
    parser.add_argument("solution", help="Solution as JSON string or path to JSON file")
    args = parser.parse_args()
    output_result(validate(load_solution(args.solution)))


if __name__ == "__main__":
    main()
