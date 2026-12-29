"""Exact resistance transmissions from the inverse grounded Laplacian."""

from fractions import Fraction

from . import success
from ._witness import certificate, graph, integer, require


def resistance_sums(adj):
    size = len(adj) - 1
    matrix = []
    for i in range(size):
        row = [Fraction(len(adj[i]) if i == j else -int(j in adj[i])) for j in range(size)]
        row.extend(Fraction(int(i == j)) for j in range(size))
        matrix.append(row)

    # A connected graph has a positive definite grounded Laplacian, hence
    # positive pivots in this order. Disconnection makes it singular.
    for j in range(size):
        pivot = matrix[j][j]
        require(pivot > 0, "Disconnected graph")
        matrix[j] = [x / pivot for x in matrix[j]]
        for i, row in enumerate(matrix):
            if i != j and row[j]:
                matrix[i] = [x - row[j] * y for x, y in zip(row, matrix[j])]

    inv = [row[size:] + [0] for row in matrix] + [[0] * (size + 1)]
    return [sum(inv[i][i] + inv[j][j] - 2 * inv[i][j] for j in range(size + 1))
            for i in range(size + 1)]


@certificate
def validate(solution):
    n = integer(solution["n"], 13, 16)
    adj = graph(n, solution["edges"])
    require(len(set(map(len, adj))) > 1, "All degrees equal")
    require(len(set(resistance_sums(adj))) == 1, "Unequal resistance sums")
    return success("Nonregular graph with equal resistance sums", vertices=n)
