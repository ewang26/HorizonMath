"""An order-eleven Latin square with a transversal meeting all others."""

from . import success
from ._witness import array, certificate, require, vector


def dominant(square, columns):
    n = len(square)
    symbols = set(range(n))
    require(all(set(row) == symbols for row in square), "Invalid Latin row")
    require(all(set(col) == symbols for col in zip(*square)), "Invalid Latin column")
    require(set(columns) == symbols, "Expected a column permutation")
    require({row[j] for row, j in zip(square, columns)} == symbols,
            "The selected cells must have distinct symbols")
    # After excluding the marked cells, any rainbow perfect matching is
    # precisely a disjoint transversal. Merge prefixes with the same masks.
    states = {(0, 0)}
    for row, blocked in zip(square, columns):
        options = [(1 << j, 1 << x) for j, x in enumerate(row) if j != blocked]
        states = {(cols | col, seen | bit) for cols, seen in states
                  for col, bit in options if not (cols & col or seen & bit)}
        if not states:
            return True
    return False


@certificate
def validate(solution):
    square = [vector(row, 11, 0, 10) for row in array(solution["square"], 11)]
    columns = vector(solution["columns"], 11, 0, 10)
    require(dominant(square, columns), "A disjoint transversal exists")
    return success("The marked transversal meets every transversal")
