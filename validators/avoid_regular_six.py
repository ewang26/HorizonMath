"""Check all induced subgraphs on exactly six vertices for regularity."""

from itertools import combinations

from . import success
from ._witness import certificate, graph, integer


@certificate
def validate(solution):
    n = integer(solution["n"], 1, 32)
    adj = graph(n, solution["edges"])
    masks = [sum(1 << j for j in neighbors) for neighbors in adj]
    for a, b, c, d, e, f in combinations(range(n), 6):
        vertices = (1 << a) | (1 << b) | (1 << c) | (1 << d) | (1 << e) | (1 << f)
        if ((masks[a] & vertices).bit_count() == (masks[b] & vertices).bit_count()
                == (masks[c] & vertices).bit_count() == (masks[d] & vertices).bit_count()
                == (masks[e] & vertices).bit_count() == (masks[f] & vertices).bit_count()):
            raise ValueError(f"Regular induced subgraph on {(a, b, c, d, e, f)}")
    return success("No regular induced subgraph of order six", vertices=n)
