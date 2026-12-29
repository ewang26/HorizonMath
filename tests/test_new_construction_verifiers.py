"""Correctness and robustness tests for the 12 new construction verifiers."""

from __future__ import annotations

import math
from itertools import combinations

import numpy as np
import pytest

import validators.bfw_enhanced as bfw
import validators.bpsw_pseudoprime as bpsw
import validators.cocyclic_hadamard_188 as cocyclic
import validators.conway_99_graph as conway
import validators.costas_array_order_32 as costas
import validators.euler_sum_of_powers_k6 as euler
import validators.grantham_challenge as grantham
import validators.pte_ideal_size_11 as pte
import validators.selfridge_fibonacci as selfridge
import validators.steiner_3_5_41 as steiner_41
import validators.steiner_3_6_46 as steiner_46
import validators.wall_sun_sun as wall
from validators._construction_combinatorics import (
    _parse_sign_matrix_or_pair_dict,
    verify_steiner_3_design,
)
from validators._construction_common import VerificationError
from validators._construction_number_theory import (
    fib_mod,
    is_bfw_enhanced_pseudoprime,
    is_quadratic_frobenius_prp,
    is_standard_bpsw_pseudoprime,
    verify_euler_sum_of_powers,
)

ADVERSARIAL = [
    None,
    True,
    False,
    0,
    1.5,
    float("nan"),
    float("inf"),
    float("-inf"),
    "witness",
    {},
    [],
    {"n": True},
    {"n": 1.0},
]


def welch(p, g):
    return [pow(g, i + 1, p) - 1 for i in range(p - 1)]


def paley9_edges():
    els = [(a, b) for a in range(3) for b in range(3)]
    mul = lambda x, y: ((x[0] * y[0] - x[1] * y[1]) % 3, (x[0] * y[1] + x[1] * y[0]) % 3)
    squares = {mul(x, x) for x in els if x != (0, 0)}
    edges = []
    for i, j in combinations(range(9), 2):
        delta = ((els[i][0] - els[j][0]) % 3, (els[i][1] - els[j][1]) % 3)
        if delta in squares:
            edges.append([i, j])
    return edges


def s348_blocks():
    blocks = []
    for comb in combinations(range(8), 4):
        acc = 0
        for value in comb:
            acc ^= value
        if acc == 0:
            blocks.append(list(comb))
    return blocks


@pytest.mark.parametrize(
    "validator",
    [
        euler.validate,
        bpsw.validate,
        selfridge.validate,
        grantham.validate,
        bfw.validate,
        wall.validate,
        cocyclic.validate,
        steiner_41.validate,
        steiner_46.validate,
        costas.validate,
        pte.validate,
        conway.validate,
    ],
)
@pytest.mark.parametrize("bad", ADVERSARIAL)
def test_new_validators_reject_adversarial_inputs(validator, bad):
    result = validator(bad)
    assert result.valid is False


def test_euler_known_smaller_cases_and_k6_rejects():
    assert verify_euler_sum_of_powers([95800, 217519, 414560, 422481], k=4).valid
    assert verify_euler_sum_of_powers([27, 84, 110, 133, 144], k=5).valid
    assert not euler.validate({"a": [1, 2, 3, 4, 5], "b": 6}).valid
    assert not euler.validate({"a": [0, 1, 2, 3, 4], "b": 5}).valid
    assert not euler.validate({"a": [1.0, 2, 3, 4, 5], "b": 6}).valid
    assert not euler.validate({"a": [True, 2, 3, 4, 5], "b": 6}).valid
    huge = euler.validate({"a": [10 ** 20000] * 5, "b": 10 ** 20000})
    assert not huge.valid


def test_euler_checks_cumulative_multiplicity_before_expansion():
    for witness in ({"a": {"1": 4, "2": 2}, "b": 3}, [{"1": 10**100}, 3]):
        result = euler.validate(witness)
        assert not result.valid and "exceed 5 terms" in result.message
    valid = {"lhs": {27: 1, 84: 1, 110: 1, 133: 1}, "b": 144}
    assert verify_euler_sum_of_powers(valid, k=5).valid


def test_bpsw_rejects_primes_and_known_composites():
    assert is_standard_bpsw_pseudoprime(101)
    assert not bpsw.validate({"n": 101}).valid
    assert not bpsw.validate({"n": 341, "divisor": 11}).valid
    assert not bpsw.validate({"n": 2047, "divisor": 23}).valid
    assert not bpsw.validate({"n": 9, "divisor": 3}).valid
    assert not bpsw.validate([341, 11.0]).valid


def test_selfridge_rejects_known_composites_and_primes():
    assert not selfridge.validate({"n": 7}).valid
    assert not selfridge.validate({"n": 341, "divisor": 11}).valid
    assert fib_mod(8, 7) == 0  # F_{p+1} for p=7, and 7 ≡ 2 mod 5


def test_grantham_rejects_composites_and_non_qualifying_primes():
    assert not is_quadratic_frobenius_prp(101, -5, 5, 5)
    assert not grantham.validate({"n": 9, "divisor": 3}).valid
    # 7 is prime and (5/7) = -1, so the test itself may pass, but compositeness fails.
    assert not grantham.validate({"n": 7}).valid


def test_bfw_rejects_known_composites():
    assert is_bfw_enhanced_pseudoprime(101)
    assert not bfw.validate({"n": 341, "divisor": 11}).valid
    assert not bfw.validate({"n": 101}).valid


def test_wall_sun_sun_rejects_small_primes_and_excluded_values():
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31):
        assert not wall.validate(p).valid
    assert not wall.validate({"p": 15, "divisor": 3}).valid
    assert not wall.validate(9).valid


def test_costas_known_small_arrays_and_target_order_gate():
    ok, msg = costas.check_costas(welch(31, 3))
    assert ok, msg
    assert not costas.validate({"permutation": welch(31, 3)}).valid
    assert not costas.validate({"permutation": list(range(32))}).valid
    assert not costas.validate({"permutation": [True] + list(range(1, 32))}).valid
    assert not costas.validate({"permutation": [float(i) for i in range(32)]}).valid
    assert not costas.validate(list(range(1, 33))).valid
    r = costas.validate(list(range(33)))
    assert not r.valid and "Repeated displacement" in r.message


def test_pte_known_ideal_solutions_and_size_gate():
    a6, b6 = [0, 5, 6, 16, 17, 22], [1, 2, 10, 12, 20, 21]
    assert pte.check_pte(a6, b6, 5)[0]
    a12 = [s * x for x in (22, 61, 86, 127, 140, 151) for s in (1, -1)]
    b12 = [s * x for x in (35, 47, 94, 121, 146, 148) for s in (1, -1)]
    assert pte.check_pte(a12, b12, 11)[0]
    assert not pte.validate({"A": a12, "B": b12}).valid
    same = list(range(11))
    assert not pte.validate({"A": same, "B": same[::-1]}).valid
    assert not pte.validate({"A": [True] * 11, "B": [0] * 11}).valid
    assert not pte.validate({"A": [1.0] * 11, "B": [1] * 11}).valid
    oversized = pte.validate({"A": [10 ** 5000] + [0] * 10, "B": [0] * 11})
    assert not oversized.valid and "more than 2000 digits" in oversized.message


def test_conway_core_accepts_paley9_and_rejects_malformed_99():
    matrix = np.zeros((9, 9), dtype=np.int64)
    for u, v in paley9_edges():
        matrix[u, v] = matrix[v, u] = 1
    ok, msg = conway.check_srg(matrix, 4, 1, 2)
    assert ok, msg
    assert not conway.validate({"edges": paley9_edges()}).valid
    zeros = [[0] * 99 for _ in range(99)]
    assert not conway.validate({"adjacency_matrix": zeros}).valid
    bad = [[0] * 99 for _ in range(99)]
    bad[0][1] = bad[1][0] = True
    assert not conway.validate({"adjacency_matrix": bad}).valid
    assert not conway.validate({"edges": [[0, 0]]}).valid
    assert not conway.validate({"edges": [[0, 1], [1, 0]]}).valid


def test_steiner_core_accepts_s348_and_target_validators_reject_wrong_size():
    result = verify_steiner_3_design({"points": list(range(8)), "blocks": s348_blocks()}, block_size=4, v=8)
    assert result.valid, result.reason
    dummy_41 = {"points": list(range(41)), "blocks": [list(range(5))] * 1066}
    dummy_46 = {"points": list(range(46)), "blocks": [list(range(6))] * 759}
    assert not steiner_41.validate(dummy_41).valid
    assert not steiner_46.validate(dummy_46).valid
    assert not steiner_41.validate({"blocks": [[0, 1, 2, 3, 3]]}).valid
    assert math.comb(41, 3) // math.comb(5, 3) == 1066
    assert math.comb(46, 3) // math.comb(6, 3) == 759


def test_cocyclic_rejects_missing_group_and_wrong_order():
    hadamard4 = [
        [1, 1, 1, 1],
        [1, -1, 1, -1],
        [1, 1, -1, -1],
        [1, -1, -1, 1],
    ]
    assert not cocyclic.validate(hadamard4).valid
    cyclic4 = [[(i + j) % 4 for j in range(4)] for i in range(4)]
    assert not cocyclic.validate({"group_table": cyclic4, "cocycle": hadamard4}).valid
    assert not cocyclic.validate({"group_table": cyclic4}).valid


def test_cocyclic_resolves_overlapping_labels_for_the_whole_matrix():
    labels = [2, 3, 1]
    matrix = [[1, 1, -1], [-1, 1, 1], [-1, -1, 1]]
    for keys in (list(range(3)), labels):
        pairs = {(keys[i], keys[j]): matrix[i][j] for i in range(3) for j in range(3)}
        for data in (pairs, {"entries": list(pairs.items())}):
            assert _parse_sign_matrix_or_pair_dict(
                data, n=3, name="psi", labels=labels
            ) == matrix
        entries = [(i, j, sign) for (i, j), sign in pairs.items()]
        with pytest.raises(VerificationError, match="duplicate entry"):
            _parse_sign_matrix_or_pair_dict(
                {"entries": entries + [entries[0]]}, n=3, name="psi", labels=labels
            )


def test_cocyclic_outer_labels_with_wrapped_table_and_indexed_cocycle():
    n = 188
    witness = {
        "labels": list(range(1, n + 1)),
        "group_table": {"op": [[(i + j) % n + 1 for j in range(n)] for i in range(n)]},
        "cocycle": {(i, j): 1 for i in range(n) for j in range(n)},
    }
    # The trivial cocycle reaches the Gram check and fails orthogonality.
    result = cocyclic.validate(witness)
    assert not result.valid and "dot product" in result.message
    witness["group_table"]["elements"] = list(range(n))
    result = cocyclic.validate(witness)
    assert not result.valid and "conflicting element labels" in result.message
