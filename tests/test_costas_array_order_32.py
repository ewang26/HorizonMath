import random
import pytest
import validators.costas_array_order_32 as M


def welch(p, g):
    """Welch Costas permutation of order p-1 (exponential, 0-based)."""
    return [pow(g, i + 1, p) - 1 for i in range(p - 1)]


def lempel_golomb_q32():
    """Lempel (alpha = beta) Costas array over GF(32): order q-2 = 30."""
    # GF(32) = GF(2)[x]/(x^5 + x^2 + 1); x is primitive
    exp = [1]
    for _ in range(30):
        v = exp[-1] << 1
        if v & 32:
            v ^= 0b100101
        exp.append(v)
    log = {v: i for i, v in enumerate(exp[:31])}
    # dot at (i, j) iff a^i + a^j = 1, i, j in 1..30
    perm = [None] * 30
    for i in range(1, 31):
        j = log[exp[i] ^ 1]
        perm[i - 1] = j - 1
    return perm


def test_welch_order_30_is_costas():
    perm = welch(31, 3)  # 3 is a primitive root mod 31
    ok, msg = M.check_costas(perm)
    assert ok, msg


def test_lempel_order_30_is_costas():
    ok, msg = M.check_costas(lempel_golomb_q32())
    assert ok, msg


def test_validate_rejects_wrong_order_even_if_costas():
    r = M.validate({"permutation": welch(31, 3)})
    assert not r.valid and "Order must be" in r.message


def test_validate_accepts_when_target_patched(monkeypatch):
    # exercise the full accept path on a genuine Costas array (order 30)
    monkeypatch.setattr(M, "TARGET_ORDERS", (30,))
    r = M.validate({"permutation": welch(31, 3)})
    assert r.valid, r.message


def test_identity_32_rejected():
    r = M.validate({"permutation": list(range(32))})
    assert not r.valid and "Repeated displacement" in r.message


def test_random_32_rejected():
    rng = random.Random(0)
    for _ in range(50):
        p = list(range(32)); rng.shuffle(p)
        assert not M.validate(p).valid


def test_welch_extended_32_rejected():
    # Welch order 30 plus two corner dots is generally NOT Costas -- must be rejected
    w = welch(31, 3)
    perm = [0] + [x + 1 for x in w] + [31]
    ok, _ = M.check_costas(perm)
    r = M.validate({"permutation": perm})
    assert r.valid == ok
    assert not r.valid


@pytest.mark.parametrize("bad", [
    {"permutation": [0] * 32},
    {"permutation": list(range(1, 33))},
    {"permutation": [True] + list(range(1, 32))},
    {"permutation": [float(i) for i in range(32)]},
    {"perm": list(range(32))},
    "not a solution",
])
def test_malformed_rejected(bad):
    assert not M.validate(bad).valid


# ---- adversarial inputs (review, Dec 2026) ----
import numpy as np


@pytest.mark.parametrize("bad", [
    list(range(1, 33)),                 # 1-based
    [float(i) for i in range(32)],
    [np.int64(i) for i in range(32)],
    [10 ** 5000] * 32,
    [0] * 32,
    list(range(-1, 31)),
    {"permutation": tuple(range(32))},
    {"permutation": [[i] for i in range(32)]},
    {"perm": list(range(32))},
    "0,1,2",
    None,
])
def test_rejects_malformed(bad):
    assert not M.validate(bad).valid


def test_order_33_path_checks_costas_property():
    # a permutation of 0..32 reaches the Costas check (rejected for the property, not the order)
    r = M.validate(list(range(33)))
    assert not r.valid and "Repeated displacement" in r.message


def test_welch_31_with_corner_is_order_31_not_accepted():
    # order-31 input (Welch order 30 shifted, plus a corner dot) must be rejected on order alone
    perm = [0] + [x + 1 for x in welch(31, 3)]
    assert not M.validate(perm).valid
