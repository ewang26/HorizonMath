import pytest
import validators.pte_ideal_size_11 as M

# n = 12 ideal symmetric solution (Kuosa, Meyrignac, Chen Shuwen 1999), as given on Wikipedia
A12 = [s * x for x in (22, 61, 86, 127, 140, 151) for s in (1, -1)]
B12 = [s * x for x in (35, 47, 94, 121, 146, 148) for s in (1, -1)]
# n = 6 ideal solution from Wikipedia
A6, B6 = [0, 5, 6, 16, 17, 22], [1, 2, 10, 12, 20, 21]
# n = 10 ideal symmetric solution (Letac 1942)
A10 = [s * x for x in (12, 11881, 20231, 20885, 23738) for s in (1, -1)]
B10 = [s * x for x in (436, 11857, 20449, 20667, 23750) for s in (1, -1)]


def test_known_ideal_solutions_pass_core_check():
    assert M.check_pte(A6, B6, 5)[0]
    assert M.check_pte(A10, B10, 9)[0]
    assert M.check_pte(A12, B12, 11)[0]


def test_known_ideal_solutions_are_not_better_than_ideal():
    # sanity: degree n is impossible, so must fail at k = n
    assert not M.check_pte(A12, B12, 12)[0]


def test_validate_accepts_when_size_patched(monkeypatch):
    monkeypatch.setattr(M, "SIZE", 12)
    r = M.validate({"A": A12, "B": B12})
    assert r.valid, r.message


def test_size11_truncations_rejected():
    # dropping one element from each side of the n=12 solution must fail for size 11
    r = M.validate({"A": A12[:11], "B": B12[:11]})
    assert not r.valid and "Power sums differ" in r.message


def test_translation_invariance_not_enough():
    # a translated n=10 solution padded with an equal element stays degree-9 only -> must be rejected
    A = [a + 7 for a in A10] + [5]
    B = [b + 7 for b in B10] + [5]
    r = M.validate({"A": A, "B": B})
    assert not r.valid and "k=10" in r.message


def test_trivial_and_malformed_rejected():
    same = list(range(11))
    assert not M.validate({"A": same, "B": same[::-1]}).valid
    for bad in ({"A": [1] * 10, "B": [2] * 11}, {"A": [True] * 11, "B": [0] * 11}, {"A": [1.0] * 11, "B": [1] * 11},
                {"A": [1] * 11}, [1, 2], {"A": [10 ** 3000] + [0] * 10, "B": [0] * 11}):
        assert not M.validate(bad).valid


# ---- adversarial inputs (review, Dec 2026) ----
def test_rejects_int_above_python_str_limit_cleanly():
    # > 4300 digits: str() would raise in Python >= 3.11; must be a clean size rejection
    r = M.validate({"A": [10 ** 5000] + [0] * 10, "B": [0] * 11})
    assert not r.valid and "more than 2000 digits" in r.message


def test_digit_cap_boundary():
    edge = 10 ** 2000 - 1  # exactly 2000 digits: allowed through to the PTE check
    r = M.validate({"A": [edge] + [0] * 10, "B": [0] * 10 + [edge]})
    assert not r.valid and "trivial" in r.message
    r = M.validate({"A": [10 ** 2000] + [0] * 10, "B": [0] * 11})
    assert not r.valid and "more than 2000 digits" in r.message


@pytest.mark.parametrize("bad", [
    {"A": [0.0] * 11, "B": [1.0] * 11},
    {"A": [True] * 11, "B": [False] * 11},
    {"A": tuple(range(11)), "B": tuple(range(1, 12))},
    {"A": list(range(11)), "B": [str(i) for i in range(11)]},
    {"A": list(range(11))},
    [list(range(11)), list(range(1, 12))],
    None,
])
def test_rejects_malformed(bad):
    assert not M.validate(bad).valid


def test_rejects_permuted_equal_multisets_with_duplicates():
    A = [1, 1, 2, 3, 5, 8, 8, 8, 0, -4, 7]
    assert not M.validate({"A": A, "B": list(reversed(A))}).valid


def test_rejects_known_ideal_size_12_and_truncations():
    A12 = [22, -22, 61, -61, 86, -86, 127, -127, 140, -140, 151, -151]
    B12 = [35, -35, 47, -47, 94, -94, 121, -121, 146, -146, 148, -148]
    assert not M.validate({"A": A12, "B": B12}).valid  # wrong size
    assert not M.validate({"A": A12[:11], "B": B12[:11]}).valid  # dropping one element breaks it


def test_shared_element_does_not_help():
    # size-10 ideal (Letac) padded with a common element 0 is a size-11 degree-9 solution only
    A = [12, -12, 11881, -11881, 20231, -20231, 20885, -20885, 23738, -23738]
    B = [436, -436, 11857, -11857, 20449, -20449, 20667, -20667, 23750, -23750]
    r = M.validate({"A": A + [0], "B": B + [0]})
    assert not r.valid and "k=10" in r.message
