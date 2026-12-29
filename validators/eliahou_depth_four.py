"""Test the strengthened depth-four inequality of Marashdeh, Conjecture 6.2."""

from . import success
from ._witness import certificate, require, word


def invariants(left):
    """Return W0 and A for the semigroup with membership bits below c."""
    c = len(left)
    m = left.find("1", 1)
    require(left[0] == "1" and left[-1] == "0", "Need zero present and c-1 absent")
    require(m > 0 and 3 * m < c <= 4 * m, "Depth must be four")
    positive = int(left[::-1], 2) ^ 1
    # Sums below c+m must use two positive elements strictly below c.
    sums = 0
    for i, bit in enumerate(left):
        if i and bit == "1":
            sums |= positive << i
    require(sums & ((1 << c) - 1) & ~positive == 0, "Not closed under addition")
    primitive = (positive & ~sums).bit_count()
    decomposable = ((sums >> c) & ((1 << m) - 1)).bit_count()
    w0 = primitive * left.count("1") - 4 * decomposable + (4 * m - c)
    return w0, m - decomposable


@certificate
def validate(solution):
    left = word(solution["left"], "01", 1, 16384)
    w0, a = invariants(left)
    require(w0 + a < 0, f"W0 + A = {w0 + a} is nonnegative")
    return success(f"Depth four with W0 = {w0} and A = {a}")
