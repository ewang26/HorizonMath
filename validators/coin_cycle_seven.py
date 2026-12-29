"""Independent waiting-time races with rational coin biases. No simulation."""

from . import success
from ._witness import array, certificate, integer, require, word


def _profile(s):
    return tuple((j, s[:j].count("1")) for j in range(1, len(s)+1) if s[:j] == s[-j:])


def _polynomial(profile, a, b):
    # Riis §2. The first-hit generating function is z^n / Q(z).
    # Return integer coefficients of D Q, where D = b^n P(word).
    n, ones = profile[-1]
    d = a**ones * (b-a)**(n-ones)
    q = [0]*n + [d]
    for j, k in profile:
        h = b**j * a**(ones-k) * (b-a)**(n-ones-j+k)
        q[n-j] += h
        q[n-j+1] -= h
    return q, d


# For the admitted biases and lengths, the polynomial 1-norms are below
# H = 10**75, since 1 + 72 * 100**36 < H. This bounds both the entries
# of the system and its inverse infinity norm (see the residual argument
# below). With m <= 72, partial pivoting at resolution e = 10**(-360)
# keeps each elimination multiplier at most 1 in magnitude, so entries
# stay below 2**(m+1) * H. Each division rounds by less than e.
#
# For the computed vector y with X = ||y||_inf, back substitution has
# residual at most e * 2**(m+1) * H. Undoing each elimination doubles
# that bound at most and adds at most e * (m*X+1) for rounding. Including
# initialization, the original residual is therefore bounded by
#   e * (2**(2*m+1) * H + 2**(m+1) * (m*X+1)) < 10**(-237) * (1+X).
# A zero pivot would give a unit null vector for a partially eliminated
# system, hence a residual below 1/H in the original homogeneous system,
# contradicting the inverse bound. Since the true solution has norm <= 1,
# X <= 1 + 10**(-162)*(1+X), so X < 2. This leaves ample margin for wins
# above 10**(-100). Acceptance always uses the exact residual itself.
_SCALE = 10**360


def _estimate(rows):
    """Fixed-point elimination with partial pivoting. The output is untrusted."""
    m = len(rows)
    matrix = [[x * _SCALE // d for x in row] for row, d in rows]
    for i in range(m):
        t = max(range(i, m), key=lambda j: abs(matrix[j][i]))
        matrix[t], matrix[i] = matrix[i], matrix[t]
        pivot = matrix[i]
        require(pivot[i], "Could not certify comparison")
        for row in matrix[i+1:]:
            if row[i]:
                for j in range(i+1, m+1):
                    if pivot[j]:
                        row[j] -= row[i]*pivot[j] // pivot[i]
    x = [0]*m
    for i in reversed(range(m)):
        row = matrix[i]
        x[i] = (row[m]*_SCALE - sum(row[j]*x[j] for j in range(i+1, m))) // row[i]
    return x


def _wins(left, right):
    """Certify G(0)>0 for G(k) = E sign(T_right - T_left + k).

    Write L for the lag operator. Q_left(L) acting on G replaces T_left
    by n, giving 1 at k>0 and 1-P(T_right=n) at 0. Q_right(L^-1)
    similarly gives -1 at k<0. These equations close on -n,...,n-1.

    If each equation has residual <= r, extend the approximation outwards
    with zero residual. The extension is bounded because 1/Q is a causal
    probability kernel (the law of T-n), so a bounded forcing and finite
    initial data give bounded solutions. Applying BOTH operators to the
    error gives sup norm <= r max(||Q_left||_1, ||Q_right||_1): at k>=0
    use right shifts of the first residual, at k<0 use left shifts of the
    second. Both inverse convolutions have norm one. Thus this also bounds
    the original error. The check below is entirely in integer arithmetic.
    """
    u, du = left
    v, dv = right
    n = len(u)-1
    rows = []
    for k in range(-n, n):
        q, d, step = (u, du, -1) if k >= 0 else (v, dv, 1)
        row = [0]*(2*n) + [-step*d]
        for i, c in enumerate(q):
            row[k+n+step*i] = c
        if k == 0:
            row = [x*v[0] for x in row]
            row[-1] -= d*dv
            d *= v[0]
        rows.append((row, d))
    x = _estimate(rows)
    norm = max((sum(map(abs, q))+d-1)//d for q, d in (left, right))
    for row, d in rows:
        residual = sum(a*b for a, b in zip(row, x)) - row[-1]*_SCALE
        if d*x[n] <= norm*abs(residual):
            return False
    return True


@certificate
def validate(solution):
    b = integer(solution["denominator"], 2, 10**50)
    a = integer(solution["numerator"], 1, b-1)
    require(b <= 100*a <= 99*b, "Bias must be in [0.01, 0.99]")
    words = [word(s, "01", 1, 36) for s in array(solution["words"], 7)]
    require(len(set(map(len, words))) == 1, "Words must have equal length")
    profiles = list(map(_profile, words))
    require(len(set(profiles)) == 7, "Seven distinct profiles required")
    laws = [_polynomial(p, a, b) for p in profiles]
    for i in range(7):
        require(_wins(laws[i], laws[(i+1) % 7]), f"Strict win at index {i} not certified")
    return success("Seven strict wins", length=len(words[0]))
