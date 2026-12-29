"""Exact verifiers for number theory construction witnesses."""

from __future__ import annotations
from dataclasses import dataclass
import math
from typing import Any, Iterable, Mapping, Sequence
import sympy as sp
from sympy.ntheory.primetest import _lucas_sequence
from ._construction_common import (
    ValidationResult,
    VerificationError,
    _as_nonstring_list,
    _is_square,
    _mapping_get_first,
    _to_int,
)


UINT64_MAX = (1 << 64) - 1


MR64_BASES = (2, 325, 9375, 28178, 450775, 9780504, 1795265022)


def _miller_rabin_u64(n: int) -> bool:
    """Deterministic Miller-Rabin for 64-bit integers."""
    if n < 2:
        return False
    small_primes = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
    for p in small_primes:
        if n == p:
            return True
        if n % p == 0:
            return False
    d = n - 1
    s = 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in MR64_BASES:
        if a % n == 0:
            continue
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = pow(x, 2, n)
            if x == n - 1:
                break
        else:
            return False
    return True


def verify_pratt_certificate(cert: Mapping[str, Any]) -> bool:
    """Verify a recursive Pratt certificate.

    Base case: {"n": 2}. For odd primes p, the certificate must include
    - 'n': p,
    - 'a': a Pratt witness,
    - 'factorization': a list of prime-power factors of p-1.

    Malformed certificates return False instead of leaking parser exceptions.
    """
    if not isinstance(cert, Mapping):
        return False
    try:
        p = _to_int(cert.get("n"), name="certificate.n")
    except VerificationError:
        return False
    if p == 2:
        return True
    if p < 2 or p % 2 == 0:
        return False
    try:
        a = _to_int(cert.get("a"), name="certificate.a")
    except VerificationError:
        return False
    try:
        factors = _as_nonstring_list(
            cert.get("factorization"), name="certificate.factorization"
        )
    except VerificationError:
        return False
    if not factors:
        return False

    factor_product = 1
    prime_divisors: list[int] = []
    for item in factors:
        if not isinstance(item, Mapping):
            return False
        try:
            q = _to_int(item.get("prime"), name="factorization.prime")
            e = _to_int(item.get("exp"), name="factorization.exp")
        except VerificationError:
            return False
        subcert = item.get("certificate")
        if q < 2 or e <= 0:
            return False
        if subcert is None or not verify_pratt_certificate(subcert):
            return False
        try:
            if _to_int(subcert.get("n"), name="subcertificate.n") != q:
                return False
        except VerificationError:
            return False
        factor_product *= q ** e
        prime_divisors.append(q)

    if factor_product != p - 1:
        return False
    if pow(a, p - 1, p) != 1:
        return False
    for q in set(prime_divisors):
        if math.gcd(pow(a, (p - 1) // q, p) - 1, p) != 1:
            return False
    return True


def _require_exact_prime(
    n: int,
    *,
    certificate: Mapping[str, Any] | None,
    allow_probable_prime: bool,
    label: str,
) -> None:
    """Raise VerificationError unless primality of n is established exactly.

    Exact modes:
    - n <= 2**64-1: deterministic Miller-Rabin
    - certificate is provided: recursive Pratt verification

    Optional practical mode:
    - allow_probable_prime=True permits SymPy's primality test for larger n.
      This is useful operationally, but not proof-producing.
    """
    if certificate is not None:
        if not verify_pratt_certificate(certificate):
            raise VerificationError(f"invalid Pratt certificate for {label}")
        if _to_int(certificate.get("n"), name=f"{label}_certificate.n") != n:
            raise VerificationError(f"Pratt certificate for {label} proves a different integer")
        return
    if n <= UINT64_MAX:
        if not _miller_rabin_u64(n):
            raise VerificationError(f"{label} is not prime")
        return
    if allow_probable_prime:
        if not sp.isprime(n):
            raise VerificationError(f"{label} is not prime")
        return
    raise VerificationError(
        f"exact primality of {label} > 2^64 requires a certificate; either add one or "
        "enable allow_probable_prime=True for a practical (not proof-producing) fallback"
    )


def _extract_compositeness_data(candidate: Any) -> tuple[int, int | None, list[int] | None]:
    """Return ``(n, divisor, factorization_list)`` from any supported composite witness format."""
    if isinstance(candidate, Mapping):
        n = _to_int(candidate.get("n"), name="n")
        divisor = _mapping_get_first(candidate, "divisor", "factor", "proper_divisor")
        divisor_i = None if divisor is None else _to_int(divisor, name="divisor")
        if "factorization" in candidate:
            factors = candidate["factorization"]
        elif "factors" in candidate:
            factors = candidate["factors"]
        else:
            factors = None
        if factors is not None:
            if isinstance(factors, Mapping):
                expanded: list[int] = []
                for p_raw, e_raw in factors.items():
                    p = _to_int(p_raw, name="factorization prime")
                    e = _to_int(e_raw, name="factorization exponent")
                    if e <= 0:
                        raise VerificationError("factorization exponents must be positive")
                    expanded.extend([p] * e)
                factors_list = expanded
            else:
                factors_list = [
                    _to_int(x, name="factor")
                    for x in _as_nonstring_list(
                        factors, name="factorization/factors"
                    )
                ]
        else:
            factors_list = None
        return n, divisor_i, factors_list
    values = _as_nonstring_list(candidate, name="composite witness")
    if len(values) != 2:
        raise VerificationError("composite witness tuple must have the form (n, divisor)")
    return _to_int(values[0], name="n"), _to_int(values[1], name="divisor"), None


def _prove_composite(n: int, divisor: int | None, factors: list[int] | None) -> None:
    if n <= 1:
        raise VerificationError("n must be > 1")
    if divisor is not None:
        if not (1 < divisor < n):
            raise VerificationError("divisor must satisfy 1 < divisor < n")
        if n % divisor != 0:
            raise VerificationError("claimed divisor does not divide n")
        return
    if factors is not None:
        if not factors:
            raise VerificationError("factorization cannot be empty")
        prod = 1
        for f in factors:
            if not (1 < f < n):
                raise VerificationError("every factor must satisfy 1 < f < n")
            prod *= f
        if prod != n:
            raise VerificationError("factorization does not multiply to n")
        return
    if n <= UINT64_MAX and not _miller_rabin_u64(n):
        return
    raise VerificationError(
        "compositeness was not proved exactly; provide a divisor or factorization for full exactness"
    )


def _jacobi(a: int, n: int) -> int:
    """Compute the Jacobi symbol ``(a|n)`` exactly for integer ``a`` and positive odd ``n``."""
    if n <= 0 or n % 2 == 0:
        raise VerificationError("Jacobi symbol requires positive odd denominator")
    a %= n
    result = 1
    while a:
        while a % 2 == 0:
            a //= 2
            if n % 8 in (3, 5):
                result = -result
        a, n = n, a
        if a % 4 == 3 and n % 4 == 3:
            result = -result
        a %= n
    return result if n == 1 else 0


def is_fermat_prp(n: int, base: int) -> bool:
    if n <= 1 or math.gcd(n, base) != 1:
        return False
    return pow(base, n - 1, n) == 1


def is_strong_prp(n: int, base: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    if math.gcd(n, base) != 1:
        return False
    d = n - 1
    s = 0
    while d % 2 == 0:
        d //= 2
        s += 1
    x = pow(base, d, n)
    if x in (1, n - 1):
        return True
    for _ in range(s - 1):
        x = (x * x) % n
        if x == n - 1:
            return True
    return False


@dataclass(frozen=True)
class LucasParams:
    D: int
    P: int
    Q: int


def method_a_star_params(n: int) -> LucasParams | None:
    """Return Selfridge Method A* parameters for the standard BPSW/BFW test.

    Sequence of discriminants: 5, -7, 9, -11, 13, -15, ...
    Special case: when ``D == 5``, use ``(P, Q) = (5, 5)`` instead of ``(1, -1)``.

    Returns ``None`` when Method A* itself detects compositeness before reaching ``Jacobi(D, n) = -1``.
    In particular, odd perfect squares are rejected here rather than raising.
    """
    if n % 2 == 0 or n <= 1:
        raise VerificationError("Method A* expects an odd integer n > 1")
    if _is_square(n):
        return None
    k = 0
    while True:
        abs_d = 2 * k + 5
        D = abs_d if k % 2 == 0 else -abs_d
        j = _jacobi(D, n)
        if j == -1:
            if D == 5:
                return LucasParams(D=5, P=5, Q=5)
            return LucasParams(D=D, P=1, Q=(1 - D) // 4)
        if j == 0:
            g = math.gcd(abs(D), n)
            if g not in (1, n):
                return None
        k += 1
        if k > 10_000:  # pragma: no cover - pathological guard
            raise VerificationError("failed to find Method A* parameters")


def _quadratic_x_power_mod(n: int, P: int, Q: int, exponent: int) -> tuple[int, int]:
    """Return coefficients ``(a, b)`` of ``x**exponent == a*x+b`` modulo
    ``(n, x**2-P*x+Q)``.
    """

    def multiply(left: tuple[int, int], right: tuple[int, int]) -> tuple[int, int]:
        a, b = left
        c, d = right
        return (
            (a * c * P + a * d + b * c) % n,
            (b * d - a * c * Q) % n,
        )

    result = (0, 1)
    base = (1, 0)
    power = exponent
    while power:
        if power & 1:
            result = multiply(result, base)
        base = multiply(base, base)
        power >>= 1
    return result


def is_quadratic_frobenius_prp(n: int, P: int, Q: int, D: int | None = None) -> bool:
    """Check the degree-two Frobenius condition when ``Jacobi(D, n) == -1``.

    In this case the complete factorization, Frobenius, and Jacobi steps are
    equivalent to ``x**n == P-x`` modulo ``(n, x**2-P*x+Q)``, provided
    ``gcd(n, 2*Q*D) == 1``.  Merely combining a Fermat and Lucas probable-prime
    test is weaker and is not sufficient.
    """
    if n <= 1 or n % 2 == 0:
        return False
    discriminant = P * P - 4 * Q
    if D is not None and D != discriminant:
        raise VerificationError("quadratic discriminant does not match P^2 - 4Q")
    D = discriminant
    if math.gcd(n, 2 * Q * D) != 1 or _jacobi(D, n) != -1:
        return False
    return _quadratic_x_power_mod(n, P, Q, n) == ((-1) % n, P % n)


def is_strong_lucas_prp(n: int, P: int, Q: int, D: int | None = None) -> bool:
    if n % 2 == 0 or n <= 1:
        return False
    if D is None:
        D = P * P - 4 * Q
    if math.gcd(n, 2 * Q * D) != 1:
        return False
    eps = _jacobi(D, n)
    delta = n - eps
    s = 0
    d = delta
    while d % 2 == 0:
        d //= 2
        s += 1
    U, V, Qk = _lucas_sequence(n, P, Q, d)
    if U % n == 0 or V % n == 0:
        return True
    for _ in range(1, s):
        V = (V * V - 2 * Qk) % n
        Qk = (Qk * Qk) % n
        if V % n == 0:
            return True
    return False


def is_standard_bpsw_pseudoprime(n: int) -> bool:
    if n <= 1 or n % 2 == 0 or _is_square(n):
        return False
    params = method_a_star_params(n)
    if params is None:
        return False
    return is_strong_prp(n, 2) and is_strong_lucas_prp(n, params.P, params.Q, params.D)


def is_bfw_enhanced_pseudoprime(n: int) -> bool:
    if n <= 1 or n % 2 == 0 or _is_square(n):
        return False
    params = method_a_star_params(n)
    if params is None:
        return False
    if not is_strong_prp(n, 2):
        return False
    if not is_strong_lucas_prp(n, params.P, params.Q, params.D):
        return False
    _, Vn1, _ = _lucas_sequence(n, params.P, params.Q, n + 1)
    if Vn1 % n != (2 * params.Q) % n:
        return False
    return pow(params.Q, (n + 1) // 2, n) == (params.Q * _jacobi(params.Q, n)) % n


def fib_mod(k: int, modulus: int) -> int:
    if k < 0:
        raise VerificationError("Fibonacci index must be nonnegative")
    if modulus <= 0:
        raise VerificationError("modulus must be positive")

    def rec(n: int) -> tuple[int, int]:
        if n == 0:
            return (0, 1)
        a, b = rec(n >> 1)
        c = (a * ((2 * b - a) % modulus)) % modulus
        d = (a * a + b * b) % modulus
        if n & 1:
            return (d, (c + d) % modulus)
        return (c, d)

    return rec(k)[0]


def _expand_euler_lhs(lhs_spec: Any, *, max_terms: int) -> list[int]:
    if isinstance(lhs_spec, Mapping):
        lhs_vals: list[int] = []
        for val_raw, mult_raw in lhs_spec.items():
            val = _to_int(val_raw, name="lhs value")
            mult = _to_int(mult_raw, name="lhs multiplicity")
            if mult <= 0:
                raise VerificationError("lhs multiplicities must be positive")
            if mult > max_terms - len(lhs_vals):
                raise VerificationError(f"lhs multiplicities exceed {max_terms} terms")
            lhs_vals.extend([val] * mult)
        return lhs_vals
    return [
        _to_int(v, name="a_i")
        for v in _as_nonstring_list(
            lhs_spec, name="Euler left-hand side"
        )
    ]


def verify_euler_sum_of_powers(candidate: Any, *, k: int) -> ValidationResult:
    """Verify a witness for the fixed-k Euler/Lander-Parkin-Selfridge special case.

    Accepted formats:
    - sequence/list/tuple of length k: [a1, ..., a_{k-1}, b]
    - ([a1, ..., a_{k-1}], b)
    - {"a": [...], "b": b}
    - {"lhs": [...], "b": b}
    - {"lhs": {... multiplicity dict ...}, "b": b}
    """
    if k < 3:
        raise VerificationError("k must be at least 3")
    if isinstance(candidate, Mapping):
        if "a" in candidate:
            lhs_vals = _expand_euler_lhs(candidate["a"], max_terms=k - 1)
        elif "lhs" in candidate:
            lhs_vals = _expand_euler_lhs(candidate["lhs"], max_terms=k - 1)
        else:
            raise VerificationError("Euler witness dict must contain either 'a' or 'lhs'")
        b = _to_int(candidate.get("b"), name="b")
        values = lhs_vals + [b]
    else:
        values_raw = _as_nonstring_list(candidate, name="Euler witness")
        if (
            len(values_raw) == 2
            and isinstance(values_raw[0], Iterable)
            and not isinstance(values_raw[0], (str, bytes, bytearray))
        ):
            lhs_vals = _expand_euler_lhs(values_raw[0], max_terms=k - 1)
            b = _to_int(values_raw[1], name="b")
            values = lhs_vals + [b]
        else:
            values = [_to_int(v, name="value") for v in values_raw]
    if len(values) != k:
        raise VerificationError(f"expected exactly {k} integers: k-1 values on the left and one on the right")
    if any(v <= 0 for v in values):
        raise VerificationError("all Euler witness integers must be positive")
    *lhs_vals, b = values
    lhs_sum = sum(pow(a, k) for a in lhs_vals)
    rhs = pow(b, k)
    if lhs_sum == rhs:
        return ValidationResult(True, f"Euler sum of powers (k={k})", "valid counterexample witness", {"a": lhs_vals, "b": b})
    return ValidationResult(False, f"Euler sum of powers (k={k})", "the supplied tuple does not satisfy the Diophantine equation")


def verify_bpsw_standard(candidate: Any) -> ValidationResult:
    n, divisor, factors = _extract_compositeness_data(candidate)
    _prove_composite(n, divisor, factors)
    ok = is_standard_bpsw_pseudoprime(n)
    return ValidationResult(
        ok,
        "Baillie-PSW standard",
        "valid counterexample witness" if ok else "n does not pass the frozen standard BPSW test",
        {"n": n},
    )


def verify_weak_selfridge_fibonacci(candidate: Any) -> ValidationResult:
    n, divisor, factors = _extract_compositeness_data(candidate)
    _prove_composite(n, divisor, factors)
    ok = (
        n % 5 in (2, 3)
        and is_fermat_prp(n, 2)
        and fib_mod(n + 1, n) == 0
    )
    return ValidationResult(
        ok,
        "Weak Selfridge/Fibonacci",
        "valid counterexample witness" if ok else "n does not satisfy the base-2 Fermat + Fibonacci conditions",
        {"n": n},
    )


def verify_grantham_challenge(candidate: Any) -> ValidationResult:
    """Verify a counterexample to Grantham's quadratic Frobenius challenge.

    The fixed polynomial is ``x^2 + 5x + 5``, represented as ``x^2-Px+Q``
    with ``(P, Q, D) = (-5, 5, 5)``. The witness is a compositeness proof
    together with ``n``.
    """
    n, divisor, factors = _extract_compositeness_data(candidate)
    _prove_composite(n, divisor, factors)
    P, Q, D = -5, 5, 5
    ok = is_quadratic_frobenius_prp(n, P, Q, D)
    return ValidationResult(
        ok,
        "Grantham challenge",
        "valid counterexample witness" if ok else "n does not pass the quadratic Frobenius conditions",
        {"n": n},
    )


def verify_bfw_enhanced(candidate: Any) -> ValidationResult:
    n, divisor, factors = _extract_compositeness_data(candidate)
    _prove_composite(n, divisor, factors)
    ok = is_bfw_enhanced_pseudoprime(n)
    return ValidationResult(
        ok,
        "Baillie-Fiori-Wagstaff enhanced",
        "valid counterexample witness" if ok else "n does not pass the frozen BFW enhanced test",
        {"n": n},
    )


def verify_wall_sun_sun(
    candidate: Any,
    *,
    allow_probable_prime: bool = False,
) -> ValidationResult:
    if isinstance(candidate, Mapping):
        p = _to_int(candidate.get("p", candidate.get("n")), name="p")
        cert = _mapping_get_first(
            candidate, "certificate", "primality_certificate"
        )
    else:
        p = _to_int(candidate, name="p")
        cert = None
    if p in (2, 5):
        return ValidationResult(False, "Wall-Sun-Sun", "2 and 5 are excluded from the standard Wall-Sun-Sun definition")
    _require_exact_prime(p, certificate=cert, allow_probable_prime=allow_probable_prime, label="p")
    eps = _jacobi(5, p)
    modulus = p * p
    ok = fib_mod(p - eps, modulus) == 0
    return ValidationResult(
        ok,
        "Wall-Sun-Sun",
        "valid counterexample witness" if ok else "p is prime but not Wall-Sun-Sun",
        {"p": p},
    )

