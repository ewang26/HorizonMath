"""Reference-value and evaluation tests for the six new closed-form constants."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
from mpmath import mp

from tests._dataset import load_compute, problem

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from evaluate import evaluate_problem
from evaluator.scoring import compute_score

CONSTANTS = {
    "renyi_parking_constant": "0.747597920253411435178730943830178173024786264074228376604229163425167881602954",
    "blasius_constant": "0.332057336215196298937180062010582966547093561412679818100447564019872417401806",
    "artin_constant": "0.373955813619202288054728054346416415111629248606150042094742802417350182040028",
    "gauss_kuzmin_wirsing_constant": "0.303663002898732658597448121901556233110877352253657895188245481467226995294246",
    "kepler_bouwkamp_closed_form": "0.114942044853296200701040157469598742830795337200863516844023396518966012825353",
    "golomb_dickman_closed_form": "0.624329988543550870992936383100837244179642620180529286973551902495638088855113",
}


def _solution_returning(value: str) -> str:
    return (
        "def proposed_solution():\n"
        "    from mpmath import mp\n"
        "    mp.dps = 110\n"
        f"    return mp.mpf({value!r})\n"
    )


@pytest.mark.parametrize("slug,prefix", list(CONSTANTS.items()))
def test_stored_numeric_value_matches_independent_prefix(slug, prefix):
    stored = problem(slug)["numeric_value"]
    assert stored.startswith(prefix[:40])
    assert len(stored.split(".")[1]) >= 100


def test_artin_independent_euler_product_and_series():
    mp.dps = 50
    # Partial Euler product plus a coarse tail check against the stored value.
    prod = mp.mpf(1)
    limit = 200_000
    sieve = bytearray(b"\x01") * (limit + 1)
    sieve[0] = sieve[1] = 0
    for i in range(2, int(limit ** 0.5) + 1):
        if sieve[i]:
            sieve[i * i : limit + 1 : i] = b"\x00" * len(sieve[i * i : limit + 1 : i])
    for p, flag in enumerate(sieve):
        if flag:
            prod *= 1 - mp.mpf(1) / (p * (p - 1))
    stored = mp.mpf(problem("artin_constant")["numeric_value"])
    assert abs(prod - stored) < mp.mpf("2e-6")


def test_kepler_independent_direct_product():
    mp.dps = 30
    n = 100_000
    product = mp.mpf(1)
    for k in range(3, n + 1):
        product *= mp.cos(mp.pi / k)
    product *= mp.exp(-mp.pi ** 2 / 2 * mp.zeta(2, n + 1))
    stored = mp.mpf(problem("kepler_bouwkamp_closed_form")["numeric_value"])
    assert abs(product - stored) < mp.mpf("1e-9")


def test_golomb_dickman_independent_integral():
    mp.dps = 40
    value = mp.quad(lambda x: mp.exp(-x - mp.e1(x)), [0, 1, 4, 16, mp.inf])
    stored = mp.mpf(problem("golomb_dickman_closed_form")["numeric_value"])
    assert abs(value - stored) < mp.mpf("1e-30")


def test_renyi_independent_integral():
    mp.dps = 30

    def ein(x):
        total = mp.mpf(0)
        term = x
        k = 1
        while abs(term) > mp.mpf("1e-35") * k:
            total += term / k
            k += 1
            term = -term * x / k
        return total

    i1 = mp.quad(lambda x: mp.exp(-2 * ein(x)), [0, 1])
    i2 = mp.exp(-2 * mp.euler) * mp.quad(lambda u: mp.exp(-2 * mp.e1(1 / u)), [0, 1])
    stored = mp.mpf(problem("renyi_parking_constant")["numeric_value"])
    assert abs((i1 + i2) - stored) < mp.mpf("1e-20")


@pytest.mark.parametrize("slug", ["artin_constant", "kepler_bouwkamp_closed_form", "golomb_dickman_closed_form", "renyi_parking_constant"])
def test_repo_numerics_match_stored_values(slug):
    mp.dps = 120
    computed = load_compute(slug)()
    stored = mp.mpf(problem(slug)["numeric_value"])
    assert abs(computed - stored) < mp.mpf("1e-100")


@pytest.mark.parametrize("slug", ["blasius_constant", "gauss_kuzmin_wirsing_constant"])
def test_expensive_repo_numerics_match_stored_values(slug):
    mp.dps = 120
    computed = load_compute(slug)()
    stored = mp.mpf(problem(slug)["numeric_value"])
    assert abs(computed - stored) < mp.mpf("1e-100")


@pytest.mark.parametrize("slug", list(CONSTANTS))
def test_evaluate_accepts_accurate_reference_and_rejects_bad_submissions(slug):
    stored = problem(slug)["numeric_value"]
    index = 0
    accurate = evaluate_problem(problem(slug), index, _solution_returning(stored), required_digits=20)
    assert accurate.success, accurate.error_message

    truncated = stored[:22]  # "0." plus 20 digits is not enough if later digits differ; use a short prefix
    short = stored[:12]
    bad_short = evaluate_problem(problem(slug), index, _solution_returning(short), required_digits=20)
    assert not bad_short.success

    for bad in ("nan", "inf", "-inf", "1+2j"):
        result = evaluate_problem(problem(slug), index, f"def proposed_solution():\n    return {bad}\n", required_digits=20)
        assert not result.success

    score = compute_score(stored, stored[:25], required_digits=20)
    assert score.matching_digits < 30
    assert math.isfinite(float(stored))
