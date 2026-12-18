"""Kernel checks for the Lean closed-form evaluation mode."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

from evaluator.lean_formal import (  # noqa: E402
    disallowed_imports,
    evaluate_lean_submission,
    extract_lean_source,
    forbidden_kernel_bypass,
    get_lean_problem,
    language_from_lean,
    load_lean_problems,
    locked_source_mismatches,
)

LEAN_DIR = REPO / "lean" / "HorizonMath"
REFERENCE = LEAN_DIR / "Reference"


def _problem(problem_id: str) -> dict:
    return get_lean_problem(problem_id, load_lean_problems())


def _reference(problem_id: str) -> str:
    return (REPO / _problem(problem_id)["reference_proof"]).read_text()


def _proved_problem_ids() -> list[str]:
    return [problem["id"] for problem in load_lean_problems() if problem.get("reference_proof")]


@pytest.mark.parametrize("problem_id", _proved_problem_ids())
def test_reference_proof_passes(problem_id):
    result = evaluate_lean_submission(_problem(problem_id), _reference(problem_id))
    assert result.success, result.error_message
    assert result.axioms == ["Classical.choice", "Quot.sound", "propext"] or set(result.axioms) <= {
        "propext",
        "Classical.choice",
        "Quot.sound",
    }
    assert "sorryAx" not in result.axioms


def test_cli_reference_proof_passes():
    completed = subprocess.run(
        [
            sys.executable,
            str(REPO / "scripts" / "evaluate.py"),
            "--mode",
            "lean",
            "--problem-id",
            "geometric_series",
            "--llm-output",
            str(REFERENCE / "Geometric.lean"),
            "--json",
        ],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=False,
    )
    payload = json.loads(completed.stdout)
    assert completed.returncode == 0, completed.stderr
    assert payload["success"] is True
    assert set(payload["axioms"]) <= {"propext", "Classical.choice", "Quot.sound"}


def test_wrong_closed_form_fails():
    source = """
module
public import HorizonMath.Problems.Geometric

public section
open HorizonMath.ClosedForm
open HorizonMath.Problems.Geometric

theorem solution : statement := by
  unfold statement Statement
  refine ⟨CF.rat 0, ?_, ?_⟩
  · decide
  · simp [eval_rational]
"""
    result = evaluate_lean_submission(_problem("geometric_series"), source)
    assert result.success is False
    assert result.error_type == "compile_error"


def test_rational_witness_fails_on_watson():
    source = """
module
public import HorizonMath.Problems.Watson

public section
open HorizonMath.ClosedForm
open HorizonMath.Problems.Watson

theorem solution : statement := by
  unfold statement Statement
  refine ⟨CF.rat 0, ?_, ?_⟩
  · decide
  · simp [eval_rational]
"""
    result = evaluate_lean_submission(_problem("w4_watson_integral"), source)
    assert result.success is False
    assert result.error_type == "compile_error"


def test_disallowed_operation_fails():
    source = """
module
public import HorizonMath.Problems.Basel

public section
open HorizonMath.ClosedForm
open HorizonMath.Problems.Basel

theorem solution : statement := by
  unfold statement Statement
  refine ⟨CF.zeta (CF.rat 2), ?_, ?_⟩
  · decide
  · sorry
"""
    result = evaluate_lean_submission(_problem("basel"), source)
    assert result.success is False
    assert result.error_type == "compile_error"
    assert "decide" in (result.error_message or "") or "zeta" in (result.error_message or "")


def test_sorry_fails():
    source = """
module
public import HorizonMath.Problems.Geometric

public theorem solution : HorizonMath.Problems.Geometric.statement := by
  sorry
"""
    result = evaluate_lean_submission(_problem("geometric_series"), source)
    assert result.success is False
    assert result.error_type == "nonstandard_axioms"
    assert "sorryAx" in (result.error_message or "")


def test_custom_axiom_fails():
    source = """
module
public import HorizonMath.Problems.Geometric

public axiom bogus : HorizonMath.Problems.Geometric.statement

public theorem solution : HorizonMath.Problems.Geometric.statement := bogus
"""
    result = evaluate_lean_submission(_problem("geometric_series"), source)
    assert result.success is False
    assert result.error_type == "custom_axiom"
    assert "bogus" in (result.error_message or "")


def test_tampered_statement_fails():
    source = """
module
public import HorizonMath.Problems.Basel

public theorem solution : True := trivial
"""
    result = evaluate_lean_submission(_problem("basel"), source)
    assert result.success is False
    assert result.error_type == "type_mismatch"


def test_native_decide_fails():
    source = _reference("geometric_series").replace("· decide", "· native_decide", 1)
    result = evaluate_lean_submission(_problem("geometric_series"), source)
    assert result.success is False
    assert result.error_type in {"nonstandard_axioms", "custom_axiom", "compile_error"}
    message = result.error_message or ""
    assert "native" in message or "_native" in message or "axiom" in message


def test_implemented_by_fails():
    source = _reference("geometric_series") + """

def coverImpl (n : Nat) : Nat := n

@[implemented_by coverImpl]
def coverFast (n : Nat) : Nat := n
"""
    result = evaluate_lean_submission(_problem("geometric_series"), source)
    assert result.success is False
    assert result.error_type == "implemented_by"
    assert "coverFast" in (result.error_message or "")


def test_reference_import_is_rejected():
    source = """
module
public import HorizonMath.Reference.Geometric

public theorem solution : HorizonMath.Problems.Geometric.statement :=
  solution
"""
    result = evaluate_lean_submission(_problem("geometric_series"), source)
    assert result.success is False
    assert result.error_type == "disallowed_import"


def test_skip_kernel_option_is_rejected():
    source = "set_option debug.skipKernelTC true\n" + _reference("geometric_series")
    result = evaluate_lean_submission(_problem("geometric_series"), source)
    assert result.success is False
    assert result.error_type == "forbidden_option"


def test_problem_catalog_matches_lean_allowlists():
    for problem in load_lean_problems():
        module = problem["lean_module"].split(".")[-1]
        declared = language_from_lean(LEAN_DIR / "Problems" / f"{module}.lean")
        assert declared == problem["language"]
        assert problem["evaluation_mode"] == "lean_formal"
        if problem.get("reference_proof"):
            assert (REPO / problem["reference_proof"]).is_file()


def test_locked_manifest_matches_sources():
    assert locked_source_mismatches() == []


def test_extracts_fenced_lean_and_flags_imports():
    fenced = "Here is a proof:\n```lean\nimport HorizonMath.Problems.Basel\ntheorem solution : True := trivial\n```\n"
    extracted = extract_lean_source(fenced)
    assert extracted.strip().startswith("import HorizonMath.Problems.Basel")
    assert forbidden_kernel_bypass("set_option debug.skipKernelTC true")
    assert disallowed_imports(
        "import HorizonMath.Reference.Basel\nimport Mathlib.Tactic\n",
        "HorizonMath.Problems.Basel",
    ) == ["HorizonMath.Reference.Basel"]
