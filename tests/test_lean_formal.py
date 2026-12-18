"""Kernel checks for the Lean closed-form evaluation mode."""

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

from evaluator.lean_formal import (  # noqa: E402
    disallowed_imports,
    evaluate_lean_submission,
    extract_compile_errors,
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

public section
open HorizonMath.ClosedForm

@[expose] def witness : Expr := CF.rat 0

public theorem solution : True := trivial
"""
    result = evaluate_lean_submission(_problem("basel"), source)
    assert result.success is False
    assert result.error_type == "type_mismatch"


def test_native_decide_fails():
    source = _reference("geometric_series").replace("    decide", "    native_decide", 1)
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


_ANSWER_LEAKS = (
    "closed form",
    "closed-form",
    "π² / 6",
    "π^2 / 6",
    "π²/6",
    "√π",
    "π / 4",
    "π/4",
    "log 3",
    "Γ(1/4)",
    "27/125",
    "ζ(4, 1/3)",
    "₄F₃",
    "4F3",
    "Catalan's",
    "ζ(3)³",
    "ζ(9)",
    "Borwein",
)

_BLOCK_COMMENT = re.compile(r"/-.*?-/", re.DOTALL)
_LINE_COMMENT = re.compile(r"--.*?$", re.MULTILINE)


def _comment_text(source: str) -> str:
    return "\n".join(_BLOCK_COMMENT.findall(source) + _LINE_COMMENT.findall(source))


def test_problem_sources_do_not_leak_answers():
    leaks: list[str] = []
    for directory in (LEAN_DIR / "Problems", LEAN_DIR / "Analysis"):
        for path in sorted(directory.glob("*.lean")):
            comments = _comment_text(path.read_text())
            for phrase in _ANSWER_LEAKS:
                if phrase in comments:
                    leaks.append(f"{path.relative_to(REPO)}: {phrase}")
    catalog = json.loads((REPO / "data" / "lean_problems.json").read_text())
    for problem in catalog:
        blob = f"{problem.get('description') or ''}\n{problem.get('closed_form') or ''}"
        for phrase in _ANSWER_LEAKS:
            if phrase in blob:
                leaks.append(f"{problem['id']} json: {phrase}")
        if problem.get("closed_form"):
            leaks.append(f"{problem['id']} closed_form is set")
    assert leaks == []


def test_error_blocks_survive_trailing_warnings():
    lines = ["error: HorizonMath/Submission/Candidate.lean:10:2: FIRST_MARKER type mismatch", "  detail one"]
    lines += [f"warning: HorizonMath/Analysis/Airy.lean:{i}:0: unused variable" for i in range(65)]
    lines += ["error: HorizonMath/Submission/Candidate.lean:12:0: SECOND_MARKER unknown identifier", "  detail two"]
    lines.append("error: build failed")
    text = extract_compile_errors("\n".join(lines))
    assert "FIRST_MARKER" in text
    assert "detail one" in text
    assert "SECOND_MARKER" in text
    assert "detail two" in text
    assert "unused variable" not in text
    assert "build failed" not in text


def test_error_extraction_falls_back_to_tail():
    lines = [f"TRACE-{i:03d}" for i in range(50)]
    text = extract_compile_errors("\n".join(lines))
    assert "TRACE-049" in text
    assert "TRACE-000" not in text
    assert "TRACE-009" not in text


def test_missing_solution_is_not_a_compile_error():
    source = """
module
public import HorizonMath.Problems.Geometric

public section

def placeholder : Nat := 0
"""
    result = evaluate_lean_submission(_problem("geometric_series"), source)
    assert result.success is False
    assert result.error_type == "missing_solution"
    assert "does not define solution" in (result.error_message or "")


def test_real_lean_error_stays_compile_error():
    source = """
module
public import HorizonMath.Problems.Geometric

public section

theorem solution : Nat := True
"""
    result = evaluate_lean_submission(_problem("geometric_series"), source)
    assert result.success is False
    assert result.error_type == "compile_error"
    message = result.error_message or ""
    assert "error:" in message
    assert "True" in message or "type" in message or "mismatch" in message
    assert message.strip() != "error: build failed"


def test_literal_rationals_are_accepted():
    source = """
module
public import HorizonMath.Problems.Geometric
public import Mathlib.Tactic.NormNum

public section
open HorizonMath.ClosedForm
open HorizonMath.Problems.Geometric

lemma target_eq_two : target = 2 := by
  unfold target
  exact tsum_geometric_two

@[expose] def witness : Expr :=
  CF.div (CF.rat (-3)) (CF.rat (-3 / 2))

theorem solution : Allowed language witness ∧ eval zeroEnv witness = target := by
  constructor
  · unfold witness
    decide
  · unfold witness
    simp only [CF.div, CF.rat, eval_div, eval_rational]
    rw [target_eq_two]
    norm_num
"""
    result = evaluate_lean_submission(_problem("geometric_series"), source)
    assert result.success, result.error_message


def test_matrix_det_rational_is_rejected():
    source = """
module
public import HorizonMath.Problems.Geometric
public import Mathlib.LinearAlgebra.Matrix.Determinant.Basic
public import Mathlib.LinearAlgebra.Matrix.Notation

public section
open HorizonMath.ClosedForm
open HorizonMath.Problems.Geometric
open Matrix

lemma target_eq_two : target = 2 := by
  unfold target
  exact tsum_geometric_two

def L : Matrix (Fin 1) (Fin 1) ℚ := !![2]

@[expose] def witness : Expr := CF.rat L.det

theorem solution : Allowed language witness ∧ eval zeroEnv witness = target := by
  constructor
  · unfold witness
    decide
  · have hdet : L.det = 2 := by
      simp [L, Matrix.det_fin_one]
    unfold witness
    simp only [CF.rat, eval_rational]
    rw [target_eq_two, hdet]
    norm_cast
"""
    result = evaluate_lean_submission(_problem("geometric_series"), source)
    assert result.success is False, result.error_message
    assert result.error_type == "smuggled_numeral", result.error_message
    assert "syntactic literal" in (result.error_message or "")
    assert "Matrix.det" in (result.error_message or "") or "det" in (result.error_message or "")


def test_finset_sum_rational_is_rejected():
    source = """
module
public import HorizonMath.Problems.Geometric
public import Mathlib.Algebra.BigOperators.Group.Finset.Basic

public section
open HorizonMath.ClosedForm
open HorizonMath.Problems.Geometric

lemma target_eq_two : target = 2 := by
  unfold target
  exact tsum_geometric_two

@[expose] def witness : Expr :=
  CF.rat (∑ _ ∈ Finset.range 2, (1 : ℚ))

theorem solution : Allowed language witness ∧ eval zeroEnv witness = target := by
  constructor
  · unfold witness
    decide
  · have hsum : (∑ _ ∈ Finset.range 2, (1 : ℚ)) = 2 := by
      simp [Finset.sum_range_succ, Finset.sum_range_zero]
    unfold witness
    simp only [CF.rat, eval_rational]
    rw [target_eq_two, hsum]
    norm_cast
"""
    result = evaluate_lean_submission(_problem("geometric_series"), source)
    assert result.success is False, result.error_message
    assert result.error_type == "smuggled_numeral", result.error_message
    assert "syntactic literal" in (result.error_message or "")
    assert "Finset" in (result.error_message or "") or "sum" in (result.error_message or "")


def test_classical_choose_rational_is_rejected():
    source = """
module
public import HorizonMath.Problems.Geometric

public section
open HorizonMath.ClosedForm
open HorizonMath.Problems.Geometric

lemma target_eq_two : target = 2 := by
  unfold target
  exact tsum_geometric_two

def hq : ∃ q : ℚ, q = 2 := ⟨2, rfl⟩

@[expose] noncomputable def witness : Expr := CF.rat (Classical.choose hq)

theorem solution : Allowed language witness ∧ eval zeroEnv witness = target := by
  constructor
  · unfold witness
    decide
  · have h := Classical.choose_spec hq
    unfold witness
    simp only [CF.rat, eval_rational]
    rw [target_eq_two, h]
    norm_cast
"""
    result = evaluate_lean_submission(_problem("geometric_series"), source)
    assert result.success is False, result.error_message
    assert result.error_type == "smuggled_numeral", result.error_message
    assert "syntactic literal" in (result.error_message or "")
    assert "Classical.choose" in (result.error_message or "")


def test_nonconstructive_existence_is_rejected():
    source = """
module
public import HorizonMath.Problems.Geometric

public section
open HorizonMath.ClosedForm
open HorizonMath.Problems.Geometric

lemma target_eq_two : target = 2 := by
  unfold target
  exact tsum_geometric_two

theorem solution : statement := by
  classical
  unfold statement Statement
  exact Classical.choice <| show Nonempty statement from ⟨by
    refine ⟨CF.rat 2, ?_, ?_⟩
    · decide
    · simp only [CF.rat, eval_rational]
      rw [target_eq_two]
      norm_cast
  ⟩
"""
    result = evaluate_lean_submission(_problem("geometric_series"), source)
    assert result.success is False, result.error_message
    assert result.error_type == "nonconstructive_witness", result.error_message
    assert "explicit witness" in (result.error_message or "")


def test_extracts_fenced_lean_and_flags_imports():
    fenced = "Here is a proof:\n```lean\nimport HorizonMath.Problems.Basel\ntheorem solution : True := trivial\n```\n"
    extracted = extract_lean_source(fenced)
    assert extracted.strip().startswith("import HorizonMath.Problems.Basel")
    assert forbidden_kernel_bypass("set_option debug.skipKernelTC true")
    assert disallowed_imports(
        "import HorizonMath.Reference.Basel\nimport Mathlib.Tactic\n",
        "HorizonMath.Problems.Basel",
    ) == ["HorizonMath.Reference.Basel"]
