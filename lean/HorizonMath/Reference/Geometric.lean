/-
Reference proof that `1 / (1 - 1/2)` is an allowed closed form for `∑ (1/2)^n`.
-/
module

public import HorizonMath.Problems.Geometric
public import Mathlib.Tactic.Ring

public section

open HorizonMath.ClosedForm
open HorizonMath.Problems.Geometric

lemma target_eq_two : target = 2 := by
  unfold target
  exact tsum_geometric_two

@[expose] def witness : Expr :=
  CF.div (CF.rat 1) (CF.sub (CF.rat 1) (CF.div (CF.rat 1) (CF.rat 2)))

theorem solution : Allowed language witness ∧ eval zeroEnv witness = target := by
  constructor
  · unfold witness
    decide
  · unfold witness
    simp only [CF.div, CF.sub, CF.rat, eval_div, eval_sub, eval_rational]
    rw [target_eq_two]
    ring
