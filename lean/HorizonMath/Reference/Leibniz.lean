/-
Reference proof that `π / 4` is an allowed closed form for the Leibniz series.
-/
module

public import HorizonMath.Problems.Leibniz
public import Mathlib.Tactic.Ring
public import Mathlib.Topology.Separation.Hausdorff

public section

open HorizonMath.ClosedForm
open HorizonMath.Problems.Leibniz

lemma target_eq_pi_div_four : target = Real.pi / 4 := by
  unfold target
  simpa using Real.tendsto_sum_pi_div_four.limUnder_eq

@[expose] def witness : Expr := CF.div CF.pi (CF.rat 4)

theorem solution : Allowed language witness ∧ eval zeroEnv witness = target := by
  constructor
  · unfold witness
    decide
  · unfold witness
    simp only [CF.div, CF.pi, CF.rat, eval_div, eval_pi, eval_rational]
    rw [target_eq_pi_div_four]
    norm_cast
