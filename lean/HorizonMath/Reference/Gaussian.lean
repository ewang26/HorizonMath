/-
Reference proof that `√π` is an allowed closed form for the Gaussian integral.
-/
module

public import HorizonMath.Problems.Gaussian
public import Mathlib.Tactic.Ring

public section

open HorizonMath.ClosedForm
open HorizonMath.Problems.Gaussian

lemma target_eq_sqrt_pi : target = Real.sqrt Real.pi := by
  unfold target
  have h := integral_gaussian (1 : ℝ)
  have hfun :
      (fun x : ℝ => Real.exp (-(1 : ℝ) * x ^ 2))
        = fun x : ℝ => Real.exp (-x ^ 2) := by
    funext x
    congr 1
    ring
  have hsqrt : Real.sqrt (Real.pi / 1) = Real.sqrt Real.pi := by
    congr 1
    ring
  rw [hfun, hsqrt] at h
  exact h

@[expose] def witness : Expr := CF.sqrt CF.pi

theorem solution : Allowed language witness ∧ eval zeroEnv witness = target := by
  constructor
  · unfold witness
    decide
  · unfold witness
    simp only [CF.sqrt, CF.pi, eval_sqrt, eval_pi]
    exact target_eq_sqrt_pi.symm
