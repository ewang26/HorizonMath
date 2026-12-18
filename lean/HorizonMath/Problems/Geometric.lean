/-
Geometric series.

The locked target is `∑' n, (1/2)^n`. The closed form `1 / (1 - 1/2)` may use
rational literals and `+ - * /` only. `π` is not permitted, which keeps this
allowlist distinct from the Basel and Leibniz problems.
-/
module

public import HorizonMath.ClosedForm
public import Mathlib.Analysis.SpecificLimits.Basic

public section

namespace HorizonMath.Problems.Geometric

open HorizonMath.ClosedForm

@[expose] def language : Language where
  rationals := true
  constants := []
  varNames := []
  operations := [.add, .sub, .mul, .div]

@[expose] noncomputable def target : ℝ :=
  ∑' n : ℕ, ((1 : ℝ) / 2) ^ n

@[expose] noncomputable def statement : Prop :=
  Statement language target

end HorizonMath.Problems.Geometric
