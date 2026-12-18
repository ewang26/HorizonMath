/-
Multiple zeta value `ζ(3,3,3) = ∑_{n₁ > n₂ > n₃ ≥ 1} (n₁ n₂ n₃)^{-3}`.

The triple sum is not an expression.
-/
module

public import HorizonMath.Analysis.MZV
public import HorizonMath.ClosedForm

public section

namespace HorizonMath.Problems.MZV

open HorizonMath.ClosedForm

@[expose] def language : Language where
  rationals := true
  constants := []
  varNames := []
  operations := [.zeta, .add, .sub, .mul, .div, .pow]

@[expose] noncomputable def target : ℝ :=
  HorizonMath.Analysis.mzvTarget

@[expose] noncomputable def statement : Prop :=
  Statement language target

end HorizonMath.Problems.MZV
