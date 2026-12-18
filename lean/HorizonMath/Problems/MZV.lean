/-
Multiple zeta value `ζ(3,3,3) = ∑_{n₁ > n₂ > n₃ ≥ 1} (n₁ n₂ n₃)^{-3}`.

The closed form `ζ(3)³/6 - ζ(3)ζ(6)/2 + ζ(9)/3` uses only `ζ` and arithmetic.
`π` is not required, and the triple sum is not an expression.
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
