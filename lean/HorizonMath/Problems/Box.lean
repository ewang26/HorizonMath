/-
Box integral `B₅(-2) = ∫_{[0,1]⁵} ‖x‖⁻² dx` with the Euclidean norm.

The integral itself is not a witness.
-/
module

public import HorizonMath.Analysis.Box
public import HorizonMath.ClosedForm

public section

namespace HorizonMath.Problems.Box

open HorizonMath.ClosedForm

@[expose] def language : Language where
  rationals := true
  constants := [.pi, .catalan]
  varNames := []
  operations := [.neg, .sqrt, .log, .zeta, .ti2, .add, .sub, .mul, .div, .pow, .polylog,
    .clausenSin, .clausenCos]

@[expose] noncomputable def target : ℝ :=
  HorizonMath.Analysis.boxTarget

@[expose] noncomputable def statement : Prop :=
  Statement language target

end HorizonMath.Problems.Box
