/-
Four-dimensional Watson integral `W₄`.

The locked target is `π⁻⁴ ∫_{[0,π]⁴} dx / (4 - ∑ cos xᵢ)`.
The closed form uses `π`, `Γ`, `√`, and two `₄F₃` series. Bessel functions are
not in the language, and neither is the integral.
-/
module

public import HorizonMath.Analysis.Watson
public import HorizonMath.ClosedForm

public section

namespace HorizonMath.Problems.Watson

open HorizonMath.ClosedForm

@[expose] def language : Language where
  rationals := true
  constants := [.pi]
  varNames := []
  operations := [.sqrt, .gamma, .hyper, .add, .sub, .mul, .div, .pow]

@[expose] noncomputable def target : ℝ :=
  HorizonMath.Analysis.watsonTarget

@[expose] noncomputable def statement : Prop :=
  Statement language target

end HorizonMath.Problems.Watson
