/-
Resultant `Res_x(T₃₀, P₂₀)`.

`Tₙ(x) = cos(n arccos x)` and `Pₘ` is the Legendre polynomial from the
generating function `(1 - 2xt + t²)^{-1/2}`. The locked target is the root
product `(2^{29})^{20} ∏_{k=1}^{30} P₂₀(cos((2k-1)π/60))`. A rational literal
is allowed, but it is not definitionally this product, so `CF.rat` of the
target does not typecheck.
-/
module

public import HorizonMath.Analysis.Resultant
public import HorizonMath.ClosedForm

public section

namespace HorizonMath.Problems.Resultant

open HorizonMath.ClosedForm

@[expose] def language : Language where
  rationals := true
  constants := []
  varNames := []
  operations := [.mul, .div]

@[expose] noncomputable def target : ℝ :=
  HorizonMath.Analysis.resultantTarget

@[expose] noncomputable def statement : Prop :=
  Statement language target

end HorizonMath.Problems.Resultant
