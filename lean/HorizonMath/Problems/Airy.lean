/-
Fourth Airy moment `a₄ = ∫_0^∞ Ai(x)⁴ dx`.

The prompt defines `Ai(x) = π⁻¹ ∫_0^∞ cos(t³/3 + x t) dt` as an improper
Riemann integral. The closed form is `log 3 / (24 π²)`. There is no Airy
operation in the language.
-/
module

public import HorizonMath.Analysis.Airy
public import HorizonMath.ClosedForm

public section

namespace HorizonMath.Problems.Airy

open HorizonMath.ClosedForm

@[expose] def language : Language where
  rationals := true
  constants := [.pi]
  varNames := []
  operations := [.log, .mul, .div, .pow]

@[expose] noncomputable def target : ℝ :=
  HorizonMath.Analysis.airyTarget

@[expose] noncomputable def statement : Prop :=
  Statement language target

end HorizonMath.Problems.Airy
