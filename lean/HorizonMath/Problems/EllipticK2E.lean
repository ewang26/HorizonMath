/-
Mixed moment `∫_0^1 K(k)² E(k) dk` in the modulus convention.

`E(k) = ∫_0^{π/2} √(1 - k² sin² θ) dθ`.
`K` and `E` are not operations.
-/
module

public import HorizonMath.Analysis.Elliptic
public import HorizonMath.ClosedForm

public section

namespace HorizonMath.Problems.EllipticK2E

open HorizonMath.ClosedForm

@[expose] def language : Language where
  rationals := true
  constants := [.pi]
  varNames := []
  operations := [.gamma, .add, .sub, .mul, .div, .pow]

@[expose] noncomputable def target : ℝ :=
  HorizonMath.Analysis.ellipticK2ETarget

@[expose] noncomputable def statement : Prop :=
  Statement language target

end HorizonMath.Problems.EllipticK2E
