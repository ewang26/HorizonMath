/-
Third moment of the complete elliptic integral of the first kind.

`K(k) = ∫_0^{π/2} (1 - k² sin² θ)^{-1/2} dθ` is the modulus convention, and the
locked target is `∫_0^1 K(k)³ dk`. The closed form is a rational multiple of
`Γ(1/4)⁸ / π²`. `K` itself is not an operation.
-/
module

public import HorizonMath.Analysis.Elliptic
public import HorizonMath.ClosedForm

public section

namespace HorizonMath.Problems.EllipticK3

open HorizonMath.ClosedForm

@[expose] def language : Language where
  rationals := true
  constants := [.pi]
  varNames := []
  operations := [.gamma, .add, .sub, .mul, .div, .pow]

@[expose] noncomputable def target : ℝ :=
  HorizonMath.Analysis.ellipticK3Target

@[expose] noncomputable def statement : Prop :=
  Statement language target

end HorizonMath.Problems.EllipticK3
