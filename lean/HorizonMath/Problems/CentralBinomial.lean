/-
Central binomial series `S₅ = ∑_{n≥1} 1/(n⁵ C(2n, n))`.

The closed form uses `π`, `√`, `ζ`, and the Hurwitz zeta values `ζ(4, 1/3)`
and `ζ(4, 2/3)`. The series itself is not an expression.
-/
module

public import HorizonMath.Analysis.Binomial
public import HorizonMath.ClosedForm

public section

namespace HorizonMath.Problems.CentralBinomial

open HorizonMath.ClosedForm

@[expose] def language : Language where
  rationals := true
  constants := [.pi]
  varNames := []
  operations := [.neg, .sqrt, .zeta, .add, .sub, .mul, .div, .pow, .hurwitzZeta]

@[expose] noncomputable def target : ℝ :=
  HorizonMath.Analysis.centralBinomialTarget

@[expose] noncomputable def statement : Prop :=
  Statement language target

end HorizonMath.Problems.CentralBinomial
