/-
Stieltjes constant `γ₁`.

The prompt expands `ζ(1+s) = 1/s + ∑_{n≥0} (-1)^n/n! γₙ s^n`.
The locked target is the equivalent limit
`lim_{N→∞} (∑_{k=1}^N (log k)/k - (log N)²/2)`, which is proved to exist, so
`limUnder` is that limit rather than a junk value. The language does not
contain a Stieltjes symbol.
-/
module

public import HorizonMath.Analysis.Stieltjes
public import HorizonMath.ClosedForm

public section

namespace HorizonMath.Problems.Stieltjes

open HorizonMath.ClosedForm

@[expose] def language : Language where
  rationals := true
  constants := [.pi, .e, .eulerMascheroni, .catalan]
  varNames := []
  operations := [.neg, .sqrt, .exp, .log, .gamma, .zeta, .add, .sub, .mul, .div, .pow,
    .polylog, .hurwitzZeta]

@[expose] noncomputable def target : ℝ :=
  HorizonMath.Analysis.stieltjesTarget

@[expose] noncomputable def statement : Prop :=
  Statement language target

end HorizonMath.Problems.Stieltjes
