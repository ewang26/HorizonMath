/-
Logarithmic Mahler measure of `x³ + y³ + 1 - 5xy`.

`m(Q) = ∫_{[0,1]²} log |Q(e^{2π i t}, e^{2π i s})| dt ds`. The closed form is
`log 5 - (2/5³) ₄F₃(4/3, 5/3, 1, 1; 2, 2, 2; 27/125)`.
-/
module

public import HorizonMath.Analysis.Mahler
public import HorizonMath.ClosedForm

public section

namespace HorizonMath.Problems.Mahler

open HorizonMath.ClosedForm

@[expose] def language : Language where
  rationals := true
  constants := []
  varNames := []
  operations := [.log, .hyper, .add, .sub, .mul, .div, .pow]

@[expose] noncomputable def target : ℝ :=
  HorizonMath.Analysis.mahlerTarget

@[expose] noncomputable def statement : Prop :=
  Statement language target

end HorizonMath.Problems.Mahler
