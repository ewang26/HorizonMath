/-
Basel problem.

The locked target is the series `∑' n, 1 / (n + 1)²`.
A witness may use rational literals, `π`, and the field operations `+ - * / ^`.
`zeta` and infinite sums are not in the language.
-/
module

public import HorizonMath.ClosedForm
public import Mathlib.NumberTheory.ZetaValues

public section

namespace HorizonMath.Problems.Basel

open HorizonMath.ClosedForm

@[expose] def language : Language where
  rationals := true
  constants := [.pi]
  varNames := []
  operations := [.add, .sub, .mul, .div, .pow]

@[expose] noncomputable def target : ℝ :=
  ∑' n : ℕ, (1 : ℝ) / ((n : ℝ) + 1) ^ 2

@[expose] noncomputable def statement : Prop :=
  Statement language target

end HorizonMath.Problems.Basel
