/-
Gaussian integral.

The locked target is `∫ x : ℝ, exp(-x²)`.
A witness may use rational literals, `π`, `sqrt`, and the field operations.
The integral sign is not an operation of the embedding, and `exp` is not permitted.
-/
module

public import HorizonMath.ClosedForm
public import Mathlib.Analysis.SpecialFunctions.Gaussian.GaussianIntegral

public section

namespace HorizonMath.Problems.Gaussian

open HorizonMath.ClosedForm

@[expose] def language : Language where
  rationals := true
  constants := [.pi]
  varNames := []
  operations := [.neg, .add, .sub, .mul, .div, .pow, .sqrt]

@[expose] noncomputable def target : ℝ :=
  ∫ x : ℝ, Real.exp (-x ^ 2)

@[expose] noncomputable def statement : Prop :=
  Statement language target

end HorizonMath.Problems.Gaussian
