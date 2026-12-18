/-
Leibniz series for π.

The locked target is the limit of the partial sums
`∑_{i < k} (-1)^i / (2i + 1)`. The closed form `π / 4` may use rational
literals, `π`, and `+ - * /`. `arctan` is not in the language.
-/
module

public import HorizonMath.ClosedForm
public import Mathlib.Analysis.Real.Pi.Leibniz

public section

namespace HorizonMath.Problems.Leibniz

open Filter
open Finset
open HorizonMath.ClosedForm

@[expose] def language : Language where
  rationals := true
  constants := [.pi]
  varNames := []
  operations := [.neg, .add, .sub, .mul, .div]

@[expose] noncomputable def target : ℝ :=
  limUnder atTop (fun k => ∑ i ∈ range k, (-1 : ℝ) ^ i / (2 * i + 1))

@[expose] noncomputable def statement : Prop :=
  Statement language target

end HorizonMath.Problems.Leibniz
