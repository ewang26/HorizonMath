/-
Resultant of the Chebyshev polynomial `T₃₀` and the Legendre polynomial `P₂₀`.

`Tₙ` has leading coefficient `2^{n-1}` and roots `cos((2k-1)π / (2n))`.
The resultant is therefore

  `Res(Tₙ, Pₘ) = (2^{n-1})ᵐ ∏_{k=1}^{n} Pₘ(cos((2k-1)π / (2n)))`,

with the explicit Legendre sum

  `Pₘ(x) = ∑_{k=0}^{⌊m/2⌋} (-1)ᵏ C(m,k) C(2m-2k, m) x^{m-2k} / 2ᵐ`.

The locked target is this real product. It is not the cast of
`Polynomial.resultant`: that rational is an allowed `CF.rat` literal, so a
target defined as the resultant itself would be witnessed by `rfl`.
-/
module

public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
public import Mathlib.Data.Nat.Choose.Basic

public section

namespace HorizonMath.Analysis

open Real

/-- Coefficient of `x^{n-2k}` in the explicit formula for `Pₙ`. -/
@[expose] noncomputable def legendreCoeff (n k : ℕ) : ℝ :=
  (-1 : ℝ) ^ k * (Nat.choose n k : ℝ) * (Nat.choose (2 * n - 2 * k) n : ℝ) / (2 : ℝ) ^ n

/-- Legendre polynomial from the generating function `(1 - 2xt + t²)^{-1/2}`. -/
@[expose] noncomputable def legendrePoly (n : ℕ) (x : ℝ) : ℝ :=
  ∑ k ∈ Finset.range (n / 2 + 1), legendreCoeff n k * x ^ (n - 2 * k)

/-- `Resₓ(T₃₀, P₂₀)`, evaluated on the Chebyshev roots. -/
@[expose] noncomputable def resultantTarget : ℝ :=
  ((2 : ℝ) ^ (29 : ℕ)) ^ (20 : ℕ) *
    ∏ k ∈ Finset.Icc (1 : ℕ) 30,
      legendrePoly 20 (Real.cos ((2 * (k : ℝ) - 1) * Real.pi / 60))

end HorizonMath.Analysis
