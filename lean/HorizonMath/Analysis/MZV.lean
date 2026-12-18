/-
Depth-three multiple zeta value `ζ(3,3,3)`.

The prompt defines
`ζ(3,3,3) = ∑_{n₁ > n₂ > n₃ ≥ 1} (n₁ n₂ n₃)⁻³`.
The summand is dominated by the product of three copies of `n⁻³`, which is
summable, so `∑'` is the mathematical sum.
-/
module

public import Mathlib.Analysis.Normed.Ring.InfiniteSum
public import Mathlib.Analysis.PSeries
public import Mathlib.NumberTheory.LSeries.RiemannZeta

public section

namespace HorizonMath.Analysis

/-- Summand of `ζ(3,3,3)`. Indices are `n > m > k ≥ 1`; every other triple contributes `0`. -/
@[expose] noncomputable def mzvTerm (p : ℕ × ℕ × ℕ) : ℝ :=
  let n := p.1
  let m := p.2.1
  let k := p.2.2
  if 0 < k ∧ k < m ∧ m < n then 1 / ((n : ℝ) ^ 3 * (m : ℝ) ^ 3 * (k : ℝ) ^ 3) else 0

lemma summable_mzvTerm : Summable mzvTerm := by
  have h3 : Summable fun n : ℕ => ‖(1 : ℝ) / (n : ℝ) ^ 3‖ := by
    refine ((Real.summable_one_div_nat_pow (p := 3)).2 (by decide)).congr fun n => ?_
    rw [Real.norm_eq_abs, abs_of_nonneg (by positivity)]
  have hpair : Summable fun p : ℕ × ℕ => ‖(1 : ℝ) / (p.1 : ℝ) ^ 3 * ((1 : ℝ) / (p.2 : ℝ) ^ 3)‖ := by
    refine (summable_mul_of_summable_norm h3 h3).congr fun p => ?_
    rw [Real.norm_eq_abs, abs_of_nonneg (by positivity)]
  refine Summable.of_norm_bounded (summable_mul_of_summable_norm h3 hpair) ?_
  rintro ⟨n, m, k⟩
  by_cases h : 0 < k ∧ k < m ∧ m < n
  · rw [mzvTerm, if_pos h, Real.norm_of_nonneg (by positivity : (0 : ℝ) ≤
        1 / ((n : ℝ) ^ 3 * (m : ℝ) ^ 3 * (k : ℝ) ^ 3))]
    exact le_of_eq (by ring)
  · rw [mzvTerm, if_neg h, norm_zero]
    positivity

/-- `ζ(3,3,3)`. -/
@[expose] noncomputable def mzvTarget : ℝ :=
  ∑' p : ℕ × ℕ × ℕ, mzvTerm p

end HorizonMath.Analysis
