/-
Central binomial series `S₅ = ∑_{n≥1} 1 / (n⁵ C(2n, n))`.

`C(2n, n) ≥ 1`, so the general term is dominated by the convergent p-series
`n⁻⁵`. The sum is therefore the mathematical series, not the junk value `0`
returned by `∑'` for a non-summable family.
-/
module

public import Mathlib.Analysis.PSeries
public import Mathlib.Data.Nat.Choose.Basic
public import Mathlib.Topology.Algebra.InfiniteSum.Basic

public section

namespace HorizonMath.Analysis

/-- General term of `S₅`, indexed so that `n = 0` is the summand at `1`. -/
@[expose] noncomputable def centralBinomialTerm (n : ℕ) : ℝ :=
  1 / ((n + 1 : ℝ) ^ 5 * (Nat.choose (2 * (n + 1)) (n + 1) : ℝ))

lemma summable_centralBinomialTerm : Summable centralBinomialTerm := by
  have h5 : Summable (fun n : ℕ => (1 : ℝ) / (n : ℝ) ^ 5) :=
    (Real.summable_one_div_nat_pow (p := 5)).2 (by decide)
  have hshift : Summable (fun n : ℕ => (1 : ℝ) / (n + 1 : ℝ) ^ 5) := by
    simpa [Nat.cast_add, Nat.cast_one] using
      (summable_nat_add_iff (f := fun n : ℕ => (1 : ℝ) / (n : ℝ) ^ 5) 1).2 h5
  refine Summable.of_norm_bounded hshift ?_
  intro n
  have hchoose : 1 ≤ Nat.choose (2 * (n + 1)) (n + 1) :=
    Nat.choose_pos (by omega : n + 1 ≤ 2 * (n + 1))
  have hle : (1 : ℝ) ≤ (Nat.choose (2 * (n + 1)) (n + 1) : ℝ) := by exact_mod_cast hchoose
  have hnonneg : 0 ≤ centralBinomialTerm n := by
    unfold centralBinomialTerm
    positivity
  rw [Real.norm_of_nonneg hnonneg]
  unfold centralBinomialTerm
  refine one_div_le_one_div_of_le (by positivity) ?_
  have hmul : (n + 1 : ℝ) ^ 5 * 1 ≤
      (n + 1 : ℝ) ^ 5 * (Nat.choose (2 * (n + 1)) (n + 1) : ℝ) := by
    gcongr
  simpa using hmul

/-- `S₅`. -/
@[expose] noncomputable def centralBinomialTarget : ℝ :=
  ∑' n : ℕ, centralBinomialTerm n

end HorizonMath.Analysis
