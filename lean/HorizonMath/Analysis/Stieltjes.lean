/-
The first Stieltjes constant as a limit of partial sums.

The Laurent expansion `ζ(1+s) = 1/s + ∑_{n≥0} (-1)^n/n! γₙ s^n` identifies `γ₁`
with a derivative of `ζ`. The locked target is the equivalent elementary limit
`lim_{N→∞} (∑_{k=1}^N (log k)/k - (log N)²/2)`. For integers `N ≥ 3` the summand
`log x / x` is antitone, so the partial sums are eventually decreasing and
bounded below. The limit therefore exists, and `limUnder` is that limit.
-/
module

public import Mathlib.Analysis.Calculus.Deriv.Basic
public import Mathlib.Analysis.Complex.ExponentialBounds
public import Mathlib.Analysis.SpecialFunctions.Log.Deriv
public import Mathlib.Analysis.SumIntegralComparisons
public import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
public import Mathlib.Topology.Order.MonotoneConvergence
public import Mathlib.Topology.UniformSpace.Cauchy

public section

namespace HorizonMath.Analysis

open Filter Finset intervalIntegral MeasureTheory Real Set
open scoped Topology

/-- `∑_{k=1}^N (log k)/k`. -/
@[expose] noncomputable def stieltjesSum (N : ℕ) : ℝ :=
  ∑ k ∈ Finset.Icc 1 N, log (k : ℝ) / k

/-- Partial expression for `γ₁`. -/
@[expose] noncomputable def stieltjesPartial (N : ℕ) : ℝ :=
  stieltjesSum N - (log (N : ℝ)) ^ 2 / 2

lemma hasDerivAt_log_sq (x : ℝ) (hx : 0 < x) :
    HasDerivAt (fun t => (log t) ^ 2 / 2) (log x / x) x := by
  have hlog : HasDerivAt log x⁻¹ x := hasDerivAt_log hx.ne'
  have hsq := hlog.pow 2
  convert hsq.div_const 2 using 1
  field_simp
  ring

lemma integral_log_div {a b : ℝ} (ha : 0 < a) (hb : a ≤ b) :
    ∫ x in a..b, log x / x = (log b) ^ 2 / 2 - (log a) ^ 2 / 2 := by
  refine integral_eq_sub_of_hasDerivAt_of_le (f := fun t => (log t) ^ 2 / 2)
    (f' := fun t => log t / t) hb ?_ ?_ ?_
  · refine ContinuousOn.div ?_ continuousOn_const (fun _ _ => two_ne_zero)
    refine ContinuousOn.pow ?_ 2
    refine ContinuousOn.log continuousOn_id ?_
    intro t ht
    exact (lt_of_lt_of_le ha ht.1).ne'
  · intro t ht
    exact hasDerivAt_log_sq t (lt_trans ha ht.1)
  · refine ContinuousOn.intervalIntegrable ?_
    refine ContinuousOn.div (ContinuousOn.log continuousOn_id ?_) continuousOn_id ?_
    · intro t ht
      rw [uIcc_of_le hb] at ht
      exact (lt_of_lt_of_le ha ht.1).ne'
    · intro t ht
      rw [uIcc_of_le hb] at ht
      exact (lt_of_lt_of_le ha ht.1).ne'

lemma antitoneOn_log_div : AntitoneOn (fun x : ℝ => log x / x) (Ici 3) := by
  refine antitoneOn_of_deriv_nonpos (convex_Ici 3) ?_ ?_ ?_
  · refine ContinuousOn.div (ContinuousOn.log continuousOn_id ?_) continuousOn_id ?_
    · intro x hx
      exact (lt_of_lt_of_le (by norm_num : (0 : ℝ) < 3) hx).ne'
    · intro x hx
      exact (lt_of_lt_of_le (by norm_num : (0 : ℝ) < 3) hx).ne'
  · refine DifferentiableOn.div (DifferentiableOn.log differentiableOn_id ?_)
      differentiableOn_id ?_
    · intro x hx
      exact (lt_of_lt_of_le (by norm_num : (0 : ℝ) < 3) (interior_subset hx)).ne'
    · intro x hx
      exact (lt_of_lt_of_le (by norm_num : (0 : ℝ) < 3) (interior_subset hx)).ne'
  · intro x hx
    rw [interior_Ici] at hx
    have hx0 : 0 < x := by
      have hx3 : (3 : ℝ) < x := hx
      linarith
    have hderiv : deriv (fun t => log t / t) x = (1 - log x) / x ^ 2 := by
      have hlog : HasDerivAt log x⁻¹ x := hasDerivAt_log hx0.ne'
      have hdiv := hlog.div (hasDerivAt_id x) hx0.ne'
      have h := (hasDerivAt_log hx0.ne').div (hasDerivAt_id x) hx0.ne'
      have hfun : (fun t => log t / t) = log / id := by
        ext t
        simp [div_eq_mul_inv]
      rw [hfun]
      rw [h.deriv]
      simp [id]
      field_simp [hx0.ne']
    rw [hderiv]
    have hlog3 : 1 < log 3 := by
      rw [← log_exp 1, log_lt_log_iff (exp_pos 1) (by norm_num)]
      simpa using exp_one_lt_three
    have hlogx : 1 ≤ log x := by
      have : log 3 ≤ log x := log_le_log (by norm_num) hx.le
      linarith
    have hnum : 1 - log x ≤ 0 := by linarith
    exact div_nonpos_of_nonpos_of_nonneg hnum (by positivity)

lemma stieltjesPartial_antitone {N M : ℕ} (hN : 3 ≤ N) (hNM : N ≤ M) :
    stieltjesPartial M ≤ stieltjesPartial N := by
  have hsum : ∑ k ∈ Finset.Ico N M, log ((k + 1 : ℕ) : ℝ) / (k + 1 : ℕ) ≤
      ∫ x in (N : ℝ)..(M : ℝ), log x / x := by
    refine AntitoneOn.sum_le_integral_Ico (f := fun x : ℝ => log x / x)
      (by exact_mod_cast hNM) ?_
    refine antitoneOn_log_div.mono ?_
    intro x hx
    have hxN : (N : ℝ) ≤ x := hx.1
    have hN3 : (3 : ℝ) ≤ (N : ℝ) := by exact_mod_cast hN
    exact le_trans hN3 hxN
  have hint := integral_log_div (a := N) (b := M) (by exact_mod_cast (by linarith : (0 : ℕ) < N))
    (by exact_mod_cast hNM)
  have htail : stieltjesSum M - stieltjesSum N =
      ∑ k ∈ Finset.Icc (N + 1) M, log (k : ℝ) / k := by
    unfold stieltjesSum
    have hdisj : Disjoint (Finset.Icc 1 N) (Finset.Icc (N + 1) M) := by
      refine disjoint_left.mpr ?_
      intro k hk hk'
      simp only [Finset.mem_Icc] at hk hk'
      omega
    have hunion : Finset.Icc 1 N ∪ Finset.Icc (N + 1) M = Finset.Icc 1 M := by
      ext k
      simp only [Finset.mem_union, Finset.mem_Icc]
      omega
    have hsplit : ∑ k ∈ Finset.Icc 1 M, log (k : ℝ) / (k : ℝ) =
        ∑ k ∈ Finset.Icc 1 N, log (k : ℝ) / (k : ℝ) +
          ∑ k ∈ Finset.Icc (N + 1) M, log (k : ℝ) / (k : ℝ) := by
      rw [← hunion, Finset.sum_union hdisj]
    linarith [hsplit]
  have hindex : ∑ k ∈ Finset.Icc (N + 1) M, log (k : ℝ) / k =
      ∑ k ∈ Finset.Ico N M, log ((k + 1 : ℕ) : ℝ) / (k + 1 : ℕ) := by
    have hcoe : Finset.Icc (N + 1) M = Finset.Ico (N + 1) (M + 1) := by
      ext k
      simp only [Finset.mem_Icc, Finset.mem_Ico]
      omega
    rw [hcoe]
    simpa using (Finset.sum_Ico_add' (fun k : ℕ => log (k : ℝ) / (k : ℝ)) N M 1).symm
  unfold stieltjesPartial
  linarith [hsum, hint, htail, hindex]

lemma stieltjesPartial_lower {N : ℕ} (hN : 3 ≤ N) :
    log 1 / 1 + log 2 / 2 - (log 3) ^ 2 / 2 ≤ stieltjesPartial N := by
  have hmono : AntitoneOn (fun x : ℝ => log x / x)
      (Set.Icc (3 : ℝ) ((N + 1 : ℕ) : ℝ)) := by
    refine antitoneOn_log_div.mono ?_
    intro x hx
    exact le_trans (by norm_num) hx.1
  have hlow := AntitoneOn.integral_le_sum_Ico (f := fun x : ℝ => log x / x)
    (by exact_mod_cast (by omega : 3 ≤ N + 1)) hmono
  have hint := integral_log_div (a := 3) (b := ((N + 1 : ℕ) : ℝ)) (by norm_num)
    (by exact_mod_cast (by omega : 3 ≤ N + 1))
  have hsum : stieltjesSum N = log 1 / 1 + log 2 / 2 + ∑ k ∈ Finset.Ico 3 (N + 1), log (k : ℝ) / k := by
    unfold stieltjesSum
    have : Finset.Icc 1 N = Finset.Icc 1 2 ∪ Finset.Ico 3 (N + 1) := by
      ext k
      simp only [Finset.mem_union, Finset.mem_Icc, Finset.mem_Ico]
      omega
    rw [this, sum_union]
    · have h12 : ∑ k ∈ Finset.Icc (1 : ℕ) 2, log (k : ℝ) / (k : ℝ) =
          log (1 : ℝ) / 1 + log (2 : ℝ) / 2 := by
        have hpair : Finset.Icc (1 : ℕ) 2 = insert 1 {2} := by decide
        rw [hpair, Finset.sum_insert (by decide : (1 : ℕ) ∉ ({2} : Finset ℕ)),
          Finset.sum_singleton, log_one]
        simp
      linarith
    · refine disjoint_left.mpr ?_
      intro k hk hk'
      simp only [Finset.mem_Icc, Finset.mem_Ico] at hk hk'
      omega
  have hlog : (log (N : ℝ)) ^ 2 ≤ (log ((N + 1 : ℕ) : ℝ)) ^ 2 := by
    have hle : log (N : ℝ) ≤ log ((N + 1 : ℕ) : ℝ) := by
      refine log_le_log (by exact_mod_cast (by omega : 0 < N)) ?_
      exact_mod_cast (by omega : N ≤ N + 1)
    have hnonneg : 0 ≤ log (N : ℝ) := log_nonneg (by exact_mod_cast (by omega : 1 ≤ N))
    nlinarith
  unfold stieltjesPartial
  linarith [hlow, hint, hsum, hlog]

lemma stieltjesPartial_tendsto_exists :
    ∃ L, Tendsto stieltjesPartial atTop (𝓝 L) := by
  let g : ℕ → ℝ := fun n => stieltjesPartial (n + 3)
  have hanti : Antitone g := by
    intro n m hnm
    exact stieltjesPartial_antitone (by omega) (by omega)
  have hbdd : BddBelow (range g) := by
    refine ⟨log 1 / 1 + log 2 / 2 - (log 3) ^ 2 / 2, ?_⟩
    rintro y ⟨n, rfl⟩
    exact stieltjesPartial_lower (by omega)
  have htend : Tendsto g atTop (𝓝 (⨅ n, g n)) := tendsto_atTop_ciInf hanti hbdd
  refine ⟨⨅ n, g n, ?_⟩
  simpa [g] using (tendsto_add_atTop_iff_nat 3).mp htend

/-- `γ₁ = lim_{N→∞} (∑_{k=1}^N (log k)/k - (log N)²/2)`. -/
@[expose] noncomputable def stieltjesTarget : ℝ :=
  limUnder atTop stieltjesPartial

lemma tendsto_stieltjesPartial : Tendsto stieltjesPartial atTop (𝓝 stieltjesTarget) :=
  tendsto_nhds_limUnder stieltjesPartial_tendsto_exists

end HorizonMath.Analysis
