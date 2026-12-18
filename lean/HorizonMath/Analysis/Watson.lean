/-
Four-dimensional Watson integral.

The prompt defines
`W₄ = π⁻⁴ ∫_{[0,π]⁴} dx / (4 - ∑ cos xᵢ)`.
On that cube, `4 - ∑ cos xᵢ = ∑ (1 - cos xᵢ) ≥ (2/π²) ‖x‖²` by the half-angle
formula and Jordan's inequality, so the integrand is dominated by a multiple of
`‖x‖⁻²`. In dimension 4 that comparison function is integrable, and the Bochner
integral is therefore the geometric integral rather than the junk value `0`.
-/
module

public import HorizonMath.Analysis.Dominated
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Bounds

public section

namespace HorizonMath.Analysis

open MeasureTheory Set Real

/-- Integrand of `W₄` on `ℝ⁴`. At the origin the denominator vanishes and Lean's
division returns `0`; that single point does not affect the integral. -/
@[expose] noncomputable def watsonIntegrand (x : Fin 4 → ℝ) : ℝ :=
  (4 - ∑ i, Real.cos (x i))⁻¹

lemma one_sub_cos_ge {u : ℝ} (hu0 : 0 ≤ u) (huπ : u ≤ Real.pi) :
    (2 / Real.pi ^ 2) * u ^ 2 ≤ 1 - Real.cos u := by
  have hhalf0 : 0 ≤ u / 2 := by linarith
  have hhalfπ : u / 2 ≤ Real.pi / 2 := by linarith
  have hsin : 2 / Real.pi * (u / 2) ≤ Real.sin (u / 2) := Real.mul_le_sin hhalf0 hhalfπ
  have hrewrite : 2 / Real.pi * (u / 2) = u / Real.pi := by field_simp
  rw [hrewrite] at hsin
  have hsq : Real.sin (u / 2) ^ 2 = (1 - Real.cos u) / 2 := by
    have hcos : 0 ≤ (1 - Real.cos u) / 2 := by
      have : Real.cos u ≤ 1 := Real.cos_le_one u
      linarith
    calc
      Real.sin (u / 2) ^ 2 = |Real.sin (u / 2)| ^ 2 := by simp [sq_abs]
      _ = (√((1 - Real.cos u) / 2)) ^ 2 := by rw [Real.abs_sin_half]
      _ = (1 - Real.cos u) / 2 := by rw [sq_sqrt hcos]
  have hsin_sq : (u / Real.pi) ^ 2 ≤ Real.sin (u / 2) ^ 2 :=
    pow_le_pow_left₀ (by positivity) hsin 2
  calc
    (2 / Real.pi ^ 2) * u ^ 2 = 2 * (u / Real.pi) ^ 2 := by field_simp
    _ ≤ 2 * Real.sin (u / 2) ^ 2 := by gcongr
    _ = 1 - Real.cos u := by rw [hsq]; field_simp

lemma watson_denominator_ge (x : Fin 4 → ℝ) (hx : x ∈ cube (d := 4) Real.pi) :
    2 / Real.pi ^ 2 * ‖x‖ ^ 2 ≤ 4 - ∑ i, Real.cos (x i) := by
  have hcoord : ∀ i, 0 ≤ x i ∧ x i ≤ Real.pi := by
    rw [cube, mem_univ_pi] at hx
    intro i
    exact ⟨(hx i).1, (hx i).2⟩
  calc
    2 / Real.pi ^ 2 * ‖x‖ ^ 2 ≤ 2 / Real.pi ^ 2 * ∑ i, (x i) ^ 2 := by
      gcongr
      exact norm_sq_le_sum_sq (by decide : 0 < 4) x
    _ = ∑ i, (2 / Real.pi ^ 2) * (x i) ^ 2 := by rw [Finset.mul_sum]
    _ ≤ ∑ i, (1 - Real.cos (x i)) :=
      Finset.sum_le_sum fun i _ => one_sub_cos_ge (hcoord i).1 (hcoord i).2
    _ = 4 - ∑ i, Real.cos (x i) := by
      simp [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin]

lemma watsonIntegrand_measurable :
    AEStronglyMeasurable watsonIntegrand (volume.restrict (cube (d := 4) Real.pi)) := by
  have hcont : Continuous fun x : Fin 4 → ℝ => 4 - ∑ i, Real.cos (x i) := by
    fun_prop
  unfold watsonIntegrand
  exact (hcont.aestronglyMeasurable.inv₀).restrict (μ := volume) (s := cube (d := 4) Real.pi)

lemma watsonIntegrand_le (x : Fin 4 → ℝ) (hx : x ∈ cube (d := 4) Real.pi) :
    ‖watsonIntegrand x‖ ≤ Real.pi ^ 2 / 2 * (‖x‖ ^ 2)⁻¹ := by
  by_cases hzero : ‖x‖ = 0
  · have hx0 : x = 0 := norm_eq_zero.mp hzero
    simp [hx0, watsonIntegrand]
  · have hnorm : 0 < ‖x‖ := lt_of_le_of_ne (norm_nonneg x) (Ne.symm hzero)
    have hden := watson_denominator_ge x hx
    have hpos : 0 < 2 / Real.pi ^ 2 * ‖x‖ ^ 2 := by positivity
    have hinv : 1 / (4 - ∑ i, Real.cos (x i)) ≤ 1 / (2 / Real.pi ^ 2 * ‖x‖ ^ 2) :=
      one_div_le_one_div_of_le hpos hden
    have hscale : 1 / (2 / Real.pi ^ 2 * ‖x‖ ^ 2) = Real.pi ^ 2 / 2 * (‖x‖ ^ 2)⁻¹ := by
      field_simp
    have hnonneg : 0 ≤ watsonIntegrand x := by
      unfold watsonIntegrand
      exact inv_nonneg.mpr (hpos.le.trans hden)
    calc
      ‖watsonIntegrand x‖ = watsonIntegrand x := Real.norm_of_nonneg hnonneg
      _ = 1 / (4 - ∑ i, Real.cos (x i)) := by unfold watsonIntegrand; rw [one_div]
      _ ≤ 1 / (2 / Real.pi ^ 2 * ‖x‖ ^ 2) := hinv
      _ = Real.pi ^ 2 / 2 * (‖x‖ ^ 2)⁻¹ := hscale

lemma integrableOn_watsonIntegrand :
    IntegrableOn watsonIntegrand (cube (d := 4) Real.pi) := by
  refine integrableOn_of_le_inv_norm_sq (d := 4) (by decide) Real.pi (C := Real.pi ^ 2 / 2)
    watsonIntegrand_measurable ?_
  filter_upwards [ae_restrict_mem (measurableSet_cube (d := 4) Real.pi)] with x hx
  simpa using watsonIntegrand_le x hx

/-- `W₄ = π⁻⁴` times the integral of the prompt. -/
@[expose] noncomputable def watsonTarget : ℝ :=
  (Real.pi ^ 4)⁻¹ * ∫ x in cube (d := 4) Real.pi, watsonIntegrand x

end HorizonMath.Analysis
