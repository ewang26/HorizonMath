/-
Box integral `B₅(-2)`.

The prompt defines `B₅(-2) = ∫_{[0,1]⁵} ‖x‖⁻² dx` with the Euclidean norm.
`∑ xᵢ² ≥ ‖x‖_∞²`, and `‖x‖_∞⁻²` is integrable on the unit cube in dimension 5,
so the Euclidean integrand is integrable and the Bochner integral is not the
junk value `0`.
-/
module

public import HorizonMath.Analysis.Dominated

public section

namespace HorizonMath.Analysis

open MeasureTheory Set

/-- Euclidean `‖x‖⁻²` on `ℝ⁵`. At the origin this is Lean's `0⁻¹ = 0`. -/
@[expose] noncomputable def boxIntegrand (x : Fin 5 → ℝ) : ℝ :=
  (∑ i, (x i) ^ 2)⁻¹

lemma boxIntegrand_le (x : Fin 5 → ℝ) : boxIntegrand x ≤ (‖x‖ ^ 2)⁻¹ := by
  by_cases hzero : x = 0
  · simp [hzero, boxIntegrand]
  · have hnorm : 0 < ‖x‖ := norm_pos_iff.mpr hzero
    have hle : ‖x‖ ^ 2 ≤ ∑ i, (x i) ^ 2 := norm_sq_le_sum_sq (by decide : 0 < 5) x
    have hinv : 1 / ∑ i, (x i) ^ 2 ≤ 1 / ‖x‖ ^ 2 :=
      one_div_le_one_div_of_le (pow_pos hnorm 2) hle
    simpa [boxIntegrand, one_div] using hinv

lemma boxIntegrand_measurable :
    AEStronglyMeasurable boxIntegrand (volume.restrict (cube (d := 5) 1)) := by
  have hcont : Continuous fun x : Fin 5 → ℝ => ∑ i, (x i) ^ 2 := by fun_prop
  unfold boxIntegrand
  exact (hcont.aestronglyMeasurable.inv₀).restrict (μ := volume) (s := cube (d := 5) 1)

lemma integrableOn_boxIntegrand : IntegrableOn boxIntegrand (cube (d := 5) 1) := by
  refine integrableOn_of_le_inv_norm_sq (d := 5) (by decide) 1 (C := 1) boxIntegrand_measurable ?_
  filter_upwards with x
  have hnonneg : 0 ≤ boxIntegrand x := by
    unfold boxIntegrand
    exact inv_nonneg.mpr (Finset.sum_nonneg fun i _ => sq_nonneg (x i))
  rw [Real.norm_of_nonneg hnonneg]
  simpa using boxIntegrand_le x

/-- `B₅(-2)`, the integral of the inverse squared Euclidean norm over the unit cube. -/
@[expose] noncomputable def boxTarget : ℝ :=
  ∫ x in cube (d := 5) 1, boxIntegrand x

end HorizonMath.Analysis
