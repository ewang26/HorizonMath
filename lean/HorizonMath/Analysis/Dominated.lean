/-
Local integrability of `‖x‖⁻²` on a cube in dimension at least 3.

On `Fin d → ℝ` the norm is the supremum norm, so `‖x‖ ^ (-2)` is locally
integrable once `2 < d`. A Bochner integral of a function that fails this test
is the junk value `0`; the tier-0 targets that blow up at the origin are
compared with this function, so their integrals are the geometric ones.
-/
module

public import Mathlib.Analysis.Normed.Group.Constructions
public import Mathlib.Analysis.SpecialFunctions.Pow.Integral
public import Mathlib.LinearAlgebra.Dimension.Constructions
public import Mathlib.MeasureTheory.Function.LocallyIntegrable
public import Mathlib.Topology.Compactness.Compact

public section

namespace HorizonMath.Analysis

open MeasureTheory Set

variable {d : ℕ}

/-- The cube `[0, a]^d`. -/
@[expose] def cube (a : ℝ) : Set (Fin d → ℝ) :=
  Set.pi univ fun _ => Icc 0 a

lemma isCompact_cube (a : ℝ) : IsCompact (cube (d := d) a) :=
  isCompact_univ_pi fun _ => isCompact_Icc

lemma measurableSet_cube (a : ℝ) : MeasurableSet (cube (d := d) a) :=
  MeasurableSet.univ_pi fun _ => measurableSet_Icc

/-- The sup norm is attained at some coordinate. -/
lemma exists_norm_eq_apply (hd : 0 < d) (x : Fin d → ℝ) : ∃ i, ‖x i‖ = ‖x‖ := by
  have hne : Nonempty (Fin d) := Fin.pos_iff_nonempty.mp hd
  classical
  obtain ⟨i, -, hi⟩ :=
    Finset.exists_max_image (Finset.univ : Finset (Fin d)) (fun i => ‖x i‖) Finset.univ_nonempty
  refine ⟨i, le_antisymm (norm_le_pi_norm x i) ?_⟩
  rw [pi_norm_le_iff_of_nonneg (r := ‖x i‖) (norm_nonneg (x i))]
  intro j
  exact hi j (Finset.mem_univ j)

/-- `‖x‖² ≤ ∑ xᵢ²` for the supremum norm. -/
lemma norm_sq_le_sum_sq (hd : 0 < d) (x : Fin d → ℝ) : ‖x‖ ^ 2 ≤ ∑ i, (x i) ^ 2 := by
  obtain ⟨i, hi⟩ := exists_norm_eq_apply hd x
  calc
    ‖x‖ ^ 2 = ‖x i‖ ^ 2 := by rw [hi]
    _ = (x i) ^ 2 := by simp [sq_abs]
    _ ≤ ∑ j, (x j) ^ 2 :=
      Finset.single_le_sum (fun j _ => sq_nonneg (x j)) (Finset.mem_univ i)

/-- `‖x‖⁻²` is integrable on a compact cube when `d ≥ 3`. -/
lemma integrableOn_inv_norm_sq (hd : 3 ≤ d) (a : ℝ) :
    IntegrableOn (fun x : Fin d → ℝ => (‖x‖ ^ 2)⁻¹) (cube (d := d) a) := by
  have hloc : LocallyIntegrable (fun x : Fin d → ℝ => (‖x‖ ^ 2)⁻¹) volume := by
    refine locallyIntegrable_of_norm_le_rpow (C := 1) (α := 2) ?hdim ?hα ?hdecay ?hmeas
    · rw [Module.finrank_pi, Fintype.card_fin]
      omega
    · rw [Module.finrank_pi, Fintype.card_fin]
      exact_mod_cast (show 2 < d by omega)
    · filter_upwards with x
      rw [Real.norm_eq_abs, abs_of_nonneg (inv_nonneg.mpr (sq_nonneg ‖x‖))]
      have hpow : (‖x‖ ^ 2)⁻¹ = ‖x‖ ^ (-2 : ℝ) := by
        rw [← Real.rpow_natCast ‖x‖ 2, ← Real.rpow_neg (norm_nonneg x)]
        norm_num
      rw [hpow]
      simp
    · exact (Continuous.aestronglyMeasurable (by fun_prop : Continuous fun x : Fin d → ℝ => ‖x‖ ^ 2)).inv₀
  exact hloc.integrableOn_isCompact (isCompact_cube a)

/-- A measurable function dominated by a multiple of `‖x‖⁻²` is integrable on the cube. -/
lemma integrableOn_of_le_inv_norm_sq (hd : 3 ≤ d) (a : ℝ) {f : (Fin d → ℝ) → ℝ} {C : ℝ}
    (hf : AEStronglyMeasurable f (volume.restrict (cube (d := d) a)))
    (hbound : ∀ᵐ x ∂volume.restrict (cube (d := d) a), ‖f x‖ ≤ C * (‖x‖ ^ 2)⁻¹) :
    IntegrableOn f (cube (d := d) a) := by
  have hdom : IntegrableOn (fun x : Fin d → ℝ => C * (‖x‖ ^ 2)⁻¹) (cube a) :=
    (integrableOn_inv_norm_sq hd a).const_mul C
  exact Integrable.mono' hdom hf hbound

end HorizonMath.Analysis
