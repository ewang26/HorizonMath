/-
Moments of complete elliptic integrals in the modulus convention.

`K(k) = ∫_0^{π/2} (1 - k² sin²θ)^{-1/2} dθ` and
`E(k) = ∫_0^{π/2} (1 - k² sin²θ)^{1/2} dθ`, for `k ∈ [0, 1)`.
On that half-open interval the integrands are continuous, so the interval
integrals are the geometric ones. `K(k)³` and `K(k)² E(k)` are dominated by an
integrable function of `log(1-k)` on `[1/2, 1)`, hence integrable on `[0, 1)`.
-/
module

public import Mathlib.Analysis.SpecialFunctions.Integrability.Basic
public import Mathlib.Analysis.SpecialFunctions.Integrals.Basic
public import Mathlib.Analysis.SpecialFunctions.Pow.Real
public import Mathlib.Analysis.Real.Pi.Bounds
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Bounds
public import Mathlib.MeasureTheory.Function.LocallyIntegrable
public import Mathlib.MeasureTheory.Integral.DominatedConvergence
public import Mathlib.MeasureTheory.Integral.IntervalIntegral.Basic

public section

namespace HorizonMath.Analysis

open Filter intervalIntegral MeasureTheory Real Set

/-- Integrand of `K` in the modulus convention. -/
@[expose] noncomputable def ellipKIntegrand (k θ : ℝ) : ℝ :=
  (sqrt (1 - k ^ 2 * sin θ ^ 2))⁻¹

/-- Integrand of `E` in the modulus convention. -/
@[expose] noncomputable def ellipEIntegrand (k θ : ℝ) : ℝ :=
  sqrt (1 - k ^ 2 * sin θ ^ 2)

lemma ellip_radicand_pos {k θ : ℝ} (hk0 : 0 ≤ k) (hk1 : k < 1) :
    0 < 1 - k ^ 2 * sin θ ^ 2 := by
  have hsin : sin θ ^ 2 ≤ 1 := by
    have h := sin_sq_add_cos_sq θ
    nlinarith [sq_nonneg (cos θ)]
  have hk : k ^ 2 < 1 := by nlinarith
  nlinarith [mul_le_of_le_one_right (sq_nonneg k) hsin]

lemma continuousOn_ellipKIntegrand {k : ℝ} (hk0 : 0 ≤ k) (hk1 : k < 1) :
    ContinuousOn (ellipKIntegrand k) (Icc 0 (Real.pi / 2)) := by
  refine ContinuousOn.inv₀ ?_ ?_
  · refine ContinuousOn.sqrt ?_
    exact (continuousOn_const.sub ((continuousOn_const.mul (continuous_sin.continuousOn.pow 2)))).congr
      fun _ _ => rfl
  · intro θ _
    exact ne_of_gt (sqrt_pos.mpr (ellip_radicand_pos hk0 hk1))

lemma intervalIntegrable_ellipK {k : ℝ} (hk0 : 0 ≤ k) (hk1 : k < 1) :
    IntervalIntegrable (ellipKIntegrand k) volume 0 (Real.pi / 2) := by
  have hcont := continuousOn_ellipKIntegrand hk0 hk1
  rw [← uIcc_of_le (by linarith [Real.pi_pos])] at hcont
  exact hcont.intervalIntegrable

lemma intervalIntegrable_ellipE {k : ℝ} (_hk0 : 0 ≤ k) (_hk1 : k < 1) :
    IntervalIntegrable (ellipEIntegrand k) volume 0 (Real.pi / 2) := by
  refine ContinuousOn.intervalIntegrable ?_
  refine ContinuousOn.sqrt ?_
  exact continuousOn_const.sub (continuousOn_const.mul (continuous_sin.continuousOn.pow 2))

/-- Complete elliptic integral of the first kind, modulus convention. -/
@[expose] noncomputable def ellipK (k : ℝ) : ℝ :=
  ∫ θ in (0 : ℝ)..(Real.pi / 2), ellipKIntegrand k θ

/-- Complete elliptic integral of the second kind, modulus convention. -/
@[expose] noncomputable def ellipE (k : ℝ) : ℝ :=
  ∫ θ in (0 : ℝ)..(Real.pi / 2), ellipEIntegrand k θ

lemma ellipE_le {k : ℝ} (hk0 : 0 ≤ k) (hk1 : k < 1) : ellipE k ≤ Real.pi / 2 := by
  have hint : IntervalIntegrable (fun _ : ℝ => (1 : ℝ)) volume 0 (Real.pi / 2) :=
    intervalIntegrable_const
  have hmono : (∫ θ in (0 : ℝ)..(Real.pi / 2), ellipEIntegrand k θ) ≤
      ∫ θ in (0 : ℝ)..(Real.pi / 2), (1 : ℝ) := by
    refine integral_mono_on (by linarith [pi_pos]) (intervalIntegrable_ellipE hk0 hk1) hint ?_
    intro θ hθ
    have hrad : 0 ≤ 1 - k ^ 2 * sin θ ^ 2 := le_of_lt (ellip_radicand_pos hk0 hk1)
    have hsq : 1 - k ^ 2 * sin θ ^ 2 ≤ 1 := by nlinarith [sq_nonneg k, sq_nonneg (sin θ)]
    simpa [ellipEIntegrand] using sqrt_le_sqrt hsq
  simpa [ellipE, intervalIntegral.integral_const] using hmono

lemma ellipK_le_half {k : ℝ} (hk0 : 0 ≤ k) (hk : k ≤ 1 / 2) : ellipK k ≤ Real.pi / sqrt 3 := by
  have hk1 : k < 1 := lt_of_le_of_lt hk (by norm_num)
  have hden : ∀ θ, sqrt (3 / 4) ≤ sqrt (1 - k ^ 2 * sin θ ^ 2) := by
    intro θ
    have hrad : 3 / 4 ≤ 1 - k ^ 2 * sin θ ^ 2 := by
      have hsin : sin θ ^ 2 ≤ 1 := by
        have h := sin_sq_add_cos_sq θ
        nlinarith [sq_nonneg (cos θ)]
      nlinarith [sq_nonneg k]
    exact sqrt_le_sqrt hrad
  have hint : IntervalIntegrable (fun _ : ℝ => (sqrt (3 / 4))⁻¹) volume 0 (Real.pi / 2) :=
    intervalIntegrable_const
  have hmono : ellipK k ≤ ∫ θ in (0 : ℝ)..(Real.pi / 2), (sqrt (3 / 4))⁻¹ := by
    refine integral_mono_on (by linarith [pi_pos]) (intervalIntegrable_ellipK hk0 hk1) hint ?_
    intro θ _
    have hpos : 0 < sqrt (1 - k ^ 2 * sin θ ^ 2) :=
      sqrt_pos.mpr (ellip_radicand_pos hk0 hk1)
    have hle : sqrt (3 / 4) ≤ sqrt (1 - k ^ 2 * sin θ ^ 2) := hden θ
    have hinv : (sqrt (1 - k ^ 2 * sin θ ^ 2))⁻¹ ≤ (sqrt (3 / 4))⁻¹ := by
      simpa [one_div] using
        one_div_le_one_div_of_le (sqrt_pos.mpr (by norm_num)) hle
    simpa [ellipKIntegrand] using hinv
  have hconst : ∫ θ in (0 : ℝ)..(Real.pi / 2), (sqrt (3 / 4))⁻¹ = Real.pi / sqrt 3 := by
    rw [intervalIntegral.integral_const, sub_zero, smul_eq_mul]
    have hsqrt : sqrt ((3 : ℝ) / 4) = sqrt 3 / 2 := by
      rw [sqrt_div (by norm_num), show (4 : ℝ) = 2 ^ 2 by norm_num, sqrt_sq (by norm_num)]
    rw [hsqrt]
    field_simp
  exact hmono.trans_eq hconst

/-- `K(k) = ∫_0^{π/2} (δ² + k² sin² φ)^{-1/2} dφ` with `δ = √(1-k²)`. -/
lemma ellipK_sin_form {k : ℝ} (_hk0 : 0 ≤ k) (_hk1 : k < 1) :
    ellipK k = ∫ φ in (0 : ℝ)..(Real.pi / 2),
      (sqrt ((1 - k ^ 2) + k ^ 2 * sin φ ^ 2))⁻¹ := by
  have hsub : (∫ φ in (0 : ℝ)..(Real.pi / 2), ellipKIntegrand k (Real.pi / 2 - φ)) =
      ∫ θ in (0 : ℝ)..(Real.pi / 2), ellipKIntegrand k θ := by
    simpa using integral_comp_sub_left (f := ellipKIntegrand k) (Real.pi / 2)
  refine hsub.symm.trans ?_
  refine integral_congr fun φ hφ => ?_
  have hsin : sin (Real.pi / 2 - φ) = cos φ := sin_pi_div_two_sub φ
  have hcos : cos (Real.pi / 2 - φ) = sin φ := cos_pi_div_two_sub φ
  have hrad : 1 - k ^ 2 * sin (Real.pi / 2 - φ) ^ 2 =
      (1 - k ^ 2) + k ^ 2 * sin φ ^ 2 := by
    rw [hsin, cos_sq']
    ring
  simp [ellipKIntegrand, hrad]

lemma ellipK_le_log {k : ℝ} (hk : 1 / 2 ≤ k) (hk1 : k < 1) :
    ellipK k ≤ 1 + Real.pi * log (Real.pi / (2 * sqrt (1 - k ^ 2))) := by
  have hk0 : 0 ≤ k := le_trans (by norm_num) hk
  set δ : ℝ := sqrt (1 - k ^ 2) with hδ
  have hδpos : 0 < δ := by
    rw [hδ]
    exact sqrt_pos.mpr (by nlinarith)
  have hδle : δ ≤ Real.pi / 2 := by
    have hδ1 : δ ≤ 1 := by
      rw [hδ]
      exact sqrt_le_one.mpr (by nlinarith)
    exact hδ1.trans (by linarith [two_le_pi])
  have hform := ellipK_sin_form hk0 hk1
  have hsplit : (∫ φ in (0 : ℝ)..δ,
        (sqrt ((1 - k ^ 2) + k ^ 2 * sin φ ^ 2))⁻¹) +
      ∫ φ in δ..(Real.pi / 2), (sqrt ((1 - k ^ 2) + k ^ 2 * sin φ ^ 2))⁻¹ =
      ∫ φ in (0 : ℝ)..(Real.pi / 2), (sqrt ((1 - k ^ 2) + k ^ 2 * sin φ ^ 2))⁻¹ := by
    refine integral_add_adjacent_intervals ?_ ?_
    · refine ContinuousOn.intervalIntegrable ?_
      refine ContinuousOn.inv₀ (ContinuousOn.sqrt (by fun_prop)) ?_
      intro φ _
      exact ne_of_gt (sqrt_pos.mpr (by nlinarith [sq_nonneg (sin φ), hδpos]))
    · refine ContinuousOn.intervalIntegrable ?_
      refine ContinuousOn.inv₀ (ContinuousOn.sqrt (by fun_prop)) ?_
      intro φ _
      exact ne_of_gt (sqrt_pos.mpr (by nlinarith [sq_nonneg (sin φ), hδpos]))
  have hnear : (∫ φ in (0 : ℝ)..δ, (sqrt ((1 - k ^ 2) + k ^ 2 * sin φ ^ 2))⁻¹) ≤ 1 := by
    have hint : IntervalIntegrable (fun _ => δ⁻¹) volume 0 δ := intervalIntegrable_const
    have hfun : IntervalIntegrable
        (fun φ => (sqrt ((1 - k ^ 2) + k ^ 2 * sin φ ^ 2))⁻¹) volume 0 δ := by
      refine ContinuousOn.intervalIntegrable ?_
      refine ContinuousOn.inv₀ (ContinuousOn.sqrt (by fun_prop)) ?_
      intro φ _
      exact ne_of_gt (sqrt_pos.mpr (by nlinarith [sq_nonneg (sin φ), hδpos]))
    have hmono : (∫ φ in (0 : ℝ)..δ, (sqrt ((1 - k ^ 2) + k ^ 2 * sin φ ^ 2))⁻¹) ≤
        ∫ φ in (0 : ℝ)..δ, δ⁻¹ := by
      refine integral_mono_on hδpos.le hfun hint ?_
      intro φ _
      have hden : δ ≤ sqrt ((1 - k ^ 2) + k ^ 2 * sin φ ^ 2) := by
        have : δ ^ 2 ≤ (1 - k ^ 2) + k ^ 2 * sin φ ^ 2 := by
          rw [hδ, sq_sqrt (by nlinarith)]
          nlinarith [sq_nonneg (sin φ)]
        exact le_sqrt_of_sq_le this
      simpa [one_div] using one_div_le_one_div_of_le hδpos hden
    have hconst : ∫ φ in (0 : ℝ)..δ, δ⁻¹ = 1 := by
      rw [intervalIntegral.integral_const, sub_zero, smul_eq_mul]
      field_simp
    exact hmono.trans_eq hconst
  have hfar : (∫ φ in δ..(Real.pi / 2), (sqrt ((1 - k ^ 2) + k ^ 2 * sin φ ^ 2))⁻¹) ≤
      Real.pi * (log (Real.pi / 2) - log δ) := by
    have hfun : IntervalIntegrable
        (fun φ => (sqrt ((1 - k ^ 2) + k ^ 2 * sin φ ^ 2))⁻¹) volume δ (Real.pi / 2) := by
      refine ContinuousOn.intervalIntegrable ?_
      refine ContinuousOn.inv₀ (ContinuousOn.sqrt (by fun_prop)) ?_
      intro φ _
      exact ne_of_gt (sqrt_pos.mpr (by nlinarith [sq_nonneg (sin φ), hδpos]))
    have hcomp : IntervalIntegrable (fun φ => Real.pi / φ) volume δ (Real.pi / 2) := by
      refine ContinuousOn.intervalIntegrable ?_
      refine continuousOn_const.div continuousOn_id ?_
      intro φ hφ
      have hφge : δ ≤ φ := le_trans (le_min le_rfl hδle) hφ.1
      exact ne_of_gt (lt_of_lt_of_le hδpos hφge)
    have hmono : (∫ φ in δ..(Real.pi / 2), (sqrt ((1 - k ^ 2) + k ^ 2 * sin φ ^ 2))⁻¹) ≤
        ∫ φ in δ..(Real.pi / 2), Real.pi / φ := by
      refine integral_mono_on hδle hfun hcomp ?_
      intro φ hφ
      have hφ0 : 0 ≤ φ := le_trans hδpos.le hφ.1
      have hk2 : (1 / 4 : ℝ) ≤ k ^ 2 := by nlinarith
      have hden : φ / Real.pi ≤ sqrt ((1 - k ^ 2) + k ^ 2 * sin φ ^ 2) := by
        have hsq : (φ / Real.pi) ^ 2 ≤ (1 - k ^ 2) + k ^ 2 * sin φ ^ 2 := by
          have hsin_sq : (2 / Real.pi * φ) ^ 2 ≤ sin φ ^ 2 := by
            have h0 : 0 ≤ 2 / Real.pi * φ := mul_nonneg (by positivity) hφ0
            exact pow_le_pow_left₀ h0 (mul_le_sin hφ0 hφ.2) 2
          have h4 : (2 / Real.pi * φ) ^ 2 = 4 * (φ / Real.pi) ^ 2 := by
            field_simp
            ring
          have hquart : (φ / Real.pi) ^ 2 ≤ sin φ ^ 2 / 4 := by
            rw [le_div_iff₀ (by norm_num : (0 : ℝ) < 4)]
            linarith [hsin_sq, h4]
          have hkmul : sin φ ^ 2 / 4 ≤ k ^ 2 * sin φ ^ 2 := by
            rw [div_eq_mul_inv]
            have : (1 / 4 : ℝ) * sin φ ^ 2 ≤ k ^ 2 * sin φ ^ 2 :=
              mul_le_mul_of_nonneg_right hk2 (sq_nonneg (sin φ))
            simpa [one_div, mul_comm] using this
          exact (hquart.trans hkmul).trans (by
            have hkSq : k ^ 2 ≤ 1 := by nlinarith
            linarith)
        exact le_sqrt_of_sq_le hsq
      have hpos : 0 < sqrt ((1 - k ^ 2) + k ^ 2 * sin φ ^ 2) :=
        sqrt_pos.mpr (by nlinarith [sq_nonneg (sin φ), hδpos])
      have hinv : (sqrt ((1 - k ^ 2) + k ^ 2 * sin φ ^ 2))⁻¹ ≤ (φ / Real.pi)⁻¹ := by
        have hφpos : 0 < φ / Real.pi := div_pos (lt_of_lt_of_le hδpos hφ.1) Real.pi_pos
        simpa [one_div] using one_div_le_one_div_of_le hφpos hden
      have : (φ / Real.pi)⁻¹ = Real.pi / φ := by field_simp
      simpa [this] using hinv
    have hint : ∫ φ in δ..(Real.pi / 2), Real.pi / φ =
        Real.pi * (log (Real.pi / 2) - log δ) := by
      have hdiv : ∀ φ, Real.pi / φ = Real.pi * φ⁻¹ := fun φ => div_eq_mul_inv _ _
      simp_rw [hdiv]
      rw [intervalIntegral.integral_const_mul, integral_inv_of_pos hδpos (by linarith [pi_pos])]
      rw [log_div (by linarith [pi_pos]) hδpos.ne']
    exact hmono.trans_eq hint
  have hsum : ellipK k ≤ 1 + Real.pi * (log (Real.pi / 2) - log δ) := by
    rw [ellipK_sin_form hk0 hk1, ← hsplit]
    linarith
  have hlog : log (Real.pi / 2) - log δ = log (Real.pi / (2 * δ)) := by
    have hrewrite : (Real.pi / 2) / δ = Real.pi / (2 * δ) := by field_simp
    rw [← hrewrite, log_div (by linarith [pi_pos]) hδpos.ne']
  simpa [hlog] using hsum

lemma neg_log_le_rpow {u : ℝ} (hu0 : 0 < u) (_hu1 : u ≤ 1) :
    -log u ≤ 6 * u ^ (-(1 / 6 : ℝ)) := by
  have h := neg_rpow_div_le_log hu0.le (ε := 1 / 6) (by norm_num)
  have : -u ^ (-(1 / 6 : ℝ)) / (1 / 6) ≤ log u := h
  linarith

lemma integrableOn_ellip_majorant :
    IntegrableOn (fun k : ℝ => (1 + |log (1 - k)|) ^ 3) (Ioo (1 / 2) 1) := by
  have hrpow : IntegrableOn (fun u : ℝ => u ^ (-(1 / 2 : ℝ))) (Ioo 0 (1 / 2)) :=
    (integrableOn_Ioo_rpow_iff (by norm_num : (0 : ℝ) < 1 / 2)).2 (by norm_num)
  have hshift : IntegrableOn (fun k : ℝ => (1 - k) ^ (-(1 / 2 : ℝ))) (Ioo (1 / 2) 1) := by
    have hint : IntervalIntegrable (fun u : ℝ => u ^ (-(1 / 2 : ℝ))) volume 0 (1 / 2) :=
      intervalIntegrable_rpow' (by norm_num)
    have hcomp := (hint.comp_sub_left 1).symm
    have hcomp' : IntervalIntegrable (fun k : ℝ => (1 - k) ^ (-(1 / 2 : ℝ))) volume (1 / 2) 1 := by
      simpa [show (1 - (2 : ℝ)⁻¹) = (2 : ℝ)⁻¹ by norm_num] using hcomp
    rwa [intervalIntegrable_iff_integrableOn_Ioo_of_le (by norm_num : (1 / 2 : ℝ) ≤ 1)] at hcomp'
  have hlogMeas : AEStronglyMeasurable (fun k : ℝ => |log (1 - k)| ^ 3)
      (volume.restrict (Ioo (1 / 2) 1)) := by
    refine ContinuousOn.aestronglyMeasurable ?_ measurableSet_Ioo
    refine ContinuousOn.pow ?_ 3
    refine ContinuousOn.abs ?_
    refine ContinuousOn.log (continuousOn_const.sub continuousOn_id) ?_
    intro k hk
    exact ne_of_gt (show 0 < 1 - k by linarith [hk.2])
  have hcubeMeas : AEStronglyMeasurable (fun k : ℝ => (1 + |log (1 - k)|) ^ 3)
      (volume.restrict (Ioo (1 / 2) 1)) := by
    refine ContinuousOn.aestronglyMeasurable ?_ measurableSet_Ioo
    refine ContinuousOn.pow (continuousOn_const.add ?_) 3
    refine ContinuousOn.abs ?_
    refine ContinuousOn.log (continuousOn_const.sub continuousOn_id) ?_
    intro k hk
    exact ne_of_gt (show 0 < 1 - k by linarith [hk.2])
  have hlog : IntegrableOn (fun k : ℝ => |log (1 - k)| ^ 3) (Ioo (1 / 2) 1) := by
    refine (hshift.const_mul 216).mono' hlogMeas ?_
    filter_upwards [ae_restrict_mem measurableSet_Ioo] with k hk
    have hu0 : 0 < 1 - k := by linarith [hk.2]
    have hu1 : 1 - k ≤ 1 / 2 := by linarith [hk.1]
    have hbound := neg_log_le_rpow hu0 (hu1.trans (by norm_num))
    have habs : |log (1 - k)| = -log (1 - k) := by
      rw [abs_of_nonpos]
      exact log_nonpos (by linarith) (hu1.trans (by norm_num))
    have hpow : (-log (1 - k)) ^ 3 ≤ (6 * (1 - k) ^ (-(1 / 6 : ℝ))) ^ 3 := by
      have hnonneg : 0 ≤ -log (1 - k) := by
        rw [← habs]; exact abs_nonneg _
      exact pow_le_pow_left₀ hnonneg hbound 3
    have hscale : (6 * (1 - k) ^ (-(1 / 6 : ℝ))) ^ 3 =
        216 * (1 - k) ^ (-(1 / 2 : ℝ)) := by
      rw [mul_pow, ← rpow_mul_natCast (x := 1 - k) hu0.le]
      norm_num
    rw [Real.norm_of_nonneg (by positivity), habs]
    exact hpow.trans_eq hscale
  have hone : IntegrableOn (fun _ : ℝ => (1 : ℝ)) (Ioo (1 / 2) 1) :=
    integrableOn_const
  have hsum : IntegrableOn (fun k : ℝ => 8 * (1 + |log (1 - k)| ^ 3)) (Ioo (1 / 2) 1) :=
    (hone.add hlog).const_mul 8
  refine hsum.mono' hcubeMeas ?_
  filter_upwards [ae_restrict_mem measurableSet_Ioo] with k hk
  have hcube : (1 + |log (1 - k)|) ^ 3 ≤ 8 * (1 + |log (1 - k)| ^ 3) := by
    set t := |log (1 - k)| with ht
    have ht0 : 0 ≤ t := abs_nonneg _
    by_cases hle : t ≤ 1
    · have ht2 : t ^ 2 ≤ t := by nlinarith
      calc
        (1 + t) ^ 3 = 1 + 3 * t + 3 * t ^ 2 + t ^ 3 := by ring
        _ ≤ 1 + 3 * t + 3 * t + t := by nlinarith [ht2, ht0]
        _ ≤ 8 := by nlinarith
        _ ≤ 8 * (1 + t ^ 3) := by nlinarith [ht0]
    · push Not at hle
      have ht1 : 1 ≤ t := le_of_lt hle
      have ht3 : t ^ 2 ≤ t ^ 3 := by
        have : t ^ 2 * 1 ≤ t ^ 2 * t := mul_le_mul_of_nonneg_left ht1 (sq_nonneg t)
        simpa [pow_succ, mul_comm] using this
      have ht1' : t ≤ t ^ 3 := by
        have : t * 1 ≤ t * t ^ 2 := mul_le_mul_of_nonneg_left (by nlinarith) ht0
        simpa [pow_succ, mul_assoc] using this
      calc
        (1 + t) ^ 3 = 1 + 3 * t + 3 * t ^ 2 + t ^ 3 := by ring
        _ ≤ 1 + 3 * t ^ 3 + 3 * t ^ 3 + t ^ 3 := by nlinarith [ht3, ht1']
        _ = 1 + 7 * t ^ 3 := by ring
        _ ≤ 8 + 8 * t ^ 3 := by nlinarith [ht0]
        _ = 8 * (1 + t ^ 3) := by ring
  rw [Real.norm_of_nonneg (by positivity)]
  exact hcube

lemma ellipK_majorized {k : ℝ} (hk0 : 0 ≤ k) (hk1 : k < 1) :
    ellipK k ≤ (1 + Real.pi * log (Real.pi / 2) + Real.pi / 2) * (1 + |log (1 - k)|) := by
  by_cases hk : k ≤ 1 / 2
  · have hconst : Real.pi / sqrt 3 ≤
        (1 + Real.pi * log (Real.pi / 2) + Real.pi / 2) * (1 + |log (1 - k)|) := by
      have hsqrt : (17 / 10 : ℝ) ≤ sqrt 3 := by
        rw [le_sqrt (by norm_num : (0 : ℝ) ≤ 17 / 10) (by norm_num : (0 : ℝ) ≤ 3)]
        norm_num
      have hdiv : Real.pi / sqrt 3 ≤ Real.pi / (17 / 10) := by
        exact div_le_div_of_nonneg_left Real.pi_pos.le (by norm_num) hsqrt
      have hnum : Real.pi / (17 / 10) < (3.15 : ℝ) / (17 / 10) := by
        exact div_lt_div_of_pos_right pi_lt_d2 (by norm_num)
      have hsmall : (3.15 : ℝ) / (17 / 10) < 2 := by norm_num
      have hhalf : (2 : ℝ) ≤ 1 + Real.pi / 2 := by linarith [two_le_pi]
      have hlog0 : 0 ≤ log (Real.pi / 2) := log_nonneg (by linarith [two_le_pi])
      have hcoeff : 1 + Real.pi / 2 ≤ 1 + Real.pi * log (Real.pi / 2) + Real.pi / 2 := by
        nlinarith [hlog0, Real.pi_pos]
      have hone : (1 : ℝ) ≤ 1 + |log (1 - k)| := by
        linarith [abs_nonneg (log (1 - k))]
      have hpi : Real.pi / sqrt 3 ≤ 1 + Real.pi / 2 := by
        linarith [hdiv, hnum, hsmall, hhalf]
      nlinarith [hpi, hcoeff, hone, Real.pi_pos]
    exact (ellipK_le_half hk0 hk).trans hconst
  · push Not at hk
    have hlog := ellipK_le_log hk.le hk1
    have hδ : sqrt (1 - k ^ 2) ≥ sqrt (1 - k) := by
      refine sqrt_le_sqrt ?_
      nlinarith
    have hcmp : log (Real.pi / (2 * sqrt (1 - k ^ 2))) ≤
        log (Real.pi / 2) + (1 / 2) * |log (1 - k)| := by
      have hpos : 0 < sqrt (1 - k) := sqrt_pos.mpr (by linarith)
      have hδpos : 0 < sqrt (1 - k ^ 2) := sqrt_pos.mpr (by nlinarith)
      have hle : Real.pi / (2 * sqrt (1 - k ^ 2)) ≤ Real.pi / (2 * sqrt (1 - k)) :=
        div_le_div_of_nonneg_left (by linarith [pi_pos]) (mul_pos two_pos hpos)
          (mul_le_mul_of_nonneg_left hδ two_pos.le)
      have hlogle := log_le_log (div_pos (by linarith [pi_pos]) (mul_pos two_pos hδpos)) hle
      have hsplit : log (Real.pi / (2 * sqrt (1 - k))) =
          log (Real.pi / 2) - log (sqrt (1 - k)) := by
        have hrewrite : Real.pi / (2 * sqrt (1 - k)) = (Real.pi / 2) / sqrt (1 - k) := by
          field_simp
        rw [hrewrite, log_div (by linarith [pi_pos]) (by positivity : sqrt (1 - k) ≠ 0)]
      have hsqrt : log (sqrt (1 - k)) = (1 / 2) * log (1 - k) := by
        rw [log_sqrt (by linarith)]
        ring
      have habs : |log (1 - k)| = -log (1 - k) := by
        rw [abs_of_nonpos (log_nonpos (by linarith) (by linarith))]
      linarith [hlogle, hsplit, hsqrt, habs]
    have hlin : 1 + Real.pi * log (Real.pi / (2 * sqrt (1 - k ^ 2))) ≤
        (1 + Real.pi * log (Real.pi / 2) + Real.pi / 2) * (1 + |log (1 - k)|) := by
      set L := log (Real.pi / (2 * sqrt (1 - k ^ 2)))
      set A := log (Real.pi / 2)
      set t := |log (1 - k)|
      have hL : L ≤ A + (1 / 2) * t := hcmp
      have hA : 0 ≤ A := log_nonneg (by linarith [two_le_pi])
      have ht : 0 ≤ t := abs_nonneg _
      have hstep : 1 + Real.pi * L ≤ 1 + Real.pi * (A + (1 / 2) * t) := by
        linarith [mul_le_mul_of_nonneg_left hL Real.pi_pos.le]
      have hrest : 1 + Real.pi * (A + (1 / 2) * t) ≤
          (1 + Real.pi * A + Real.pi / 2) * (1 + t) := by
        have lhs : 1 + Real.pi * (A + (1 / 2) * t) = 1 + Real.pi * A + Real.pi * t / 2 := by ring
        have rhs : (1 + Real.pi * A + Real.pi / 2) * (1 + t) =
            1 + Real.pi * A + Real.pi / 2 + t + Real.pi * A * t + Real.pi * t / 2 := by ring
        have hnonneg : 0 ≤ Real.pi / 2 + t + Real.pi * A * t := by
          have hπ : 0 ≤ Real.pi / 2 := by linarith [pi_pos]
          have hAt : 0 ≤ Real.pi * A * t := mul_nonneg (mul_nonneg Real.pi_pos.le hA) ht
          linarith
        rw [lhs, rhs]
        linarith [hnonneg]
      linarith [hstep, hrest]
    exact hlog.trans hlin

lemma continuousAt_ellipK {k0 : ℝ} (hk0 : 0 ≤ k0) (hk1 : k0 < 1) : ContinuousAt ellipK k0 := by
  have hkb : k0 < (1 + k0) / 2 := by linarith
  have hb1 : (1 + k0) / 2 < 1 := by linarith
  set b : ℝ := (1 + k0) / 2
  refine continuousAt_of_dominated_interval (a := 0) (b := Real.pi / 2)
      (F := fun k θ => ellipKIntegrand k θ)
      (bound := fun _ => (sqrt (1 - b ^ 2))⁻¹) ?_ ?_ intervalIntegrable_const ?_
  · refine Eventually.of_forall fun k => ?_
    unfold ellipKIntegrand
    fun_prop
  · filter_upwards [Ioo_mem_nhds (show -b < k0 by linarith) hkb] with k hk
    refine ae_of_all _ fun θ _hθ => ?_
    have hkabs : |k| < b := abs_lt.mpr hk
    have hrad : sqrt (1 - b ^ 2) ≤ sqrt (1 - k ^ 2 * sin θ ^ 2) := by
      refine sqrt_le_sqrt ?_
      have hsin : sin θ ^ 2 ≤ 1 := by
        have h := sin_sq_add_cos_sq θ
        nlinarith [sq_nonneg (cos θ)]
      have hbpos : 0 < b := by linarith
      have hk2 : k ^ 2 < b ^ 2 := (sq_lt_sq).2 <| by
        simpa [abs_of_pos hbpos] using hkabs
      have hprod : k ^ 2 * sin θ ^ 2 ≤ k ^ 2 := by
        simpa using mul_le_mul_of_nonneg_left hsin (sq_nonneg k)
      linarith
    have hpos : 0 < sqrt (1 - b ^ 2) := sqrt_pos.mpr (by nlinarith)
    have hinv : ellipKIntegrand k θ ≤ (sqrt (1 - b ^ 2))⁻¹ := by
      simpa [one_div, ellipKIntegrand] using one_div_le_one_div_of_le hpos hrad
    rw [Real.norm_of_nonneg (by unfold ellipKIntegrand; positivity)]
    exact hinv
  · refine ae_of_all _ fun θ _hθ => ?_
    have hne : sqrt (1 - k0 ^ 2 * sin θ ^ 2) ≠ 0 :=
      ne_of_gt (sqrt_pos.mpr (ellip_radicand_pos hk0 hk1))
    refine ContinuousAt.inv₀ ?_ hne
    refine ContinuousAt.sqrt ?_
    fun_prop

lemma continuousOn_ellipK : ContinuousOn ellipK (Ico 0 1) :=
  fun k0 hk0 => (continuousAt_ellipK hk0.1 hk0.2).continuousWithinAt

lemma integrableOn_ellipK_pow :
    IntegrableOn (fun k : ℝ => ellipK k ^ 3) (Ico 0 1) := by
  have hmeas : AEStronglyMeasurable (fun k : ℝ => ellipK k ^ 3) (volume.restrict (Ico 0 1)) :=
    (continuousOn_ellipK.pow 3).aestronglyMeasurable measurableSet_Ico
  let B : ℝ := 1 + Real.pi * log (Real.pi / 2) + Real.pi / 2
  have hB : 0 ≤ B := by
    have : 0 ≤ log (Real.pi / 2) := log_nonneg (by linarith [two_le_pi])
    positivity
  have hdom : IntegrableOn (fun k : ℝ => (B * (1 + |log (1 - k)|)) ^ 3) (Ico 0 1) := by
    have hcompact : IntegrableOn (fun k : ℝ => (B * (1 + |log (1 - k)|)) ^ 3) (Icc 0 (1 / 2)) := by
      refine ContinuousOn.integrableOn_compact isCompact_Icc ?_
      refine ContinuousOn.pow (continuousOn_const.mul (continuousOn_const.add ?_)) 3
      refine ContinuousOn.abs ?_
      refine ContinuousOn.log (continuousOn_const.sub continuousOn_id) ?_
      intro k hk
      exact ne_of_gt (show 0 < 1 - k by linarith [hk.2])
    have htail : IntegrableOn (fun k : ℝ => (B * (1 + |log (1 - k)|)) ^ 3) (Ioo (1 / 2) 1) := by
      have hmul : IntegrableOn (fun k : ℝ => B ^ 3 * (1 + |log (1 - k)|) ^ 3) (Ioo (1 / 2) 1) :=
        integrableOn_ellip_majorant.const_mul _
      simpa [mul_pow] using hmul
    refine (hcompact.union htail).mono_set ?_
    intro k hk
    rcases le_or_gt k (1 / 2) with hkle | hkgt
    · exact Or.inl ⟨hk.1, hkle⟩
    · exact Or.inr ⟨hkgt, hk.2⟩
  refine hdom.mono' hmeas ?_
  filter_upwards [ae_restrict_mem measurableSet_Ico] with k hk
  have hle := ellipK_majorized hk.1 hk.2
  have hnonneg : 0 ≤ ellipK k := by
    unfold ellipK
    refine integral_nonneg_of_forall (by linarith [pi_pos]) ?_
    intro θ
    unfold ellipKIntegrand
    exact inv_nonneg.mpr (sqrt_nonneg _)
  have hpow : ellipK k ^ 3 ≤ (B * (1 + |log (1 - k)|)) ^ 3 :=
    pow_le_pow_left₀ hnonneg hle 3
  simpa [Real.norm_of_nonneg (pow_nonneg hnonneg 3)] using hpow

lemma integrableOn_ellipK2E :
    IntegrableOn (fun k : ℝ => ellipK k ^ 2 * ellipE k) (Ico 0 1) := by
  have hmeas : AEStronglyMeasurable (fun k : ℝ => ellipK k ^ 2 * ellipE k)
      (volume.restrict (Ico 0 1)) := by
    have hK : ContinuousOn ellipK (Ico 0 1) := continuousOn_ellipK
    have hE : ContinuousOn ellipE (Ico 0 1) := by
      intro k0 hk0
      let b : ℝ := (1 + k0) / 2
      have hcont : ContinuousAt ellipE k0 := by
        refine continuousAt_of_dominated_interval (a := 0) (b := Real.pi / 2)
          (F := fun k θ => ellipEIntegrand k θ) (bound := fun _ => 1)
          (Eventually.of_forall fun k => by
            unfold ellipEIntegrand
            fun_prop)
          ?_ intervalIntegrable_const ?_
        · refine Eventually.of_forall fun k => ?_
          refine ae_of_all _ fun θ _ => ?_
          have hle : ellipEIntegrand k θ ≤ 1 := by
            simpa [ellipEIntegrand, mul_pow] using
              sqrt_le_one.mpr (sub_le_self _ (sq_nonneg (k * sin θ)))
          rw [Real.norm_of_nonneg (by unfold ellipEIntegrand; exact sqrt_nonneg _)]
          exact hle
        · refine ae_of_all _ fun θ _ => ?_
          unfold ellipEIntegrand
          fun_prop
      exact hcont.continuousWithinAt
    exact ((hK.pow 2).mul hE).aestronglyMeasurable measurableSet_Ico
  have hdom : IntegrableOn (fun k : ℝ => (Real.pi / 2) * ellipK k ^ 2) (Ico 0 1) := by
    have hcube : IntegrableOn (fun k : ℝ => ellipK k ^ 3) (Ico 0 1) := integrableOn_ellipK_pow
    -- `K^2` is dominated by `1 + K^3` because `t^2 ≤ 1 + t^3` for `t ≥ 0`.
    have hsq : IntegrableOn (fun k : ℝ => 1 + ellipK k ^ 3) (Ico 0 1) := by
      have hone : IntegrableOn (fun _ : ℝ => (1 : ℝ)) (Ico 0 1) := integrableOn_const
      exact hone.add hcube
    have hmul := hsq.const_mul (Real.pi / 2)
    refine hmul.mono' ?_ ?_
    · exact ((continuousOn_ellipK.pow 2).const_smul (Real.pi / 2)).aestronglyMeasurable measurableSet_Ico
    · filter_upwards [ae_restrict_mem measurableSet_Ico] with k hk
      have hnonneg : 0 ≤ ellipK k := by
        unfold ellipK
        refine integral_nonneg_of_forall (by linarith [pi_pos]) ?_
        intro θ
        exact inv_nonneg.mpr (sqrt_nonneg _)
      have ht : ellipK k ^ 2 ≤ 1 + ellipK k ^ 3 := by nlinarith [sq_nonneg (ellipK k - 1)]
      have hpi : 0 ≤ Real.pi / 2 := by linarith [pi_nonneg]
      simpa [Real.norm_of_nonneg (mul_nonneg hpi (pow_nonneg hnonneg 2)), abs_of_nonneg hpi] using
        mul_le_mul_of_nonneg_left ht hpi
  refine hdom.mono' hmeas ?_
  filter_upwards [ae_restrict_mem measurableSet_Ico] with k hk
  have hK : 0 ≤ ellipK k := by
    unfold ellipK
    refine integral_nonneg_of_forall (by linarith [pi_pos]) ?_
    intro θ
    exact inv_nonneg.mpr (sqrt_nonneg _)
  have hE : ellipE k ≤ Real.pi / 2 := ellipE_le hk.1 hk.2
  have hEnonneg : 0 ≤ ellipE k := by
    unfold ellipE
    refine integral_nonneg_of_forall (by linarith [pi_pos]) ?_
    intro θ
    exact sqrt_nonneg _
  have hmul : ellipK k ^ 2 * ellipE k ≤ (Real.pi / 2) * ellipK k ^ 2 := by
    calc
      ellipK k ^ 2 * ellipE k ≤ ellipK k ^ 2 * (Real.pi / 2) :=
        mul_le_mul_of_nonneg_left hE (pow_nonneg hK 2)
      _ = (Real.pi / 2) * ellipK k ^ 2 := by ring
  simpa [Real.norm_of_nonneg (mul_nonneg (pow_nonneg hK 2) hEnonneg)] using hmul

/-- `∫_0^1 K(k)³ dk`. -/
@[expose] noncomputable def ellipticK3Target : ℝ :=
  ∫ k in Ico (0 : ℝ) 1, ellipK k ^ 3

/-- `∫_0^1 K(k)² E(k) dk`. -/
@[expose] noncomputable def ellipticK2ETarget : ℝ :=
  ∫ k in Ico (0 : ℝ) 1, ellipK k ^ 2 * ellipE k

end HorizonMath.Analysis
