/-
Fourth moment of the Airy function of the first kind.

The prompt defines
`Ai(x) = π⁻¹ ∫_0^∞ cos(t³/3 + x t) dt`
as an improper Riemann integral. For `x ≥ 0` the phase derivative `t² + x` is
positive for `t > 0`, and one integration by parts bounds the tail by
`3 / (A² + x)`. The improper integral therefore converges, and `Ai⁴` is
dominated by an integrable function on `[0, ∞)`.
-/
module

public import Mathlib.Analysis.Calculus.Deriv.Basic
public import Mathlib.Analysis.SpecialFunctions.ImproperIntegrals
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv
public import Mathlib.MeasureTheory.Constructions.BorelSpace.Metrizable
public import Mathlib.MeasureTheory.Function.LocallyIntegrable
public import Mathlib.MeasureTheory.Integral.IntervalIntegral.IntegrationByParts
public import Mathlib.Topology.MetricSpace.Pseudo.Basic
public import Mathlib.Topology.UniformSpace.Cauchy

public section

namespace HorizonMath.Analysis

open Filter intervalIntegral MeasureTheory Real Set
open scoped Topology

/-- Phase of the Airy integral. -/
@[expose] noncomputable def airyPhase (x t : ℝ) : ℝ :=
  t ^ 3 / 3 + x * t

/-- Phase derivative `t² + x`. -/
@[expose] noncomputable def airyPhaseDeriv (x t : ℝ) : ℝ :=
  t ^ 2 + x

lemma hasDerivAt_airyPhase (x t : ℝ) :
    HasDerivAt (airyPhase x) (airyPhaseDeriv x t) t := by
  unfold airyPhase airyPhaseDeriv
  have hcube : HasDerivAt (fun s : ℝ => s ^ 3) (3 * t ^ 2) t := hasDerivAt_pow 3 t
  have hdiv : HasDerivAt (fun s : ℝ => s ^ 3 / 3) (t ^ 2) t := by
    convert hcube.div_const 3 using 1
    ring
  have hlin : HasDerivAt (fun s : ℝ => x * s) x t := by
    simpa using (hasDerivAt_id t).const_mul x
  convert hdiv.add hlin using 1 <;> ring

/-- Partial Airy integral up to `T`. -/
@[expose] noncomputable def airyPartial (x T : ℝ) : ℝ :=
  ∫ t in (0 : ℝ)..T, cos (airyPhase x t)

lemma airy_tail_bound {x A B : ℝ} (hx : 0 ≤ x) (hA : 0 ≤ A) (hAB : A ≤ B)
    (hdenA : 0 < A ^ 2 + x) :
    |∫ t in A..B, cos (airyPhase x t)| ≤ 3 / (A ^ 2 + x) := by
  let u : ℝ → ℝ := fun t => (airyPhaseDeriv x t)⁻¹
  let v : ℝ → ℝ := fun t => sin (airyPhase x t)
  let u' : ℝ → ℝ := fun t => -((2 * t) / (airyPhaseDeriv x t) ^ 2)
  let v' : ℝ → ℝ := fun t => airyPhaseDeriv x t * cos (airyPhase x t)
  have hden_pos : ∀ t, A ≤ t → 0 < airyPhaseDeriv x t := by
    intro t ht
    unfold airyPhaseDeriv
    nlinarith [sq_nonneg t, hx, hA, hdenA]
  have hu : ∀ t ∈ Ioo A B, HasDerivAt u (u' t) t := by
    intro t ht
    have hderiv : HasDerivAt (airyPhaseDeriv x) (2 * t) t := by
      unfold airyPhaseDeriv
      convert ((hasDerivAt_pow 2 t).add (hasDerivAt_const t x)) using 1
      · ring
    have hinv := hderiv.inv (hden_pos t ht.1.le).ne'
    unfold u u' airyPhaseDeriv
    convert hinv using 1
    · ext s
      rfl
    · simp [airyPhaseDeriv, neg_div, pow_two]
  have hv : ∀ t ∈ Ioo A B, HasDerivAt v (v' t) t := by
    intro t ht
    simpa [v, v', mul_comm] using (hasDerivAt_airyPhase x t).sin
  have hucont : ContinuousOn u (uIcc A B) := by
    unfold u airyPhaseDeriv
    refine ContinuousOn.inv₀ (by fun_prop) ?_
    intro t ht
    rw [uIcc_of_le hAB] at ht
    exact (hden_pos t ht.1).ne'
  have hvcont : ContinuousOn v (uIcc A B) := by
    unfold v airyPhase
    fun_prop
  have hu'int : IntervalIntegrable u' volume A B := by
    refine ContinuousOn.intervalIntegrable ?_
    unfold u' airyPhaseDeriv
    refine ContinuousOn.neg (ContinuousOn.div (by fun_prop) (by fun_prop) ?_)
    intro t ht
    rw [uIcc_of_le hAB] at ht
    exact pow_ne_zero 2 (hden_pos t ht.1).ne'
  have hv'int : IntervalIntegrable v' volume A B := by
    refine ContinuousOn.intervalIntegrable ?_
    unfold v' airyPhase airyPhaseDeriv
    fun_prop
  have huIoo : ∀ t ∈ Ioo (min A B) (max A B), HasDerivAt u (u' t) t := by
    simpa [min_eq_left hAB, max_eq_right hAB] using hu
  have hvIoo : ∀ t ∈ Ioo (min A B) (max A B), HasDerivAt v (v' t) t := by
    simpa [min_eq_left hAB, max_eq_right hAB] using hv
  have hibp := integral_mul_deriv_eq_deriv_mul_of_hasDerivAt hucont hvcont huIoo hvIoo hu'int hv'int
  have hident : ∀ t ∈ Icc A B, u t * v' t = cos (airyPhase x t) := by
    intro t ht
    have hpos := hden_pos t ht.1
    unfold u v' airyPhaseDeriv
    have hnz : t ^ 2 + x ≠ 0 := by
      simpa [airyPhaseDeriv] using hpos.ne'
    exact inv_mul_cancel_left₀ hnz (cos (airyPhase x t))
  have hint : ∫ t in A..B, cos (airyPhase x t) =
      u B * v B - u A * v A - ∫ t in A..B, u' t * v t := by
    rw [← hibp]
    refine integral_congr ?_
    intro t ht
    rw [uIcc_of_le hAB] at ht
    exact (hident t ht).symm
  have hu_pos : ∀ t, A ≤ t → 0 < u t := by
    intro t ht
    exact inv_pos.mpr (hden_pos t ht)
  have hu_anti : ∀ t, A ≤ t → u t ≤ u A := by
    intro t ht
    have hden : airyPhaseDeriv x A ≤ airyPhaseDeriv x t := by
      unfold airyPhaseDeriv
      nlinarith [sq_nonneg A, sq_nonneg t, ht]
    simpa [u, one_div] using one_div_le_one_div_of_le (hden_pos A le_rfl) hden
  have hboundary : |u B * v B - u A * v A| ≤ 2 * u A := by
    have hsin : ∀ t, |v t| ≤ 1 := fun t => by
      simpa [v] using abs_sin_le_one (airyPhase x t)
    have habs : |u B * v B| ≤ u B := by
      rw [abs_mul, abs_of_pos (hu_pos B hAB)]
      nlinarith [hsin B, hu_pos B hAB]
    have habsA : |u A * v A| ≤ u A := by
      rw [abs_mul, abs_of_pos (hu_pos A le_rfl)]
      nlinarith [hsin A, hu_pos A le_rfl]
    have hub : u B ≤ u A := hu_anti B hAB
    calc
      |u B * v B - u A * v A| ≤ |u B * v B| + |u A * v A| := abs_sub _ _
      _ ≤ u B + u A := add_le_add habs habsA
      _ ≤ u A + u A := by linarith
      _ = 2 * u A := by ring
  have hinterior : |∫ t in A..B, u' t * v t| ≤ u A := by
    have habs : |∫ t in A..B, u' t * v t| ≤ ∫ t in A..B, |u' t * v t| :=
      abs_integral_le_integral_abs hAB
    have hpoint : ∀ t ∈ Icc A B, |u' t * v t| ≤ -u' t := by
      intro t ht
      have hvabs : |v t| ≤ 1 := by simpa [v] using abs_sin_le_one (airyPhase x t)
      have hu'nonpos : u' t ≤ 0 := by
        unfold u' airyPhaseDeriv
        have hnum : 0 ≤ 2 * t := by nlinarith [ht.1, hA]
        have hden : 0 ≤ (t ^ 2 + x) ^ 2 := sq_nonneg _
        exact neg_nonpos.mpr (div_nonneg hnum hden)
      rw [abs_mul]
      have : |u' t| = -u' t := abs_of_nonpos hu'nonpos
      nlinarith [mul_le_mul_of_nonneg_left hvabs (abs_nonneg (u' t)), this]
    have hintle : ∫ t in A..B, |u' t * v t| ≤ ∫ t in A..B, -u' t := by
      refine integral_mono_on hAB ?_ ?_ hpoint
      · refine ContinuousOn.intervalIntegrable ?_
        refine ContinuousOn.abs (ContinuousOn.mul ?_ ?_)
        · unfold u' airyPhaseDeriv
          refine ContinuousOn.neg (ContinuousOn.div (by fun_prop) (by fun_prop) ?_)
          intro t ht
          rw [uIcc_of_le hAB] at ht
          exact pow_ne_zero 2 (hden_pos t ht.1).ne'
        · unfold v airyPhase
          fun_prop
      · refine ContinuousOn.intervalIntegrable ?_
        refine ContinuousOn.neg ?_
        unfold u' airyPhaseDeriv
        refine ContinuousOn.neg (ContinuousOn.div (by fun_prop) (by fun_prop) ?_)
        intro t ht
        rw [uIcc_of_le hAB] at ht
        exact pow_ne_zero 2 (hden_pos t ht.1).ne'
    have hftc : ∫ t in A..B, u' t = u B - u A := by
      refine integral_eq_sub_of_hasDerivAt_of_le hAB ?_ ?_ hu'int
      · unfold u airyPhaseDeriv
        refine ContinuousOn.inv₀ (by fun_prop) ?_
        intro t ht
        exact (hden_pos t ht.1).ne'
      · intro t ht
        exact hu t ht
    have hneg : ∫ t in A..B, -u' t = u A - u B := by
      rw [intervalIntegral.integral_neg, hftc]
      ring
    have hub : 0 ≤ u A - u B := by linarith [hu_anti B hAB]
    calc
      |∫ t in A..B, u' t * v t| ≤ ∫ t in A..B, |u' t * v t| := habs
      _ ≤ ∫ t in A..B, -u' t := hintle
      _ = u A - u B := hneg
      _ ≤ u A := by linarith [hu_pos B hAB]
  rw [hint]
  have huA : u A = 1 / (A ^ 2 + x) := by simp [u, airyPhaseDeriv, one_div]
  calc
    |u B * v B - u A * v A - ∫ t in A..B, u' t * v t|
        ≤ |u B * v B - u A * v A| + |∫ t in A..B, u' t * v t| := abs_sub _ _
    _ ≤ 2 * u A + u A := add_le_add hboundary hinterior
    _ = 3 * u A := by ring
    _ = 3 / (A ^ 2 + x) := by rw [huA]; ring

lemma airyPartial_tendsto (x : ℝ) (hx : 0 ≤ x) :
    ∃ L, Tendsto (airyPartial x) atTop (𝓝 L) := by
  have hCauchy : Cauchy (atTop.map (airyPartial x)) := by
    rw [Metric.cauchy_iff]
    refine ⟨inferInstance, ?_⟩
    intro ε hε
    obtain ⟨T0, hT0, hTε⟩ : ∃ T0 : ℝ, 1 ≤ T0 ∧ 6 / T0 < ε := by
      refine ⟨max 1 (7 / ε), le_max_left _ _, ?_⟩
      have hden : 0 < max 1 (7 / ε) := by positivity
      have hle : 6 / max 1 (7 / ε) ≤ 6 / (7 / ε) := by
        exact div_le_div_of_nonneg_left (by norm_num) (by positivity) (le_max_right _ _)
      have hsmall : 6 / (7 / ε) < ε := by
        field_simp
        nlinarith [hε]
      exact lt_of_le_of_lt hle hsmall
    refine ⟨airyPartial x '' Ici T0, ?_, ?_⟩
    · rw [mem_map]
      exact mem_of_superset (Ici_mem_atTop T0) (subset_preimage_image _ _)
    · intro y hy z hz
      rcases hy with ⟨S, hS, rfl⟩
      rcases hz with ⟨R, hR, rfl⟩
      have htail : ∀ {C D}, T0 ≤ C → C ≤ D → |airyPartial x D - airyPartial x C| ≤ 3 / C := by
        intro C D hC hCD
        have hdiff : airyPartial x D - airyPartial x C = ∫ t in C..D, cos (airyPhase x t) := by
          unfold airyPartial
          have hleft : IntervalIntegrable (fun t => cos (airyPhase x t)) volume 0 C := by
            refine ContinuousOn.intervalIntegrable ?_
            unfold airyPhase
            fun_prop
          have hright : IntervalIntegrable (fun t => cos (airyPhase x t)) volume C D := by
            refine ContinuousOn.intervalIntegrable ?_
            unfold airyPhase
            fun_prop
          have hadd := integral_add_adjacent_intervals hleft hright
          rw [← hadd]
          abel
        rw [hdiff]
        have hbound := airy_tail_bound hx (by linarith [hT0, hC]) hCD
          (by nlinarith [sq_nonneg C, hx, hT0, hC])
        have hCpos : 0 < C := by linarith [hT0, hC]
        have hden : C ≤ C ^ 2 + x := by nlinarith [sq_nonneg C, hx, hT0, hC]
        have hcmp : 3 / (C ^ 2 + x) ≤ 3 / C :=
          div_le_div_of_nonneg_left (by norm_num) hCpos hden
        exact hbound.trans hcmp
      have hT0pos : (0 : ℝ) < T0 := by linarith
      rcases le_total S R with hSR | hRS
      · have hle := htail hS hSR
        have hT : 3 / T0 ≤ 6 / T0 :=
          div_le_div_of_nonneg_right (by norm_num : (3 : ℝ) ≤ 6) hT0pos.le
        have hSle : T0 ≤ S := hS
        have hSden : 3 / S ≤ 3 / T0 :=
          div_le_div_of_nonneg_left (by norm_num : (0 : ℝ) ≤ 3) hT0pos hSle
        have hdist : dist (airyPartial x S) (airyPartial x R) ≤ 6 / T0 := by
          calc
            dist (airyPartial x S) (airyPartial x R)
                = |airyPartial x R - airyPartial x S| := by
                  rw [dist_eq_norm, Real.norm_eq_abs, abs_sub_comm]
            _ ≤ 3 / S := hle
            _ ≤ 3 / T0 := hSden
            _ ≤ 6 / T0 := hT
        exact hdist.trans_lt hTε
      · have hle := htail hR hRS
        have hT : 3 / T0 ≤ 6 / T0 :=
          div_le_div_of_nonneg_right (by norm_num : (3 : ℝ) ≤ 6) hT0pos.le
        have hRle : T0 ≤ R := hR
        have hRden : 3 / R ≤ 3 / T0 :=
          div_le_div_of_nonneg_left (by norm_num : (0 : ℝ) ≤ 3) hT0pos hRle
        have hdist : dist (airyPartial x S) (airyPartial x R) ≤ 6 / T0 := by
          calc
            dist (airyPartial x S) (airyPartial x R)
                = |airyPartial x S - airyPartial x R| := by
                  rw [dist_eq_norm, Real.norm_eq_abs]
            _ ≤ 3 / R := hle
            _ ≤ 3 / T0 := hRden
            _ ≤ 6 / T0 := hT
        exact hdist.trans_lt hTε
  exact CompleteSpace.complete hCauchy

/-- `Ai(x) = π⁻¹ lim_{T→∞} ∫_0^T cos(t³/3 + x t) dt`. -/
@[expose] noncomputable def airyAi (x : ℝ) : ℝ :=
  (Real.pi)⁻¹ * limUnder atTop (airyPartial x)

lemma tendsto_airyPartial (x : ℝ) (hx : 0 ≤ x) :
    Tendsto (airyPartial x) atTop (𝓝 (Real.pi * airyAi x)) := by
  have hlim := tendsto_nhds_limUnder (airyPartial_tendsto x hx)
  rw [show limUnder atTop (airyPartial x) = Real.pi * airyAi x by
    rw [airyAi, ← mul_assoc, mul_inv_cancel₀ Real.pi_ne_zero, one_mul]] at hlim
  exact hlim

lemma abs_cos_integral_le_length {x a b : ℝ} (hab : a ≤ b) :
    |∫ t in a..b, cos (airyPhase x t)| ≤ b - a := by
  have hle := abs_integral_le_integral_abs hab (f := fun t => cos (airyPhase x t)) (μ := volume)
  have hcos : ∫ t in a..b, |cos (airyPhase x t)| ≤ ∫ t in a..b, 1 := by
    refine integral_mono_on hab ?_ intervalIntegrable_const ?_
    · refine ContinuousOn.intervalIntegrable ?_
      unfold airyPhase
      fun_prop
    · intro t _
      exact abs_cos_le_one _
  have hconst : ∫ t in a..b, (1 : ℝ) = b - a := by
    rw [intervalIntegral.integral_const, smul_eq_mul, mul_one]
  linarith

lemma airyPartial_abs_le {x T : ℝ} (hx : 0 ≤ x) (hT : 1 ≤ T) : |airyPartial x T| ≤ 4 := by
  have hsplit : airyPartial x T =
      (∫ t in (0 : ℝ)..1, cos (airyPhase x t)) + ∫ t in (1 : ℝ)..T, cos (airyPhase x t) := by
    unfold airyPartial
    have hleft : IntervalIntegrable (fun t => cos (airyPhase x t)) volume 0 1 := by
      refine ContinuousOn.intervalIntegrable ?_
      unfold airyPhase
      fun_prop
    have hright : IntervalIntegrable (fun t => cos (airyPhase x t)) volume 1 T := by
      refine ContinuousOn.intervalIntegrable ?_
      unfold airyPhase
      fun_prop
    rw [← integral_add_adjacent_intervals hleft hright]
  have hhead := abs_cos_integral_le_length (x := x) (by norm_num : (0 : ℝ) ≤ 1)
  have htail := airy_tail_bound hx (by norm_num : (0 : ℝ) ≤ 1) hT (by nlinarith)
  have hcmp : 3 / (1 ^ 2 + x) ≤ 3 := by
    have hden : (1 : ℝ) ≤ 1 ^ 2 + x := by
      simp [sq]
      linarith [hx]
    have hcmp' : 3 / (1 ^ 2 + x) ≤ 3 / 1 :=
      div_le_div_of_nonneg_left (by norm_num : (0 : ℝ) ≤ 3) (by positivity) hden
    simpa using hcmp'
  have htail' : |∫ t in (1 : ℝ)..T, cos (airyPhase x t)| ≤ 3 := htail.trans hcmp
  calc
    |airyPartial x T| = |(∫ t in (0 : ℝ)..1, cos (airyPhase x t)) +
        ∫ t in (1 : ℝ)..T, cos (airyPhase x t)| := by rw [hsplit]
    _ ≤ |∫ t in (0 : ℝ)..1, cos (airyPhase x t)| +
        |∫ t in (1 : ℝ)..T, cos (airyPhase x t)| := abs_add_le _ _
    _ ≤ (1 - 0) + 3 := add_le_add hhead htail'
    _ = 4 := by ring

lemma airyAi_abs_le {x : ℝ} (hx : 0 ≤ x) : |airyAi x| ≤ 4 / Real.pi := by
  have htend := tendsto_airyPartial x hx
  have hmem : Real.pi * airyAi x ∈ Icc (-4) 4 := by
    refine isClosed_Icc.mem_of_tendsto htend ?_
    filter_upwards [Ici_mem_atTop (1 : ℝ)] with T hT
    rw [mem_Icc]
    exact abs_le.mp (airyPartial_abs_le hx hT)
  have hπ : 0 < Real.pi := pi_pos
  rw [abs_le]
  constructor
  · refine le_of_mul_le_mul_right ?_ hπ
    calc
      -(4 / Real.pi) * Real.pi = -((4 / Real.pi) * Real.pi) := by ring
      _ = -4 := by rw [div_mul_cancel₀ _ hπ.ne']
      _ ≤ Real.pi * airyAi x := hmem.1
      _ = airyAi x * Real.pi := by ring
  · rw [le_div_iff₀ hπ, mul_comm]
    exact hmem.2

lemma airyAi_bound_large {x : ℝ} (hx : 1 ≤ x) : |airyAi x| ≤ 3 / (Real.pi * x) := by
  have htend := tendsto_airyPartial x (by linarith)
  have hpartial : ∀ T, 0 ≤ T → |airyPartial x T| ≤ 3 / x := by
    intro T hT
    simpa [airyPartial] using
      airy_tail_bound (by linarith : 0 ≤ x) (by linarith : (0 : ℝ) ≤ 0) hT (by nlinarith)
  have hmem : Real.pi * airyAi x ∈ Icc (-(3 / x)) (3 / x) := by
    refine isClosed_Icc.mem_of_tendsto htend ?_
    filter_upwards [Ici_mem_atTop (0 : ℝ)] with T hT
    rw [mem_Icc]
    exact abs_le.mp (hpartial T hT)
  have hπ : 0 < Real.pi := pi_pos
  have hxpos : 0 < x := by linarith
  have hden : 0 < Real.pi * x := mul_pos hπ hxpos
  rw [abs_le]
  constructor
  · refine le_of_mul_le_mul_right ?_ hden
    have h := hmem.1
    have hmul := mul_le_mul_of_nonneg_right h hxpos.le
    have hcancel : -(3 / x) * x = -3 := by field_simp
    have hstart : -(3 / (Real.pi * x)) * (Real.pi * x) = -3 := by field_simp
    have hcomm : (Real.pi * airyAi x) * x = airyAi x * (Real.pi * x) := by ring
    linarith [hmul, hcancel, hstart, hcomm]
  · rw [le_div_iff₀ hden]
    have h := hmem.2
    rw [le_div_iff₀ hxpos] at h
    linarith

lemma measurable_airyPartial (T : ℝ) : Measurable fun x => airyPartial x T := by
  have hcont : Continuous fun x => airyPartial x T := by
    by_cases hT : T = 0
    · simpa [airyPartial, hT, integral_same] using continuous_const
    refine continuous_of_dominated_interval (a := 0) (b := T)
      (F := fun x t => cos (airyPhase x t)) (bound := fun _ => 1) ?_ ?_ intervalIntegrable_const ?_
    · intro x
      unfold airyPhase
      fun_prop
    · intro x
      refine ae_of_all _ fun t _ => ?_
      simpa [Real.norm_eq_abs] using abs_cos_le_one (airyPhase x t)
    · refine ae_of_all _ fun t _ => ?_
      unfold airyPhase
      fun_prop
  exact hcont.measurable

lemma integrableOn_airyAi_pow : IntegrableOn (fun x : ℝ => airyAi x ^ 4) (Ici 0) := by
  have hseq : AEMeasurable (fun x : ℝ => Real.pi * airyAi x) (volume.restrict (Ici 0)) := by
    refine aemeasurable_of_tendsto_metrizable_ae'
      (f := fun n x => airyPartial x (n : ℝ))
      (g := fun x => Real.pi * airyAi x) ?_ ?_
    · intro n
      exact (measurable_airyPartial (n : ℝ)).aemeasurable.mono_measure
        Measure.restrict_le_self
    · filter_upwards [ae_restrict_mem measurableSet_Ici] with x hx
      exact (tendsto_airyPartial x hx).comp tendsto_natCast_atTop_atTop
  have hmeas : AEStronglyMeasurable (fun x : ℝ => airyAi x ^ 4) (volume.restrict (Ici 0)) := by
    have hAi : AEMeasurable airyAi (volume.restrict (Ici 0)) := by
      have hmul := hseq.const_mul (Real.pi)⁻¹
      convert hmul using 2
      unfold airyAi
      conv_rhs => rw [← mul_assoc, inv_mul_cancel₀ Real.pi_ne_zero, one_mul]
    exact (hAi.pow_const 4).aestronglyMeasurable
  have hsmall : IntegrableOn (fun _ : ℝ => (4 / Real.pi) ^ 4) (Icc 0 1) := by
    refine ContinuousOn.integrableOn_compact isCompact_Icc continuousOn_const
  have hlarge : IntegrableOn (fun x : ℝ => (3 / Real.pi) ^ 4 * x ^ (-4 : ℝ)) (Ioi 1) := by
    exact (integrableOn_Ioi_rpow_of_lt (by norm_num : (-4 : ℝ) < -1) one_pos).const_mul _
  let dom : ℝ → ℝ := fun x =>
    if x ≤ 1 then (4 / Real.pi) ^ 4 else (3 / Real.pi) ^ 4 * x ^ (-4 : ℝ)
  have hdom : IntegrableOn dom (Ici 0) := by
    have hpiece1 : IntegrableOn dom (Icc 0 1) := by
      refine hsmall.congr_fun (fun x hx => ?_) measurableSet_Icc
      simp [dom, hx.2]
    have hpiece2 : IntegrableOn dom (Ioi 1) := by
      refine hlarge.congr_fun (fun x hx => ?_) measurableSet_Ioi
      simp [dom, not_le.mpr hx]
    have hunion : Icc (0 : ℝ) 1 ∪ Ioi 1 = Ici 0 := by
      ext x
      simp only [mem_union, mem_Icc, mem_Ioi, mem_Ici]
      constructor
      · rintro (⟨hx0, _⟩ | hx)
        · exact hx0
        · have hx1 : (1 : ℝ) < x := hx
          linarith
      · intro hx0
        by_cases hxe : x ≤ 1
        · exact Or.inl ⟨hx0, hxe⟩
        · exact Or.inr (lt_of_not_ge hxe)
    simpa [hunion] using hpiece1.union hpiece2
  refine hdom.mono' hmeas ?_
  filter_upwards [ae_restrict_mem measurableSet_Ici] with x hx
  by_cases hxe : x ≤ 1
  · rw [show dom x = (4 / Real.pi) ^ 4 by simp [dom, hxe], Real.norm_of_nonneg (by positivity)]
    have habs := airyAi_abs_le hx
    have hpow : |airyAi x| ^ 4 ≤ (4 / Real.pi) ^ 4 := by
      have hnonneg : 0 ≤ |airyAi x| := abs_nonneg _
      exact pow_le_pow_left₀ hnonneg habs 4
    have hnn : 0 ≤ airyAi x ^ 4 := by positivity
    rw [← abs_of_nonneg hnn, abs_pow]
    exact hpow
  · rw [show dom x = (3 / Real.pi) ^ 4 * x ^ (-4 : ℝ) by simp [dom, hxe],
      Real.norm_of_nonneg (by positivity)]
    have hx1 : 1 ≤ x := le_of_not_ge hxe
    have habs := airyAi_bound_large hx1
    have hpow : |airyAi x| ^ 4 ≤ (3 / (Real.pi * x)) ^ 4 := by
      exact pow_le_pow_left₀ (abs_nonneg _) habs 4
    have hx0 : (0 : ℝ) ≤ x := by linarith
    have hscale : (3 / (Real.pi * x)) ^ 4 = (3 / Real.pi) ^ 4 * x ^ (-4 : ℝ) := by
      calc
        (3 / (Real.pi * x)) ^ 4 = 3 ^ 4 / (Real.pi * x) ^ 4 := by rw [div_pow]
        _ = 3 ^ 4 / (Real.pi ^ 4 * x ^ 4) := by rw [mul_pow]
        _ = (3 ^ 4 / Real.pi ^ 4) * (x ^ 4)⁻¹ := by field_simp
        _ = (3 / Real.pi) ^ 4 * (x ^ 4)⁻¹ := by rw [← div_pow]
        _ = (3 / Real.pi) ^ 4 * x ^ (-4 : ℝ) := by
          have hinv : (x ^ (4 : ℝ))⁻¹ = x ^ (-4 : ℝ) := by
            rw [← Real.rpow_neg hx0 (y := (4 : ℝ))]
          simpa using congrArg (fun t => (3 / Real.pi) ^ 4 * t) hinv
    have hnn : 0 ≤ airyAi x ^ 4 := by positivity
    rw [← abs_of_nonneg hnn, abs_pow]
    exact hpow.trans (le_of_eq hscale)

/-- `a₄ = ∫_0^∞ Ai(x)⁴ dx`. -/
@[expose] noncomputable def airyTarget : ℝ :=
  ∫ x in Ici (0 : ℝ), airyAi x ^ 4

end HorizonMath.Analysis
