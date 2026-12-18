/-
Logarithmic Mahler measure of `x³ + y³ + 1 - 5xy`.

Rogers' normalization is the integral over the unit cube of the torus,

  `m(P) = ∫_{[0,1]²} log |P(e^{2π i t}, e^{2π i s})| dt ds`.

On the unit torus `|x³ + y³ + 1| ≤ 3 < 5 = |5xy|`, so `|Q₅| ≥ 2`. The integrand
is continuous on a compact square of finite measure, hence integrable, and the
integral is not the junk value `0`.
-/
module

public import Mathlib.Analysis.Complex.Exponential
public import Mathlib.Analysis.SpecialFunctions.Log.Basic
public import Mathlib.MeasureTheory.Function.LocallyIntegrable
public import Mathlib.MeasureTheory.Integral.DominatedConvergence

public section

namespace HorizonMath.Analysis

open MeasureTheory Set Complex

/-- Point `e^{2π i t}` on the unit circle. -/
@[expose] noncomputable def torusPoint (t : ℝ) : ℂ :=
  Complex.exp (2 * Real.pi * Complex.I * t)

/-- `Q₅` evaluated on the unit torus. -/
@[expose] noncomputable def mahlerPolynomial (t s : ℝ) : ℂ :=
  let x := torusPoint t
  let y := torusPoint s
  x ^ 3 + y ^ 3 + 1 - 5 * x * y

lemma torusPoint_norm (t : ℝ) : ‖torusPoint t‖ = 1 := by
  simp [torusPoint, Complex.norm_exp, Complex.mul_I_im]

lemma mahlerPolynomial_norm_ge (t s : ℝ) : 2 ≤ ‖mahlerPolynomial t s‖ := by
  set x := torusPoint t
  set y := torusPoint s
  have hx : ‖x‖ = 1 := torusPoint_norm t
  have hy : ‖y‖ = 1 := torusPoint_norm s
  have hsum : ‖x ^ 3 + y ^ 3 + 1‖ ≤ 3 := by
    calc
      ‖x ^ 3 + y ^ 3 + 1‖ ≤ ‖x ^ 3‖ + ‖y ^ 3‖ + ‖(1 : ℂ)‖ := norm_add₃_le
      _ = ‖x‖ ^ 3 + ‖y‖ ^ 3 + 1 := by simp [norm_pow]
      _ = 3 := by simp [hx, hy]; norm_num
  have hprod : ‖(5 : ℂ) * x * y‖ = 5 := by
    simp [norm_mul, hx, hy, Complex.norm_real, abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 5)]
  have hpoly : mahlerPolynomial t s = -((5 : ℂ) * x * y - (x ^ 3 + y ^ 3 + 1)) := by
    simp [mahlerPolynomial, x, y]
  have hdiff : (2 : ℝ) ≤ ‖(5 : ℂ) * x * y‖ - ‖x ^ 3 + y ^ 3 + 1‖ := by
    linarith
  exact hdiff.trans <| (norm_sub_norm_le ((5 : ℂ) * x * y) (x ^ 3 + y ^ 3 + 1)).trans_eq
    (by rw [hpoly, norm_neg])

/-- Integrand of the logarithmic Mahler measure. -/
@[expose] noncomputable def mahlerIntegrand (p : ℝ × ℝ) : ℝ :=
  Real.log ‖mahlerPolynomial p.1 p.2‖

lemma continuous_mahlerIntegrand : Continuous mahlerIntegrand := by
  have hpoly : Continuous fun p : ℝ × ℝ => mahlerPolynomial p.1 p.2 := by
    unfold mahlerPolynomial torusPoint
    fun_prop
  have hnorm : Continuous fun p : ℝ × ℝ => ‖mahlerPolynomial p.1 p.2‖ := hpoly.norm
  refine Real.continuousOn_log.comp_continuous hnorm ?_
  intro p
  exact ne_of_gt (lt_of_lt_of_le (by norm_num : (0 : ℝ) < 2) (mahlerPolynomial_norm_ge p.1 p.2))

lemma mahlerIntegrand_abs_le (p : ℝ × ℝ) : ‖mahlerIntegrand p‖ ≤ Real.log 8 := by
  have hge : 2 ≤ ‖mahlerPolynomial p.1 p.2‖ := mahlerPolynomial_norm_ge p.1 p.2
  have hle : ‖mahlerPolynomial p.1 p.2‖ ≤ 8 := by
    set x := torusPoint p.1
    set y := torusPoint p.2
    have hx : ‖x‖ = 1 := torusPoint_norm p.1
    have hy : ‖y‖ = 1 := torusPoint_norm p.2
    calc
      ‖mahlerPolynomial p.1 p.2‖ = ‖x ^ 3 + y ^ 3 + 1 - 5 * x * y‖ := by
        simp [mahlerPolynomial, x, y]
      _ ≤ ‖x ^ 3 + y ^ 3 + 1‖ + ‖(5 : ℂ) * x * y‖ := norm_sub_le _ _
      _ ≤ ‖x ^ 3‖ + ‖y ^ 3‖ + ‖(1 : ℂ)‖ + ‖(5 : ℂ) * x * y‖ := by
        gcongr
        exact norm_add₃_le
      _ = 8 := by
        simp [norm_pow, norm_mul, hx, hy, Complex.norm_real, abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 5)]
        norm_num
  have hlog : Real.log ‖mahlerPolynomial p.1 p.2‖ ≤ Real.log 8 :=
    Real.log_le_log (by linarith) hle
  have hpos : 0 ≤ Real.log ‖mahlerPolynomial p.1 p.2‖ :=
    Real.log_nonneg (by linarith)
  simpa [mahlerIntegrand, Real.norm_of_nonneg hpos] using hlog

lemma intervalIntegrable_mahler_inner (t : ℝ) :
    IntervalIntegrable (fun s : ℝ => mahlerIntegrand (t, s)) volume 0 1 := by
  refine Continuous.intervalIntegrable ?_ 0 1
  exact continuous_mahlerIntegrand.comp (continuous_const.prodMk continuous_id)

lemma continuous_mahler_outer :
    Continuous fun t : ℝ => ∫ s in (0 : ℝ)..1, mahlerIntegrand (t, s) := by
  refine intervalIntegral.continuous_of_dominated_interval
    (bound := fun _ => Real.log 8)
    (fun t => (continuous_mahlerIntegrand.comp (continuous_const.prodMk continuous_id)).aestronglyMeasurable)
    (fun t => ae_of_all _ fun s _ => mahlerIntegrand_abs_le (t, s))
    (Continuous.intervalIntegrable continuous_const 0 1)
    (ae_of_all _ fun s _ => continuous_mahlerIntegrand.comp (continuous_id.prodMk continuous_const))

/-- Logarithmic Mahler measure `m(x³ + y³ + 1 - 5xy)`, as an iterated integral over `[0,1]²`. -/
@[expose] noncomputable def mahlerTarget : ℝ :=
  ∫ t in (0 : ℝ)..1, ∫ s in (0 : ℝ)..1, mahlerIntegrand (t, s)

end HorizonMath.Analysis
