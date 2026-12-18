/-
Reference proof that `π² / 6` is an allowed closed form for the Basel series.
-/
module

public import HorizonMath.Problems.Basel
public import Mathlib.Analysis.SpecialFunctions.Pow.Real
public import Mathlib.Topology.Algebra.InfiniteSum.NatInt

public section

open HorizonMath.ClosedForm
open HorizonMath.Problems.Basel

lemma target_eq_pi_sq_div_six : target = Real.pi ^ 2 / 6 := by
  unfold target
  have hs : Summable (fun n : ℕ => (1 : ℝ) / (n : ℝ) ^ 2) := hasSum_zeta_two.summable
  have h := hs.sum_add_tsum_nat_add 1
  simp only [Finset.range_one, Finset.sum_singleton] at h
  have h0 : (1 : ℝ) / ((0 : ℕ) : ℝ) ^ 2 = 0 := by simp
  rw [h0, zero_add] at h
  have hshift :
      (∑' i : ℕ, (1 : ℝ) / ((i + 1 : ℕ) : ℝ) ^ 2)
        = ∑' i : ℕ, (1 : ℝ) / ((i : ℝ) + 1) ^ 2 := by
    refine tsum_congr fun i => ?_
    congr 1
    rw [Nat.cast_add, Nat.cast_one]
  rw [← hshift, h]
  exact hasSum_zeta_two.tsum_eq

@[expose] def witness : Expr :=
  CF.div (CF.pow CF.pi (CF.rat 2)) (CF.rat 6)

theorem solution : Allowed language witness ∧ eval zeroEnv witness = target := by
  constructor
  · unfold witness
    decide
  · unfold witness
    simp only [CF.div, CF.pow, CF.pi, CF.rat, eval_div, eval_pow, eval_pi, eval_rational]
    rw [target_eq_pi_sq_div_six]
    rw [Rat.cast_ofNat (α := ℝ) 2, Rat.cast_ofNat (α := ℝ) 6]
    rw [Real.rpow_two]
