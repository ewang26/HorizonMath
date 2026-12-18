/-
Closed-form expressions for HorizonMath's Lean verification mode.

A solution is not a bare real number. It is a term of the deep embedding `Expr`,
interpreted by `eval`, whose constructors are restricted by a per-problem
`Language`. The locked statement is

  `∃ e, Allowed language e ∧ eval (fun _ => 0) e = target`.

`Allowed` is decidable by kernel reduction. An operation or constant that is
absent from the problem's language makes `Allowed` false, so it cannot appear
in a kernel-checked witness. `sorry`, custom axioms, and `native_decide` are
rejected separately by the verification harness.

The embedding is large enough for the tier-0 closed forms:

* `eulerMascheroni` and `catalan` (`∑ (-1)^n / (2n+1)^2`);
* `polylog` (`Li_s(z) = ∑_{n≥1} z^n / n^s`), `hurwitzZeta` (`ζ(s,a) = ∑_{n≥0} (n+a)^{-s}`),
  `clausenSin` / `clausenCos` (`∑ sin(nθ)/n^s` and `∑ cos(nθ)/n^s`), and
  `ti2` (`Ti₂(x) = ∑_{n≥0} (-1)^n x^{2n+1} / (2n+1)^2`, the inverse-tangent integral
  on `|x| ≤ 1`);
* `hyper`, the generalized hypergeometric series `₄F₃`,
  `₄F₃(a1,a2,a3,a4; b1,b2,b3; z) = ∑ (a1)_n(a2)_n(a3)_n(a4)_n / ((b1)_n(b2)_n(b3)_n n!) z^n`.
  Fixed arity keeps `Allowed` structurally recursive, so `decide` still reduces in the kernel.

A series is interpreted by `∑'`. That equals the mathematical sum on the nose when
the summand is summable, which is the case for every series used by a genuine
closed form below (absolute convergence for `|z| < 1`, and at `z = 1` when the
parameter gap is positive). Outside the disk of convergence `∑'` is the junk
value `0`, and `Allowed` still rejects an operation the problem did not permit.
-/
module

public import Mathlib.Algebra.BigOperators.Group.List.Basic
public import Mathlib.Analysis.PSeries
public import Mathlib.Analysis.SpecialFunctions.Gamma.Basic
public import Mathlib.Analysis.SpecialFunctions.Log.Basic
public import Mathlib.Analysis.SpecialFunctions.Pow.Real
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
public import Mathlib.NumberTheory.Harmonic.EulerMascheroni
public import Mathlib.NumberTheory.LSeries.RiemannZeta
public import Mathlib.Topology.Algebra.InfiniteSum.Basic

public section

namespace HorizonMath.ClosedForm

/-- Named constants that may be permitted by a problem language. -/
inductive NamedConst where
  | pi
  | e
  | eulerMascheroni
  | catalan
  deriving DecidableEq, Repr, BEq, Inhabited

/-- Every operation the embedding knows how to interpret.

Problems do not have to permit all of them. A problem `Language` lists the
operations that may occur in a witness. `hyper` is not unary or binary: it is
the head of the `Expr.hyper` constructor.
-/
inductive Op where
  | neg
  | abs
  | sqrt
  | exp
  | log
  | sin
  | cos
  | gamma
  | zeta
  | ti2
  | add
  | sub
  | mul
  | div
  | pow
  | polylog
  | hurwitzZeta
  | clausenSin
  | clausenCos
  | hyper
  deriving DecidableEq, Repr, BEq, Inhabited

/-- Unary operations. Binary names and `hyper` are rejected by `Allowed`. -/
@[expose] def Op.isUnary : Op → Bool
  | .neg | .abs | .sqrt | .exp | .log | .sin | .cos | .gamma | .zeta | .ti2 => true
  | .add | .sub | .mul | .div | .pow | .polylog | .hurwitzZeta | .clausenSin
      | .clausenCos | .hyper => false

/-- Binary operations. Unary names and `hyper` are rejected by `Allowed`. -/
@[expose] def Op.isBinary : Op → Bool
  | .add | .sub | .mul | .div | .pow | .polylog | .hurwitzZeta | .clausenSin | .clausenCos => true
  | .neg | .abs | .sqrt | .exp | .log | .sin | .cos | .gamma | .zeta | .ti2 | .hyper => false

/-- Per-problem allowlist for closed forms.

`rationals = true` permits rational literals. `constants`, `variables`, and
`operations` are the only non-rational symbols a witness may use. Infinite
sums, integrals, and any other operator outside `Op` are not even representable.
-/
structure Language where
  rationals : Bool
  constants : List NamedConst
  /-- Names of variables the problem permits. Empty for constant closed forms. -/
  varNames : List String
  operations : List Op
  deriving Repr, BEq, Inhabited

/-- Deep embedding of a closed-form expression.

`hyper a1 a2 a3 a4 b1 b2 b3 z` is `₄F₃(a1,a2,a3,a4; b1,b2,b3; z)`.
-/
inductive Expr where
  | rational : ℚ → Expr
  | const : NamedConst → Expr
  | var : String → Expr
  | unary : Op → Expr → Expr
  | binary : Op → Expr → Expr → Expr
  | hyper : Expr → Expr → Expr → Expr → Expr → Expr → Expr → Expr → Expr
  deriving Repr, Inhabited

/-- An expression uses only symbols permitted by `L`. -/
@[expose] def Allowed (L : Language) : Expr → Prop
  | .rational _ => L.rationals = true
  | .const c => c ∈ L.constants
  | .var s => s ∈ L.varNames
  | .unary op e => op ∈ L.operations ∧ op.isUnary = true ∧ Allowed L e
  | .binary op a b =>
      op ∈ L.operations ∧ op.isBinary = true ∧ Allowed L a ∧ Allowed L b
  | .hyper a1 a2 a3 a4 b1 b2 b3 z =>
      Op.hyper ∈ L.operations ∧ Allowed L a1 ∧ Allowed L a2 ∧ Allowed L a3 ∧ Allowed L a4 ∧
        Allowed L b1 ∧ Allowed L b2 ∧ Allowed L b3 ∧ Allowed L z

/-- Decidable list membership from `DecidableEq`, reduced by the kernel. -/
@[expose] def listMemDec {α : Type} [DecidableEq α] (a : α) :
    (as : List α) → Decidable (a ∈ as)
  | [] => isFalse (fun h => by cases h)
  | b :: bs =>
    if h : a = b then
      isTrue (by subst h; exact List.Mem.head bs)
    else
      match listMemDec a bs with
      | isTrue hmem => isTrue (List.Mem.tail b hmem)
      | isFalse hn =>
        isFalse (fun hmem => by
          cases hmem with
          | head => exact h rfl
          | tail _ h' => exact hn h')

/-- Conjunction of two kernel-reducible decisions. `And` is right-associative, so folding
this keeps the proof of a parameter list a right-nested tuple. -/
def decAnd {p q : Prop} : Decidable p → Decidable q → Decidable (p ∧ q)
  | isTrue hp, isTrue hq => isTrue ⟨hp, hq⟩
  | isFalse hp, _ => isFalse fun h => hp h.1
  | _, isFalse hq => isFalse fun h => hq h.2

/-- Kernel-reducible decision procedure for `Allowed`.

`decide` reduces this in the kernel. `native_decide` is not required, and the
verification harness rejects it.
-/
@[expose] def allowedDec (L : Language) (e : Expr) : Decidable (Allowed L e) :=
  match e with
  | .rational _ =>
    if h : L.rationals = true then isTrue h else isFalse h
  | .const c => listMemDec c L.constants
  | .var s => listMemDec s L.varNames
  | .unary op e =>
    match listMemDec op L.operations, allowedDec L e with
    | isFalse hmem, _ => isFalse (fun h => hmem h.1)
    | _, isFalse hnot => isFalse (fun h => hnot h.2.2)
    | isTrue hmem, isTrue hok =>
      if hu : op.isUnary = true then
        isTrue ⟨hmem, hu, hok⟩
      else
        isFalse (fun h => hu h.2.1)
  | .binary op a b =>
    match listMemDec op L.operations, allowedDec L a, allowedDec L b with
    | isFalse hmem, _, _ => isFalse (fun h => hmem h.1)
    | _, isFalse hnot, _ => isFalse (fun h => hnot h.2.2.1)
    | _, _, isFalse hnot => isFalse (fun h => hnot h.2.2.2)
    | isTrue hmem, isTrue ha, isTrue hb =>
      if hbin : op.isBinary = true then
        isTrue ⟨hmem, hbin, ha, hb⟩
      else
        isFalse (fun h => hbin h.2.1)
  | .hyper a1 a2 a3 a4 b1 b2 b3 z =>
    match listMemDec Op.hyper L.operations with
    | isFalse hmem => isFalse fun h => hmem h.1
    | isTrue hmem =>
      match decAnd (allowedDec L a1)
          (decAnd (allowedDec L a2)
            (decAnd (allowedDec L a3)
              (decAnd (allowedDec L a4)
                (decAnd (allowedDec L b1)
                  (decAnd (allowedDec L b2)
                    (decAnd (allowedDec L b3) (allowedDec L z))))))) with
      | isFalse hnot => isFalse fun h => hnot h.2
      | isTrue hok => isTrue ⟨hmem, hok⟩

instance allowedDecidable (L : Language) (e : Expr) : Decidable (Allowed L e) :=
  allowedDec L e

/-- Variable assignment. Constant problems use the zero environment. -/
abbrev Env := String → ℝ

/-- Rising factorial `(a)_n`. -/
@[expose] def pochhammer (a : ℝ) : ℕ → ℝ
  | 0 => 1
  | n + 1 => pochhammer a n * (a + n)

/-- General term of `ₚF_q`. A vanishing denominator rising factorial makes the
term `0` in `ℝ`; the tier-0 parameters never hit that case. -/
@[expose] noncomputable def hyperTerm (a b : List ℝ) (z : ℝ) (n : ℕ) : ℝ :=
  (a.map (fun t => pochhammer t n)).prod /
      ((b.map (fun t => pochhammer t n)).prod * (n.factorial : ℝ)) * z ^ n

/-- Generalized hypergeometric series `ₚF_q(a; b; z)`. -/
@[expose] noncomputable def hypergeometric (a b : List ℝ) (z : ℝ) : ℝ :=
  ∑' n : ℕ, hyperTerm a b z n

/-- Summand `(-1)^n / (2n+1)^2` of Catalan's constant. -/
@[expose] noncomputable def catalanTerm (n : ℕ) : ℝ :=
  (-1 : ℝ) ^ n / (2 * (n : ℝ) + 1) ^ 2

lemma summable_catalanTerm : Summable catalanTerm := by
  have hsq : Summable (fun n : ℕ => (1 : ℝ) / (n : ℝ) ^ 2) :=
    (Real.summable_one_div_nat_pow (p := 2)).2 (by decide)
  have hshift : Summable (fun n : ℕ => (1 : ℝ) / ((n : ℝ) + 1) ^ 2) := by
    simpa [Nat.cast_add, Nat.cast_one] using
      (summable_nat_add_iff (f := fun n : ℕ => (1 : ℝ) / (n : ℝ) ^ 2) 1).2 hsq
  refine Summable.of_norm_bounded hshift ?_
  intro n
  have hbase : (n : ℝ) + 1 ≤ 2 * (n : ℝ) + 1 := by linarith
  have hsq : ((n : ℝ) + 1) ^ 2 ≤ (2 * (n : ℝ) + 1) ^ 2 :=
    pow_le_pow_left₀ (by positivity) hbase 2
  have hnorm : ‖catalanTerm n‖ = 1 / (2 * (n : ℝ) + 1) ^ 2 := by
    have hpos : (0 : ℝ) < 2 * (n : ℝ) + 1 := by positivity
    simp [catalanTerm, abs_of_pos hpos]
  rw [hnorm]
  exact one_div_le_one_div_of_le (a := ((n : ℝ) + 1) ^ 2) (b := (2 * (n : ℝ) + 1) ^ 2)
    (by positivity) hsq

/-- Catalan's constant `G = ∑_{n≥0} (-1)^n / (2n+1)^2`. -/
@[expose] noncomputable def catalanConstant : ℝ :=
  ∑' n : ℕ, catalanTerm n

/-- Interpret a closed-form expression as a real number.

Ill-arity uses of an operation evaluate to `0`. `Allowed` rejects those terms,
so a successful witness never depends on the junk clause. Series (`polylog`,
`hurwitzZeta`, `clausenSin`, `clausenCos`, `ti2`, `hyper`) are `∑'`, hence the
mathematical sum whenever the general term is summable.
-/
@[expose] noncomputable def eval (env : Env) : Expr → ℝ
  | .rational q => q
  | .const .pi => Real.pi
  | .const .e => Real.exp 1
  | .const .eulerMascheroni => Real.eulerMascheroniConstant
  | .const .catalan => catalanConstant
  | .var name => env name
  | .unary op e =>
      let x := eval env e
      match op with
      | .neg => -x
      | .abs => |x|
      | .sqrt => Real.sqrt x
      | .exp => Real.exp x
      | .log => Real.log x
      | .sin => Real.sin x
      | .cos => Real.cos x
      | .gamma => Real.Gamma x
      | .zeta => (riemannZeta (x : ℂ)).re
      | .ti2 => ∑' n : ℕ, (-1 : ℝ) ^ n * x ^ (2 * n + 1) / (2 * (n : ℝ) + 1) ^ 2
      | .add | .sub | .mul | .div | .pow | .polylog | .hurwitzZeta | .clausenSin
          | .clausenCos | .hyper => 0
  | .binary op a b =>
      let x := eval env a
      let y := eval env b
      match op with
      | .add => x + y
      | .sub => x - y
      | .mul => x * y
      | .div => x / y
      | .pow => x ^ y
      | .polylog => ∑' n : ℕ, y ^ (n + 1) / (n + 1 : ℝ) ^ x
      | .hurwitzZeta => ∑' n : ℕ, 1 / ((n : ℝ) + y) ^ x
      | .clausenSin => ∑' n : ℕ, Real.sin ((n + 1 : ℝ) * y) / (n + 1 : ℝ) ^ x
      | .clausenCos => ∑' n : ℕ, Real.cos ((n + 1 : ℝ) * y) / (n + 1 : ℝ) ^ x
      | .neg | .abs | .sqrt | .exp | .log | .sin | .cos | .gamma | .zeta | .ti2 | .hyper => 0
  | .hyper a1 a2 a3 a4 b1 b2 b3 z =>
      hypergeometric
        [eval env a1, eval env a2, eval env a3, eval env a4]
        [eval env b1, eval env b2, eval env b3]
        (eval env z)

@[simp] theorem eval_rational (env : Env) (q : ℚ) :
    eval env (.rational q) = (q : ℝ) := rfl

@[simp] theorem eval_pi (env : Env) :
    eval env (.const .pi) = Real.pi := rfl

@[simp] theorem eval_e (env : Env) :
    eval env (.const .e) = Real.exp 1 := rfl

@[simp] theorem eval_eulerMascheroni (env : Env) :
    eval env (.const .eulerMascheroni) = Real.eulerMascheroniConstant := rfl

@[simp] theorem eval_catalan (env : Env) :
    eval env (.const .catalan) = catalanConstant := rfl

@[simp] theorem eval_var (env : Env) (name : String) :
    eval env (.var name) = env name := rfl

@[simp] theorem eval_neg (env : Env) (e : Expr) :
    eval env (.unary .neg e) = -eval env e := rfl

@[simp] theorem eval_abs (env : Env) (e : Expr) :
    eval env (.unary .abs e) = |eval env e| := rfl

@[simp] theorem eval_sqrt (env : Env) (e : Expr) :
    eval env (.unary .sqrt e) = Real.sqrt (eval env e) := rfl

@[simp] theorem eval_exp (env : Env) (e : Expr) :
    eval env (.unary .exp e) = Real.exp (eval env e) := rfl

@[simp] theorem eval_log (env : Env) (e : Expr) :
    eval env (.unary .log e) = Real.log (eval env e) := rfl

@[simp] theorem eval_sin (env : Env) (e : Expr) :
    eval env (.unary .sin e) = Real.sin (eval env e) := rfl

@[simp] theorem eval_cos (env : Env) (e : Expr) :
    eval env (.unary .cos e) = Real.cos (eval env e) := rfl

@[simp] theorem eval_gamma (env : Env) (e : Expr) :
    eval env (.unary .gamma e) = Real.Gamma (eval env e) := rfl

@[simp] theorem eval_zeta (env : Env) (e : Expr) :
    eval env (.unary .zeta e) = (riemannZeta ((eval env e) : ℂ)).re := rfl

@[simp] theorem eval_add (env : Env) (a b : Expr) :
    eval env (.binary .add a b) = eval env a + eval env b := rfl

@[simp] theorem eval_sub (env : Env) (a b : Expr) :
    eval env (.binary .sub a b) = eval env a - eval env b := rfl

@[simp] theorem eval_mul (env : Env) (a b : Expr) :
    eval env (.binary .mul a b) = eval env a * eval env b := rfl

@[simp] theorem eval_div (env : Env) (a b : Expr) :
    eval env (.binary .div a b) = eval env a / eval env b := rfl

@[simp] theorem eval_pow (env : Env) (a b : Expr) :
    eval env (.binary .pow a b) = (eval env a ^ eval env b) := rfl

namespace CF

@[expose] def rat (q : ℚ) : Expr := .rational q
@[expose] def pi : Expr := .const .pi
@[expose] def e : Expr := .const .e
@[expose] def eulerMascheroni : Expr := .const .eulerMascheroni
@[expose] def catalan : Expr := .const .catalan
@[expose] def sqrt (a : Expr) : Expr := .unary .sqrt a
@[expose] def neg (a : Expr) : Expr := .unary .neg a
@[expose] def abs (a : Expr) : Expr := .unary .abs a
@[expose] def exp (a : Expr) : Expr := .unary .exp a
@[expose] def log (a : Expr) : Expr := .unary .log a
@[expose] def sin (a : Expr) : Expr := .unary .sin a
@[expose] def cos (a : Expr) : Expr := .unary .cos a
@[expose] def gamma (a : Expr) : Expr := .unary .gamma a
@[expose] def zeta (a : Expr) : Expr := .unary .zeta a
@[expose] def ti2 (a : Expr) : Expr := .unary .ti2 a
@[expose] def add (a b : Expr) : Expr := .binary .add a b
@[expose] def sub (a b : Expr) : Expr := .binary .sub a b
@[expose] def mul (a b : Expr) : Expr := .binary .mul a b
@[expose] def div (a b : Expr) : Expr := .binary .div a b
@[expose] def pow (a b : Expr) : Expr := .binary .pow a b
@[expose] def polylog (s z : Expr) : Expr := .binary .polylog s z
@[expose] def hurwitzZeta (s a : Expr) : Expr := .binary .hurwitzZeta s a
@[expose] def clausenSin (s θ : Expr) : Expr := .binary .clausenSin s θ
@[expose] def clausenCos (s θ : Expr) : Expr := .binary .clausenCos s θ
@[expose] def hyper (a1 a2 a3 a4 b1 b2 b3 z : Expr) : Expr :=
  .hyper a1 a2 a3 a4 b1 b2 b3 z

end CF

/-- Zero environment used by constant-valued problems. -/
@[expose] def zeroEnv : Env := fun _ => 0

/-- Locked proposition for a constant closed form.

The witness is an expression, not a real. `C` itself is not a valid witness
unless it is the interpretation of an allowed expression.
-/
@[expose] def Statement (L : Language) (target : ℝ) : Prop :=
  ∃ e : Expr, Allowed L e ∧ eval zeroEnv e = target

end HorizonMath.ClosedForm
