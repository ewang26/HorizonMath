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
-/
module

public import Mathlib.Analysis.SpecialFunctions.Gamma.Basic
public import Mathlib.Analysis.SpecialFunctions.Log.Basic
public import Mathlib.Analysis.SpecialFunctions.Pow.Real
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
public import Mathlib.NumberTheory.LSeries.RiemannZeta

public section

namespace HorizonMath.ClosedForm

/-- Named constants that may be permitted by a problem language. -/
inductive NamedConst where
  | pi
  | e
  deriving DecidableEq, Repr, BEq, Inhabited

/-- Every operation the embedding knows how to interpret.

Problems do not have to permit all of them. A problem `Language` lists the
operations that may occur in a witness.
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
  | add
  | sub
  | mul
  | div
  | pow
  deriving DecidableEq, Repr, BEq, Inhabited

/-- Unary operations. Binary names are rejected by `Allowed`. -/
@[expose] def Op.isUnary : Op → Bool
  | .neg | .abs | .sqrt | .exp | .log | .sin | .cos | .gamma | .zeta => true
  | .add | .sub | .mul | .div | .pow => false

/-- Binary operations. Unary names are rejected by `Allowed`. -/
@[expose] def Op.isBinary : Op → Bool
  | .add | .sub | .mul | .div | .pow => true
  | .neg | .abs | .sqrt | .exp | .log | .sin | .cos | .gamma | .zeta => false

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

/-- Deep embedding of a closed-form expression. -/
inductive Expr where
  | rational : ℚ → Expr
  | const : NamedConst → Expr
  | var : String → Expr
  | unary : Op → Expr → Expr
  | binary : Op → Expr → Expr → Expr
  deriving Repr, BEq, Inhabited

/-- An expression uses only symbols permitted by `L`. -/
@[expose] def Allowed (L : Language) : Expr → Prop
  | .rational _ => L.rationals = true
  | .const c => c ∈ L.constants
  | .var s => s ∈ L.varNames
  | .unary op e => op ∈ L.operations ∧ op.isUnary = true ∧ Allowed L e
  | .binary op a b =>
      op ∈ L.operations ∧ op.isBinary = true ∧ Allowed L a ∧ Allowed L b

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

instance allowedDecidable (L : Language) (e : Expr) : Decidable (Allowed L e) :=
  allowedDec L e

/-- Variable assignment. Constant problems use the zero environment. -/
abbrev Env := String → ℝ

/-- Interpret a closed-form expression as a real number.

Ill-arity uses of an operation (a binary name in `unary`, or the reverse)
evaluate to `0`. `Allowed` rejects those terms, so a successful witness never
depends on the junk clause.
-/
@[expose] noncomputable def eval (env : Env) : Expr → ℝ
  | .rational q => q
  | .const .pi => Real.pi
  | .const .e => Real.exp 1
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
      | .add | .sub | .mul | .div | .pow => 0
  | .binary op a b =>
      let x := eval env a
      let y := eval env b
      match op with
      | .add => x + y
      | .sub => x - y
      | .mul => x * y
      | .div => x / y
      | .pow => x ^ y
      | .neg | .abs | .sqrt | .exp | .log | .sin | .cos | .gamma | .zeta => 0

@[simp] theorem eval_rational (env : Env) (q : ℚ) :
    eval env (.rational q) = (q : ℝ) := rfl

@[simp] theorem eval_pi (env : Env) :
    eval env (.const .pi) = Real.pi := rfl

@[simp] theorem eval_e (env : Env) :
    eval env (.const .e) = Real.exp 1 := rfl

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
@[expose] def sqrt (a : Expr) : Expr := .unary .sqrt a
@[expose] def neg (a : Expr) : Expr := .unary .neg a
@[expose] def abs (a : Expr) : Expr := .unary .abs a
@[expose] def exp (a : Expr) : Expr := .unary .exp a
@[expose] def log (a : Expr) : Expr := .unary .log a
@[expose] def sin (a : Expr) : Expr := .unary .sin a
@[expose] def cos (a : Expr) : Expr := .unary .cos a
@[expose] def gamma (a : Expr) : Expr := .unary .gamma a
@[expose] def zeta (a : Expr) : Expr := .unary .zeta a
@[expose] def add (a b : Expr) : Expr := .binary .add a b
@[expose] def sub (a b : Expr) : Expr := .binary .sub a b
@[expose] def mul (a b : Expr) : Expr := .binary .mul a b
@[expose] def div (a b : Expr) : Expr := .binary .div a b
@[expose] def pow (a b : Expr) : Expr := .binary .pow a b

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
