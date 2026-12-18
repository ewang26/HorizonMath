/-
Kernel-level checker for a HorizonMath closed-form submission.

The command `#horizon_check solution <statement> <module>` elaborates after the
submission has been imported, so every declaration has already been kernel-checked.
It then rejects the submission unless all of the following hold:

* `witness` is an `@[expose] def` of type `Expr` whose value is a concrete closed
  form. Every `ℕ`, `ℤ`, or `ℚ` argument (`Expr.rational`, and any numeric
  parameter of `pow`, `zeta`, `polylog`, `hurwitzZeta`, `clausenSin`,
  `clausenCos`, or `hyper`) is a syntactic numeral literal: `0`, `1`, `-3`,
  `5/2`, and the same forms built by `OfNat`, `Neg`, and division. A term such
  as `Matrix.det`, `Finset.sum`, or `Classical.choose` is rejected even if it
  would compute.
* `solution` proves `Allowed language witness ∧ eval zeroEnv witness = target`
  for that exposed definition. A non-constructive proof of `∃ e, …` does not
  exhibit a witness, so it is rejected.
* The only axioms reachable from the submission module are `propext`,
  `Classical.choice`, and `Quot.sound`. That rules out `sorry` / `admit`
  (`sorryAx`), custom axioms, and `native_decide` / `bv_decide` (which add a
  fresh axiom; older Lean builds used `Lean.ofReduceBool` and `Lean.trustCompiler`).
* The submission module declares no `axiom` and applies `implemented_by` to
  no declaration.
* Direct imports stay inside Mathlib, its supporting packages, `HorizonMath.ClosedForm`,
  and the single locked problem module.
-/
module

public meta import Lean.Compiler.ImplementedByAttr
public meta import Lean.Elab.Command
public meta import Lean.Util.CollectAxioms

public section

open Lean Meta Elab Command

namespace HorizonMath.Verify

/-- Axioms admitted in a kernel-checked classical proof. -/
meta def standardAxioms : Array Name := #[`propext, `Classical.choice, `Quot.sound]

meta def jsonEscape (s : String) : String :=
  let s := s.replace "\\" "\\\\"
  let s := s.replace "\"" "\\\""
  let s := s.replace "\n" "\\n"
  let s := s.replace "\r" "\\r"
  "\"" ++ s ++ "\""

meta def namesJson (names : Array Name) : String :=
  let parts := names.toList.map fun n => jsonEscape n.toString
  "[" ++ ", ".intercalate parts ++ "]"

meta def emit (ok : Bool) (reason : String) (axioms : Array Name) : IO Unit := do
  let line :=
    "{\"ok\": " ++ (if ok then "true" else "false") ++
    ", \"reason\": " ++ jsonEscape reason ++
    ", \"axioms\": " ++ namesJson axioms ++ "}"
  IO.println s!"HORIZON_RESULT {line}"

meta def importAllowed (problemModule submissionModule mod : Name) : Bool :=
  let s := mod.toString
  s == "HorizonMath.ClosedForm"
    || s == problemModule.toString
    || s == submissionModule.toString
    || s == "Init" || s.startsWith "Init."
    || s == "Std" || s.startsWith "Std."
    || s == "Batteries" || s.startsWith "Batteries."
    || s == "Mathlib" || s.startsWith "Mathlib."
    || s == "Qq" || s.startsWith "Qq."
    || s == "Aesop" || s.startsWith "Aesop."

/-- Axioms that must be rejected even if a future Lean rename still contains these stems. -/
meta def axiomForbidden (n : Name) : Bool :=
  let s := n.toString
  let parts := s.splitOn "."
  s == "sorryAx"
    || s.startsWith "sorryAx."
    || parts.contains "ofReduceBool"
    || parts.contains "trustCompiler"
    || s.startsWith "_native."
    || parts.contains "native_decide"
    || parts.contains "bv_decide"

/-- A kernel literal `n`, not `Nat.succ` and not a computation. -/
meta def isNatLiteral (e : Lean.Expr) : Bool :=
  match e with
  | .lit (.natVal _) => true
  | .mdata _ e => isNatLiteral e
  | _ => false

/-- `0`, `1`, `-3`, `5/2`: `OfNat` on a nat literal, negation, or division of those.
Nothing else — in particular no `whnf`, so `Matrix.det` cannot compute its way in. -/
meta partial def isNumLit (e : Lean.Expr) : Bool :=
  match e with
  | .mdata _ e => isNumLit e
  | .lit (.natVal _) => true
  | _ =>
    let f := e.getAppFn
    if f.isConstOf ``OfNat.ofNat then
      match e.getAppArgs with
      | #[_, n, _] => isNatLiteral n
      | _ => false
    else if f.isConstOf ``Neg.neg then
      match e.getAppArgs with
      | #[_, _, a] => isNumLit a
      | _ => false
    else if f.isConstOf ``HDiv.hDiv then
      match e.getAppArgs with
      | #[_, _, _, _, a, b] => isNumLit a && isNumLit b
      | _ => false
    else if f.isConstOf ``Div.div then
      match e.getAppArgs with
      | #[_, _, a, b] => isNumLit a && isNumLit b
      | _ => false
    else
      false

meta def headName (e : Lean.Expr) : String :=
  match e.getAppFn with
  | .const n _ => n.toString
  | .lit (.natVal n) => s!"{n}"
  | .lit (.strVal s) => s
  | _ => "non-literal"

-- Names are quoted without resolution: this module does not import `ClosedForm`.
meta def nExpr : Name := `HorizonMath.ClosedForm.Expr
meta def nExprRational : Name := `HorizonMath.ClosedForm.Expr.rational
meta def nExprConst : Name := `HorizonMath.ClosedForm.Expr.const
meta def nExprVar : Name := `HorizonMath.ClosedForm.Expr.var
meta def nExprUnary : Name := `HorizonMath.ClosedForm.Expr.unary
meta def nExprBinary : Name := `HorizonMath.ClosedForm.Expr.binary
meta def nExprHyper : Name := `HorizonMath.ClosedForm.Expr.hyper
meta def nAllowed : Name := `HorizonMath.ClosedForm.Allowed
meta def nEval : Name := `HorizonMath.ClosedForm.eval
meta def nZeroEnv : Name := `HorizonMath.ClosedForm.zeroEnv
meta def nReal : Name := `Real

/-- Walk a concrete `Expr` term. Numeric payloads must be syntactic literals;
expression payloads are walked. `whnf` is used only to unfold `CF.*` wrappers
and stops at each `Expr` constructor, so a numeric argument is never reduced. -/
meta partial def checkClosedForm (e : Lean.Expr) : MetaM (Except String Unit) := do
  let e ← whnf e
  if e.isFVar || e.isMVar || e.isBVar || e.isLet || e.isLambda || e.isForall || e.isProj then
    return .error "smuggled numeral: witness is not a concrete closed-form expression"
  let fn := e.getAppFn
  unless fn.isConstOf nExprRational
      || fn.isConstOf nExprConst
      || fn.isConstOf nExprVar
      || fn.isConstOf nExprUnary
      || fn.isConstOf nExprBinary
      || fn.isConstOf nExprHyper do
    return .error s!"smuggled numeral: witness is not a concrete closed-form expression (head: {headName e})"
  let mut failure : Option String := none
  for a in e.getAppArgs do
    if failure.isSome then
      continue
    let t ← whnf (← inferType a)
    if t.isConstOf ``Nat || t.isConstOf ``Int || t.isConstOf ``Rat then
      if !isNumLit a then
        failure := some s!"smuggled numeral: Expr.rational argument is not a syntactic literal (head: {headName a})"
    else if t.isConstOf nExpr then
      match ← checkClosedForm a with
      | .error err => failure := some err
      | .ok () => pure ()
    else
      pure ()
  match failure with
  | some err => return .error err
  | none => return .ok ()

syntax (name := horizonCheckCmd) "#horizon_check " ident ident ident : command

@[command_elab horizonCheckCmd]
meta def elabHorizonCheckCmd : CommandElab := fun stx => do
  let solStx := stx[1]
  let expectedStx := stx[2]
  let modStx := stx[3]
  let submissionModule := modStx.getId
  let fail (reason : String) (axioms : Array Name := #[]) : CommandElabM Unit := do
    emit false reason axioms
    throwError "{reason}"
  let opts ← getOptions
  if debug.skipKernelTC.get opts then
    fail "debug.skipKernelTC is set; kernel checking was not enforced"
    return
  let solConsts ←
    try
      liftCoreM <| realizeGlobalConstWithInfos solStx
    catch _ =>
      -- An unknown `solution` throws during elaboration, before any result line.
      -- Emit the result here so a compiling candidate with no `solution` is
      -- `missing_solution` rather than a bare compile error.
      fail "submission does not define solution"
      return
  let some solName := solConsts.head? | fail "submission does not define solution"
  if solConsts.length ≠ 1 then
    fail s!"name {solName} is ambiguous"
    return
  -- Importers see public theorem declarations without bodies. The private view still
  -- has `thmInfo` for a proof and `axiomInfo` only for a real axiom.
  let env ← getEnv
  let privateEnv := env.setExporting false
  let some solInfo := privateEnv.find? solName | fail s!"constant {solName} not found after import"
  -- Imported modules may present theorems as axioms in `find?`. Real axioms are
  -- detected from the submission's module data below, where declarations keep
  -- their original `ConstantInfo` kind.
  let expectedConsts ← liftCoreM <| realizeGlobalConstWithInfos expectedStx
  let some expectedName := expectedConsts.head?
    | fail "locked statement constant was not found"
  let problemModule := expectedName.getPrefix
  let some idx := env.getModuleIdx? submissionModule
    | fail s!"submission module {submissionModule} is not imported"
  let some data := env.header.moduleData[idx]?
    | fail s!"no module data for {submissionModule}"
  let mut badImports : Array Name := #[]
  for imp in data.imports do
    unless importAllowed problemModule submissionModule imp.module do
      badImports := badImports.push imp.module
  unless badImports.isEmpty do
    fail s!"disallowed imports: {badImports}"
    return
  -- Under the module system, exported theorem bodies are stored without their
  -- proofs, so `ConstantInfo` for a theorem can look like an axiom. `collectAxioms`
  -- still has the export-time dependency list: a real axiom lists itself, while a
  -- theorem lists only `propext`, `Classical.choice`, and `Quot.sound` (plus any
  -- nonstandard axiom it actually uses).
  let mut implemented : Array Name := #[]
  let mut selfAxioms : Array Name := #[]
  let mut axioms : Array Name := #[]
  let mut seen : Array Name := #[]
  for ci in data.constants do
    if (Lean.Compiler.getImplementedBy? privateEnv ci.name).isSome then
      implemented := implemented.push ci.name
    let axs ← collectAxioms ci.name
    if axs.contains ci.name then
      selfAxioms := selfAxioms.push ci.name
    for ax in axs do
      unless seen.contains ax do
        seen := seen.push ax
        axioms := axioms.push ax
  unless implemented.isEmpty do
    fail s!"submission uses implemented_by on: {implemented}"
    return
  unless selfAxioms.isEmpty do
    fail s!"submission declares axioms: {selfAxioms}" selfAxioms
    return
  let sortedAxioms := axioms.qsort Name.lt
  let mut bad : Array Name := #[]
  for ax in sortedAxioms do
    unless standardAxioms.contains ax do
      bad := bad.push ax
    if axiomForbidden ax then
      unless bad.contains ax do
        bad := bad.push ax
  unless bad.isEmpty do
    fail s!"nonstandard axioms: {bad}" sortedAxioms
    return
  -- Theorem bodies are erased on export, so the `∃ e` proof cannot be inspected.
  -- The submission must instead expose `def witness : Expr` and prove the
  -- conjunction for that definition. A decoy literal cannot discharge the goal,
  -- and a numeric computation stored in `witness` is still visible.
  let mut witnessNames : Array Name := #[]
  for ci in data.constants do
    if ci.name.components.getLast? == some `witness then
      witnessNames := witnessNames.push ci.name
  if witnessNames.isEmpty then
    fail "non-constructive witness: submission does not expose an explicit witness expression"
    return
  if witnessNames.size ≠ 1 then
    fail s!"non-constructive witness: submission defines multiple witness expressions {witnessNames}"
    return
  let witnessName := witnessNames[0]!
  let some witnessInfo := env.find? witnessName
    | fail "non-constructive witness: submission does not expose an explicit witness expression"
  let some witnessValue := witnessInfo.value?
    | fail "non-constructive witness: submission does not expose an explicit witness expression (mark witness as `@[expose] def`)"
  let inspected ← liftTermElabM do
    let wty ← inferType witnessValue
    let wty ← whnf wty
    if wty.isConstOf nExpr then
      checkClosedForm witnessValue
    else
      pure (.error "non-constructive witness: witness must be a ClosedForm.Expr")
  match inspected with
  | .error reason =>
    fail reason
    return
  | .ok () => pure ()
  let typeOk ← liftTermElabM do
    let lang := mkConst (problemModule ++ `language)
    let tgt := mkConst (problemModule ++ `target)
    let w := mkConst witnessName
    let allowed := mkApp2 (mkConst nAllowed) lang w
    let evaluated := mkApp2 (mkConst nEval) (mkConst nZeroEnv) w
    let eq := mkApp3 (mkConst ``Eq [Level.one]) (mkConst nReal) evaluated tgt
    let expected := mkApp2 (mkConst ``And) allowed eq
    let ty ← instantiateMVars solInfo.type
    let ok ← isDefEq ty expected
    if ok then
      pure (none : Option String)
    else
      let got ← ppExpr ty
      let exp ← ppExpr expected
      pure (some s!"type mismatch: solution has type {got} but the locked statement is {exp}")
  match typeOk with
  | some rendered =>
    fail rendered
    return
  | none => pure ()
  emit true "ok" sortedAxioms
  logInfo m!"HORIZON_RESULT verified {solName} axioms={sortedAxioms}"

end HorizonMath.Verify
