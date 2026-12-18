/-
Kernel-level checker for a HorizonMath closed-form submission.

The command `#horizon_check solution <statement> <module>` elaborates after the
submission has been imported, so every declaration has already been kernel-checked.
It then rejects the submission unless all of the following hold:

* `solution` is definitionally the locked problem `statement`.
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
  let solConsts ← liftCoreM <| realizeGlobalConstWithInfos solStx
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
  let some expectedInfo := env.find? expectedName
    | fail s!"locked statement {expectedName} not found"
  let expectedExpr := mkConst expectedName (expectedInfo.levelParams.map Level.param)
  let typeOk ← liftTermElabM do
    let ty ← instantiateMVars solInfo.type
    isDefEq ty expectedExpr
  unless typeOk do
    let rendered ← liftTermElabM do
      let ty ← ppExpr (← instantiateMVars solInfo.type)
      let exp ← ppExpr expectedExpr
      pure s!"type mismatch: solution has type {ty} but the locked statement is {exp}"
    fail rendered
    return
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
  emit true "ok" sortedAxioms
  logInfo m!"HORIZON_RESULT verified {solName} axioms={sortedAxioms}"

end HorizonMath.Verify
