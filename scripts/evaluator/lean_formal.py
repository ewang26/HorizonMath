"""Lean 4 kernel checker for closed-form witnesses.

A submission is a Lean file that defines `solution` as a proof of one locked
problem statement. The statement lives in the Lake project under ``lean/`` and
is not taken from the submission. The checker compiles the file against that
project and accepts the proof only when the kernel's axiom footprint is exactly
the standard trio ``propext``, ``Classical.choice``, and ``Quot.sound``.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
LEAN_ROOT = REPO_ROOT / "lean"
PROBLEMS_PATH = REPO_ROOT / "data" / "lean_problems.json"
MANIFEST_PATH = REPO_ROOT / "data" / "lean_locked_sources.json"
SUBMISSION_DIR = LEAN_ROOT / "HorizonMath" / "Submission"
LOCK_PATH = LEAN_ROOT / ".verify.lock"

STANDARD_AXIOMS = ("propext", "Classical.choice", "Quot.sound")

_RESULT_RE = re.compile(r"HORIZON_RESULT\s+(\{.*\})")
_FENCE_RE = re.compile(r"```(?:lean|lean4)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_IMPORT_RE = re.compile(
    r"^\s*(?:public\s+|private\s+|meta\s+)*import\s+(?:all\s+)?([A-Za-z0-9_.]+)",
    re.MULTILINE,
)
_LANG_RE = re.compile(
    r"def language : Language where\n"
    r"  rationals := (true|false)\n"
    r"  constants := \[(.*?)\]\n"
    r"  varNames := \[(.*?)\]\n"
    r"  operations := \[(.*?)\]",
    re.DOTALL,
)

_ALLOWED_IMPORT_PREFIXES = (
    "Init",
    "Std",
    "Batteries",
    "Mathlib",
    "Qq",
    "Aesop",
    "HorizonMath.ClosedForm",
)


@dataclass
class LeanEvaluationResult:
    """Result of checking one Lean submission against a locked problem."""

    problem_id: str
    success: bool
    error_type: Optional[str] = None
    error_message: Optional[str] = None
    axioms: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)


def load_lean_problems(path: Path = PROBLEMS_PATH) -> list[dict]:
    with path.open() as handle:
        problems = json.load(handle)
    if not isinstance(problems, list):
        raise ValueError(f"{path} must contain a JSON list")
    return problems


def get_lean_problem(problem_id: str, problems: Optional[list[dict]] = None) -> dict:
    problems = load_lean_problems() if problems is None else problems
    for problem in problems:
        if problem.get("id") == problem_id:
            return problem
    known = ", ".join(problem.get("id", "?") for problem in problems)
    raise KeyError(f"unknown Lean problem {problem_id!r}; known ids: {known}")


def locked_source_paths() -> list[Path]:
    """Sources the submission is not allowed to replace.

    Every Lean file that defines a target is hashed. Reference proofs and
    submission scratch files are not part of the lock.
    """
    paths = [
        LEAN_ROOT / "lakefile.toml",
        LEAN_ROOT / "lean-toolchain",
        LEAN_ROOT / "lake-manifest.json",
        LEAN_ROOT / "HorizonMath.lean",
    ]
    root = LEAN_ROOT / "HorizonMath"
    for path in sorted(root.rglob("*.lean")):
        if path.relative_to(root).parts[0] in {"Reference", "Submission"}:
            continue
        paths.append(path)
    return paths


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def locked_manifest() -> dict[str, str]:
    manifest: dict[str, str] = {}
    for path in locked_source_paths():
        manifest[path.relative_to(REPO_ROOT).as_posix()] = file_sha256(path)
    return manifest


def write_locked_manifest(path: Path = MANIFEST_PATH) -> dict[str, str]:
    manifest = locked_manifest()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"files": manifest}, indent=2) + "\n")
    return manifest


def locked_source_mismatches(path: Path = MANIFEST_PATH) -> list[str]:
    if not path.exists():
        return [f"missing lock manifest {path.relative_to(REPO_ROOT)}"]
    recorded = json.loads(path.read_text()).get("files", {})
    current = locked_manifest()
    mismatches: list[str] = []
    for rel, digest in current.items():
        if recorded.get(rel) != digest:
            mismatches.append(rel)
    for rel in recorded:
        if rel not in current:
            mismatches.append(rel)
    return mismatches


def extract_lean_source(text: str) -> str:
    """Return a Lean module from a raw file or a fenced block in a model response."""
    stripped = text.lstrip()
    if stripped.startswith("import ") or stripped.startswith("module") or stripped.startswith("public import"):
        return text
    blocks = _FENCE_RE.findall(text)
    for block in reversed(blocks):
        if "solution" in block:
            return block.strip() + "\n"
    if blocks:
        return blocks[-1].strip() + "\n"
    return text


def _code_without_comments(source: str) -> str:
    """Drop line and block comments so option scans do not trip on prose."""
    without_blocks = re.sub(r"/-.*?-/", "", source, flags=re.DOTALL)
    lines = []
    for line in without_blocks.splitlines():
        lines.append(line.split("--", 1)[0])
    return "\n".join(lines)


def forbidden_kernel_bypass(source: str) -> Optional[str]:
    code = _code_without_comments(source)
    if "skipKernelTC" in code:
        return "debug.skipKernelTC is forbidden; it can skip the kernel type checker"
    return None


def imported_modules(source: str) -> list[str]:
    return _IMPORT_RE.findall(_code_without_comments(source))


def disallowed_imports(source: str, problem_module: str) -> list[str]:
    bad: list[str] = []
    for name in imported_modules(source):
        if name == problem_module or name == "HorizonMath.ClosedForm":
            continue
        if any(name == prefix or name.startswith(prefix + ".") for prefix in _ALLOWED_IMPORT_PREFIXES):
            continue
        bad.append(name)
    return bad


def language_from_lean(problem_module_file: Path) -> dict:
    text = problem_module_file.read_text()
    match = _LANG_RE.search(text)
    if not match:
        raise ValueError(f"no language declaration in {problem_module_file}")
    rationals, constants, variables, operations = match.groups()

    def symbols(body: str) -> list[str]:
        return re.findall(r"\.([A-Za-z0-9_]+)", body)

    return {
        "rationals": rationals == "true",
        "constants": symbols(constants),
        "variables": symbols(variables),
        "operations": symbols(operations),
    }


def _lean_env() -> dict[str, str]:
    env = os.environ.copy()
    elan = Path.home() / ".elan" / "bin"
    if elan.is_dir():
        env["PATH"] = str(elan) + os.pathsep + env.get("PATH", "")
    return env


def _classify_reason(reason: str) -> str:
    if reason.startswith("type mismatch"):
        return "type_mismatch"
    if reason.startswith("smuggled numeral"):
        return "smuggled_numeral"
    if reason.startswith("non-constructive witness"):
        return "nonconstructive_witness"
    if reason.startswith("submission declares axioms"):
        return "custom_axiom"
    if reason.startswith("nonstandard axioms"):
        return "nonstandard_axioms"
    if reason.startswith("submission uses implemented_by"):
        return "implemented_by"
    if reason.startswith("disallowed imports"):
        return "disallowed_import"
    if "skipKernelTC" in reason:
        return "forbidden_option"
    if "not found" in reason or "does not define" in reason:
        return "missing_solution"
    return "verification"


_DIAG_HEADER = re.compile(r"^(?:error|warning|info):")


def extract_compile_errors(output: str, *, max_chars: int = 12000, tail_lines: int = 40) -> str:
    """Return every ``error:`` diagnostic, including indented continuations.

    ``lake build`` prints warnings after the real errors. Keeping only the
    tail of the log drops those errors on files with a long warning list.
    A block runs from an ``error:`` header through the following lines until
    the next ``error:``, ``warning:``, or ``info:`` header. The generic
    ``error: build failed`` trailer is omitted when a real diagnostic exists.
    If the log has no ``error:`` header, the last ``tail_lines`` are returned.
    """
    lines = output.splitlines()
    blocks: list[str] = []
    index = 0
    while index < len(lines):
        line = lines[index]
        if line.startswith("error:"):
            block = [line]
            index += 1
            while index < len(lines) and _DIAG_HEADER.match(lines[index]) is None:
                block.append(lines[index])
                index += 1
            text = "\n".join(block).strip()
            if text != "error: build failed":
                blocks.append(text)
            continue
        index += 1
    if not blocks:
        tail = "\n".join(lines[-tail_lines:])
        return tail or "Lean exited without a kernel result"
    rendered = "\n\n".join(blocks)
    if len(rendered) > max_chars:
        rendered = rendered[:max_chars].rstrip() + "\n… (error output truncated)"
    return rendered


def _parse_horizon_result(output: str) -> Optional[dict]:
    matches = _RESULT_RE.findall(output)
    if not matches:
        return None
    return json.loads(matches[-1])


def _check_file(problem: dict) -> str:
    statement = problem["statement"]
    return f"""module

public import HorizonMath.Verify
public import HorizonMath.Submission.Candidate
public import {problem["lean_module"]}

#horizon_check solution {statement} HorizonMath.Submission.Candidate
"""


def evaluate_lean_submission(
    problem: dict,
    source: str,
    timeout: int = 300,
    check_lock: bool = True,
) -> LeanEvaluationResult:
    """Compile ``source`` against the locked problem and inspect its axioms."""
    problem_id = problem["id"]
    if check_lock:
        mismatches = locked_source_mismatches()
        if mismatches:
            listed = ", ".join(mismatches)
            return LeanEvaluationResult(
                problem_id=problem_id,
                success=False,
                error_type="locked_sources",
                error_message=(
                    "locked Lean sources do not match data/lean_locked_sources.json: "
                    f"{listed}. Run `uv run python scripts/evaluate.py --update-lean-lock` "
                    "after an intentional edit."
                ),
            )

    lean_source = extract_lean_source(source)
    bypass = forbidden_kernel_bypass(lean_source)
    if bypass:
        return LeanEvaluationResult(
            problem_id=problem_id,
            success=False,
            error_type="forbidden_option",
            error_message=bypass,
        )
    bad_imports = disallowed_imports(lean_source, problem["lean_module"])
    if bad_imports:
        return LeanEvaluationResult(
            problem_id=problem_id,
            success=False,
            error_type="disallowed_import",
            error_message=f"disallowed imports: {bad_imports}",
        )

    SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)
    candidate = SUBMISSION_DIR / "Candidate.lean"
    checker = SUBMISSION_DIR / "Check.lean"
    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOCK_PATH.open("w") as lock_handle:
        import fcntl

        fcntl.flock(lock_handle, fcntl.LOCK_EX)
        candidate.write_text(lean_source if lean_source.endswith("\n") else lean_source + "\n")
        checker.write_text(_check_file(problem))
        try:
            completed = subprocess.run(
                ["lake", "build", "HorizonMath.Submission.Check"],
                cwd=LEAN_ROOT,
                env=_lean_env(),
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return LeanEvaluationResult(
                problem_id=problem_id,
                success=False,
                error_type="timeout",
                error_message=f"Lean check exceeded {timeout}s",
            )
        output = (completed.stdout or "") + "\n" + (completed.stderr or "")

    parsed = _parse_horizon_result(output)
    if parsed is None:
        return LeanEvaluationResult(
            problem_id=problem_id,
            success=False,
            error_type="compile_error",
            error_message=extract_compile_errors(output),
        )
    axioms = list(parsed.get("axioms") or [])
    if parsed.get("ok") is True:
        unexpected = [name for name in axioms if name not in STANDARD_AXIOMS]
        if unexpected:
            return LeanEvaluationResult(
                problem_id=problem_id,
                success=False,
                error_type="nonstandard_axioms",
                error_message=f"nonstandard axioms: {unexpected}",
                axioms=axioms,
            )
        return LeanEvaluationResult(problem_id=problem_id, success=True, axioms=axioms)
    reason = str(parsed.get("reason") or "verification failed")
    return LeanEvaluationResult(
        problem_id=problem_id,
        success=False,
        error_type=_classify_reason(reason),
        error_message=reason,
        axioms=axioms,
    )


def main() -> None:
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="Update the Lean locked-source manifest")
    parser.add_argument("--update-lean-lock", action="store_true")
    args = parser.parse_args()
    if not args.update_lean_lock:
        parser.print_help()
        sys.exit(1)
    manifest = write_locked_manifest()
    print(f"Wrote {MANIFEST_PATH} ({len(manifest)} files)")


if __name__ == "__main__":
    main()
