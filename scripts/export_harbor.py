#!/usr/bin/env python3
"""Build a self-contained local Harbor dataset from the canonical problem files."""

import argparse
import json
import math
import re
import shutil
import tempfile
import tomllib
from pathlib import Path
from string import Template

from baseline_comparator import load_baselines, parse_baseline_value
from dataset import (
    DEFAULT_DATA_FILE,
    PROJECT_ROOT,
    add_dataset_argument,
    normalize_dataset_name,
    resolve_problems,
)
from harbor_adapter import instruction_prefix, package_name
from prompts import SYSTEM_MESSAGES

SCRIPTS = PROJECT_ROOT / "scripts"
ADAPTER = SCRIPTS / "harbor_adapter"
VALIDATORS = PROJECT_ROOT / "validators"
# Runtime dependencies of the evaluator, validators and submissions. Read versions
# from the same lock as the legacy runner, without installing the benchmark on host.
PACKAGES = (
    "cysignals",
    "fpylll",
    "google-genai",
    "mpmath",
    "networkx",
    "numpy",
    "openai",
    "python-dotenv",
    "scipy",
    "sympy",
)
SAGE_INSTALL = """
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends sagemath gap-transgrp \\
    && rm -rf /var/lib/apt/lists/* \\
    && PATH=/usr/bin:/bin sage -c "print(ZZ(1))"
ENV SAGE_CMD="env PATH=/usr/bin:/bin /usr/bin/sage"
"""


def requirements() -> str:
    with (PROJECT_ROOT / "uv.lock").open("rb") as f:
        packages = tomllib.load(f)["package"]
    versions = {p["name"]: p["version"] for p in packages}
    return "".join(f"{name}=={versions[name]}\n" for name in PACKAGES)


def validate_numeric_reference(problem):
    """Preserve decimal precision by requiring the evaluator's string format."""
    pid = problem["id"]
    value = problem.get("numeric_value")
    points = problem.get("test_points")
    if value is not None and (not isinstance(value, str) or not value.strip()):
        raise ValueError(f"{pid}: numeric_value must be a nonempty string")
    if not value and not points:
        raise ValueError(f"{pid}: missing numeric reference")
    if points is not None and (
        not isinstance(points, list)
        or any(
            not isinstance(point, dict)
            or not isinstance(point.get("args"), list)
            or not isinstance(point.get("expected"), str)
            or not point["expected"].strip()
            for point in points
        )
    ):
        raise ValueError(
            f"{pid}: each test point needs an args list and expected string"
        )


def write_task(
    path, dataset, index, problem, baselines, pins, *, legacy_task_names=False
):
    pid = problem["id"]
    mode = problem.get("evaluation_mode", "ground_truth_computable")
    numeric = mode == "ground_truth_computable"
    prompt = problem.get("prompt")
    if mode not in SYSTEM_MESSAGES or not isinstance(prompt, str) or not prompt.strip():
        raise ValueError(f"{pid}: missing prompt or unsupported evaluation mode")
    if mode == "benchmark_best_known":
        baseline = baselines.get(pid, {}).get("baseline")
        if not isinstance(baseline, dict):
            raise ValueError(f"{pid}: missing benchmark baseline")
        value = parse_baseline_value(baseline.get("value"))
        if (
            value is None
            or not math.isfinite(value)
            or baseline.get("direction") not in ("minimize", "maximize")
        ):
            raise ValueError(f"{pid}: invalid benchmark baseline value or direction")
    if numeric:
        validate_numeric_reference(problem)
    validator = VALIDATORS / f"{pid}.py"
    if not numeric and not validator.is_file():
        raise ValueError(f"{pid}: missing validator")
    sage = not numeric and "run_sage_script" in validator.read_text()

    oracle = ADAPTER / "solutions" / f"{pid}.py"
    has_oracle = dataset != "custom" and oracle.is_file()
    metadata = {
        "dataset": dataset,
        "problem_id": pid,
        "problem_index": index,
        "evaluation_mode": mode,
        "domain": problem.get("domain", "unknown"),
        "output_type": problem.get("output_type", "unknown"),
        "solvability": problem.get("solvability", -1),
        "requires_sage": sage,
        "has_oracle": has_oracle,
    }
    config = Template((ADAPTER / "task.toml.in").read_text()).substitute(
        metadata="\n".join(
            f"{k} = {json.dumps(v, ensure_ascii=False)}"
            for k, v in metadata.items()
            if v is not None
        ),
        timeout=3600.0 if numeric else 1200.0,
    )
    if numeric:
        config += (ADAPTER / "reviewer.toml.in").read_text()
    if not legacy_task_names:
        config += f'\n[task]\nname = "{package_name(pid)}"\n'

    env = path / "environment"
    env.mkdir(parents=True)
    (path / "task.toml").write_text(config)
    (path / "instruction.md").write_text(instruction_prefix(mode) + problem["prompt"])
    dockerfile = (ADAPTER / "Dockerfile").read_text() + (SAGE_INSTALL if sage else "")
    (env / "Dockerfile").write_text(dockerfile)
    (env / "requirements.txt").write_text(pins)

    # A separate verifier built from tests/ must include its own grading files.
    # Keep these files and the reference data out of the agent image.
    tests = path / "tests"
    scripts = tests / "scripts"
    scripts.mkdir(parents=True)
    (tests / "requirements.txt").write_text(pins)
    (tests / "Dockerfile").write_text(dockerfile + "\nCOPY . /tests/\n")
    shutil.copy(ADAPTER / "test.sh", tests)
    shutil.copy(ADAPTER / "verify.py", scripts)
    for module in (
        "dataset",
        "evaluate",
        "evaluate_responses",
        "run_summary",
        "baseline_comparator",
        "validator_registry",
    ):
        shutil.copy(SCRIPTS / f"{module}.py", scripts)
    (scripts / "evaluator").mkdir()
    for module in (SCRIPTS / "evaluator").glob("*.py"):
        shutil.copy(module, scripts / "evaluator")
    if not numeric:
        validators = tests / "validators"
        validators.mkdir()
        for module in [validator, VALIDATORS / "utils.py", *VALIDATORS.glob("_*.py")]:
            shutil.copy(module, validators)
    case = {
        "problem": problem,
        "index": index,
        "baselines": {pid: baselines[pid]} if pid in baselines else {},
    }
    (tests / "case.json").write_text(
        json.dumps(case, indent=2, ensure_ascii=False) + "\n"
    )
    if has_oracle:
        solution = path / "solution"
        solution.mkdir()
        shutil.copy(ADAPTER / "solve.sh", solution)
        shutil.copy(oracle, solution / "solution.py")


def _same_export(expected: Path, existing: Path) -> bool:
    """Allow rerunning the quickstart without overwriting local changes."""
    if existing.is_symlink():
        return False
    if expected.is_dir():
        if not existing.is_dir():
            return False
        names = {p.name for p in expected.iterdir()}
        return names == {p.name for p in existing.iterdir()} and all(
            _same_export(expected / name, existing / name) for name in names
        )
    return (
        existing.is_file()
        and expected.stat().st_size == existing.stat().st_size
        and (expected.stat().st_mode & 0o111) == (existing.stat().st_mode & 0o111)
        and expected.read_bytes() == existing.read_bytes()
    )


def export_dataset(
    output: Path,
    dataset: str,
    *,
    problems=(),
    data_file=DEFAULT_DATA_FILE,
    baselines_file=PROJECT_ROOT / "data/baselines.json",
    legacy_task_names: bool = False,
) -> int:
    rows, _ = resolve_problems(PROJECT_ROOT, dataset=dataset, data_file=data_file)
    dataset = normalize_dataset_name(dataset)
    if (PROJECT_ROOT / data_file).resolve() != PROJECT_ROOT / DEFAULT_DATA_FILE:
        dataset = "custom"
    ids = [p.get("id") if isinstance(p, dict) else None for p in rows]
    if (
        not ids
        or any(
            not isinstance(pid, str)
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", pid)
            for pid in ids
        )
        or len(set(ids)) != len(ids)
    ):
        raise ValueError("Expected a nonempty dataset with unique, safe problem IDs")
    selected = set(problems) or set(ids)
    if missing := selected.difference(ids):
        raise ValueError(f"Unknown problem IDs for {dataset}: {sorted(missing)}")
    if not legacy_task_names and len({package_name(pid) for pid in selected}) != len(
        selected
    ):
        raise ValueError("Task names must be unique after lowercasing problem IDs")
    if not baselines_file.is_file():
        raise FileNotFoundError(baselines_file)
    baselines = load_baselines(baselines_file)
    pins = requirements()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        staging = Path(temp) / "tasks"
        for index, problem in enumerate(rows):
            if problem["id"] in selected:
                write_task(
                    staging / problem["id"],
                    dataset,
                    index,
                    problem,
                    baselines,
                    pins,
                    legacy_task_names=legacy_task_names,
                )
        shutil.copy(ADAPTER / "metric.py", staging)
        shutil.copy(ADAPTER / "score_types.json", staging)
        if output.is_symlink() or (
            output.exists() and (not output.is_dir() or any(output.iterdir()))
        ):
            if not _same_export(staging, output):
                raise ValueError(
                    f"{output} is not empty. Choose a new --output directory."
                )
        else:
            staging.rename(output)
    return len(selected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_dataset_argument(parser)
    parser.add_argument(
        "--problem", action="append", default=[], help="Problem ID (repeatable)"
    )
    parser.add_argument("--data-file", default=DEFAULT_DATA_FILE)
    parser.add_argument(
        "--legacy-task-names",
        action="store_true",
        help="Use bare task names when regrading Harbor jobs created before namespaced exports",
    )
    parser.add_argument(
        "--baselines-file", type=Path, default=PROJECT_ROOT / "data/baselines.json"
    )
    parser.add_argument(
        "-o", "--output", type=Path, help="New or empty dataset directory"
    )
    args = parser.parse_args()
    name = (
        normalize_dataset_name(args.dataset)
        if args.data_file == DEFAULT_DATA_FILE
        else "custom"
    )
    output = args.output or Path("harbor-tasks") / name
    try:
        count = export_dataset(
            output,
            args.dataset,
            problems=args.problem,
            data_file=args.data_file,
            baselines_file=args.baselines_file,
            legacy_task_names=args.legacy_task_names,
        )
    except (OSError, ValueError, KeyError) as e:
        parser.error(str(e))
    print(f"Exported {count} HorizonMath tasks to {output}")


if __name__ == "__main__":
    main()
