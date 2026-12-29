"""Load the 113, 131 and 161 problem sets, preserving the order of existing IDs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ORIGINAL_PROBLEMS_PATH = PROJECT_ROOT / "data" / "problems_full.json"
EXTENDED_ADDITIONS_PATH = PROJECT_ROOT / "data" / "problems_extended_additions.json"
EXPANDED_ADDITIONS_PATH = PROJECT_ROOT / "data" / "problems_expanded_additions.json"
DEFAULT_DATA_FILE = "data/problems_full.json"
DEFAULT_DATASET = "original"

DATASET_ALIASES = {
    "original": "original",
    "113": "original",
    "default": "original",
    "extended": "extended",
    "131": "extended",
    "v2": "extended",
    "expanded": "expanded",
    "161": "expanded",
}

DATASET_CHOICES = tuple(DATASET_ALIASES)


def normalize_dataset_name(name: str) -> str:
    """Return the canonical dataset name for a user-facing alias."""
    key = str(name).strip().lower()
    if key not in DATASET_ALIASES:
        allowed = ", ".join(sorted(set(DATASET_ALIASES)))
        raise ValueError(f"Unknown dataset {name!r}. Choose one of: {allowed}")
    return DATASET_ALIASES[key]


def _read_problem_list(path: Path) -> list[dict]:
    with path.open() as f:
        problems = json.load(f)
    if not isinstance(problems, list):
        raise ValueError(f"{path} must contain a JSON list of problems")
    return problems


def load_dataset(name: str = DEFAULT_DATASET) -> list[dict]:
    """Append each requested set of additions once, rejecting duplicate IDs."""
    canonical = normalize_dataset_name(name)
    original = _read_problem_list(ORIGINAL_PROBLEMS_PATH)
    if canonical == "original":
        return original

    additions = _read_problem_list(EXTENDED_ADDITIONS_PATH)
    if canonical == "expanded":
        additions.extend(_read_problem_list(EXPANDED_ADDITIONS_PATH))
    seen = {problem["id"] for problem in original}
    for problem in additions:
        problem_id = problem.get("id")
        if problem_id in seen:
            raise ValueError(f"Duplicate problem id in {canonical} dataset: {problem_id}")
        seen.add(problem_id)
    return original + additions


def add_dataset_argument(parser: argparse.ArgumentParser, *, default: str | None = DEFAULT_DATASET) -> None:
    """Add the shared --dataset flag to an argument parser."""
    parser.add_argument(
        "--dataset",
        type=str,
        default=default,
        choices=DATASET_CHOICES,
        help=(
            "Problem set to evaluate: original/113 (default), extended/131 or expanded/161. "
            "Ignored when --data-file points at a custom JSON file."
        ),
    )


def resolve_problems(
    project_root: Path,
    *,
    dataset: str = DEFAULT_DATASET,
    data_file: str | None = DEFAULT_DATA_FILE,
) -> tuple[list[dict], Path]:
    """Resolve the problem list for CLI entry points.

    A custom --data-file still loads that JSON file directly. Otherwise the
    named dataset is used, defaulting to the original 113 problems.
    """
    data_file = data_file or DEFAULT_DATA_FILE
    data_path = (project_root / data_file).resolve()
    default_path = (project_root / DEFAULT_DATA_FILE).resolve()
    if data_path != default_path:
        if not data_path.exists():
            raise FileNotFoundError(f"Data file not found: {data_path}")
        return _read_problem_list(data_path), data_path

    problems = load_dataset(dataset)
    source = {
        "original": ORIGINAL_PROBLEMS_PATH,
        "extended": EXTENDED_ADDITIONS_PATH,
        "expanded": EXPANDED_ADDITIONS_PATH,
    }[normalize_dataset_name(dataset)]
    return problems, source
