"""Dataset registry for the original 113-problem set and the extended 131-problem set.

`data/problems_full.json` remains the original 113 problems so existing scripts
that read that file directly keep working. The 18 additional problems live in
`data/problems_extended_additions.json`. The extended dataset is the concatenation
of those two files, with duplicate IDs rejected.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ORIGINAL_PROBLEMS_PATH = PROJECT_ROOT / "data" / "problems_full.json"
EXTENDED_ADDITIONS_PATH = PROJECT_ROOT / "data" / "problems_extended_additions.json"
DEFAULT_DATA_FILE = "data/problems_full.json"
DEFAULT_DATASET = "original"

DATASET_ALIASES = {
    "original": "original",
    "113": "original",
    "default": "original",
    "extended": "extended",
    "131": "extended",
    "v2": "extended",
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
    """Load the original 113 problems or the extended 131-problem dataset."""
    canonical = normalize_dataset_name(name)
    original = _read_problem_list(ORIGINAL_PROBLEMS_PATH)
    if canonical == "original":
        return original

    additions = _read_problem_list(EXTENDED_ADDITIONS_PATH)
    seen = {problem["id"] for problem in original}
    for problem in additions:
        problem_id = problem.get("id")
        if problem_id in seen:
            raise ValueError(f"Duplicate problem id in extended dataset: {problem_id}")
        seen.add(problem_id)
    return original + additions


def add_dataset_argument(parser: argparse.ArgumentParser) -> None:
    """Add the shared --dataset flag to an argument parser."""
    parser.add_argument(
        "--dataset",
        type=str,
        default=DEFAULT_DATASET,
        choices=DATASET_CHOICES,
        help=(
            "Problem set to evaluate: original/113 (default) or extended/131. "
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
    source = ORIGINAL_PROBLEMS_PATH if normalize_dataset_name(dataset) == "original" else EXTENDED_ADDITIONS_PATH
    return problems, source
