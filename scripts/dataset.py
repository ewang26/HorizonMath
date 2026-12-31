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


def load_run_config(directory: Path) -> dict:
    """Restore implicit tool settings from runs created before --tools."""
    path = directory / "config.json"
    if not path.exists():
        return {}
    config = json.loads(path.read_text())
    provider = config.get("provider")
    if provider and config.get("model") and "tools" not in config:
        config["tools"] = provider == "gemini" or (
            provider == "openai" and "pro" not in config["model"].lower()
        )
    return config


def load_run_problems(root: Path, config: dict, dataset=None, data_file=None):
    """Use the generation dataset for both resume and evaluation."""
    saved = config.get("dataset")
    name = normalize_dataset_name(dataset or saved or DEFAULT_DATASET)
    if saved and name != normalize_dataset_name(saved):
        raise ValueError(f"--dataset conflicts with saved dataset {saved!r}")
    source = config.get("problems_file")
    if source and data_file and (root / source).resolve() != (root / data_file).resolve():
        raise ValueError(f"--data-file conflicts with saved problems file {source!r}")
    path = (root / (data_file or source or DEFAULT_DATA_FILE)).resolve()
    problems, _ = resolve_problems(root, dataset=name, data_file=str(path))
    indexed = {p["id"]: (i, p) for i, p in enumerate(problems)}
    if not indexed or len(indexed) != len(problems):
        raise ValueError("Expected a nonempty problem set with unique IDs")
    config["dataset"] = name
    config["problems_file"] = DEFAULT_DATA_FILE if path == (root / DEFAULT_DATA_FILE).resolve() else str(path)
    return indexed


def load_responses(path: Path, config: dict) -> tuple[dict[str, dict], set[str]]:
    """Return answers and IDs with only blank responses from older runs."""
    responses = {}
    empty = set()
    with path.open() as f:
        for number, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{number}: {exc}") from exc
            if not isinstance(row, dict) or not row.get("problem_id") or "response" not in row:
                raise ValueError(f"{path}:{number}: invalid response record")
            pid = row["problem_id"]
            if not isinstance(pid, str) or not isinstance(row["response"], (str, type(None))):
                raise ValueError(f"{path}:{number}: invalid problem ID or response")
            if not (row["response"] or "").strip():
                empty.add(pid)
                continue
            if pid in responses:
                raise ValueError(f"Duplicate response for {pid}")
            for key in ("provider", "model", "reasoning_effort", "tools"):
                if key in row and key in config and row[key] != config[key]:
                    raise ValueError(f"{pid}: {key} conflicts with config.json")
            responses[pid] = row
    return responses, empty - responses.keys()
