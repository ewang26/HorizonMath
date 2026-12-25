"""Helpers for loading HorizonMath dataset entries in unit tests."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROBLEMS = json.loads((ROOT / "data" / "problems_full.json").read_text())
PROBLEMS_BY_ID = {p["id"]: p for p in PROBLEMS}


def problem(slug: str) -> dict:
    return PROBLEMS_BY_ID[slug]


def load_compute(slug: str):
    path = ROOT / "numerics" / f"{slug}.py"
    spec = importlib.util.spec_from_file_location(slug, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.compute


def numerics_path(slug: str) -> Path:
    return ROOT / "numerics" / f"{slug}.py"
