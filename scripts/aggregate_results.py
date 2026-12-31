#!/usr/bin/env python3
"""Combine disjoint portions of a HorizonMath run."""

import argparse
import json
from pathlib import Path

from dataset import load_run_config, normalize_dataset_name
from run_summary import compute_summary, passed, print_summary


def load_evaluations(directories):
    rows = {}
    sources = {}
    settings = {}
    for directory in directories:
        config = load_run_config(directory)
        if config.get("dataset"):
            config["dataset"] = normalize_dataset_name(config["dataset"])
        for key in ("provider", "model", "dataset", "problems_file", "reasoning_effort", "tools"):
            if key in config and settings.setdefault(key, config[key]) != config[key]:
                raise ValueError(f"{directory}: incompatible {key}")
        ids = set()
        with (directory / "evaluation.jsonl").open() as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                pid = row.get("problem_id")
                if not pid or pid in rows:
                    raise ValueError(f"{directory}: missing or duplicate problem ID {pid!r}")
                for key in ("compliance_provider", "compliance_model"):
                    if row.get(key) and settings.setdefault(key, row[key]) != row[key]:
                        raise ValueError(f"{directory}: incompatible {key}")
                ids.add(pid)
                rows[pid] = row
                sources[pid] = str(directory)
        if not ids or ("problem_ids" in config and ids != set(config["problem_ids"])):
            raise ValueError(f"{directory}: empty or incomplete evaluation")
    return [rows[pid] for pid in sorted(rows)], sources, settings


def format_problem_line(row):
    if row.get("error_type") == "compliance_indeterminate":
        status = "INDETERMINATE"
    else:
        status = "PASS" if passed(row) else "FAIL"
    comparison = (row.get("baseline_comparison") or {}).get("result")
    detail = row.get("error_type") or comparison
    return f"{status}  {row['problem_id']}" + (f" ({detail})" if detail else "")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_dirs", nargs="+", type=Path)
    parser.add_argument("-o", "--output-dir", type=Path, help="Save combined results in a new directory")
    args = parser.parse_args(argv)
    try:
        rows, sources, settings = load_evaluations(args.results_dirs)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))

    summary = compute_summary(rows, settings)
    for row in rows:
        print(format_problem_line(row))
    print_summary(summary)
    out = args.output_dir
    if out:
        if out.exists() and (not out.is_dir() or any(out.iterdir())):
            parser.error("Choose an empty output directory")
        out.mkdir(parents=True, exist_ok=True)
        (out / "evaluation.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        (out / "provenance.json").write_text(json.dumps(sources, indent=2) + "\n")
        (out / "config.json").write_text(json.dumps({**settings, "problem_ids": sorted(sources)}, indent=2) + "\n")


if __name__ == "__main__":
    main()
