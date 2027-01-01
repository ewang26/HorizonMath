#!/usr/bin/env python3
"""Convert a completed, single-attempt Harbor job to HorizonMath result files."""

import argparse
import json
from datetime import datetime
from pathlib import Path

from dataset import DATASET_ALIASES
from harbor_adapter import package_name
from run_summary import compute_summary, passed


def read_job(job: Path) -> tuple[list[dict], dict, float]:
    """Read only complete, consistent attempts from the Harbor reward index."""
    result = json.loads((job / "result.json").read_text())
    groups = result["stats"]["evals"]
    if len(groups) != 1:
        raise ValueError("Expected one agent/model and dataset per job")
    # Harbor's reward index only includes the current valid attempts. Scanning
    # directories instead can pick up stale retries or incomplete trials.
    scores = next(iter(groups.values()))["reward_stats"].get("reward", {})
    trials = [(name, float(score)) for score, names in scores.items() for name in names]
    if (
        not result.get("finished_at")
        or not trials
        or len(trials) != result["n_total_trials"]
    ):
        raise ValueError(
            "Incomplete or errored job. Resolve missing rewards before collecting."
        )

    records = {}
    models = set()
    settings = {}
    for name, reward in trials:
        if Path(name).name != name or name in ("", ".."):
            raise ValueError(f"Invalid trial name {name!r}")
        trial = job / name
        info = json.loads((trial / "result.json").read_text())
        agent = info["agent_info"]
        # Harbor may still award a valid zero after an agent exception. A
        # missing replay record or failed provider call isn't a submitted answer.
        if agent["name"] in {"horizonmath-direct", "horizonmath-replay"} and (
            error := info.get("exception_info")
        ):
            raise ValueError(
                f"{name}: {agent['name']} failed ({error['exception_type']}). "
                "Resolve the agent error before collecting."
            )
        evaluation = json.loads((trial / "verifier/evaluation.json").read_text())
        pid = evaluation["problem_id"]
        if pid in records:
            raise ValueError(
                f"Multiple attempts for {pid}. Use Harbor metrics for multi-attempt jobs."
            )
        task_name = info["task_name"]
        if (
            task_name.split("/")[-1] != pid and task_name != package_name(pid)
        ) or reward != int(passed(evaluation)):
            raise ValueError(f"Inconsistent evaluation or reward in {name}")

        model = agent.get("model_info") or {}
        metadata = (info.get("agent_result") or {}).get("metadata") or {}
        dataset = metadata.get("dataset", info.get("source"))
        if dataset in DATASET_ALIASES:
            metadata["dataset"] = DATASET_ALIASES[dataset]
        else:
            metadata.pop("dataset", None)
        for key in ("dataset", "tools", "reasoning_effort"):
            if (
                key in metadata
                and settings.setdefault(key, metadata[key]) != metadata[key]
            ):
                raise ValueError(f"Incompatible {key} in {name}")
        provider = metadata.get("provider") or model.get("provider") or agent["name"]
        model_name = metadata.get("model") or model.get("name") or agent["name"]
        models.add((provider, model_name))
        evaluation["harbor_trial"] = name
        records[pid] = evaluation

    if len(models) != 1:
        raise ValueError(
            "Cannot combine different models in a single HorizonMath summary"
        )
    provider, model = models.pop()
    config = {
        "run_id": job.name,
        "timestamp": result["started_at"],
        "provider": provider,
        "model": model,
        **settings,
    }
    duration = datetime.fromisoformat(result["finished_at"]) - datetime.fromisoformat(
        result["started_at"]
    )
    rows = sorted(records.values(), key=lambda row: row["problem_index"])
    return rows, config, duration.total_seconds()


def collect(job: Path, output: Path) -> dict:
    rows, config, duration = read_job(job)
    summary = compute_summary(rows, config, duration)
    output.mkdir(exist_ok=True, parents=True)
    if any(output.iterdir()):
        raise ValueError(f"Expected an empty output directory: {output}")
    (output / "evaluation.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows)
    )
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    config["problem_ids"] = [row["problem_id"] for row in rows]
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        summary = collect(args.job, args.output)
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))
    print(
        f"{summary['passed']}/{summary['total_problems']} passed, "
        f"{summary['indeterminate']} indeterminate. Wrote results to {args.output}"
    )


if __name__ == "__main__":
    main()
