"""Grade a validated HorizonMath run as a Harbor replay job."""

import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import mkdtemp

from collect_harbor import read_job
from export_harbor import SCRIPTS, export_dataset


def grade_responses(
    directory: Path, config: dict, responses: dict, baselines: Path
) -> dict[str, dict]:
    # A forced regrade must leave the previous job and scores intact.
    root = directory.resolve() / "harbor"
    root.mkdir(exist_ok=True)
    run = Path(mkdtemp(dir=root, prefix="run-"))
    tasks = run / "tasks"
    export_dataset(
        tasks,
        config["dataset"],
        problems=responses.keys(),
        data_file=config["problems_file"],
        baselines_file=baselines,
    )

    # Resume can leave blank attempts followed by a valid response for the
    # same ID. Replay exactly the records accepted by dataset.load_responses.
    saved = run / "responses.jsonl"
    with saved.open("w") as stream:
        for record in responses.values():
            stream.write(json.dumps(record) + "\n")

    env = os.environ.copy()
    paths = [str(SCRIPTS)]
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    print(f"Harbor job: {run / 'job'}", flush=True)
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "harbor.cli.main",
            "run",
            "-p",
            str(tasks),
            "-a",
            "harbor_adapter.agents:ReplayAgent",
            "--ak",
            f"responses={saved}",
            "-n",
            "1",
            "-o",
            str(run),
            "--job-name",
            "job",
            "--yes",
        ],
        env=env,
        check=False,
    )
    if result.returncode:
        raise RuntimeError(
            f"Harbor exited with status {result.returncode}. Check Docker, run "
            f"'uv sync --locked' and inspect {run}. Use --local for trusted submissions."
        )
    rows, _, _ = read_job(run / "job")
    graded = {row["problem_id"]: row for row in rows}
    if graded.keys() != responses.keys():
        raise ValueError("Harbor results do not match the saved selection")
    for row in rows:
        # Keep the original evaluation.jsonl schema. Trial IDs remain in the job.
        del row["harbor_trial"]
    return graded
