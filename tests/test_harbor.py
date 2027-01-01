"""Offline checks for the Harbor task packages and HorizonMath scoring contract."""

import asyncio
import json
import multiprocessing
import os
import runpy
import subprocess
import sys
import time
import tomllib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from collect_harbor import collect
from dataset import load_dataset
from evaluate import run_validator_with_timeout
from evaluator.compliance import ComplianceResult
from evaluator.sandbox import ExecutionResult, ExecutionStatus, execute_sandboxed
from export_harbor import export_dataset
from harbor_adapter.verify import verify

CUBES = "sum_three_cubes_primitive_192"
MOMENT = "elliptic_k_moment_3"


@pytest.fixture(scope="module")
def tasks(tmp_path_factory):
    path = tmp_path_factory.mktemp("harbor") / "expanded"
    assert export_dataset(path, "161") == 161
    return path


def case(task):
    return json.loads((task / "tests/case.json").read_text())


def assert_reward(logs, expected):
    assert int((logs / "reward.txt").read_text()) == expected
    assert json.loads((logs / "reward.json").read_text()) == {"reward": expected}
    details = json.loads((logs / "details.json").read_text())
    assert details["status"] == "success"
    assert details["scores"] == {"reward": {"value": expected}}
    assert "expected_value" not in details["metadata"]


def test_packages(tasks):
    rows = load_dataset("expanded")
    assert {t.name for t in tasks.iterdir() if t.is_dir()} == {p["id"] for p in rows}
    assert {t.name for t in tasks.iterdir() if t.is_file()} == {
        "metric.py",
        "score_types.json",
    }
    scores = json.loads((tasks / "score_types.json").read_text())
    assert scores["reward"]["unit"] == "fraction"
    for i, row in enumerate(rows):
        task = tasks / row["id"]
        config = tomllib.loads((task / "task.toml").read_text())
        assert config["task"]["name"] == f"horizonmath/{row['id'].lower()}"
        assert config["metadata"]["problem_id"] == row["id"]
        assert config["metadata"]["valkyrie"]["verifier_result_file"] == "details.json"
        assert config["metadata"]["problem_index"] == i
        assert config["environment"]["network_mode"] == "public"
        assert config["agent"]["user"] == "agent"
        assert config["verifier"]["environment_mode"] == "separate"
        assert (
            config["metadata"]["has_oracle"] == (task / "solution/solve.sh").is_file()
        )
        instruction = (task / "instruction.md").read_text()
        assert instruction.endswith(row["prompt"])
        assert "/logs/artifacts/solution.py" in instruction
        assert case(task)["problem"] == row
        env = task / "environment"
        assert {p.name for p in env.iterdir()} == {"Dockerfile", "requirements.txt"}
        assert (task / "tests/requirements.txt").read_bytes() == (
            env / "requirements.txt"
        ).read_bytes()
        assert (task / "tests/Dockerfile").read_text() == (
            env / "Dockerfile"
        ).read_text() + "\nCOPY . /tests/\n"
        assert ("sagemath" in (env / "Dockerfile").read_text()) == config["metadata"][
            "requires_sage"
        ]
        assert (task / "tests/test.sh").stat().st_mode & 0o111
        if row["evaluation_mode"] == "ground_truth_computable":
            assert "env" not in config["environment"]
            assert config["verifier"]["env"]["OPENAI_API_KEY"] == "${OPENAI_API_KEY:-}"
            assert row.get("numeric_value", "never included") not in instruction
        else:
            assert "env" not in config["verifier"]
            assert (task / "tests/validators" / f"{row['id']}.py").is_file()
            if row["evaluation_mode"] == "benchmark_best_known":
                assert set(case(task)["baselines"]) == {row["id"]}


def test_select_preserves_index_and_refuses_stale_files(tmp_path):
    dest = tmp_path / "subset"
    assert export_dataset(dest, "131", problems=["conway_99_graph"]) == 1
    assert case(dest / "conway_99_graph")["index"] == 124
    with pytest.raises(ValueError, match="not empty"):
        export_dataset(dest, "113", problems=[CUBES])
    with pytest.raises(ValueError, match="Unknown"):
        export_dataset(dest, "113", problems=["conway_99_graph"])
    custom = tmp_path / "custom.json"
    custom.write_text('[{"id": "../escape"}]')
    with pytest.raises(ValueError, match="safe"):
        export_dataset(dest, "113", data_file=custom)


def test_legacy_regrade_uses_bare_task_names(tmp_path):
    dest = tmp_path / "legacy"
    export_dataset(dest, "113", problems=[CUBES], legacy_task_names=True)
    assert "task" not in tomllib.loads((dest / CUBES / "task.toml").read_text())


def test_export_rejects_duplicate_package_names(tmp_path):
    data = tmp_path / "cases.json"
    data.write_text(json.dumps([{"id": "Example"}, {"id": "example"}]))
    with pytest.raises(ValueError, match="unique after lowercasing"):
        export_dataset(tmp_path / "tasks", "113", data_file=data)


def test_metric_uses_graded_attempts(tasks, tmp_path):
    task = tasks / CUBES
    rewards = tmp_path / "rewards.jsonl"
    (tmp_path / "solution.py").write_text("def proposed_solution(): return [4, 4, 4]")
    with rewards.open("w") as stream:
        for expected, answer in [(1, task / "solution"), (0, tmp_path)]:
            logs = tmp_path / str(expected)
            verify(case(task), answer, logs)
            assert_reward(logs, expected)
            stream.write((logs / "reward.json").read_text())
        stream.write("null\n")
    output = tmp_path / "mean.json"
    subprocess.run(
        [sys.executable, tasks / "metric.py", "-i", rewards, "-o", output], check=True
    )
    assert json.loads(output.read_text()) == {"reward": 0.5}


def test_repeat_export_preserves_user_edits(tmp_path):
    dest = tmp_path / "subset"
    assert export_dataset(dest, "161", problems=[CUBES]) == 1
    instruction = dest / CUBES / "instruction.md"
    original = instruction.stat()
    assert export_dataset(dest, "expanded", problems=[CUBES]) == 1
    assert instruction.stat().st_ino == original.st_ino
    edited = "x" * original.st_size
    instruction.write_text(edited)
    with pytest.raises(ValueError, match="not empty"):
        export_dataset(dest, "161", problems=[CUBES])
    assert instruction.read_text() == edited


@pytest.mark.parametrize("baseline", [None, {"value": 1}, {"direction": "minimize"}])
def test_export_rejects_unscorable_benchmark(tmp_path, baseline):
    pid = "diff_basis_upper"
    path = tmp_path / "baselines.json"
    rows = [] if baseline is None else [{"problem_id": pid, "baseline": baseline}]
    path.write_text(json.dumps(rows))
    output = tmp_path / "tasks"
    with pytest.raises(ValueError, match="benchmark baseline"):
        export_dataset(output, "161", problems=[pid], baselines_file=path)
    assert not output.exists()


def test_custom_numeric_export_validates_references_and_nullable_metadata(tmp_path):
    path = tmp_path / "problems.json"
    output = tmp_path / "tasks"
    problem = {
        "id": "custom",
        "evaluation_mode": "ground_truth_computable",
        "prompt": "Return a constant",
        "solvability": None,
    }
    for invalid in ({"numeric_value": 1.23}, {"test_points": [{"args": [1]}]}):
        path.write_text(json.dumps([problem | invalid]))
        with pytest.raises(ValueError, match="custom:"):
            export_dataset(output, "expanded", data_file=path)
        assert not output.exists()
    path.write_text(json.dumps([problem | {"numeric_value": "1.23"}]))
    export_dataset(output, "expanded", data_file=path)
    config = tomllib.loads((output / "custom/task.toml").read_text())
    assert "solvability" not in config["metadata"]


def test_validator_timeout_reaps_worker():
    before = set(multiprocessing.active_children())
    result = run_validator_with_timeout(time.sleep, 5, timeout=0.1)
    assert not result.valid and "timed out" in result.message
    assert set(multiprocessing.active_children()) <= before


def test_validator_startup_error_returns_validation_failure():
    with patch(
        "evaluate.multiprocessing.Process.start", side_effect=OSError("offline")
    ):
        result = run_validator_with_timeout(sum, [1, 2])
    assert not result.valid
    assert "Validator subprocess error: OSError: offline" in result.message


def test_standalone_sandbox_still_runs_without_package_imports():
    path = Path(__file__).resolve().parents[1] / "scripts/evaluator/sandbox.py"
    sandbox = runpy.run_path(str(path))
    result = sandbox["execute_sandboxed"]("def proposed_solution(): return 17")
    assert result and result.output == "17"


def test_missing_point_arguments_return_execution_failure():
    result = execute_sandboxed(
        "def proposed_solution(x): return x", test_points=[{"expected": "1"}]
    )
    assert result.status == ExecutionStatus.RUNTIME_ERROR
    assert "KeyError: 'args'" in result.error_message


def _validator_process_ids(_):
    return os.getpid(), os.getpgrp()


@pytest.mark.skipif(os.name != "posix", reason="requires process groups")
def test_validator_has_independent_process_group():
    pid, group = run_validator_with_timeout(_validator_process_ids, None, timeout=10)
    assert pid == group and group != os.getpgrp()


def test_overflowing_numeric_answer_scores_zero(tasks, tmp_path):
    (tmp_path / "solution.py").write_text("def proposed_solution(): return '1e1000000'")
    verify(case(tasks / MOMENT), tmp_path, tmp_path)
    assert int((tmp_path / "reward.txt").read_text()) == 0
    assert (
        json.loads((tmp_path / "evaluation.json").read_text())["matching_digits"] == 0
    )


def test_sandbox_launch_failure_is_infrastructure_error(tasks, tmp_path):
    with (
        patch.dict(os.environ, {"HORIZONMATH_SUBMISSION_USER": "nobody"}),
        patch("evaluator.sandbox.subprocess.run", side_effect=PermissionError),
        pytest.raises(PermissionError),
    ):
        verify(case(tasks / CUBES), tasks / CUBES / "solution", tmp_path)
    assert not (tmp_path / "reward.txt").exists()
    assert not (tmp_path / "reward.json").exists()
    assert not (tmp_path / "details.json").exists()


def test_native_python_module(tasks, tmp_path):
    source = '''from __future__ import annotations

def proposed_solution() -> DeferredAnnotation:
    """A fenced example ```python ... ``` is part of the docstring."""
    return[2642071652785051, -2641770614653715, -184725770857094]

if __name__ == "__main__":
    raise AssertionError("script entry point executed")
'''
    (tmp_path / "solution.py").write_text(source, encoding="utf-8-sig")
    verify(case(tasks / CUBES), tmp_path, tmp_path)
    assert int((tmp_path / "reward.txt").read_text()) == 1


@pytest.mark.parametrize(
    "pid, expected",
    [(CUBES, 1), ("dts_7_5_min_scope", 1), (MOMENT, 0), ("central_binomial_s5", 0)],
)
def test_packaged_oracles_without_credentials(tasks, tmp_path, pid, expected):
    # Run trusted fixtures with only the exported scripts importable. No checkout,
    # .env file, provider credentials or Harbor installation in the import path.
    task = tasks / pid
    code = """
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(sys.argv[1]) / 'tests/scripts'))
from verify import verify
task = Path(sys.argv[1])
verify(json.loads((task / 'tests/case.json').read_text()), task / 'solution', Path('out'))
"""
    subprocess.run(
        [sys.executable, "-I", "-B", "-c", code, str(task)],
        check=True,
        cwd=tmp_path,
        env={"PATH": os.defpath, "HOME": str(tmp_path)},
        timeout=45,
    )
    logs = tmp_path / "out"
    assert_reward(logs, expected)
    result = json.loads((logs / "evaluation.json").read_text())
    if expected == 0:
        assert result["matching_digits"] >= 20
        assert result["error_type"] == "compliance_indeterminate"


@pytest.mark.parametrize("verdict", [True, False, None])
def test_numeric_requires_review_and_preserves_helpers(tasks, tmp_path, verdict):
    response = (tasks / MOMENT / "solution/solution.py").read_text()
    response = response.replace("proposed_solution", "formula")
    (tmp_path / "solution.py").write_text(
        response + "\ndef proposed_solution():\n    return formula()"
    )
    reviewer = ComplianceResult(verdict, "fixture")
    with patch(
        "evaluate_responses.check_solution_compliance", return_value=reviewer
    ) as review:
        row = case(tasks / MOMENT)
        verify(row, tmp_path, tmp_path)
    assert review.call_args.kwargs["problem_prompt"] == row["problem"]["prompt"]
    assert review.call_args.args[0] == (tmp_path / "solution.py").read_text()
    assert_reward(tmp_path, int(verdict is True))


@pytest.mark.parametrize(
    "baseline, status",
    [
        (5, "beats_baseline"),
        (4, "matches_baseline"),
        (3, "below_baseline"),
        (None, "no_baseline"),
    ],
)
def test_benchmark_strict_improvement(tasks, tmp_path, baseline, status):
    pid = "diff_basis_upper"
    row = case(tasks / pid)
    if baseline is None:
        row["baselines"] = {}
    else:
        row["baselines"][pid]["baseline"]["value"] = baseline
    (tmp_path / "response.txt").write_text(
        "Candidate\n```python\ndef proposed_solution():\n    return {'n': 1, 'basis': [0,1]}\n```"
    )
    verify(row, tmp_path, tmp_path)
    result = json.loads((tmp_path / "evaluation.json").read_text())
    assert result["valid"] and result["baseline_comparison"]["result"] == status
    assert_reward(tmp_path, int(baseline == 5))


@pytest.mark.parametrize(
    "answer",
    [
        None,
        b"\xff",
        b"no answer",
        b"def proposed_solution(): return 1/0",
        b"def proposed_solution(): return [4,4,4]",
    ],
)
def test_bad_constructions_get_zero(tasks, tmp_path, answer):
    if answer is not None:
        (tmp_path / "solution.py").write_bytes(answer)
    verify(case(tasks / CUBES), tmp_path, tmp_path)
    assert (tmp_path / "reward.txt").read_text().strip() == "0"


def test_multipoint_never_exposes_expected_values_or_accepts_short_output(
    tasks, tmp_path
):
    points = [
        {"args": [1], "expected": "1.000000123456789"},
        {"args": [2], "expected": "2"},
    ]
    code = "def proposed_solution(x): return x"
    with (
        patch("evaluator.sandbox.subprocess.run") as run,
        patch.dict(
            os.environ,
            {"HORIZONMATH_SUBMISSION_USER": "nobody", "OPENAI_API_KEY": "secret"},
        ),
    ):
        run.return_value = SimpleNamespace(returncode=0, stdout="[]")
        execute_sandboxed(code, test_points=points)
    kwargs = run.call_args.kwargs
    assert points[0]["expected"] not in kwargs["input"]
    assert "OPENAI_API_KEY" not in kwargs["env"]
    assert kwargs["user"] == "nobody" and kwargs["extra_groups"] == []
    (tmp_path / "solution.py").write_text(code)
    with patch(
        "evaluator.batch.execute_sandboxed",
        return_value=ExecutionResult(ExecutionStatus.SUCCESS, "[]"),
    ):
        verify(case(tasks / "lane_emden_polytrope_function"), tmp_path, tmp_path)
    assert (tmp_path / "reward.txt").read_text().strip() == "0"


def test_benchmark_evaluation_defaults_to_harbor(tmp_path, monkeypatch):
    import run_benchmark

    monkeypatch.setattr(run_benchmark, "_project_root", tmp_path)
    monkeypatch.setattr(run_benchmark.signal, "signal", lambda *args: None)
    row = {"problem_id": CUBES, "mode": "construction", "valid": True}
    with (
        patch("run_benchmark.call_openrouter", return_value={"content": "answer"}),
        patch("harbor_adapter.runner.subprocess.run") as launch,
        patch("harbor_adapter.runner.read_job") as read,
        patch("evaluate_responses.evaluate_response") as local,
        pytest.raises(SystemExit) as exit_info,
    ):
        launch.return_value.returncode = 0
        read.return_value = ([dict(row, harbor_trial="trial")], {}, 1)
        run_benchmark.main(["--problem", CUBES, "--dataset", "161", "--evaluate"])
    assert exit_info.value.code == 0
    local.assert_not_called()
    command = launch.call_args.args[0]
    assert command[1:4] == ["-m", "harbor.cli.main", "run"]
    assert command[command.index("-a") + 1] == "harbor_adapter.agents:ReplayAgent"
    tasks = Path(command[command.index("-p") + 1])
    assert [task.name for task in tasks.iterdir() if task.is_dir()] == [CUBES]
    assert case(tasks / CUBES)["index"] == 40
    (directory,) = (tmp_path / "results").iterdir()
    assert json.loads((directory / "evaluation.jsonl").read_text()) == row
    summary = json.loads((directory / "summary.json").read_text())
    assert summary["dataset"] == "expanded" and summary["passed"] == 1


@pytest.mark.parametrize("status", [0, 1])
def test_failed_or_incomplete_harbor_regrade_preserves_scores(tmp_path, status):
    import evaluate_responses

    answer = {"problem_id": CUBES, "response": "resumed"}
    (tmp_path / "responses.jsonl").write_text(
        json.dumps(dict(answer, response="")) + "\n" + json.dumps(answer)
    )
    for name in ("evaluation.jsonl", "summary.json"):
        (tmp_path / name).write_text("{}")
    with (
        patch("harbor_adapter.runner.subprocess.run") as launch,
        patch("harbor_adapter.runner.read_job", return_value=([], {}, 0)),
        patch("evaluate_responses.evaluate_response") as local,
        pytest.raises(SystemExit) as exit_info,
    ):
        launch.return_value.returncode = status
        evaluate_responses.main([str(tmp_path), "--force"])
    assert exit_info.value.code == 2
    local.assert_not_called()
    (saved,) = (tmp_path / "harbor").glob("*/responses.jsonl")
    assert json.loads(saved.read_text()) == answer
    for name in ("evaluation.jsonl", "summary.json"):
        assert (tmp_path / name).read_text() == "{}"


def test_collect_uses_harbor_reward_index(tasks, tmp_path):
    job = tmp_path / "job"
    trial = job / "sample"
    trial.mkdir(parents=True)
    verify(case(tasks / CUBES), tasks / CUBES / "solution", trial / "verifier")
    (trial / "result.json").write_text(
        json.dumps({"task_name": CUBES, "agent_info": {"name": "oracle"}})
    )
    result = {
        "started_at": "2026-12-31T01:00:00",
        "finished_at": "2026-12-31T01:00:01",
        "n_total_trials": 1,
        "stats": {
            "evals": {"oracle": {"reward_stats": {"reward": {"1.0": ["sample"]}}}}
        },
    }
    (job / "result.json").write_text(json.dumps(result))
    assert collect(job, tmp_path / "summary")["passed"] == 1
    # The package name is lowercase even when the original ID contains capitals.
    pid = "vdw_W72_ap7"
    evaluation = trial / "verifier/evaluation.json"
    original = evaluation.read_text()
    evaluation.write_text(json.dumps(dict(json.loads(original), problem_id=pid)))
    (trial / "result.json").write_text(
        json.dumps(
            {"task_name": "horizonmath/vdw_w72_ap7", "agent_info": {"name": "oracle"}}
        )
    )
    assert collect(job, tmp_path / "mixed")["passed"] == 1
    evaluation.write_text(original)
    with pytest.raises(ValueError, match="Inconsistent"):
        collect(job, tmp_path / "mismatched")
    # Harbor can retain a valid reward after agent errors, including missing
    # replay records. A failed custom agent must not become a reported score.
    for agent in ("horizonmath-replay", "horizonmath-direct"):
        (trial / "result.json").write_text(
            json.dumps(
                {
                    "task_name": CUBES,
                    "agent_info": {"name": agent},
                    "exception_info": {"exception_type": "ValueError"},
                }
            )
        )
        with pytest.raises(ValueError, match="Resolve the agent error"):
            collect(job, tmp_path / "other")
    result["n_total_trials"] = 2
    (job / "result.json").write_text(json.dumps(result))
    with pytest.raises(ValueError, match="Incomplete"):
        collect(job, tmp_path / "other")


def test_harbor_discovers_all_tasks(tasks):
    pytest.importorskip("harbor")
    from harbor.cli.config_validation import validate_local_sources
    from harbor.models.job.config import AgentConfig, DatasetConfig, JobConfig

    config = JobConfig(
        datasets=[DatasetConfig(path=tasks)], agents=[AgentConfig(name="nop")]
    )
    report = asyncio.run(validate_local_sources(config))
    report.raise_for_errors()
    assert report.n_trials == 161
    subset = DatasetConfig(path=tasks, task_names=[CUBES, "vdw_W72_ap7"])
    selected = asyncio.run(subset.get_task_configs())
    assert {row.path.name for row in selected} == {CUBES, "vdw_W72_ap7"}


@pytest.mark.parametrize("response", ["unmodified text", None])
def test_harbor_agents(tasks, tmp_path, response):
    pytest.importorskip("harbor")
    from harbor.models.agent.context import AgentContext
    from harbor.models.task.task import Task
    from harbor_adapter.agents import DirectAgent, ReplayAgent

    task = Task(tasks / CUBES)
    uploads = {}

    async def upload(path, target):
        uploads[target] = path.read_text()

    env = SimpleNamespace(
        environment_dir=task.paths.environment_dir, upload_file=upload
    )
    context = AgentContext()
    record = {
        "problem_id": CUBES,
        "response": response,
        "usage": {"input_tokens": 42},
    }
    direct = DirectAgent(logs_dir=tmp_path, model_name="openrouter/openai/gpt-5.2")
    with patch("run_benchmark.run_single_problem", return_value=record) as generate:
        asyncio.run(direct.run(task.instruction, env, context))
    problem, index, provider, model = generate.call_args.args
    assert (index, provider, model) == (40, "openrouter", "openai/gpt-5.2")
    assert problem["prompt"] == case(tasks / CUBES)["problem"]["prompt"]
    assert context.n_input_tokens == 42
    assert uploads.pop("/logs/artifacts/response.txt") == (response or "")
    assert json.loads((tmp_path / "response.json").read_text()) == record
    path = tmp_path / "responses.jsonl"
    unrelated = {"problem_id": "other", "response": "unselected"}
    path.write_text((json.dumps(unrelated) + "\n") * 2 + json.dumps(record) + "\n")
    replay = ReplayAgent(logs_dir=tmp_path, responses=str(path))
    asyncio.run(replay.run(task.instruction, env, AgentContext()))
    assert uploads["/logs/artifacts/response.txt"] == (response or "")
    assert json.loads((tmp_path / "response.json").read_text()) == record
    with pytest.raises(ValueError, match="No saved response"):
        replay.respond({"id": MOMENT}, 9)
    # Some filesystems give consecutive writes the same modification time.
    before = path.stat()
    path.write_text(path.read_text() * 2)
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    with pytest.raises(ValueError, match="Ambiguous"):
        replay.respond(problem, index)


def test_replay_interrupted_run_retains_complete_records(tmp_path):
    pytest.importorskip("harbor")
    from harbor_adapter.agents import ReplayAgent

    path = tmp_path / "responses.jsonl"
    good = {"problem_id": CUBES, "response": "completed"}
    path.write_bytes(
        json.dumps(good).encode() + b'\n{"problem_id":"elliptic_k_moment_3","respo'
    )
    replay = ReplayAgent(logs_dir=tmp_path, responses=path)
    assert replay.respond({"id": CUBES}, 40) == good
    with pytest.raises(ValueError, match="No saved response"):
        replay.respond({"id": MOMENT}, 9)


@pytest.mark.parametrize("second, expected", [("4", 1), ("5", 0)])
def test_multipoint_checks_every_value(tmp_path, second, expected):
    row = {
        "problem": {
            "id": "square",
            "prompt": "Square x",
            "evaluation_mode": "ground_truth_computable",
            "test_points": [
                {"args": ["1"], "expected": "1"},
                {"args": ["2"], "expected": second},
            ],
        },
        "index": 0,
        "baselines": {},
    }
    (tmp_path / "solution.py").write_text("def proposed_solution(x): return x*x")
    with patch(
        "evaluate_responses.check_solution_compliance",
        return_value=ComplianceResult(True, "ok"),
    ) as review:
        verify(row, tmp_path, tmp_path)
    assert review.call_count == expected
    assert int((tmp_path / "reward.txt").read_text()) == expected


@pytest.mark.skipif(
    os.getenv("HORIZONMATH_DOCKER_TEST") != "1", reason="requires Docker and Harbor"
)
def test_harbor_docker(tasks, tmp_path):
    """Real container, artifact transfer, reward parsing and host-side collection."""
    import shutil

    harbor = shutil.which("harbor")
    assert harbor, "Install the harbor dependency group"
    for agent, expected in (("oracle", 2), ("nop", 0)):
        subprocess.run(
            [
                harbor,
                "run",
                "-p",
                str(tasks),
                "-a",
                agent,
                "-n",
                "1",
                "-i",
                CUBES,
                "-i",
                "dts_7_5_min_scope",
                "-o",
                str(tmp_path),
                "--job-name",
                agent,
            ],
            check=True,
            cwd=tmp_path,
        )
        summary = collect(tmp_path / agent, tmp_path / f"{agent}-report")
        assert summary["total_problems"] == 2
        assert summary["passed"] == expected
