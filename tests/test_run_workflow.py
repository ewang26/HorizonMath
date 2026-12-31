"""Offline regression tests for generation, resume and scoring."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import aggregate_results
import evaluate_responses
import run_benchmark
from evaluator import ComplianceResult, evaluate_single, execute_sandboxed
from evaluator.sandbox import ExecutionResult, ExecutionStatus


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.setattr(run_benchmark, "_project_root", tmp_path)
    monkeypatch.setattr(run_benchmark.signal, "signal", lambda *args: None)
    monkeypatch.delenv("OPENMATH_API_TIMEOUT_MINUTES", raising=False)
    return tmp_path


def run(*args, code=0):
    with pytest.raises(SystemExit) as outcome:
        run_benchmark.main(list(map(str, args)))
    assert outcome.value.code == code


def test_generate_and_evaluate_same_selection(workspace):
    response = {"content": "def proposed_solution():\n    return {'n': 3, 'basis': [0, 1, 3]}"}
    with patch("run_benchmark.call_openrouter", return_value=response) as api:
        run("--problem", "diff_basis_upper", "--evaluate", "--local")
        assert api.call_args.args[1] == "openai/gpt-6.2-sol"
    directory, = (workspace / "results").iterdir()
    row = json.loads((directory / "evaluation.jsonl").read_text())
    assert row["valid"] and row["baseline_comparison"]["result"] == "below_baseline"
    summary = json.loads((directory / "summary.json").read_text())
    assert summary["total_problems"] == 1 and summary["passed"] == 0
    run("--resume", directory, "--evaluate", code=2)


def test_debug_and_resume_custom_file(workspace):
    data = workspace / "custom problems.json"
    data.write_text(json.dumps([{"id": str(i), "prompt": str(i), "numeric_value": "2"} for i in range(3)]))
    with patch("run_benchmark.call_openrouter") as api:
        run("--debug", "--evaluate", "--range", "1-2", "--data-file", data,
            "--api-timeout-minutes", "2", "--reasoning-effort", "medium", "--empty-retries", "0")
        directory, = (workspace / "results").iterdir()
        assert not (directory / "responses.jsonl").exists()
        for conflict in (("--all",), ("--reasoning-effort", "high"), ("--data-file", "other")):
            run("--resume", directory, *conflict, code=2)
        api.assert_not_called()
        api.side_effect = [{"content": "def proposed_solution(): return 2"}, {"content": ""}]
        run("--resume", directory, "--evaluate", code=1)
        assert not (directory / "evaluation.jsonl").exists()
        with pytest.raises(SystemExit):
            evaluate_responses.main([str(directory)])
        api.side_effect = [{"content": "def proposed_solution(): return 3"}]
        with patch("evaluate_responses.check_solution_compliance",
                   return_value=ComplianceResult(compliant=None, reason="no majority")) as reviewer:
            run("--resume", directory, "--evaluate", "--local")
            reviewer.assert_called_once()
        assert [c.args[0] for c in api.call_args_list] == ["1", "2", "2"]
        assert api.call_args.kwargs["timeout_seconds"] == 120
        assert api.call_args.kwargs["reasoning_effort"] == "medium"
        summary = json.loads((directory / "summary.json").read_text())
        assert (summary["failed"], summary["indeterminate"], summary["passed"]) == (1, 1, 0)


@pytest.mark.parametrize("bad", ["{", '{"problem_id":"bogus","response":"x"}',
                                '{"problem_id":"diff_basis_upper","response":"x"}',
                                '{"problem_id":"other","response":""}'])
def test_reject_bad_rows_before_overwriting_scores(tmp_path, bad):
    output = tmp_path / "evaluation.jsonl"
    output.write_text("existing")
    (tmp_path / "responses.jsonl").write_text('{"problem_id":"diff_basis_upper","response":"x"}\n' + bad)
    with patch("evaluate_responses.evaluate_response") as evaluate, pytest.raises(SystemExit):
        evaluate_responses.main([str(tmp_path), "--force"])
    evaluate.assert_not_called()
    assert output.read_text() == "existing"


def test_response_tools_and_timeout():
    with patch("run_benchmark.genai.Client") as client:
        generate = client.return_value.models.generate_content
        generate.return_value.text = "answer"
        generate.return_value.usage_metadata = None
        problem = {"prompt": "example", "id": "p"}
        run_benchmark.run_single_problem(problem, 0, "gemini", "gemini-4-carbon", api_timeout_seconds=2)
        assert client.call_args.kwargs["http_options"].timeout == 2000
        assert not generate.call_args.kwargs["config"].tools
        run_benchmark.run_single_problem(problem, 0, "gemini", "gemini-4-carbon", tools=True)
        assert len(generate.call_args.kwargs["config"].tools) == 2
    with patch("run_benchmark.openai.OpenAI") as client:
        create = client.return_value.responses.create
        run_benchmark.call_openai("example")
        assert "tools" not in create.call_args.kwargs
        run_benchmark.call_openai("example", tools=True)
        assert create.call_args.kwargs["tools"] == [{"type": "web_search"}]


def test_multi_point_answer_requires_every_result():
    problem = {"id": "p", "test_points": [{"args": [x], "expected": str(x)} for x in (1, 2)]}
    code = "def proposed_solution(x): return x"
    assert evaluate_single(code, problem, 0).success
    for output in ('[]', '["1"]', '["1", "2", "3"]', '{}'):
        with patch("evaluator.batch.execute_sandboxed", return_value=ExecutionResult(ExecutionStatus.SUCCESS, output)):
            assert not evaluate_single(code, problem, 0).success


def test_submission_does_not_inherit_key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    result = execute_sandboxed('import os\ndef proposed_solution(): return "OPENAI_API_KEY" in os.environ')
    assert result.output == "False"


def test_aggregate_disjoint_runs_only(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    for folder in (a, b):
        folder.mkdir()
        (folder / "config.json").write_text('{"model":"same","dataset":"113"}')
        (folder / "evaluation.jsonl").write_text('{"problem_id":"p","mode":"numeric","success":true}')
    with pytest.raises(ValueError, match="duplicate"):
        aggregate_results.load_evaluations([a, b])
    (b / "evaluation.jsonl").write_text('{"problem_id":"q","mode":"construction","valid":false}')
    (b / "config.json").write_text('{"model":"other"}')
    with pytest.raises(ValueError, match="model"):
        aggregate_results.load_evaluations([a, b])
    (b / "config.json").write_text('{"model":"same","dataset":"original"}')
    out = tmp_path / "combined"
    aggregate_results.main([str(a), str(b), "-o", str(out)])
    summary = json.loads((out / "summary.json").read_text())
    assert summary["total_problems"] == 2 and summary["passed"] == 1


def test_tmux_forwards_literal_arguments(tmp_path):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    wrapper = shutil.copy(SCRIPTS / "tmux_run.sh", scripts)
    for name, body in [("tmux", 'shift 4\nexec "$@"'), ("uv", 'printf "%s\\n" "$@" > args')]:
        path = tmp_path / name
        path.write_text("#!/bin/bash\n" + body)
        path.chmod(0o755)
    env = {**os.environ, "PATH": str(tmp_path) + os.pathsep + os.environ["PATH"]}
    subprocess.run([wrapper], env=env, check=True)
    assert (tmp_path / "args").read_text().splitlines() == [
        "run", "scripts/run_benchmark.py", "--parallel", "5", "--evaluate",
    ]
    folder = "results/a b; $(echo hi)"
    for phase in ("generate", "evaluate", "both"):
        subprocess.run(["bash", wrapper, "--phase", phase, "--resume", folder], env=env, check=True)
        args = (tmp_path / "args").read_text().splitlines()
        assert args.count(folder) == 1 and "--force" not in args
        assert ("--evaluate" in args) == (phase == "both")
        assert ("scripts/evaluate_responses.py" in args) == (phase == "evaluate")


def test_legacy_generation_error_can_be_retried_without_force(workspace):
    directory = workspace / "legacy"
    directory.mkdir()
    (directory / "config.json").write_text('{"provider":"openrouter","model":"old"}')
    (directory / "evaluation.jsonl").write_text('{"problem_id":"diff_basis_upper","error_type":"runtime"}\n')
    (directory / "responses.jsonl").write_text('{"problem_id":"diff_basis_upper","response":""}\n')
    with patch("run_benchmark.call_openrouter", return_value={"content": "no solution"}) as api:
        run("--resume", directory, code=2)
        api.assert_not_called()
        run("--resume", directory, "--problem", "diff_basis_upper", "--evaluate", "--local")
        assert api.call_args.args[1] == "old"
    assert json.loads((directory / "summary.json").read_text())["failed"] == 1
    assert len(list(directory.glob("previous_evaluation_*/evaluation.jsonl"))) == 1


def test_interrupted_rescore_preserves_previous_results(tmp_path):
    (tmp_path / "responses.jsonl").write_text('{"problem_id":"diff_basis_upper","response":"x"}')
    for name in ("summary.json", "evaluation.jsonl"):
        (tmp_path / name).write_text("{}")
    with patch("evaluate_responses.evaluate_response", side_effect=KeyboardInterrupt), pytest.raises(KeyboardInterrupt):
        evaluate_responses.main([str(tmp_path), "--force", "--local"])
    for name in ("summary.json", "evaluation.jsonl"):
        assert (tmp_path / name).read_text() == "{}"


def test_local_batch_rejects_unknown_problem_and_empty_numeric_set(tmp_path):
    import evaluate

    path = tmp_path / "batch.jsonl"
    with patch.object(sys, "argv", ["evaluate.py", "--batch", str(path)]):
        for pid in ("missing", "diff_basis_upper"):
            path.write_text(json.dumps({"problem_id": pid, "response": "x"}))
            with pytest.raises(SystemExit) as error:
                evaluate.main()
            assert error.value.code == 2


@pytest.mark.parametrize("error", ["runtime", "extraction"])
def test_old_tmux_resume_preserves_partial_scores_and_retries_only_missing(workspace, error):
    (workspace / "config.json").write_text('{"provider":"openrouter","model":"openai/gpt-5.2"}')
    responses = ['{"problem_id":"w4_watson_integral","response":"x"}']
    if error == "extraction":
        responses.append('{"problem_id":"diff_basis_upper","response":""}')
    (workspace / "responses.jsonl").write_text("\n".join(responses))
    original = json.dumps({"problem_id": "diff_basis_upper", "error_type": error}) + "\n"
    original += '{"problem_id":"w4_watson_integral","mode":"numeric","success":false}\n'
    (workspace / "evaluation.jsonl").write_text(original)
    (workspace / "summary.json").write_text('{"total_problems":2}')
    with patch("run_benchmark.call_openrouter", return_value={"content": "no answer"}) as api:
        run("--resume", workspace, "--evaluate", "--local")
        api.assert_called_once()
        assert api.call_args.args[1] == "openai/gpt-5.2"
    backup, = workspace.glob("previous_evaluation_*")
    assert (backup / "evaluation.jsonl").read_text() == original
    assert (backup / "summary.json").read_text() == '{"total_problems":2}'
    rows = [json.loads(line) for line in (workspace / "responses.jsonl").read_text().splitlines()]
    assert [r["problem_id"] for r in rows if r["response"]] == ["w4_watson_integral", "diff_basis_upper"]
    assert json.loads((workspace / "summary.json").read_text())["total_problems"] == 2


@pytest.mark.parametrize("provider, model", [("gemini", "gemini-4-carbon"), ("openai", "gpt-5.2")])
def test_aggregate_respects_implicit_legacy_tools(tmp_path, provider, model):
    old, new = tmp_path / "old", tmp_path / "new"
    for folder in (old, new):
        folder.mkdir()
        config = {"provider": provider, "model": model}
        if folder == new:
            config["tools"] = False
        (folder / "config.json").write_text(json.dumps(config))
        (folder / "evaluation.jsonl").write_text(json.dumps({"problem_id": folder.name, "mode": "numeric"}))
    with pytest.raises(ValueError, match="tools"):
        aggregate_results.load_evaluations([old, new])
