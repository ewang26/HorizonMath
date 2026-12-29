"""Check the settings sent to Gemini and saved with each answer."""

import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

from run_benchmark import main, run_single_problem


@pytest.mark.parametrize(
    "model, effort, limit",
    [
        ("gemini-4-neon", "xhigh", 1_048_576),
        ("gemini-4-carbon", "high", 1_048_576),
        ("gemini-3.1-pro-preview", "high", 65_536),
    ],
)
def test_gemini_generation_settings(model, effort, limit):
    with patch("run_benchmark.genai.Client") as client:
        generate = client.return_value.models.generate_content
        generate.return_value.text = "9"
        generate.return_value.usage_metadata = None
        result = run_single_problem({"id": "test", "prompt": "3 * 3"}, 0, "gemini", model)

    config = generate.call_args.kwargs["config"]
    assert config.thinking_config.thinking_level == effort.upper()
    assert config.max_output_tokens == limit
    assert result["reasoning_effort"] == effort


@pytest.mark.parametrize("model, effort", [("gemini-4-neon", "xhigh"), ("gemini-4-carbon", "high")])
def test_resume_uses_saved_gemini_model(tmp_path, monkeypatch, model, effort):
    (tmp_path / "config.json").write_text(json.dumps({"provider": "gemini", "model": model}))
    monkeypatch.setattr(sys, "argv", ["run_benchmark.py", "--resume", str(tmp_path), "--range", "0-0"])
    with patch("run_benchmark.signal.signal"), patch("run_benchmark.run_single_problem", return_value={}) as run:
        with pytest.raises(SystemExit) as exit_info:
            main()
    assert exit_info.value.code == 0
    run.assert_called_once()
    assert run.call_args.args[2:4] == ("gemini", model)
    assert run.call_args.kwargs["reasoning_effort"] == effort


@pytest.mark.parametrize("override", [("--provider", "openrouter"), ("--model", "gemini-4-carbon")])
def test_resume_rejects_conflicting_model(tmp_path, monkeypatch, override):
    saved = {"provider": "gemini", "model": "gemini-4-neon"}
    (tmp_path / "config.json").write_text(json.dumps(saved))
    monkeypatch.setattr(sys, "argv", ["run_benchmark.py", "--resume", str(tmp_path), *override, "--debug"])
    with pytest.raises(SystemExit) as exit_info:
        main()
    assert exit_info.value.code == 2
    assert not (tmp_path / "prompts.jsonl").exists()


@pytest.mark.parametrize("mode", ["ground_truth_computable", "benchmark_best_known", "new_construction"])
def test_instructions_follow_evaluation_mode(mode):
    problem = {"id": "test", "prompt": "Example", "evaluation_mode": mode}
    with patch("run_benchmark.genai.Client") as client:
        generate = client.return_value.models.generate_content
        generate.return_value.text = "def proposed_solution(): return 1"
        generate.return_value.usage_metadata = None
        run_single_problem(problem, 0, "gemini", "gemini-4-neon")

    instructions = generate.call_args.kwargs["config"].system_instruction
    assert "proposed_solution" in instructions
    assert ("closed-form" in instructions) == (mode == "ground_truth_computable")
    assert ("strictly improves" in instructions) == (mode == "benchmark_best_known")
