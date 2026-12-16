"""Check the settings sent to Gemini and saved with each answer."""

import sys
from pathlib import Path
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

from run_benchmark import run_single_problem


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
