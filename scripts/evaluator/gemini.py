"""Gemini generation settings shared by the solver and permissibility checker."""

from google.genai import types


def thinking_level(model: str) -> types.ThinkingLevel:
    if model.removeprefix("models/") == "gemini-4-neon":
        return types.ThinkingLevel.XHIGH
    return types.ThinkingLevel.HIGH


def generation_config(model: str, **kwargs) -> types.GenerateContentConfig:
    name = model.removeprefix("models/")
    if name in {"gemini-4-neon", "gemini-4-carbon"}:
        # The API deducts input tokens from this shared context budget.
        # google-genai >= 2.34 automatically follows continuation tokens.
        kwargs["max_output_tokens"] = 1_048_576
    elif name == "gemini-3.1-pro-preview":
        kwargs["max_output_tokens"] = 65_536
    return types.GenerateContentConfig(
        thinking_config=types.ThinkingConfig(thinking_level=thinking_level(model)),
        **kwargs,
    )
