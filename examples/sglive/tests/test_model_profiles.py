"""Check which profile a model's name finds."""

from __future__ import annotations

import pytest
from gateway.model_profiles import ModelProfile, model_profile

LOW_EFFORT = {"effort": "low"}
PIXELS = ModelProfile(pixel_coordinates=True)
DEEPSEEK = ModelProfile(pixel_coordinates=True, kept_screens=12)


def anthropic_profile(**params: object) -> ModelProfile:
    return ModelProfile(
        anthropic_api=True, anthropic_params=params, pixel_coordinates=True
    )


@pytest.mark.parametrize(
    ("model", "profile"),
    [
        (
            "claude-sonnet-5-5",
            anthropic_profile(
                thinking={"type": "between_tools"}, output_config=LOW_EFFORT
            ),
        ),
        ("claude-haiku-5", anthropic_profile(thinking={"type": "disabled"})),
        (
            "claude-opus-5",
            anthropic_profile(max_tokens=4000, output_config=LOW_EFFORT),
        ),
        # Another host serves Claude through Chat Completions.
        ("anthropic/claude-sonnet-5-5", PIXELS),
        ("deepseek-flash", DEEPSEEK),
        ("deepseek-ai/DeepSeek-V4", DEEPSEEK),
        (
            "moonshotai/Kimi-K3",
            ModelProfile(
                pixel_coordinates=True,
                custom_temperature=False,
                thinking_switch=False,
                kept_screens=12,
            ),
        ),
        (
            "kimi-k2.7-code",
            ModelProfile(custom_temperature=False, thinking_switch=False),
        ),
        (
            "kimi-k2.7-code-highspeed",
            ModelProfile(custom_temperature=False, thinking_switch=False),
        ),
        ("kimi-k2.6", ModelProfile(custom_temperature=False)),
        ("kimi-k2.5", ModelProfile(custom_temperature=False)),
        ("kimi-k2", ModelProfile()),
        ("gpt-4o", ModelProfile(sglang_extensions=False)),
        ("openai/gpt-4o", ModelProfile(sglang_extensions=False)),
        (
            "gpt-6",
            ModelProfile(sglang_extensions=False, custom_temperature=False),
        ),
        ("openai/gpt-oss-120b", ModelProfile()),
        ("Qwen/Qwen3-ASR-1.7B", ModelProfile(vocabulary_prompt=True)),
        ("Qwen3-ASR-0.6B-4bit", ModelProfile(vocabulary_prompt=True)),
        ("Qwen/Qwen3.8-27B", ModelProfile()),
        ("deepseek-ai/another-model", ModelProfile()),
    ],
)
def test_the_name_of_a_model_finds_its_profile(
    model: str, profile: ModelProfile
) -> None:
    assert model_profile(model) == profile
