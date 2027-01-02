"""Check which profile a model's name finds."""

from __future__ import annotations

import pytest
from gateway.executor.requests import with_reasoning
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
                faster_defaults=True,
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


def test_a_model_with_a_thinking_switch_and_no_levels_thinks_within_a_budget() -> None:
    body = {"model": "MiniCPM-o-5.5", "max_tokens": 400}
    url = "http://127.0.0.1:28951/v1"
    thinking = with_reasoning(dict(body), "low", url)
    assert "reasoning_effort" not in thinking
    assert thinking["chat_template_kwargs"] == {
        "enable_thinking": True,
        "thinking_budget": 400,
    }
    assert with_reasoning(dict(body), "none", url)["reasoning_effort"] == "none"
    assert "chat_template_kwargs" not in with_reasoning(dict(body), None, url)


@pytest.mark.parametrize(
    "name", ["MiniCPM-o-5.5", "/models/MiniCPM-o-5_5", "/home/minicpm55/model"]
)
def test_minicpm_is_known_by_its_folder_names(name):
    assert model_profile(name).takes_sound


def test_other_minicpm_models_keep_the_default():
    assert not model_profile("openbmb/MiniCPM-o-2_6").takes_sound
