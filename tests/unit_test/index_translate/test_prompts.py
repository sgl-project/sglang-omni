# SPDX-License-Identifier: Apache-2.0
"""Prompt construction parity with the single-stage plugin templates."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from transformers import AutoTokenizer

from sglang_omni.models.index_translate.audio import num_audio_tokens
from sglang_omni.models.index_translate.omni.prompts import (
    AUDIO_END,
    AUDIO_PAD,
    AUDIO_START,
    apply_chat_template_text,
    default_audio_prompt,
    has_media_part,
    render_audio_prompt_text,
    resolve_audio_prompt,
)


def legacy_default_audio_prompt(params):
    language = params.get("language")
    if params.get("task") == "translate":
        return "Translate the following audio into English: <audio>"
    elif language == "zh":
        return "请将这段音频转写为中文：<audio>"
    elif language == "en":
        return "Transcribe the following audio in English: <audio>"
    else:
        return "Transcribe the following audio: <audio>"


def legacy_audio_tail(params):
    prompt = params.get("prompt")
    if not isinstance(prompt, str) or not prompt:
        prompt = legacy_default_audio_prompt(params)
    else:
        pass
    if "<audio>" not in prompt:
        prompt = f"{prompt}\n<audio>"
    else:
        pass
    language = params.get("language") or "en"
    return prompt, str(language)


def legacy_audio_prompt_text(params, audio_tokens):
    user_prompt, _ = legacy_audio_tail(params)
    block = f"{AUDIO_START}{AUDIO_PAD * audio_tokens}{AUDIO_END}"
    content = user_prompt.replace("<audio>", block, 1)
    return (
        f"<|im_start|>user\n{content}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


@pytest.mark.parametrize(
    ("params", "expected_prompt", "expected_language"),
    [
        (
            {"task": "translate"},
            "Translate the following audio into English: <audio>",
            "en",
        ),
        (
            {"language": "zh"},
            "请将这段音频转写为中文：<audio>",
            "zh",
        ),
        (
            {"language": "en"},
            "Transcribe the following audio in English: <audio>",
            "en",
        ),
        (
            {},
            "Transcribe the following audio: <audio>",
            "en",
        ),
        (
            {"prompt": "Custom prompt", "language": "zh"},
            "Custom prompt\n<audio>",
            "zh",
        ),
    ],
)
def test_audio_prompt_selection_matches_legacy(
    params,
    expected_prompt,
    expected_language,
):
    assert default_audio_prompt(params) == legacy_default_audio_prompt(params)
    prompt, language = resolve_audio_prompt(params)
    legacy_prompt, legacy_language = legacy_audio_tail(params)
    assert prompt == legacy_prompt == expected_prompt
    assert language == legacy_language == expected_language


def test_audio_prompt_text_matches_legacy_layout():
    params = {"prompt": "<audio>\nTranscribe the speech.", "language": "en"}
    rendered = render_audio_prompt_text(
        resolve_audio_prompt(params)[0],
        13,
    )
    assert rendered == legacy_audio_prompt_text(params, 13)
    assert rendered.count(AUDIO_PAD) == 13
    assert AUDIO_START in rendered
    assert AUDIO_END in rendered


def test_audio_token_formula():
    assert num_audio_tokens(100) == 13
    assert num_audio_tokens(50) == 7


def test_media_part_detection():
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}},
                {"type": "text", "text": "describe"},
            ],
        }
    ]
    assert has_media_part(messages, ("image", "image_url", "input_image"))
    assert not has_media_part(messages, ("audio", "input_audio"))
    string_messages = [{"role": "user", "content": "plain text"}]
    assert not has_media_part(string_messages, ("image", "image_url"))


def find_test_model_path() -> Path:
    override = os.environ.get("INDEX_OMNI_TEST_MODEL")
    if override:
        return Path(override)
    else:
        return (
            Path(__file__).resolve().parents[3]
            / "models"
            / "Index-Translate-omni-2B-FP8"
        )


def test_tokenizer_chat_and_audio_prompt_parity():
    model_path = find_test_model_path()
    if not (model_path / "tokenizer.json").is_file():
        pytest.skip(f"Index-Omni tokenizer not available at {model_path}")
    else:
        pass
    tokenizer = AutoTokenizer.from_pretrained(str(model_path))
    messages = [
        {
            "role": "user",
            "content": "将下面这句话翻译成英文：人工智能正在改变内容创作的方式。",
        }
    ]
    expected = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    assert apply_chat_template_text(tokenizer, messages) == expected

    params = {"prompt": "<audio>\nTranscribe the speech.", "language": "en"}
    rendered = render_audio_prompt_text(resolve_audio_prompt(params)[0], 13)
    input_ids = tokenizer.encode(rendered, add_special_tokens=False)
    pad_id = tokenizer.convert_tokens_to_ids(AUDIO_PAD)
    assert input_ids.count(pad_id) == 13
    assert rendered == legacy_audio_prompt_text(params, 13)
