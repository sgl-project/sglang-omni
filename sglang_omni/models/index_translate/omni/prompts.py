# SPDX-License-Identifier: Apache-2.0
"""Prompt construction helpers for Index-Translate-Omni.

The templates match the released single-stage inference path so the split
pipeline keeps the same rendered prompts.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from transformers import PreTrainedTokenizerBase

from sglang_omni.models.index_translate.audio import (
    AUDIO_END,
    AUDIO_PAD,
    AUDIO_START,
    MAX_AUDIO_SECONDS,
    SAMPLE_RATE,
    build_feature_extractor,
)

AUDIO_MARKER = "<audio>"
IMAGE_PART_TYPES = ("image", "image_url", "input_image")
AUDIO_PART_TYPES = ("audio", "input_audio", "audio_url")


def default_audio_prompt(params: Mapping[str, object]) -> str:
    language = params.get("language")
    if params.get("task") == "translate":
        return "Translate the following audio into English: <audio>"
    elif language == "zh":
        return "请将这段音频转写为中文：<audio>"
    elif language == "en":
        return "Transcribe the following audio in English: <audio>"
    else:
        return "Transcribe the following audio: <audio>"


def resolve_audio_prompt(params: Mapping[str, object]) -> tuple[str, str]:
    prompt = params.get("prompt")
    if not isinstance(prompt, str) or not prompt:
        prompt = default_audio_prompt(params)
    else:
        pass
    if AUDIO_MARKER not in prompt:
        prompt = f"{prompt}\n{AUDIO_MARKER}"
    else:
        pass
    language = params.get("language") or "en"
    return prompt, str(language)


def render_audio_prompt_text(user_prompt: str, audio_tokens: int) -> str:
    audio_block = f"{AUDIO_START}{AUDIO_PAD * audio_tokens}{AUDIO_END}"
    content = user_prompt.replace(AUDIO_MARKER, audio_block, 1)
    return (
        f"<|im_start|>user\n{content}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def apply_chat_template_text(
    tokenizer: PreTrainedTokenizerBase,
    messages: Sequence[Mapping[str, object]],
) -> str:
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )


def has_media_part(
    messages: Sequence[Mapping[str, object]],
    part_types: tuple[str, ...],
) -> bool:
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        else:
            pass
        for part in content:
            if isinstance(part, Mapping) and part.get("type") in part_types:
                return True
            else:
                pass
    return False


__all__ = [
    "AUDIO_END",
    "AUDIO_MARKER",
    "AUDIO_PAD",
    "AUDIO_START",
    "AUDIO_PART_TYPES",
    "IMAGE_PART_TYPES",
    "MAX_AUDIO_SECONDS",
    "SAMPLE_RATE",
    "apply_chat_template_text",
    "build_feature_extractor",
    "default_audio_prompt",
    "has_media_part",
    "render_audio_prompt_text",
    "resolve_audio_prompt",
]
