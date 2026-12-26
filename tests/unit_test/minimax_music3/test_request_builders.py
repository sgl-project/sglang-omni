# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import time

import pytest

from sglang_omni.models.minimax_music3.prompt import (
    clean_caption,
    normalize_lyrics,
    strip_markdown_residuals,
)
from sglang_omni.models.minimax_music3.request_builders import build_ttm_state
from sglang_omni.proto import OmniRequest, StagePayload


def payload(
    *,
    params: dict | None = None,
    tts_params: dict | None = None,
) -> StagePayload:
    return StagePayload(
        request_id="req-minimax",
        request=OmniRequest(
            inputs="[Verse]\nNowhere man",
            params=params or {},
            metadata={
                "tts_params": {
                    "instructions": "British art rock with warm vocals",
                    **(tts_params or {}),
                }
            },
        ),
        data={},
    )


def test_build_ttm_state_accepts_the_supported_contract() -> None:
    state = build_ttm_state(
        payload(params={"max_new_tokens": 250}, tts_params={"seed": 7})
    )

    assert state.seed == 7
    assert state.max_audio_frames == 250
    assert state.prompt is not None and state.prompt.endswith("<|audio_start|>")


@pytest.mark.parametrize("value", [0, 9001, 1.5, True])
def test_build_ttm_state_rejects_invalid_frame_limits(value: object) -> None:
    with pytest.raises(ValueError, match="max_new_tokens"):
        build_ttm_state(payload(params={"max_new_tokens": value}))


@pytest.mark.parametrize("value", [-1, 2**64, 1.5, True])
def test_build_ttm_state_rejects_invalid_seeds(value: object) -> None:
    with pytest.raises(ValueError, match="seed"):
        build_ttm_state(payload(tts_params={"seed": value}))


@pytest.mark.parametrize(
    "tts_params",
    [
        {"speed": 1.25},
        {"speed": "1.0"},
        {"voice": "alloy"},
        {"ref_audio": "/tmp/reference.wav"},
        {"language": "en"},
    ],
)
def test_build_ttm_state_rejects_ignored_speech_controls(
    tts_params: dict,
) -> None:
    with pytest.raises(ValueError, match="does not support|only supports"):
        build_ttm_state(payload(tts_params=tts_params))


@pytest.mark.parametrize("name", ["temperature", "top_p", "top_k"])
def test_build_ttm_state_rejects_explicit_sampling_controls(name: str) -> None:
    with pytest.raises(ValueError, match="sampling parameters"):
        build_ttm_state(payload(params={name: 0.5}))


def test_request_data_asks_the_scheduler_to_enforce_limits() -> None:
    """Without this flag validate_input_length never runs for this model."""
    from sglang_omni.models.minimax_music3.sglang_request_builder import (
        MiniMaxMusic3SGLangRequestData,
    )

    assert MiniMaxMusic3SGLangRequestData().enforce_request_limits is True


@pytest.mark.parametrize(
    ("raw_text", "expected"),
    [
        ("**bold** text", "bold text"),
        ("****nested****", "nested"),
        ("***a**", "*a"),
        ("****a***", "**a*"),
        ("**a***b**", "a*b**"),
        ("****a****b****", "ab"),
        ("x **** y", "x **** y"),
        ("****", ""),
        ("**unclosed", "**unclosed"),
        ("**a*b**", "**a*b**"),
        ("foo\n---\nbar", "foo\n\nbar"),
        ("foo\n---\n---\nbar", "foo\n\n\nbar"),
        ("foo\n---\n\n---\nbar", "foo\n\nbar"),
        ("\n\n---\n\nfoo", "\nfoo"),
        ("\n\n---\n\n", ""),
    ],
)
def test_strip_markdown_residuals_preserves_nested_bold_and_rule_edge_cases(
    raw_text: str, expected: str
) -> None:
    cleaned = strip_markdown_residuals(raw_text)

    assert cleaned == expected, f"unexpected cleaned output for {raw_text!r}"


@pytest.mark.parametrize(
    ("caption", "expected"),
    [
        ("**" * 16384 + "a" + "**" * 16384, "a"),
        ("\n" * 40000 + "!", "\n!"),
    ],
    ids=["deeply_nested_bold_markers", "long_blank_line_prefix"],
)
def test_clean_caption_processes_large_repetitive_inputs_in_linear_time(
    caption: str, expected: str
) -> None:
    max_elapsed_seconds = 0.5

    start_seconds = time.perf_counter()
    cleaned = clean_caption(caption)
    elapsed_seconds = time.perf_counter() - start_seconds

    assert cleaned == expected
    assert (
        elapsed_seconds < max_elapsed_seconds
    ), f"clean_caption took {elapsed_seconds:.3f}s on {len(caption)} chars"


def test_normalize_lyrics_lowercases_tags_and_handles_unclosed_brackets_in_linear_time() -> (
    None
):
    bracket_count = 20000
    unclosed_lyrics = "[" * bracket_count
    mixed_lyrics = "[Verse]\nHello [A[B] []"
    max_elapsed_seconds = 0.5

    mixed_normalized = normalize_lyrics(mixed_lyrics)
    start_seconds = time.perf_counter()
    unclosed_normalized = normalize_lyrics(unclosed_lyrics)
    elapsed_seconds = time.perf_counter() - start_seconds

    assert mixed_normalized == "[start]\n[verse]\nHello\n[a[b]\n[]"
    assert unclosed_normalized == f"[start]\n{unclosed_lyrics}"
    assert (
        elapsed_seconds < max_elapsed_seconds
    ), f"normalize_lyrics took {elapsed_seconds:.3f}s on {len(unclosed_lyrics)} chars"
