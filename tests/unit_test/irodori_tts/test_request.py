# SPDX-License-Identifier: Apache-2.0
"""Irodori-TTS speech request validation on the host."""

from __future__ import annotations

import base64
from pathlib import Path

import numpy as np
import pytest

from sglang_omni.models.irodori_tts.codec import FRAMES_PER_SECOND
from sglang_omni.models.irodori_tts.request import (
    CODEC_SAMPLE_RATE,
    CONTINUATION_MARGIN_FRAMES,
    STYLE_CAPTION_PREFIX,
    IrodoriPreprocessor,
    IrodoriSpeechRequestValidator,
    IrodoriUtterance,
)
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.serve.protocol import CreateSpeechRequest
from sglang_omni.serve.speech_errors import SpeechAPIError
from tests.unit_test.irodori_tts.tiny import tiny_parsed_config


class CharacterTokenizer:
    """One id per character, after a BOS id of 1."""

    def encode(self, text: str) -> list[int]:
        return [1] + [ord(character) % 50 + 4 for character in text]


def preprocess(
    inputs: object,
    max_chunk_characters: int = 100,
    max_one_pass_seconds: float = 60.0,
    **params: object,
) -> IrodoriUtterance:
    metadata = {"tts_params": params.pop("tts_params", {})}
    payload = StagePayload(
        request_id="r",
        request=OmniRequest(inputs=inputs, params=params, metadata=metadata),
        data=None,
    )
    preprocessor = IrodoriPreprocessor(
        CharacterTokenizer(),
        tiny_parsed_config(),
        max_chunk_characters,
        max_one_pass_seconds,
    )
    utterance = preprocessor(payload).data
    assert isinstance(utterance, IrodoriUtterance)
    return utterance


def test_speed_and_instructions_map_to_duration_and_style() -> None:
    utterance = preprocess(
        "こんにちは。", seed=5, tts_params={"speed": 2.0, "instructions": "穏やかに"}
    )
    assert len(utterance.chunks) == 1 and not utterance.anchored
    prepared = utterance.chunks[0]
    assert prepared.parameters.duration_scale == 0.5
    assert prepared.style_ids == CharacterTokenizer().encode(
        STYLE_CAPTION_PREFIX + "穏やかに"
    )
    assert prepared.seed == 5 and prepared.num_steps == 40
    assert prepared.untagged_ids is None and prepared.voice_ids is None


@pytest.mark.parametrize(
    ("inputs", "params", "message"),
    [
        ("", {}, "empty"),
        ("テスト", {"seed": -1}, "seed"),
        ("テスト", {"tts_params": {"speed": 0}}, "speed"),
        (
            "テスト",
            {"stage_params": {"generation": {"num_steps": 0}}},
            "num_steps|greater",
        ),
        (
            "テスト",
            {"stage_params": {"generation": {"seconds": float("inf")}}},
            "finite",
        ),
        (
            "テスト",
            {"stage_params": {"generation": {"duration_scale": float("nan")}}},
            "finite",
        ),
        (
            {"text": "テスト", "references": [{"audio_path": "/a.wav"}]},
            {"stage_params": {"generation": {"voice_caption": "男性"}}},
            "voice caption cannot be combined",
        ),
    ],
)
def test_invalid_requests_fail_with_the_request_prefix(
    inputs: object, params: dict[str, object], message: str
) -> None:
    with pytest.raises(ValueError, match=f"Irodori-TTS request:.*({message})"):
        preprocess(inputs, **params)


def test_long_text_splits_into_chunks_that_share_the_captions() -> None:
    text = "今日は晴れ。明日は雨。あさっては雪。"
    utterance = preprocess(
        text,
        max_chunk_characters=9,
        seed=5,
        tts_params={"instructions": "穏やかに"},
        stage_params={"generation": {"voice_caption": "男性"}},
    )
    tokenizer = CharacterTokenizer()
    assert [chunk.text_ids for chunk in utterance.chunks] == [
        tokenizer.encode(piece)
        for piece in ("今日は晴れ。明日は雨。", "あさっては雪。")
    ]
    assert [chunk.seed for chunk in utterance.chunks] == [5, 6]
    first, second = utterance.chunks
    assert first.style_ids == second.style_ids and first.voice_ids == second.voice_ids
    assert utterance.anchored


def test_a_split_text_keeps_its_whole_form_for_one_pass() -> None:
    text = "今日は晴れ。明日は雨。あさっては雪。"
    utterance = preprocess(text, max_chunk_characters=9, seed=5)
    whole = utterance.whole
    assert len(utterance.chunks) == 2 and whole is not None
    assert whole.text_ids == CharacterTokenizer().encode(text)
    assert whole.seed == 5 and whole.duration_ids is None
    assert whole.one_pass_max_frames == min(tiny_parsed_config().max_clip_frames, 1500)
    assert all(chunk.one_pass_max_frames is None for chunk in utterance.chunks)
    assert preprocess(text).whole is None
    assert (
        preprocess(text, max_chunk_characters=9, max_one_pass_seconds=0).whole is None
    )


def test_slower_speech_and_fixed_seconds_change_the_chunking() -> None:
    text = "今日は晴れ。明日は雨。あさっては雪。"
    assert len(preprocess(text, max_chunk_characters=12).chunks) == 2
    assert (
        len(preprocess(text, max_chunk_characters=12, tts_params={"speed": 0.5}).chunks)
        == 3
    )
    fixed = {"stage_params": {"generation": {"seconds": 2.0}}}
    assert len(preprocess(text, max_chunk_characters=12, **fixed).chunks) == 1
    assert len(preprocess(text, max_chunk_characters=0).chunks) == 1


def test_reference_audio_cache_hits_and_invalidates_on_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    audio_file = tmp_path / "ref.wav"
    audio_file.write_bytes(b"first")
    calls = 0

    def fake_load(source: object, **kwargs: object) -> np.ndarray:
        nonlocal calls
        calls += 1
        return np.full(48000, 0.1 * calls, dtype=np.float32)

    monkeypatch.setattr("sglang_omni.models.irodori_tts.request.load_audio", fake_load)
    preprocessor = IrodoriPreprocessor(CharacterTokenizer(), tiny_parsed_config(), 100)
    first_wave, first_fp = preprocessor.load_references([str(audio_file)])
    second_wave, second_fp = preprocessor.load_references([str(audio_file)])
    assert calls == 1 and first_fp == second_fp and first_wave[0] is second_wave[0]
    audio_file.write_bytes(b"second-longer")
    _, third_fp = preprocessor.load_references([str(audio_file)])
    assert calls == 2 and third_fp != first_fp


def test_a_continuation_conditions_on_both_texts_and_keeps_the_end_of_its_audio(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hop_length = 1920
    config = tiny_parsed_config()
    total_frames = config.max_prefix_frames + 100
    monkeypatch.setattr(
        "sglang_omni.models.irodori_tts.request.load_audio",
        lambda source, **kwargs: np.full(
            total_frames * hop_length + 7, 0.1, dtype=np.float32
        ),
    )
    text = "今日は晴れ。明日は雨。あさっては雪。"
    utterance = preprocess(
        text,
        max_chunk_characters=9,
        stage_params={
            "generation": {
                "original_text": "昨日は曇り。",
                "continuation_audio": "/before.wav",
            }
        },
    )
    tokenizer = CharacterTokenizer()
    assert len(utterance.chunks) == 1 and not utterance.anchored
    chunk = utterance.chunks[0]
    assert chunk.text_ids == tokenizer.encode("昨日は曇り。" + text)
    assert chunk.duration_ids == tokenizer.encode(text)
    assert chunk.continuation_waveform is not None
    kept_frames = config.max_prefix_frames + CONTINUATION_MARGIN_FRAMES
    assert chunk.continuation_waveform.shape == (kept_frames * hop_length + 7,)


@pytest.mark.parametrize(
    "generation",
    [{"original_text": "昨日は曇り。"}, {"continuation_audio": "/before.wav"}],
)
def test_a_continuation_needs_its_audio_and_transcript(
    generation: dict[str, object],
) -> None:
    with pytest.raises(ValueError, match="Irodori-TTS request:.*continuation"):
        preprocess("テスト", stage_params={"generation": generation})


@pytest.mark.parametrize("continued", [False, True])
def test_seconds_beyond_one_generation_fail_instead_of_being_cut_to_it(
    monkeypatch: pytest.MonkeyPatch, continued: bool
) -> None:
    monkeypatch.setattr(
        "sglang_omni.models.irodori_tts.request.load_audio",
        lambda source, **kwargs: np.full(48000, 0.1, dtype=np.float32),
    )
    config = tiny_parsed_config()
    longest = (
        config.max_clip_frames - (config.min_frames if continued else 0)
    ) / FRAMES_PER_SECOND
    generation = (
        {"original_text": "昨日は曇り。", "continuation_audio": "/before.wav"}
        if continued
        else {}
    )
    utterance = preprocess(
        "テスト", stage_params={"generation": {**generation, "seconds": longest}}
    )
    assert utterance.chunks[0].parameters.seconds == longest
    for seconds in (longest + 1 / CODEC_SAMPLE_RATE, 1e9):
        with pytest.raises(
            ValueError,
            match=f"Irodori-TTS request: seconds must be at most {longest:g}",
        ):
            preprocess(
                "テスト",
                stage_params={"generation": {**generation, "seconds": seconds}},
            )


@pytest.mark.parametrize(
    ("original_text", "text"), [("Hello ", "world"), ("Hello", " world")]
)
def test_a_space_where_the_two_texts_of_a_continuation_meet_is_kept(
    monkeypatch: pytest.MonkeyPatch, original_text: str, text: str
) -> None:
    monkeypatch.setattr(
        "sglang_omni.models.irodori_tts.request.load_audio",
        lambda source, **kwargs: np.full(48000, 0.1, dtype=np.float32),
    )
    utterance = preprocess(
        text,
        stage_params={
            "generation": {
                "original_text": original_text,
                "continuation_audio": "/before.wav",
            }
        },
    )
    tokenizer = CharacterTokenizer()
    assert utterance.chunks[0].text_ids == tokenizer.encode("Hello world")
    assert utterance.chunks[0].duration_ids == tokenizer.encode("world")


def speech_request(continuation_audio: str) -> CreateSpeechRequest:
    return CreateSpeechRequest(
        input="テスト",
        stage_params={
            "generation": {
                "original_text": "昨日は曇り。",
                "continuation_audio": continuation_audio,
            }
        },
    )


def test_continuation_audio_passes_the_reference_audio_media_checks(
    tmp_path: Path,
) -> None:
    allowed = tmp_path / "media"
    allowed.mkdir()
    inside = allowed / "before.wav"
    inside.write_bytes(b"RIFF")
    outside = tmp_path / "secret.wav"
    outside.write_bytes(b"RIFF")
    validator = IrodoriSpeechRequestValidator(
        default_model="irodori",
        allowed_local_media_path=allowed,
        allowed_media_domains=["example.com"],
    )
    prepared = validator.prepare_request(speech_request(str(inside)))
    assert prepared.stage_params is not None
    generation = prepared.stage_params["generation"]
    assert generation["continuation_audio"] == str(inside.resolve())
    assert generation["original_text"] == "昨日は曇り。"
    encoded = base64.b64encode(b"RIFF").decode()
    data_uri = f"data:audio/wav;base64,{encoded}"
    prepared = validator.prepare_request(speech_request(data_uri))
    assert prepared.stage_params is not None
    assert prepared.stage_params["generation"]["continuation_audio"] == data_uri
    for source in (str(outside), "https://other.invalid/a.wav"):
        with pytest.raises(SpeechAPIError) as raised:
            validator.prepare_request(speech_request(source))
        assert raised.value.param == "stage_params.generation.continuation_audio"
