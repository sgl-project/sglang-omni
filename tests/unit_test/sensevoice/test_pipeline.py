# SPDX-License-Identifier: Apache-2.0
"""Request validation, routing and isolation for SenseVoiceSmall."""

from __future__ import annotations

import io
import wave
from pathlib import Path

import pytest
import torch

from sglang_omni.config.manager import resolve_config_cls_for_model_path
from sglang_omni.config.runtime import resolve_stage_factory_args
from sglang_omni.models.sensevoice import stages
from sglang_omni.models.sensevoice.config import SenseVoicePipelineConfig
from sglang_omni.models.sensevoice.model import Utterance
from sglang_omni.proto import OmniRequest, StagePayload
from sglang_omni.serve.openai_errors import generation_error_status_code
from sglang_omni.utils import audio
from sglang_omni.utils.checkpoint import is_sensevoice_small


def test_register_original_checkpoint_and_pinned_model(tmp_path: Path) -> None:
    for name in ("model.pt", "am.mvn", "config.yaml"):
        (tmp_path / name).touch()
    assert not is_sensevoice_small(str(tmp_path))
    (tmp_path / "chn_jpn_yue_eng_ko_spectok.bpe.model").touch()
    for path in (str(tmp_path), "FunAudioLLM/SenseVoiceSmall@revision"):
        assert resolve_config_cls_for_model_path(path) is SenseVoicePipelineConfig
    config = SenseVoicePipelineConfig(model_path=str(tmp_path))
    restored = SenseVoicePipelineConfig.model_validate(config.model_dump())
    assert restored.resolved_audio_chunking.max_native_clip_s == 30
    inputs = resolve_stage_factory_args(restored.stages[0], restored, gpu_id=1)
    assert inputs["gpu_id"] == 1
    assert inputs["use_itn"] is True
    assert inputs["dither"] == 0.0


def recording(value: int, sample_rate: int = 16000, samples: int = 3200) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as output:
        output.setparams((1, 2, sample_rate, 0, "NONE", ""))
        output.writeframes(value.to_bytes(2, "little") * samples)
    return buffer.getvalue()


def request(name: str, audio: bytes, **params: object) -> StagePayload:
    return StagePayload(name, OmniRequest({"audio_bytes": audio}, params), None)


def test_decode_clip_bounds_work_before_resampling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected(*args: object) -> None:
        pytest.fail("unsupported clips must not allocate a filter bank")

    monkeypatch.setattr(stages, "resample_audio", unexpected)
    with pytest.raises(ValueError, match="sample rate"):
        stages.decode_clip(request("rate", recording(1, 16001)))
    with pytest.raises(ValueError, match="30 seconds"):
        stages.decode_clip(request("long", recording(1, 8000, 240001)))
    with pytest.raises(ValueError, match="25 ms"):
        stages.decode_clip(request("short", recording(1, 44100, 1102)))


@pytest.mark.parametrize(
    "params",
    [
        {"task": "translate"},
        {"prompt": "prompt"},
        {"language": "fr"},
        {"temperature": 0.2},
        {"itn": "false"},
        {"beam_width": 3},
        {"max_new_tokens": 4},
        {"repetition_penalty": 2.0},
    ],
)
def test_unsupported_options_fail_before_audio_decode(
    params: dict[str, object]
) -> None:
    with pytest.raises(ValueError) as error:
        stages.prepare_utterance(
            request("bad", b"invalid", **params),
            (torch.zeros(560), torch.ones(560)),
            True,
            0.0,
        )
    assert "audio" not in str(error.value)


class TestVocabulary:
    def vocab_size(self) -> int:
        return 25055

    def id_to_piece(self, token: int) -> str:
        return {24884: "<|zh|>", 24885: "<|en|>", 24993: "<|Speech|>", 7: "a", 8: "b"}[
            token
        ]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.id_to_piece(token) for token in ids)


def test_batch_isolates_silence_and_failed_requests(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls = []

    def recognize(batch: list[Utterance]) -> list[list[int]]:
        calls.append([item.query_ids() for item in batch])
        return [[24885, 24993, 0, 0, 7, 7], [24884, 24993, 0, 0, 8, 8]]

    monkeypatch.setattr(
        stages, "SentencePieceProcessor", lambda model_file: TestVocabulary()
    )
    monkeypatch.setattr(
        stages, "load_cmvn", lambda path: (torch.zeros(560), torch.ones(560))
    )
    monkeypatch.setattr(
        stages.SenseVoiceSmall, "from_checkpoint", lambda path, device: recognize
    )
    scheduler = stages.create_executor(str(tmp_path), device="cpu")
    good = recording(1)
    invalid = request("invalid", good, language="bad")
    silent = request("blank", recording(0))
    results = scheduler.batch_fn(
        [
            request("first", good, language="en"),
            invalid,
            silent,
            request("last", good, language="zh", itn=False),
        ]
    )
    assert calls == [[[4, 1, 2, 14], [3, 1, 2, 15]]]
    assert (
        isinstance(results[1], ValueError)
        and generation_error_status_code(results[1]) == 400
    )
    assert [
        (item.request_id, item.data["text"], item.data["language"])
        for item in results
        if isinstance(item, StagePayload)
    ] == [("first", "a", "en"), ("blank", "", None), ("last", "b", "zh")]
    with pytest.raises(ValueError, match="language"):
        scheduler.fn(invalid)
    assert scheduler.fn(silent).data["audio_tokens"] == 0
    assert len(calls) == 1
    monkeypatch.setattr(audio, "check_torchcodec_ready", lambda: False)
    empty = request("empty", recording(0, 48000, 0))
    bad, blank = scheduler.batch_fn([empty, silent])
    assert isinstance(bad, ValueError)
    assert blank.request_id == "blank" and blank.data["text"] == ""


def test_tagged_text_preserves_model_labels() -> None:
    result = stages.transcription(
        request("spoken", b""), [24884, 24993, 7, 0, 7], 0.1, TestVocabulary(), True
    )
    assert result.data["text"] == "<|zh|><|Speech|>aa"
    assert result.data["language"] == "zh"
