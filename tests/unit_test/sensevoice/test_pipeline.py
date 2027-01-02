# SPDX-License-Identifier: Apache-2.0
"""Request validation, routing and isolation for SenseVoiceSmall."""

from __future__ import annotations

import io
import wave
from pathlib import Path

import httpx
import pytest
import torch

from sglang_omni.config.manager import resolve_config_cls_for_model_path
from sglang_omni.config.runtime import resolve_stage_factory_args
from sglang_omni.models.sensevoice import stages
from sglang_omni.models.sensevoice.config import SenseVoicePipelineConfig
from sglang_omni.models.sensevoice.model import Utterance
from sglang_omni.preprocessing import transcription
from sglang_omni.preprocessing.resource_connector import (
    ALLOWED_LOCAL_MEDIA_PATH_ENV,
    ALLOWED_MEDIA_DOMAINS_ENV,
    MultiModalResourceConnector,
)
from sglang_omni.proto import OmniRequest, StagePayload
from sglang_omni.scheduling.simple_scheduler import SimpleScheduler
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


def make_scheduler(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> tuple[SimpleScheduler, list[list[list[int]]]]:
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
    return stages.create_executor(str(tmp_path), device="cpu"), calls


def test_batch_isolates_silence_and_failed_requests(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    scheduler, calls = make_scheduler(monkeypatch, tmp_path)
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


@pytest.fixture
def connector(monkeypatch: pytest.MonkeyPatch) -> MultiModalResourceConnector:
    monkeypatch.delenv(ALLOWED_LOCAL_MEDIA_PATH_ENV, raising=False)
    monkeypatch.delenv(ALLOWED_MEDIA_DOMAINS_ENV, raising=False)
    connector = MultiModalResourceConnector()
    monkeypatch.setattr(
        transcription, "get_global_resource_connector", lambda: connector
    )
    return connector


@pytest.mark.parametrize("failure", ["404", "timeout", "invalid", "policy"])
def test_batch_isolates_remote_audio_failures(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    connector: MultiModalResourceConnector,
    failure: str,
) -> None:
    url = "https://audio.example/clip.wav?signature=private"
    remote = StagePayload("remote", OmniRequest({"url": url}, {}), None)

    def fetch(source: str, **kwargs: object) -> httpx.Response:
        assert source == url
        if failure == "timeout":
            raise httpx.ReadTimeout(source)
        elif failure == "invalid":
            raise httpx.InvalidURL(source)
        elif failure == "policy":
            raise ValueError(f"Media URL returned HTTP 404: {source}")
        else:
            return httpx.Response(404, request=httpx.Request("GET", source))

    if failure == "policy":
        monkeypatch.setattr(connector, "allowed_media_domains", ["audio.example"])
        monkeypatch.setattr(connector, "load_http_bytes", fetch)
    else:
        monkeypatch.setattr(audio.httpx, "get", fetch)

    scheduler, calls = make_scheduler(monkeypatch, tmp_path)
    first, error, last = scheduler.batch_fn(
        [request("first", recording(1)), remote, request("last", recording(2))]
    )
    assert (first.request_id, first.data["text"]) == ("first", "a")
    assert (last.request_id, last.data["text"]) == ("last", "b")
    assert len(calls) == 1 and len(calls[0]) == 2
    assert isinstance(error, ValueError) and generation_error_status_code(error) == 400
    assert "audio.example" not in str(error) and "private" not in str(error)
    with pytest.raises(ValueError, match="remote audio"):
        scheduler.fn(remote)


@pytest.mark.usefixtures("connector")
@pytest.mark.parametrize(
    "kind", ["removed", "uri", "directory", "not-directory", "missing"]
)
def test_batch_isolates_missing_audio_files(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, kind: str
) -> None:
    path = tmp_path / "clip with spaces.wav"
    if kind == "removed":
        path.write_bytes(recording(1))
    elif kind == "directory":
        path.mkdir()
    elif kind == "not-directory":
        path.touch()
        path = path / "child.wav"
    else:
        pass
    source = path.as_uri() if kind == "uri" else str(path)
    missing = StagePayload("bad", OmniRequest({"audio_path": source}, {}), None)

    def decode(filename: str, **kwargs: object) -> None:
        assert filename == str(path)
        if kind == "removed":
            path.unlink()
        elif kind == "missing":
            raise FileNotFoundError(str(path))
        else:
            pass
        raise RuntimeError("failed to open audio")

    monkeypatch.setattr(audio, "load_with_torchaudio", decode)
    scheduler, calls = make_scheduler(monkeypatch, tmp_path)
    first, error, last = scheduler.batch_fn(
        [request("first", recording(1)), missing, request("last", recording(2))]
    )
    assert (first.request_id, last.request_id) == ("first", "last")
    assert len(calls) == 1 and len(calls[0]) == 2
    assert isinstance(error, ValueError) and generation_error_status_code(error) == 400
    assert str(tmp_path) not in str(error)


@pytest.mark.usefixtures("connector")
@pytest.mark.parametrize("local", [True, False])
@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("decoder unavailable"),
        PermissionError(),
        MemoryError(),
        torch.OutOfMemoryError(),
    ],
)
def test_batch_propagates_decoder_failures(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, local: bool, error: Exception
) -> None:
    def fail(*args: object, **kwargs: object) -> None:
        raise error

    if local:
        path = tmp_path / "audio.wav"
        if not isinstance(error, torch.OutOfMemoryError):
            path.write_bytes(recording(1))
        else:
            pass
        inputs = {"audio_path": str(path)}
    else:
        url = "https://audio.example/clip"
        inputs = {"url": url}
        response = httpx.Response(
            200, request=httpx.Request("GET", url), content=b"data"
        )
        monkeypatch.setattr(audio.httpx, "get", lambda *args, **kwargs: response)
    failed = StagePayload("failed", OmniRequest(inputs, {}), None)
    monkeypatch.setattr(audio, "load_with_torchaudio", fail)
    scheduler, calls = make_scheduler(monkeypatch, tmp_path)
    with pytest.raises(type(error)) as caught:
        scheduler.batch_fn([failed, request("good", recording(1))])
    assert caught.value is error
    assert not calls


def test_tagged_text_preserves_model_labels() -> None:
    result = stages.transcription(
        request("spoken", b""), [24884, 24993, 7, 0, 7], 0.1, TestVocabulary(), True
    )
    assert result.data["text"] == "<|zh|><|Speech|>aa"
    assert result.data["language"] == "zh"
