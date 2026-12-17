# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import io
import json
import struct
import wave
from collections.abc import AsyncIterator
from types import SimpleNamespace

import av
import numpy as np
import pytest
from fastapi import HTTPException

from sglang_omni.client.types import GenerateChunk
from sglang_omni.scheduling.types import SpecTokensDetailsDict
from sglang_omni.serve import speech_to_text, transcriptions
from sglang_omni.serve.transcription_chunking import ChunkPlan, ChunkSpan


def test_build_request_passes_a_set_repetition_penalty() -> None:
    req = speech_to_text.build_speech_to_text_generate_request(
        audio_bytes=b"RIFF",
        filename="sample.wav",
        content_type="audio/wav",
        model="openai/whisper-large-v3",
        language="en",
        prompt=None,
        temperature=None,
        repetition_penalty=1.3,
    )

    assert req.sampling.repetition_penalty == 1.3


def test_build_request_leaves_repetition_penalty_unset_by_default() -> None:
    req = speech_to_text.build_speech_to_text_generate_request(
        audio_bytes=b"RIFF",
        filename="sample.wav",
        content_type="audio/wav",
        model="openai/whisper-large-v3",
        language="en",
        prompt=None,
        temperature=None,
        task="transcribe",
    )

    assert req.sampling.repetition_penalty is None


def test_response_format_validation_preserves_endpoint_error_contract() -> None:
    with pytest.raises(HTTPException) as exc_info:
        speech_to_text.validate_speech_to_text_response_format(
            " SRT ",
            stream=False,
            endpoint_path="/v1/audio/transcriptions",
        )

    assert exc_info.value.status_code == 400
    assert exc_info.value.detail == (
        "Unsupported response_format for /v1/audio/transcriptions: ' SRT '"
    )


def test_assemble_uses_the_caller_probed_duration(monkeypatch) -> None:
    # A handler that already probed the upload passes the duration in;
    # assembling the response must not probe the same bytes again.
    monkeypatch.setattr(
        speech_to_text,
        "probe_audio_duration",
        lambda audio_bytes: pytest.fail("re-probed the upload"),
    )

    response = speech_to_text.assemble_speech_to_text_response(
        text="hello world",
        response_format="json",
        endpoint_path="/v1/audio/transcriptions",
        task="transcribe",
        language="en",
        audio_bytes=b"not-a-real-audio-file",
        architectures=None,
        duration_s=2.4,
    )

    assert json.loads(response.body)["usage"] == {"seconds": 3, "type": "duration"}
    assert "finish_reason" not in json.loads(response.body)
    assert "x-finish-reason" not in {name.lower() for name in response.headers}


def test_assemble_surfaces_a_token_budget_stop() -> None:
    response = speech_to_text.assemble_speech_to_text_response(
        text="repeated sentence",
        response_format="json",
        endpoint_path="/v1/audio/transcriptions",
        task="transcribe",
        language="en",
        audio_bytes=b"not-a-real-audio-file",
        architectures=None,
        duration_s=3600,
        finish_reason="length",
    )

    assert response.status_code == 200
    assert json.loads(response.body)["finish_reason"] == "length"
    assert response.headers["x-finish-reason"] == "length"


def test_text_response_surfaces_truncation_in_a_header() -> None:
    response = speech_to_text.assemble_speech_to_text_response(
        text="repeated sentence",
        response_format="text",
        endpoint_path="/v1/audio/transcriptions",
        task="transcribe",
        language="en",
        audio_bytes=b"not-a-real-audio-file",
        architectures=None,
        duration_s=3600,
        finish_reason="length",
    )

    assert response.body == b"repeated sentence"
    assert response.headers["x-finish-reason"] == "length"


@pytest.mark.asyncio
async def test_stream_done_event_surfaces_a_token_budget_stop() -> None:
    from sglang_omni.client import GenerateChunk

    async def chunks():
        yield GenerateChunk(request_id="req", text="hello ", modality="text")
        yield GenerateChunk(
            request_id="req",
            text="hello again",
            modality="text",
            finish_reason="length",
        )

    events = [
        line
        async for line in speech_to_text.speech_to_text_stream(
            chunks(),
            first_chunk=None,
            request_id="req",
            adapter=speech_to_text.resolve_speech_to_text_adapter(None),
            duration_s=3600,
        )
    ]

    done = json.loads(events[-2].removeprefix("data: ").strip())
    assert done["finish_reason"] == "length"
    assert done["text"] == "hello again"


@pytest.mark.asyncio
async def test_stream_done_event_merges_spec_details_and_probabilities_when_requested() -> (
    None
):
    spec_details: SpecTokensDetailsDict = {
        "spec_accept_length": 2.0,
        "spec_num_correct_drafts": 2,
        "spec_verify_ct": 2,
        "spec_correct_drafts_histogram": [0, 2],
    }

    async def chunks() -> AsyncIterator[GenerateChunk]:
        yield GenerateChunk(
            request_id="req",
            text="hello ",
            modality="text",
            spec_tokens_details=spec_details,
        )
        yield GenerateChunk(
            request_id="req",
            text="hello world",
            modality="text",
            finish_reason="stop",
            no_speech_prob=0.025,
            language_probability=0.92,
        )

    events = [
        line
        async for line in speech_to_text.speech_to_text_stream(
            chunks(),
            first_chunk=None,
            request_id="req",
            adapter=speech_to_text.resolve_speech_to_text_adapter(None),
            duration_s=1.0,
            return_spec_tokens_details=True,
            return_no_speech_prob=True,
            return_language_probability=False,
        )
    ]

    done = json.loads(events[-2].removeprefix("data: ").strip())
    assert done["sglext"] == {
        "spec_tokens_details": spec_details,
        "no_speech_prob": 0.025,
    }


def test_probe_measures_wav_without_the_av_fallback(monkeypatch) -> None:
    monkeypatch.setattr(
        speech_to_text,
        "av_duration",
        lambda audio_bytes: pytest.fail("fell back to av for a wav upload"),
    )
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(16000)
        writer.writeframes(b"\x00\x00" * 8000)

    assert speech_to_text.probe_audio_duration(buffer.getvalue()) == pytest.approx(0.5)


def test_av_duration_measures_a_container_whose_tags_are_not_utf8() -> None:
    title = b"\xff\xfe titles\x00"
    info = b"INFO" + b"INAM" + struct.pack("<I", len(title)) + title
    samples = b"\x00\x00" * 8000
    body = (
        b"WAVE"
        + b"fmt "
        + struct.pack("<IHHIIHH", 16, 1, 1, 16000, 32000, 2, 16)
        + b"LIST"
        + struct.pack("<I", len(info))
        + info
        + b"data"
        + struct.pack("<I", len(samples))
        + samples
    )

    upload = b"RIFF" + struct.pack("<I", len(body)) + body

    assert speech_to_text.av_duration(upload) == pytest.approx(0.5)


def test_av_duration_measures_the_audio_track_of_a_longer_video() -> None:
    video_seconds, audio_seconds, sample_rate_hz = 45, 2, 16000
    mp4_buffer = io.BytesIO()
    with av.open(mp4_buffer, mode="w", format="mp4") as container:
        video_stream = container.add_stream("mpeg4", rate=1)
        video_stream.width, video_stream.height = 64, 64
        video_stream.pix_fmt = "yuv420p"
        audio_stream = container.add_stream("aac", rate=sample_rate_hz)
        audio_stream.layout = "mono"
        black_pixels = np.zeros((64, 64, 3), dtype=np.uint8)
        for second in range(video_seconds):
            video_frame = av.VideoFrame.from_ndarray(black_pixels, format="rgb24")
            video_frame.pts = second
            container.mux(video_stream.encode(video_frame))
        container.mux(video_stream.encode())
        silence = np.zeros((1, audio_seconds * sample_rate_hz), dtype=np.float32)
        audio_frame = av.AudioFrame.from_ndarray(silence, format="fltp", layout="mono")
        audio_frame.sample_rate, audio_frame.pts = sample_rate_hz, 0
        container.mux(audio_stream.encode(audio_frame))
        container.mux(audio_stream.encode())

    assert speech_to_text.av_duration(mp4_buffer.getvalue()) == pytest.approx(
        audio_seconds, abs=0.1
    )


def test_av_duration_falls_back_to_the_container_without_a_track_duration() -> None:
    audio_seconds, sample_rate_hz = 3, 48000
    webm_buffer = io.BytesIO()
    with av.open(webm_buffer, mode="w", format="webm") as container:
        audio_stream = container.add_stream("libopus", rate=sample_rate_hz)
        audio_stream.layout = "mono"
        silence = np.zeros((1, audio_seconds * sample_rate_hz), dtype=np.float32)
        audio_frame = av.AudioFrame.from_ndarray(silence, format="fltp", layout="mono")
        audio_frame.sample_rate, audio_frame.pts = sample_rate_hz, 0
        container.mux(audio_stream.encode(audio_frame))
        container.mux(audio_stream.encode())

    assert speech_to_text.av_duration(webm_buffer.getvalue()) == pytest.approx(
        audio_seconds, abs=0.1
    )


def test_probe_keeps_estimated_containers_on_av(monkeypatch) -> None:
    import soundfile

    monkeypatch.setattr(
        soundfile,
        "info",
        lambda *args, **kwargs: pytest.fail(
            "soundfile consulted for a container it can only estimate"
        ),
    )
    monkeypatch.setattr(speech_to_text, "av_duration", lambda audio_bytes: 86.0)
    header = b"ID3\x04\x00\x00\x00\x00\x00\x00" + b"\xff\xfb\x90\x00" * 32

    assert speech_to_text.probe_audio_duration(header) == 86.0


def test_probe_falls_back_when_soundfile_cannot_measure(monkeypatch) -> None:
    monkeypatch.setattr(speech_to_text, "av_duration", lambda audio_bytes: 12.5)

    assert speech_to_text.probe_audio_duration(b"fLaC" + b"\x00" * 64) == 12.5


@pytest.mark.parametrize(
    ("header", "info"),
    [
        pytest.param(
            b"RIFF\x16\x2c\x0a\x00WAVEfmt ",
            SimpleNamespace(
                samplerate=44100, frames=1_471_236, subtype="MPEG_LAYER_III"
            ),
            id="mpeg-inside-wav",
        ),
        pytest.param(
            b"fLaC" + b"\x00" * 64,
            SimpleNamespace(samplerate=44100, frames=2**63 - 1, subtype="PCM_16"),
            id="flac-unknown-length",
        ),
    ],
)
def test_probe_distrusts_inexact_soundfile_answers(monkeypatch, header, info) -> None:
    import soundfile

    monkeypatch.setattr(soundfile, "info", lambda *args, **kwargs: info)
    monkeypatch.setattr(speech_to_text, "av_duration", lambda audio_bytes: 100.0)

    assert speech_to_text.probe_audio_duration(header) == 100.0


def test_probe_returns_zero_for_unreadable_bytes() -> None:
    assert speech_to_text.probe_audio_duration(b"\x00not-audio") == 0.0


def test_verbose_response_uses_requested_task() -> None:
    response = speech_to_text.assemble_speech_to_text_response(
        text="hello world",
        response_format="verbose_json",
        endpoint_path="/v1/audio/transcriptions",
        task="translate",
        language="en",
        audio_bytes=b"not-a-real-audio-file",
        architectures=None,
    )

    assert json.loads(response.body)["task"] == "translate"


def test_text_response_drops_model_markers() -> None:
    response = speech_to_text.assemble_speech_to_text_response(
        text='What was that?\n||{"wer": 0.0, "ins": 0}',
        response_format="text",
        endpoint_path="/v1/audio/transcriptions",
        task="transcribe",
        language="en",
        audio_bytes=b"not-a-real-audio-file",
        architectures=["MiniCPMO"],
        duration_s=1.0,
    )

    assert response.body == b"What was that?"


def test_chunked_text_response_drops_model_markers() -> None:
    plan = ChunkPlan(
        sample_rate=16000,
        duration_s=1.0,
        spans=[
            ChunkSpan(index=0, start_sample=0, end_sample=16000, start_s=0.0, end_s=1.0)
        ],
        waveform=np.zeros(16000, dtype=np.float32),
    )
    response = transcriptions.assemble_chunked_response(
        text='What was that?\n||{"wer": 0.0, "ins": 0}',
        response_format="text",
        language="en",
        plan=plan,
        chunk_texts=['What was that?\n||{"wer": 0.0, "ins": 0}'],
        architectures=["MiniCPMO"],
    )

    assert response.body == b"What was that?"


class Upload:
    def __init__(self, data: bytes, content_type: str | None, filename: str | None):
        self.data = data
        self.content_type = content_type
        self.filename = filename

    async def read(self) -> bytes:
        return self.data


@pytest.mark.asyncio
async def test_read_wraps_declared_g711_upload_in_a_wav_container() -> None:
    raw = bytes([0xFF] * 8000)

    audio_bytes = await speech_to_text.read_and_validate_speech_to_text_audio(
        Upload(raw, "audio/basic", "call.bin")
    )

    assert audio_bytes[:4] == b"RIFF"
    assert audio_bytes.endswith(raw)
    # The probe reads the header we added: 8000 µ-law bytes are one second.
    assert speech_to_text.probe_audio_duration(audio_bytes) == pytest.approx(1.0)


@pytest.mark.asyncio
async def test_read_passes_other_uploads_through_unchanged() -> None:
    raw = b"RIFF" + b"\x00" * 40

    audio_bytes = await speech_to_text.read_and_validate_speech_to_text_audio(
        Upload(raw, "audio/wav", "clip.wav")
    )

    assert audio_bytes is raw


@pytest.mark.asyncio
async def test_read_still_rejects_empty_g711_uploads() -> None:
    with pytest.raises(HTTPException) as exc_info:
        await speech_to_text.read_and_validate_speech_to_text_audio(
            Upload(b"", "audio/basic", "call.ulaw")
        )

    assert exc_info.value.status_code == 400


@pytest.mark.asyncio
async def test_read_keeps_sun_au_declared_as_audio_basic_intact() -> None:
    # Sun AU header by hand (Python 3.13 drops sunau): 1 s of 8 kHz µ-law.
    payload = b"\xff" * 8000
    au = b".snd" + struct.pack(">IIIII", 24, len(payload), 1, 8000, 1) + payload

    audio_bytes = await speech_to_text.read_and_validate_speech_to_text_audio(
        Upload(au, "audio/basic", "call.au")
    )

    assert audio_bytes is au
    assert speech_to_text.probe_audio_duration(audio_bytes) == pytest.approx(1.0)


@pytest.mark.parametrize("content_type", ["audio/basic", "audio/PCMA"])
@pytest.mark.asyncio
async def test_probe_measures_wrapped_g711_without_the_av_fallback(
    monkeypatch, content_type
) -> None:
    monkeypatch.setattr(
        speech_to_text,
        "av_duration",
        lambda audio_bytes: pytest.fail("fell back to av for a G.711 upload"),
    )

    audio_bytes = await speech_to_text.read_and_validate_speech_to_text_audio(
        Upload(b"\xff" * 12000, content_type, "call.bin")
    )

    assert speech_to_text.probe_audio_duration(audio_bytes) == pytest.approx(1.5)
