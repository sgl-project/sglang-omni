# SPDX-License-Identifier: Apache-2.0
"""The Magenta RealTime 3 offline route against the live stream of the same recording."""

import asyncio
import base64
import io
import wave

import httpx
import numpy as np
import pytest

from sglang_omni.models.magenta_rt3.offline import CONTENT_LEAD_FRAMES
from tests.test_model.magenta_rt3_client import (
    FRAME_SAMPLES,
    SAMPLE_RATE_HZ,
    stream_session,
    synthesize_loop,
    to_pcm16,
)
from tests.test_model.magenta_rt3_server import start_server
from tests.utils import stop_server

INPUT_FRAMES = 250
STEREO = 2


def wav_data_uri(
    pcm: bytes, channels: int = 1, sample_rate_hz: int = SAMPLE_RATE_HZ
) -> str:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as writer:
        writer.setnchannels(channels)
        writer.setsampwidth(2)
        writer.setframerate(sample_rate_hz)
        writer.writeframes(pcm)
    return "data:audio/wav;base64," + base64.b64encode(buffer.getvalue()).decode()


def offline_audio(port: int, audio_uri: str, alignment: str) -> np.ndarray:
    """The route's reply as [samples, 2] int16, checked to be 48 kHz stereo."""
    response = httpx.post(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        json={
            "model": "magenta-rt3",
            "messages": [{"role": "user", "content": ""}],
            "audios": [audio_uri],
            "modalities": ["audio"],
            "stage_params": {"preprocessing": {"output_alignment": alignment}},
        },
        timeout=300,
    )
    response.raise_for_status()
    audio = base64.b64decode(response.json()["choices"][0]["message"]["audio"]["data"])
    with wave.open(io.BytesIO(audio)) as reader:
        assert (reader.getframerate(), reader.getnchannels()) == (
            SAMPLE_RATE_HZ,
            STEREO,
        )
        samples = np.frombuffer(reader.readframes(reader.getnframes()), "<i2")
    return samples.reshape(-1, STEREO)


def offline_frames(
    port: int, pcm: bytes, alignment: str, channels: int = 1
) -> np.ndarray:
    return offline_audio(port, wav_data_uri(pcm, channels), alignment).reshape(
        -1, FRAME_SAMPLES, STEREO
    )


def as_wav_int16(pcm: bytes) -> np.ndarray:
    """Live int16 samples through the server WAV writer's trunc(32767 * s / 32768)."""
    return (
        (np.frombuffer(pcm, "<i2").astype(np.float32) / np.float32(32768))
        * np.float32(32767)
    ).astype(np.int16)


@pytest.mark.accelerator
def test_offline_output_is_the_live_stream_aligned(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    seconds = INPUT_FRAMES * FRAME_SAMPLES / SAMPLE_RATE_HZ
    samples = synthesize_loop(seconds)
    pcm = to_pcm16(samples)
    stereo_pcm = to_pcm16(
        np.stack([samples, synthesize_loop(seconds, tempo_bpm=96.0)], axis=1)
    )
    process, port = start_server(tmp_path_factory, "magenta_rt3_offline", [])
    try:
        content = offline_frames(port, pcm, "content")
        stream = offline_frames(port, pcm, "stream")
        stereo_stream = offline_frames(port, stereo_pcm, "stream", channels=STEREO)
    finally:
        stop_server(process)
    process, port = start_server(
        tmp_path_factory,
        "magenta_rt3_session_reference",
        ["--variant", "session", "--enable-realtime"],
    )
    try:
        url = f"ws://127.0.0.1:{port}/v1/realtime"
        live_result = asyncio.run(
            stream_session(
                url,
                to_pcm16(np.stack([samples, samples], axis=1)),
                channels=STEREO,
                paced=False,
            )
        )
        stereo_live_result = asyncio.run(
            stream_session(url, stereo_pcm, channels=STEREO, paced=False)
        )
    finally:
        stop_server(process)
    live = as_wav_int16(live_result.audio).reshape(-1, FRAME_SAMPLES, STEREO)
    stereo_live = as_wav_int16(stereo_live_result.audio).reshape(
        -1, FRAME_SAMPLES, STEREO
    )
    assert (
        content.shape
        == stream.shape
        == live.shape
        == (INPUT_FRAMES, FRAME_SAMPLES, STEREO)
    )
    np.testing.assert_array_equal(stream[:-1], live[1:])
    np.testing.assert_array_equal(stereo_stream[:-1], stereo_live[1:])
    assert not np.array_equal(stereo_stream, stream)
    assert not content[:CONTENT_LEAD_FRAMES].any()
    np.testing.assert_array_equal(
        content[CONTENT_LEAD_FRAMES:], stream[:-CONTENT_LEAD_FRAMES]
    )


@pytest.mark.accelerator
def test_any_rate_mono_or_stereo_recording_returns_48_khz_stereo(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    seconds = 3
    process, port = start_server(tmp_path_factory, "magenta_rt3_offline_rates", [])
    try:
        for sample_rate_hz in (44_100, 16_000):
            time_s = np.arange(seconds * sample_rate_hz) / sample_rate_hz
            tone = 0.3 * np.sin(2 * np.pi * 220 * time_s)
            for channels in (1, STEREO):
                samples = np.stack([tone, -tone], axis=1)[:, :channels]
                audio = offline_audio(
                    port,
                    wav_data_uri(to_pcm16(samples), channels, sample_rate_hz),
                    "stream",
                )
                assert audio.shape == (seconds * SAMPLE_RATE_HZ, STEREO)
    finally:
        stop_server(process)
