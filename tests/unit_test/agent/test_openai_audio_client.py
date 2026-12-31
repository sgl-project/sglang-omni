# SPDX-License-Identifier: Apache-2.0
"""External ASR/TTS HTTP clients and failure isolation tests using MockTransport."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import struct
import wave
from array import array

import httpx
import pytest

from sglang_omni.agent.adapters.audio_io import EnergyVoiceActivityDetector
from sglang_omni.agent.adapters.openai_audio_client import (
    AudioApiError,
    OpenAIAsrTranscriber,
    OpenAIAudioApiConfig,
    OpenAITtsSynthesizer,
)
from sglang_omni.agent.adapters.openai_realtime import OpenAIRealtimeSessionHandler
from sglang_omni.agent.coordinator import AsyncAgentCoordinator
from sglang_omni.agent.mock_backend import MockAgentBackend, MockTextStep, MockTurnPlan
from tests.unit_test.fixtures.agent_fakes import MemoryWireSender

LOOPBACK_BASE_URL = "http://127.0.0.1:9/v1"


def make_wav(rate: int, channels: int, duration_ms: int) -> bytes:
    sample_count = rate * duration_ms // 1000
    values = []
    for index in range(sample_count):
        value = 4000 if (index // 20) % 2 == 0 else -4000
        values.extend([value] * channels)
    raw = struct.pack(f"<{len(values)}h", *values)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(raw)
    return buffer.getvalue()


class FakeAudioApiServer:
    def __init__(self, asr_status: int = 200, tts_status: int = 200) -> None:
        self.asr_status = asr_status
        self.tts_status = tts_status
        self.tts_wav = make_wav(16000, 2, 500)
        self.requests: list[tuple[str, bytes, dict[str, str]]] = []

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        body = await request.aread()
        self.requests.append((request.url.path, body, dict(request.headers)))
        if request.url.path.endswith("/audio/transcriptions"):
            if self.asr_status >= 400:
                return httpx.Response(self.asr_status, json={"error": "unavailable"})
            return httpx.Response(200, json={"text": "  open stickies please  "})
        if request.url.path.endswith("/audio/speech"):
            if self.tts_status >= 400:
                return httpx.Response(self.tts_status, json={"error": "overloaded"})
            return httpx.Response(200, content=self.tts_wav)
        return httpx.Response(404)


def make_config() -> OpenAIAudioApiConfig:
    return OpenAIAudioApiConfig(
        base_url=LOOPBACK_BASE_URL,
        asr_model="test-asr",
        tts_model="test-tts",
        api_key="k-test",
        voice="voice-a",
        language="en",
    )


@pytest.mark.asyncio
async def test_asr_client_posts_wav_and_parses_text():
    server = FakeAudioApiServer()
    client = httpx.AsyncClient(transport=httpx.MockTransport(server))
    asr = OpenAIAsrTranscriber(make_config(), client=client)

    pcm = struct.pack("<1600h", *([100] * 1600))
    text = await asr.transcribe(pcm, 16000)
    assert text == "open stickies please"
    path, body, headers = server.requests[0]
    assert path == "/v1/audio/transcriptions"
    assert headers.get("authorization") == "Bearer k-test"
    assert (
        b'filename="utterance.wav"' in body and b"RIFF" in body and b"test-asr" in body
    )

    server.asr_status = 500
    with pytest.raises(AudioApiError):
        await asr.transcribe(pcm, 16000)

    await asr.close()
    assert not client.is_closed
    await client.aclose()


@pytest.mark.asyncio
async def test_tts_client_resamples_stereo_16k_wav_to_mono_24k():
    server = FakeAudioApiServer()
    client = httpx.AsyncClient(transport=httpx.MockTransport(server))
    tts = OpenAITtsSynthesizer(make_config(), client=client)

    pcm = await tts.synthesize("hello world", None)
    expected_bytes = 24000 * 2 // 2
    assert abs(len(pcm) - expected_bytes) <= 64
    samples = array("h")
    samples.frombytes(pcm)
    assert max(abs(sample) for sample in samples) > 3000

    _, body, _ = server.requests[0]
    payload = json.loads(body)
    assert payload["response_format"] == "wav" and payload["voice"] == "voice-a"
    await tts.synthesize("override", "voice-b")
    assert json.loads(server.requests[-1][1])["voice"] == "voice-b"

    server.tts_status = 429
    with pytest.raises(AudioApiError):
        await tts.synthesize("hi", None)
    await client.aclose()


@pytest.mark.asyncio
async def test_external_asr_and_tts_503_do_not_crash_bridge_or_emit_fatal_errors():
    server = FakeAudioApiServer(asr_status=503, tts_status=503)
    client = httpx.AsyncClient(transport=httpx.MockTransport(server))
    config = make_config()
    asr = OpenAIAsrTranscriber(config, client=client)
    tts = OpenAITtsSynthesizer(config, client=client)

    backend = MockAgentBackend(
        [MockTurnPlan(steps=[MockTextStep(text="Still alive.")])]
    )
    coordinator = AsyncAgentCoordinator(backend)
    sender = MemoryWireSender()
    handler = OpenAIRealtimeSessionHandler(
        session_id="api_fail_s1",
        model_name="qwen4-agent",
        coordinator=coordinator,
        sender=sender,
        transcriber=asr,
        synthesizer=tts,
        vad=EnergyVoiceActivityDetector(silence_duration_ms=100, min_speech_ms=60),
    )
    await handler.start()

    loud = struct.pack("<2880h", *([5000] * 2880))
    quiet = struct.pack("<3840h", *([0] * 3840))
    await handler.handle_client_event(
        {"type": "input_audio_buffer.append", "audio": base64.b64encode(loud).decode()}
    )
    await handler.handle_client_event(
        {"type": "input_audio_buffer.append", "audio": base64.b64encode(quiet).decode()}
    )

    assert len(sender.of_type("input_audio_buffer.speech_started")) == 1
    assert len(sender.of_type("input_audio_buffer.speech_stopped")) == 1
    assert sender.of_type("response.created") == []
    assert sender.of_type("error") == []

    await handler.handle_client_event(
        {"type": "response.create", "event_id": "dcx_rc1"}
    )
    for _ in range(200):
        if sender.of_type("response.done"):
            break
        await asyncio.sleep(0)

    done = sender.of_type("response.done")
    assert len(done) == 1
    response_obj = done[0]["response"]
    assert isinstance(response_obj, dict) and response_obj["status"] == "completed"
    assert sender.of_type("error") == []
    assert handler.driver.stopped is False
    await handler.close()
    await client.aclose()
