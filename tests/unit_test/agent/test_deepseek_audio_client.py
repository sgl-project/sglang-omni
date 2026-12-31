# SPDX-License-Identifier: Apache-2.0
"""DeepSeek ASR/TTS contract tests against mocked official endpoints."""

from __future__ import annotations

import json
import struct

import httpx
import pytest

from sglang_omni.agent.adapters.deepseek_audio_client import (
    DeepSeekAsrConfig,
    DeepSeekAsrTranscriber,
    DeepSeekTtsConfig,
    DeepSeekTtsSynthesizer,
)
from sglang_omni.agent.adapters.openai_audio_client import AudioApiError


class FakeDeepSeekServer:
    def __init__(self) -> None:
        self.asr_queue: list[httpx.Response] = []
        self.tts_queue: list[httpx.Response] = []
        self.requests: list[tuple[str, dict[str, str], bytes]] = []

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        body = await request.aread()
        self.requests.append((request.url.path, dict(request.headers), body))
        queue = (
            self.asr_queue
            if request.url.path.endswith("/v1/tools/asr")
            else self.tts_queue
        )
        if queue:
            return queue.pop(0)
        return httpx.Response(500, json={"error": "unexpected queue empty"})


@pytest.mark.asyncio
async def test_deepseek_asr_sends_only_file_wav_and_retries_429(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "env-secret-key")
    server = FakeDeepSeekServer()
    server.asr_queue.extend(
        [
            httpx.Response(429, json={"error": "rate_limit"}),
            httpx.Response(
                200,
                json={"request_id": "r1", "text": "Open Stickies", "duration_ms": 1200},
            ),
        ]
    )
    client = httpx.AsyncClient(transport=httpx.MockTransport(server))
    asr = DeepSeekAsrTranscriber(DeepSeekAsrConfig(retry_backoff_s=0.0), client=client)

    pcm = struct.pack("<2400h", *([100] * 2400))
    text = await asr.transcribe(pcm, 24000)
    assert text == "Open Stickies"
    assert len(server.requests) == 2
    path, headers, body = server.requests[0]
    assert path == "/v1/tools/asr"
    assert headers.get("authorization") == "Bearer env-secret-key"
    assert b'name="file"' in body and b"RIFF" in body
    assert b'name="model"' not in body and b'name="language"' not in body

    server.asr_queue.append(httpx.Response(400, json={"error": "bad file"}))
    before = len(server.requests)
    with pytest.raises(AudioApiError):
        await asr.transcribe(pcm, 24000)
    assert len(server.requests) == before + 1
    await client.aclose()


@pytest.mark.asyncio
async def test_deepseek_tts_retries_429_and_returns_raw_24k_pcm():
    server = FakeDeepSeekServer()
    pcm_out = struct.pack("<4800h", *([321] * 4800))
    server.tts_queue.extend(
        [
            httpx.Response(429, json={"error": "rate_limit"}),
            httpx.Response(200, content=pcm_out),
        ]
    )
    client = httpx.AsyncClient(transport=httpx.MockTransport(server))
    tts = DeepSeekTtsSynthesizer(
        DeepSeekTtsConfig(api_key="cfg-key", voice_id="stella", retry_backoff_s=0.0),
        client=client,
    )

    pcm = await tts.synthesize("Hello from DeepSeek", None)
    assert pcm == pcm_out
    assert len(server.requests) == 2
    payload = json.loads(server.requests[0][2])
    assert payload["format"] == "pcm" and payload["voice_id"] == "stella"
    assert "model" not in payload
    await client.aclose()


@pytest.mark.asyncio
async def test_deepseek_tts_truncated_body_raises_and_empty_text_skips_http():
    server = FakeDeepSeekServer()
    server.tts_queue.append(httpx.Response(200, content=b"\x01\x00\x01"))
    client = httpx.AsyncClient(transport=httpx.MockTransport(server))
    tts = DeepSeekTtsSynthesizer(DeepSeekTtsConfig(api_key="cfg-key"), client=client)

    with pytest.raises(AudioApiError):
        await tts.synthesize("Hello", None)
    _, _, first_body = server.requests[0]
    payload = json.loads(first_body)
    assert payload == {
        "text": "Hello",
        "voice_id": "stella",
        "format": "pcm",
        "filter_markdown": True,
    }
    assert "model" not in payload

    before = len(server.requests)
    empty_result = await tts.synthesize("   ", "tide")
    assert empty_result == b"" and len(server.requests) == before

    server.tts_queue.append(httpx.Response(200, content=b"\x02\x00" * 100))
    out = await tts.synthesize("Good morning", "tide")
    assert out == b"\x02\x00" * 100
    assert json.loads(server.requests[-1][2])["voice_id"] == "tide"
    await client.aclose()


@pytest.mark.asyncio
async def test_missing_key_fails_before_sending_http(monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    server = FakeDeepSeekServer()
    client = httpx.AsyncClient(transport=httpx.MockTransport(server))
    tts = DeepSeekTtsSynthesizer(DeepSeekTtsConfig(), client=client)
    with pytest.raises(AudioApiError):
        await tts.synthesize("Hello", None)
    assert server.requests == []
    await client.aclose()


@pytest.mark.asyncio
async def test_deepseek_tts_falls_back_to_config_voice_for_unknown_voice_names():
    server = FakeDeepSeekServer()
    pcm_out = b"\x01\x00" * 200
    server.tts_queue.extend([httpx.Response(200, content=pcm_out) for _ in range(3)])
    client = httpx.AsyncClient(transport=httpx.MockTransport(server))
    tts = DeepSeekTtsSynthesizer(
        DeepSeekTtsConfig(api_key="k", voice_id="stella"), client=client
    )

    await tts.synthesize("one", "default")
    await tts.synthesize("two", "alloy")
    await tts.synthesize("three", "tide")
    assert json.loads(server.requests[0][2])["voice_id"] == "stella"
    assert json.loads(server.requests[1][2])["voice_id"] == "stella"
    assert json.loads(server.requests[2][2])["voice_id"] == "tide"
    await client.aclose()
