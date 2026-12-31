# SPDX-License-Identifier: Apache-2.0
"""DeepSeek ASR and TTS HTTP clients matching official tool API contracts.

ASR: POST /v1/tools/asr (multipart file field only; 16-bit PCM WAV; non-streaming).
TTS: POST /v1/tools/tts (JSON text/voice_id/format/filter_markdown; raw 24 kHz PCM).
"""

from __future__ import annotations

import asyncio
import logging
import os
from dataclasses import dataclass

import httpx

from sglang_omni.agent.adapters.audio_io import SpeechSynthesizer, Transcriber
from sglang_omni.agent.adapters.openai_audio_client import (
    AudioApiError,
    pcm16_to_wav_bytes,
)

logger = logging.getLogger(__name__)

DEEPSEEK_DEFAULT_BASE_URL = "https://api.deepseek.com"
DEEPSEEK_VALID_VOICES = frozenset({"stella", "tide"})
DEEPSEEK_TTS_SAMPLE_RATE = 24000
DEEPSEEK_MAX_TTS_CHARS = 10000
SUPPORTED_ASR_SAMPLE_RATES = frozenset({8000, 16000, 22050, 24000, 32000, 44100, 48000})
RETRYABLE_HTTP_STATUSES = frozenset({429, 503, 504})


@dataclass(frozen=True, kw_only=True)
class DeepSeekAsrConfig:
    base_url: str = DEEPSEEK_DEFAULT_BASE_URL
    api_key: str | None = None
    api_key_env: str = "DEEPSEEK_API_KEY"
    timeout_s: float = 30.0
    max_retries: int = 2
    retry_backoff_s: float = 0.3


@dataclass(frozen=True, kw_only=True)
class DeepSeekTtsConfig:
    base_url: str = DEEPSEEK_DEFAULT_BASE_URL
    api_key: str | None = None
    api_key_env: str = "DEEPSEEK_API_KEY"
    voice_id: str = "stella"
    filter_markdown: bool = True
    timeout_s: float = 30.0
    max_retries: int = 2
    retry_backoff_s: float = 0.3


def resolve_api_key(config_key: str | None, env_name: str) -> str:
    key = config_key if config_key else os.environ.get(env_name, "")
    if not key:
        raise AudioApiError(
            f"DeepSeek API key is not set (pass api_key or export {env_name})"
        )
    else:
        return key


async def execute_with_retry(
    client: httpx.AsyncClient,
    url: str,
    api_key: str,
    label: str,
    max_retries: int,
    retry_backoff_s: float,
    files: dict[str, tuple[str, bytes, str]] | None = None,
    json_payload: dict[str, object] | None = None,
) -> httpx.Response:
    for attempt in range(max_retries + 1):
        try:
            response = await client.post(
                url,
                headers={"Authorization": f"Bearer {api_key}"},
                files=files,
                json=json_payload,
            )
        except httpx.HTTPError as exc:
            if attempt < max_retries:
                await asyncio.sleep(retry_backoff_s * (attempt + 1))
                continue
            else:
                raise AudioApiError(f"{label} HTTP transport failed: {exc}") from exc

        if response.status_code in RETRYABLE_HTTP_STATUSES and attempt < max_retries:
            await asyncio.sleep(retry_backoff_s * (attempt + 1))
            continue
        elif response.status_code >= 400:
            raise AudioApiError(f"{label} returned HTTP {response.status_code}")
        else:
            return response
    raise AudioApiError(f"{label} exhausted retries")


class DeepSeekAsrTranscriber(Transcriber):
    """Non-streaming DeepSeek ASR on complete VAD utterances."""

    def __init__(
        self, config: DeepSeekAsrConfig, client: httpx.AsyncClient | None = None
    ) -> None:
        self.config = config
        self.client = client or httpx.AsyncClient(timeout=config.timeout_s)
        self.owns_client = client is None

    async def transcribe(self, pcm_bytes: bytes, sample_rate_hz: int) -> str:
        if sample_rate_hz not in SUPPORTED_ASR_SAMPLE_RATES:
            raise AudioApiError(
                f"DeepSeek ASR does not support sample rate {sample_rate_hz}"
            )
        else:
            pass
        api_key = resolve_api_key(self.config.api_key, self.config.api_key_env)
        wav_bytes = pcm16_to_wav_bytes(pcm_bytes, sample_rate_hz)
        url = f"{self.config.base_url.rstrip('/')}/v1/tools/asr"
        response = await execute_with_retry(
            self.client,
            url,
            api_key,
            "DeepSeek ASR",
            self.config.max_retries,
            self.config.retry_backoff_s,
            files={"file": ("speech.wav", wav_bytes, "audio/wav")},
        )
        try:
            payload = response.json()
        except ValueError as exc:
            raise AudioApiError("DeepSeek ASR response is not valid JSON") from exc
        if isinstance(payload, dict) and isinstance(payload.get("text"), str):
            return payload["text"].strip()
        else:
            raise AudioApiError("DeepSeek ASR response is missing text field")

    async def close(self) -> None:
        if self.owns_client:
            await self.client.aclose()
        else:
            pass


class DeepSeekTtsSynthesizer(SpeechSynthesizer):
    """DeepSeek TTS returning raw 24 kHz 16-bit mono PCM directly."""

    def __init__(
        self, config: DeepSeekTtsConfig, client: httpx.AsyncClient | None = None
    ) -> None:
        self.config = config
        self.client = client or httpx.AsyncClient(timeout=config.timeout_s)
        self.owns_client = client is None

    async def synthesize(self, text: str, voice: str | None) -> bytes:
        cleaned = text.strip()
        if not cleaned:
            return b""
        else:
            pass
        api_key = resolve_api_key(self.config.api_key, self.config.api_key_env)
        payload: dict[str, object] = {
            "text": cleaned[:DEEPSEEK_MAX_TTS_CHARS],
            "voice_id": (
                voice if voice in DEEPSEEK_VALID_VOICES else self.config.voice_id
            ),
            "format": "pcm",
            "filter_markdown": self.config.filter_markdown,
        }
        url = f"{self.config.base_url.rstrip('/')}/v1/tools/tts"
        response = await execute_with_retry(
            self.client,
            url,
            api_key,
            "DeepSeek TTS",
            self.config.max_retries,
            self.config.retry_backoff_s,
            json_payload=payload,
        )
        body = response.content
        if not body or len(body) % 2 != 0:
            raise AudioApiError(
                f"DeepSeek TTS returned invalid pcm byte count {len(body)}"
            )
        else:
            return body

    async def close(self) -> None:
        if self.owns_client:
            await self.client.aclose()
        else:
            pass
