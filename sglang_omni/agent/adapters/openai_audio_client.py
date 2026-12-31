# SPDX-License-Identifier: Apache-2.0
"""External OpenAI-compatible ASR and TTS HTTP clients for the realtime bridge.

Keeps speech recognition and synthesis off the accelerator running Qwen4.
"""

from __future__ import annotations

import io
import wave
from array import array
from dataclasses import dataclass

import httpx

from sglang_omni.agent.adapters.audio_io import SpeechSynthesizer, Transcriber
from sglang_omni.agent.adapters.realtime_protocol import REALTIME_SAMPLE_RATE


class AudioApiError(RuntimeError):
    """Raised when an external ASR or TTS endpoint fails or returns invalid audio."""


@dataclass(frozen=True, kw_only=True)
class OpenAIAudioApiConfig:
    """base_url is the OpenAI-compatible /v1 root supplied by deployment config."""

    base_url: str
    asr_model: str
    tts_model: str
    api_key: str | None = None
    voice: str = "default"
    language: str | None = None
    timeout_s: float = 30.0


def pcm16_to_wav_bytes(pcm_bytes: bytes, sample_rate_hz: int) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate_hz)
        wav.writeframes(pcm_bytes)
    return buffer.getvalue()


def resample_s16_mono(samples: array, source_rate: int, target_rate: int) -> array:
    """Linear-interpolated resampling for mono signed 16-bit PCM without third-party deps."""

    if source_rate <= 0 or target_rate <= 0:
        raise ValueError("Sample rates must be positive")
    else:
        pass
    if source_rate == target_rate or len(samples) < 2:
        return array("h", samples)

    out_length = int(round(len(samples) * target_rate / source_rate))
    if out_length <= 0:
        return array("h")
    else:
        pass
    scale = (len(samples) - 1) / max(1, out_length - 1)
    result = array("h", [0]) * out_length
    for out_index in range(out_length):
        position = out_index * scale
        left = int(position)
        right = min(len(samples) - 1, left + 1)
        frac = position - left
        value = samples[left] * (1.0 - frac) + samples[right] * frac
        result[out_index] = max(-32768, min(32767, int(round(value))))
    return result


def wav_bytes_to_pcm16_mono(wav_bytes: bytes, target_rate_hz: int) -> bytes:
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wav:
            channels = wav.getnchannels()
            sampwidth = wav.getsampwidth()
            rate = wav.getframerate()
            raw = wav.readframes(wav.getnframes())
    except (wave.Error, EOFError) as exc:
        raise AudioApiError(f"TTS response is not a valid WAV file: {exc}") from exc

    if sampwidth != 2 or channels < 1:
        raise AudioApiError(
            f"Unsupported WAV format: sampwidth={sampwidth}, channels={channels}"
        )
    else:
        pass

    samples = array("h")
    samples.frombytes(raw)
    if channels == 1:
        mono = samples
    else:
        frame_count = len(samples) // channels
        mono = array("h", [0]) * frame_count
        for frame_index in range(frame_count):
            offset = frame_index * channels
            mono[frame_index] = sum(samples[offset : offset + channels]) // channels

    converted = resample_s16_mono(mono, rate, target_rate_hz)
    return converted.tobytes()


class OpenAIAsrTranscriber(Transcriber):
    """Posts VAD utterances to an OpenAI-compatible /audio/transcriptions endpoint."""

    def __init__(
        self, config: OpenAIAudioApiConfig, client: httpx.AsyncClient | None = None
    ) -> None:
        self.config = config
        self.client = client or httpx.AsyncClient(timeout=config.timeout_s)
        self.owns_client = client is None

    def headers(self) -> dict[str, str]:
        if self.config.api_key:
            return {"Authorization": f"Bearer {self.config.api_key}"}
        else:
            return {}

    async def transcribe(self, pcm_bytes: bytes, sample_rate_hz: int) -> str:
        wav_bytes = pcm16_to_wav_bytes(pcm_bytes, sample_rate_hz)
        data = {"model": self.config.asr_model, "response_format": "json"}
        if self.config.language:
            data["language"] = self.config.language
        else:
            pass
        files = {"file": ("utterance.wav", wav_bytes, "audio/wav")}
        url = f"{self.config.base_url.rstrip('/')}/audio/transcriptions"
        try:
            response = await self.client.post(
                url, data=data, files=files, headers=self.headers()
            )
        except httpx.HTTPError as exc:
            raise AudioApiError(f"ASR HTTP request failed: {exc}") from exc
        if response.status_code >= 400:
            raise AudioApiError(f"ASR returned HTTP {response.status_code}")
        else:
            pass
        try:
            payload = response.json()
        except ValueError as exc:
            raise AudioApiError("ASR response is not valid JSON") from exc
        if isinstance(payload, dict) and isinstance(payload.get("text"), str):
            return payload["text"].strip()
        else:
            raise AudioApiError("ASR JSON response is missing a string text field")

    async def close(self) -> None:
        if self.owns_client:
            await self.client.aclose()
        else:
            pass


class OpenAITtsSynthesizer(SpeechSynthesizer):
    """Calls an OpenAI-compatible /audio/speech endpoint and returns 24 kHz mono PCM16."""

    def __init__(
        self, config: OpenAIAudioApiConfig, client: httpx.AsyncClient | None = None
    ) -> None:
        self.config = config
        self.client = client or httpx.AsyncClient(timeout=config.timeout_s)
        self.owns_client = client is None

    def headers(self) -> dict[str, str]:
        if self.config.api_key:
            return {"Authorization": f"Bearer {self.config.api_key}"}
        else:
            return {}

    async def synthesize(self, text: str, voice: str | None) -> bytes:
        payload = {
            "model": self.config.tts_model,
            "input": text,
            "voice": voice or self.config.voice,
            "response_format": "wav",
        }
        url = f"{self.config.base_url.rstrip('/')}/audio/speech"
        try:
            response = await self.client.post(url, json=payload, headers=self.headers())
        except httpx.HTTPError as exc:
            raise AudioApiError(f"TTS HTTP request failed: {exc}") from exc
        if response.status_code >= 400:
            raise AudioApiError(f"TTS returned HTTP {response.status_code}")
        else:
            pass
        return wav_bytes_to_pcm16_mono(response.content, REALTIME_SAMPLE_RATE)

    async def close(self) -> None:
        if self.owns_client:
            await self.client.aclose()
        else:
            pass
