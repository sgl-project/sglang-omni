# SPDX-License-Identifier: Apache-2.0
"""Text-driven Flash TTS backends for AmphionLive sessions."""

from __future__ import annotations

import base64
import re
import time
from dataclasses import dataclass, field
from typing import Protocol

import httpx
import numpy as np
import torch

from sglang_omni.models.amphionlive.talker_utils import (
    DOTS_SAMPLE_RATE_HZ,
    PATCH_DURATION_MS,
    PCM16_SAMPLE_BYTES,
    TalkerFrameInput,
    TalkerStepOutput,
    spoken_number_words,
    waveform_to_pcm16_bytes,
)

FLASH_CLAUSE_BOUNDARY = re.compile(r"[.!?,;:\u3002\uff01\uff1f\uff0c\uff1b\uff1a\n]")


class FlashTtsSynthesizer(Protocol):
    """Pluggable synthesizer hook for fast TTS backends such as Qwen3-TTS or CosyVoice3."""

    sample_rate_hz: int

    def synthesize(
        self,
        text: str,
        voice: str,
        voice_sample_pcm16: bytes | str | None,
    ) -> torch.Tensor: ...


class HttpFlashTtsSynthesizer:
    """OpenAI-compatible /v1/audio/speech adapter for colocated Flash TTS servers."""

    def __init__(
        self,
        base_url: str,
        *,
        model_name: str = "flash-tts",
        sample_rate_hz: int = 24000,
        timeout_seconds: float = 15.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.sample_rate_hz = int(sample_rate_hz)
        self.client = httpx.Client(timeout=timeout_seconds)

    def synthesize(
        self,
        text: str,
        voice: str,
        voice_sample_pcm16: bytes | str | None,
    ) -> torch.Tensor:
        body: dict[str, str] = {
            "model": self.model_name,
            "input": text,
            "voice": voice,
            "response_format": "pcm",
        }
        if isinstance(voice_sample_pcm16, bytes):
            body["reference_audio_base64"] = base64.b64encode(
                voice_sample_pcm16
            ).decode("ascii")
        elif isinstance(voice_sample_pcm16, str):
            body["reference_audio_base64"] = voice_sample_pcm16
        else:
            pass
        response = self.client.post(f"{self.base_url}/v1/audio/speech", json=body)
        response.raise_for_status()
        pcm_bytes = response.content
        if len(pcm_bytes) == 0:
            return torch.zeros(0, dtype=torch.float32)
        else:
            usable_bytes = len(pcm_bytes) - (len(pcm_bytes) % PCM16_SAMPLE_BYTES)
            samples = (
                np.frombuffer(pcm_bytes[:usable_bytes], dtype="<i2").astype(np.float32)
                / 32768.0
            )
            return torch.from_numpy(samples.copy())


@dataclass(kw_only=True)
class FlashSessionState:
    session_key: str
    voice: str
    voice_sample_pcm16: bytes | str | None
    active_reply_id: int | None = None
    buffered_text: str = ""
    pending_pcm_bytes: bytearray = field(default_factory=bytearray)
    text_finished: bool = False


class PluggableFlashTalkerBackend:
    """Text-driven Flash TTS adapter for plugging native Qwen3-TTS or CosyVoice3 synthesizers."""

    def __init__(
        self,
        *,
        synthesizer: FlashTtsSynthesizer | None = None,
        flash_tts_model_path: str | None = None,
        output_sample_rate_hz: int = DOTS_SAMPLE_RATE_HZ,
        default_voice: str = "serena",
        use_number_words: bool = True,
    ) -> None:
        if synthesizer is not None:
            self.synthesizer: FlashTtsSynthesizer = synthesizer
        elif flash_tts_model_path is not None and flash_tts_model_path.startswith(
            ("http://", "https://")
        ):
            self.synthesizer = HttpFlashTtsSynthesizer(flash_tts_model_path)
        else:
            raise ValueError(
                "PluggableFlashTalkerBackend requires a FlashTtsSynthesizer instance "
                "or an HTTP flash_tts_model_path endpoint"
            )
        self.output_sample_rate_hz = int(output_sample_rate_hz)
        self.default_voice = default_voice
        self.use_number_words = use_number_words
        self.patch_bytes = (
            self.output_sample_rate_hz * PATCH_DURATION_MS // 1000 * PCM16_SAMPLE_BYTES
        )
        self.sessions: dict[str, FlashSessionState] = {}

    def open_session(
        self,
        session_key: str,
        voice: str,
        voice_sample_pcm16: bytes | str | None,
        *,
        eos_threshold: float | None = None,
        seed: int | None = None,
    ) -> None:
        resolved_voice = voice if voice else self.default_voice
        self.sessions[session_key] = FlashSessionState(
            session_key=session_key,
            voice=resolved_voice,
            voice_sample_pcm16=voice_sample_pcm16,
        )

    def abort_session(self, session_key: str) -> None:
        session = self.sessions.get(session_key)
        if session is None:
            return
        else:
            session.active_reply_id = None
            session.buffered_text = ""
            session.pending_pcm_bytes.clear()
            session.text_finished = False

    def close_session(self, session_key: str) -> None:
        self.sessions.pop(session_key, None)

    def shutdown(self) -> None:
        self.sessions.clear()
        if isinstance(self.synthesizer, HttpFlashTtsSynthesizer):
            self.synthesizer.client.close()
        else:
            pass

    def usage_bytes(self, session_key: str) -> int:
        session = self.sessions.get(session_key)
        if session is None:
            return 0
        else:
            return len(session.pending_pcm_bytes)

    def synthesize_segment(
        self, session: FlashSessionState, segment_text: str
    ) -> bytes:
        cleaned = segment_text.strip()
        if not cleaned:
            return b""
        else:
            pass
        if self.use_number_words:
            spoken_text, _ = spoken_number_words(cleaned)
        else:
            spoken_text = cleaned
        waveform = self.synthesizer.synthesize(
            spoken_text, session.voice, session.voice_sample_pcm16
        )
        return waveform_to_pcm16_bytes(
            waveform,
            source_sample_rate_hz=self.synthesizer.sample_rate_hz,
            target_sample_rate_hz=self.output_sample_rate_hz,
        )

    def pop_due_patches(
        self, session: FlashSessionState, *, flush_all: bool
    ) -> list[bytes]:
        patches: list[bytes] = []
        if flush_all:
            while len(session.pending_pcm_bytes) >= self.patch_bytes:
                patches.append(bytes(session.pending_pcm_bytes[: self.patch_bytes]))
                session.pending_pcm_bytes = session.pending_pcm_bytes[
                    self.patch_bytes :
                ]
            if session.pending_pcm_bytes:
                patches.append(bytes(session.pending_pcm_bytes))
                session.pending_pcm_bytes.clear()
            else:
                pass
        else:
            if len(session.pending_pcm_bytes) >= self.patch_bytes:
                patches.append(bytes(session.pending_pcm_bytes[: self.patch_bytes]))
                session.pending_pcm_bytes = session.pending_pcm_bytes[
                    self.patch_bytes :
                ]
            else:
                pass
        return patches

    def step_sessions(
        self, batch: list[tuple[str, TalkerFrameInput]]
    ) -> list[TalkerStepOutput]:
        outputs: list[TalkerStepOutput] = []
        for session_key, frame_input in batch:
            start_time = time.perf_counter()
            session = self.sessions[session_key]
            if frame_input.yield_fired:
                done_reply_id = session.active_reply_id
                self.abort_session(session_key)
                elapsed_ms = (time.perf_counter() - start_time) * 1000.0
                outputs.append(
                    TalkerStepOutput(
                        reply_done_reason="yield",
                        reply_done_reply_id=done_reply_id,
                        micro_timings={
                            "dots_engine_ms": 0.0,
                            "vocoder_ms": 0.0,
                            "talker_step_ms": elapsed_ms,
                        },
                    )
                )
                continue
            else:
                pass

            if frame_input.reply_started and frame_input.reply_id is not None:
                session.active_reply_id = frame_input.reply_id
                session.buffered_text = ""
                session.pending_pcm_bytes.clear()
                session.text_finished = False
            else:
                pass
            if frame_input.reply_text_delta:
                session.buffered_text += frame_input.reply_text_delta
            else:
                pass
            if frame_input.reply_finished:
                session.text_finished = True
            else:
                pass

            vocoder_ms = 0.0
            synth_start = time.perf_counter()
            boundary_match = FLASH_CLAUSE_BOUNDARY.search(session.buffered_text)
            if session.text_finished and session.buffered_text:
                pcm = self.synthesize_segment(session, session.buffered_text)
                session.pending_pcm_bytes.extend(pcm)
                session.buffered_text = ""
                vocoder_ms = (time.perf_counter() - synth_start) * 1000.0
            elif boundary_match is not None:
                split_at = boundary_match.end()
                segment = session.buffered_text[:split_at]
                session.buffered_text = session.buffered_text[split_at:]
                pcm = self.synthesize_segment(session, segment)
                session.pending_pcm_bytes.extend(pcm)
                vocoder_ms = (time.perf_counter() - synth_start) * 1000.0
            else:
                pass

            done_reason: str | None = None
            done_reply_id: int | None = None
            if frame_input.eos:
                done_reply_id = session.active_reply_id
                patches = self.pop_due_patches(session, flush_all=True)
                self.abort_session(session_key)
                done_reason = "session_end"
            elif session.text_finished and not session.buffered_text:
                done_reply_id = session.active_reply_id
                patches = self.pop_due_patches(session, flush_all=True)
                session.active_reply_id = None
                session.text_finished = False
                done_reason = "eos"
            else:
                patches = self.pop_due_patches(session, flush_all=False)
            elapsed_ms = (time.perf_counter() - start_time) * 1000.0
            outputs.append(
                TalkerStepOutput(
                    pcm_patches=patches,
                    reply_done_reason=done_reason,
                    reply_done_reply_id=done_reply_id,
                    talker_speaking=(
                        session.active_reply_id is not None
                        or bool(session.pending_pcm_bytes)
                    ),
                    micro_timings={
                        "dots_engine_ms": 0.0,
                        "vocoder_ms": vocoder_ms,
                        "talker_step_ms": elapsed_ms,
                    },
                )
            )
        return outputs
