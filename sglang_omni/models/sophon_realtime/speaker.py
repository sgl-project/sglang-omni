# SPDX-License-Identifier: Apache-2.0
"""The reply speaker of a Sophon-Realtime Session: streams each reply's text and 24 kHz speech from the speech server."""

from __future__ import annotations

import base64
import json
import logging
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import ClassVar, Literal

import httpx
import numpy as np
from pydantic import Field

from sglang_omni.models.sophon_realtime.session_audio import (
    SPEECH_SAMPLE_RATE_HZ,
    speech_to_input_rate,
)
from sglang_omni.models.sophon_realtime.spoken_text import speakable_text
from sglang_omni.models.streaming_cascade.base import (
    ComponentConfig,
    Replier,
    Replies,
    audio_chunk,
    bearer_headers,
    control_chunk,
    replying,
    text_chunk,
)
from sglang_omni.proto.session import TimedChunk
from sglang_omni.proto.streams import (
    INTERRUPT,
    MESSAGES,
    REPLY_PROGRESS,
    TURN_DONE,
    control_type,
)
from sglang_omni.scheduling.session import ChunkEmitter

logger = logging.getLogger(__name__)

# Policy to speaker: speak the held draft of this turn
RELEASE = "sophon.release"
DEFAULT_MAX_TOKENS = 120
SILENT_SAMPLE_LEVEL = 1e-3
LEAD_MARGIN_SECONDS = 0.02


@dataclass(kw_only=True)
class ReplyLink:
    """What the speaker of a Session tells its policy about each reply: raw text, 16 kHz audio and the end of generation."""

    raw_text: dict[int, str] = field(default_factory=dict)
    audio: dict[int, list[np.ndarray]] = field(default_factory=dict)
    generated: set[int] = field(default_factory=set)

    def reply_audio(self, turn: int) -> np.ndarray | None:
        parts = self.audio.get(turn)
        return np.concatenate(parts) if parts else None

    def forget(self, turn: int) -> None:
        self.raw_text.pop(turn, None)
        self.audio.pop(turn, None)
        self.generated.discard(turn)


# The policy and the speaker of a Session run in the cascade process and find their link by id.
REPLY_LINKS: dict[str, ReplyLink] = {}


class SophonReplyConfig(ComponentConfig):
    """Streams each reply from the Sophon-Realtime server's chat API at base_url."""

    session_fields: ClassVar[frozenset[str]] = frozenset({"lead_trim_s"})

    kind: Literal["sophon_reply"] = "sophon_reply"
    base_url: str = Field(pattern=r"^https?://[^/]+")
    model: str = "sophon-realtime"
    api_key_env: str = "OPENAI_API_KEY"
    # Leading silence dropped from each reply, so its first word plays at once
    lead_trim_s: float = Field(default=1.0, ge=0)


class SophonReply(Replier):
    """One reply at a time: text deltas, 24 kHz audio and reply.progress, then turn.done; a draft is held until released."""

    def __init__(self, config: SophonReplyConfig) -> None:
        super().__init__()
        self.config = config
        self.client = httpx.AsyncClient(
            timeout=config.timeout_s, headers=bearer_headers(config.api_key_env)
        )
        self.emit: ChunkEmitter | None = None
        # The output of a draft, until the policy releases its turn
        self.held: dict[int, list[TimedChunk]] = {}

    async def control(self, event: TimedChunk) -> None:
        if control_type(event) == RELEASE:
            assert self.emit is not None
            for chunk in self.held.pop(event.turn, []):
                self.emit(chunk)
        elif control_type(event) == INTERRUPT:
            self.held.pop(event.turn, None)
            await super().control(event)
        else:
            await super().control(event)

    def out(self, chunk: TimedChunk) -> None:
        held = self.held.get(chunk.turn)
        if held is not None:
            held.append(chunk)
        else:
            assert self.emit is not None
            self.emit(chunk)

    async def close(self) -> None:
        await self.client.aclose()

    async def process(
        self, inputs: AsyncIterator[TimedChunk], emit: ChunkEmitter
    ) -> None:
        self.emit = emit

        async def handle(chunk: TimedChunk, replies: Replies) -> None:
            if (
                chunk.format == MESSAGES
                and chunk.turn is not None
                and chunk.turn not in replies.interrupted
            ):
                await replies.finish()
                if chunk.payload.get("draft"):
                    self.held[chunk.turn] = []
                else:
                    pass
                replies.start(chunk.turn, self.speak(chunk, self.out))
            else:
                pass

        await replying(inputs, handle, self.replies)

    async def speak(self, chunk: TimedChunk, emit: ChunkEmitter) -> None:
        turn = chunk.turn
        assert turn is not None
        request = chunk.payload
        link = REPLY_LINKS.get(str(request.get("link") or ""))
        language = request.get("language")
        body = {
            "model": self.config.model,
            "messages": request["messages"],
            "stream": True,
            "modalities": ["text", "audio"],
            "audio": {"format": "pcm"},
            "max_tokens": request.get("max_tokens") or DEFAULT_MAX_TOKENS,
            "stage_params": {
                "thinker": dict(request.get("thinker") or {}),
                "talker": {
                    "language": language,
                    "voice": request.get("voice") or None,
                },
            },
        }
        start_seconds = time.perf_counter()
        raw_text = ""
        shown_characters = 0
        audio_ms = 0.0
        trimmed_samples = 0
        is_started = False
        try:
            async with self.client.stream(
                "POST", f"{self.config.base_url}/chat/completions", json=body
            ) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line.startswith("data:") or line.strip() == "data: [DONE]":
                        continue
                    else:
                        pass
                    for choice in json.loads(line[5:]).get("choices") or []:
                        delta = choice.get("delta") or {}
                        if delta.get("content"):
                            raw_text += delta["content"]
                            visible = speakable_text(raw_text, final=False)
                            if len(visible) > shown_characters:
                                emit(
                                    text_chunk(
                                        visible[shown_characters:], turn, language
                                    )
                                )
                                shown_characters = len(visible)
                            else:
                                pass
                            if link is not None:
                                link.raw_text[turn] = raw_text
                            else:
                                pass
                        else:
                            pass
                        data = (delta.get("audio") or {}).get("data")
                        if not data:
                            continue
                        else:
                            pass
                        pcm = np.frombuffer(base64.b64decode(data), dtype="<i2")
                        samples = pcm.astype(np.float32) / 32768.0
                        if not is_started:
                            samples, trimmed_samples = self.trim_lead(
                                samples, trimmed_samples
                            )
                            is_started = samples.size > 0
                            if is_started:
                                elapsed_ms = (
                                    time.perf_counter() - start_seconds
                                ) * 1000
                                logger.info(
                                    f"first audio of turn {turn} {elapsed_ms:.0f} ms after the request"
                                )
                            else:
                                continue
                        else:
                            pass
                        emit(audio_chunk(samples, SPEECH_SAMPLE_RATE_HZ, turn))
                        if link is not None:
                            link.audio.setdefault(turn, []).append(
                                speech_to_input_rate(samples)
                            )
                        else:
                            pass
                        audio_ms += samples.size * 1000 / SPEECH_SAMPLE_RATE_HZ
                        emit(
                            control_chunk(
                                REPLY_PROGRESS,
                                turn=turn,
                                text_end=shown_characters,
                                audio_ms=audio_ms,
                            )
                        )
        finally:
            if link is not None:
                link.generated.add(turn)
            else:
                pass
        emit(
            control_chunk(
                REPLY_PROGRESS, turn=turn, text_end=shown_characters, audio_ms=audio_ms
            )
        )
        emit(control_chunk(TURN_DONE, turn=turn))
        elapsed_ms = (time.perf_counter() - start_seconds) * 1000
        logger.info(
            f"reply of turn {turn} generated: {audio_ms / 1000:.1f} s of audio, "
            f"{shown_characters} characters, {elapsed_ms:.0f} ms"
        )

    def trim_lead(
        self, samples: np.ndarray, trimmed_samples: int
    ) -> tuple[np.ndarray, int]:
        """Drop the talker's leading silence, up to lead_trim_s in all."""
        limit_samples = int(self.config.lead_trim_s * SPEECH_SAMPLE_RATE_HZ)
        voiced = np.flatnonzero(np.abs(samples) > SILENT_SAMPLE_LEVEL)
        if voiced.size == 0 and trimmed_samples + samples.size <= limit_samples:
            return samples[:0], trimmed_samples + samples.size
        elif voiced.size == 0:
            return samples, trimmed_samples
        else:
            margin = int(LEAD_MARGIN_SECONDS * SPEECH_SAMPLE_RATE_HZ)
            drop = min(
                max(0, int(voiced[0]) - margin),
                max(0, limit_samples - trimmed_samples),
            )
            return samples[drop:], trimmed_samples + drop
