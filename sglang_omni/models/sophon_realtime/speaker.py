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
    trim_lead,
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
    SPEECH_ERROR,
    SPOKEN_TEXT_END,
    TURN_DONE,
    control_type,
)
from sglang_omni.scheduling.session import ChunkEmitter

logger = logging.getLogger(__name__)

# Policy to speaker: speak the held draft of this turn
RELEASE = "sophon.release"
DEFAULT_MAX_TOKENS = 120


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


class SpeechServerError(RuntimeError):
    """The speech server reported an error inside its stream."""


@dataclass(kw_only=True)
class StreamedReply:
    """One reply as it streams: the text a listener may see and the audio to play, the talker's leading silence dropped; the link gets what a history keeps. The cascade speaker and the native full-duplex session both stream through it."""

    turn: int
    link: ReplyLink | None
    lead_trim_samples: int
    raw_text: str = ""
    shown: str = ""
    audio_ms: float = 0.0
    trimmed_samples: int = 0
    is_started: bool = False

    def add_text(self, text: str) -> str:
        """The shown text that this raw text adds, or nothing."""
        self.raw_text += text
        if self.link is not None:
            self.link.raw_text[self.turn] = self.raw_text
        else:
            pass
        visible = speakable_text(self.raw_text, final=False)
        if len(visible) > len(self.shown):
            added, self.shown = visible[len(self.shown) :], visible
            return added
        else:
            return ""

    def add_audio(self, samples: np.ndarray) -> np.ndarray:
        """The 24 kHz audio to play from these samples, none while the leading silence is dropped."""
        if not self.is_started:
            samples, self.trimmed_samples = trim_lead(
                samples, self.trimmed_samples, self.lead_trim_samples
            )
            self.is_started = samples.size > 0
        else:
            pass
        if samples.size == 0:
            return samples
        else:
            pass
        if self.link is not None:
            self.link.audio.setdefault(self.turn, []).append(
                speech_to_input_rate(samples)
            )
        else:
            pass
        self.audio_ms += samples.size * 1000 / SPEECH_SAMPLE_RATE_HZ
        return samples

    def end(self) -> None:
        if self.link is not None:
            self.link.generated.add(self.turn)
        else:
            pass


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
        # The newest turn the policy has released. A long request travels in pieces and can arrive after its release.
        self.released_turn = -1

    def hold(self, chunk: TimedChunk) -> None:
        """Holds the output of a draft whose turn is not released yet."""
        assert chunk.turn is not None
        if chunk.payload.get("draft") and chunk.turn > self.released_turn:
            self.held[chunk.turn] = []
        else:
            pass

    async def control(self, event: TimedChunk) -> None:
        if control_type(event) == RELEASE:
            assert self.emit is not None and event.turn is not None
            self.released_turn = max(self.released_turn, event.turn)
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
                self.hold(chunk)
                replies.start(chunk.turn, self.speak(chunk, self.out))
            else:
                pass

        await replying(inputs, handle, self.replies)

    async def speak(self, chunk: TimedChunk, emit: ChunkEmitter) -> None:
        turn = chunk.turn
        assert turn is not None
        request = chunk.payload
        language = request.get("language")
        assert language is None or isinstance(language, str)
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
        reply = StreamedReply(
            turn=turn,
            link=REPLY_LINKS.get(str(request.get("link") or "")),
            lead_trim_samples=int(self.config.lead_trim_s * SPEECH_SAMPLE_RATE_HZ),
        )
        start_seconds = time.perf_counter()
        error: Exception | None = None
        try:
            await self.stream(body, reply, emit, language, start_seconds)
        except (httpx.HTTPError, SpeechServerError, ValueError) as failure:
            # Like the cascade's speech synthesizer: a failed reply ends its turn and the Session goes on.
            logger.error(f"speech of turn {turn} failed: {failure!r}")
            error = failure
        finally:
            reply.end()
        progress = control_chunk(
            REPLY_PROGRESS,
            turn=turn,
            text_end=len(reply.shown),
            audio_ms=reply.audio_ms,
        )
        emit(progress)
        if error is None:
            emit(control_chunk(TURN_DONE, turn=turn))
        else:
            emit(
                control_chunk(
                    TURN_DONE,
                    turn=turn,
                    **{SPEECH_ERROR: repr(error), SPOKEN_TEXT_END: len(reply.shown)},
                )
            )
        elapsed_ms = (time.perf_counter() - start_seconds) * 1000
        logger.info(
            f"reply of turn {turn} generated: {reply.audio_ms / 1000:.1f} s of audio, "
            f"{len(reply.shown)} characters, {elapsed_ms:.0f} ms"
        )

    async def stream(
        self,
        body: dict[str, object],
        reply: StreamedReply,
        emit: ChunkEmitter,
        language: str | None,
        start_seconds: float,
    ) -> None:
        """Stream one reply from the speech server; an error status or an error event raises."""
        async with self.client.stream(
            "POST", f"{self.config.base_url}/chat/completions", json=body
        ) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not line.startswith("data:") or line.strip() == "data: [DONE]":
                    continue
                else:
                    pass
                event = json.loads(line[5:])
                if event.get("error") is not None:
                    raise SpeechServerError(str(event["error"]))
                else:
                    pass
                for choice in event.get("choices") or []:
                    delta = choice.get("delta") or {}
                    if delta.get("content"):
                        shown = reply.add_text(delta["content"])
                        if shown:
                            emit(text_chunk(shown, reply.turn, language))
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
                    was_started = reply.is_started
                    samples = reply.add_audio(pcm.astype(np.float32) / 32768.0)
                    if samples.size == 0:
                        continue
                    elif not was_started:
                        elapsed_ms = (time.perf_counter() - start_seconds) * 1000
                        logger.info(
                            f"first audio of turn {reply.turn} {elapsed_ms:.0f} ms after the request"
                        )
                    else:
                        pass
                    emit(audio_chunk(samples, SPEECH_SAMPLE_RATE_HZ, reply.turn))
                    emit(
                        control_chunk(
                            REPLY_PROGRESS,
                            turn=reply.turn,
                            text_end=len(reply.shown),
                            audio_ms=reply.audio_ms,
                        )
                    )
