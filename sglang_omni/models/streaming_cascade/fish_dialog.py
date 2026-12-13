# SPDX-License-Identifier: Apache-2.0
"""Turn ownership and speculative audio prompts for Fish Realtime."""

import asyncio
import base64
from collections import deque
from collections.abc import AsyncIterator
from dataclasses import dataclass, replace
from typing import Literal

import httpx
from pydantic import Field

from sglang_omni.audio.wav import pcm16_wav
from sglang_omni.models.streaming_cascade.base import (
    ComponentConfig,
    StreamComponent,
    audio_bytes,
    bearer_headers,
    control_chunk,
    text_chunk,
)
from sglang_omni.proto.session import TimedChunk
from sglang_omni.proto.streams import (
    COMMIT,
    INTERRUPT,
    PCM16,
    REPLY_TRUNCATED,
    SEGMENTATION_MODE,
    SESSION_CONTROL,
    SESSION_CONTROL_INTERNAL,
    SPEECH_ERROR,
    SPEECH_STARTED,
    SPEECH_STOPPED,
    TURN_DONE,
    TURN_INTERRUPTED,
    TURN_QUEUED,
    TURN_STARTED,
    control_type,
)
from sglang_omni.scheduling.session import ChunkEmitter

BYTES_PER_MS = 32  # Mono, signed 16-bit PCM at 16 kHz.

# ATD background class emitted once per ATD frame when no user voice is present.
BG_SILENT = "<|background_user_silent|>"


@dataclass
class Exchange:
    audio: str
    answer: str = ""

    def user_message(self) -> dict:
        return {
            "role": "user",
            "content": [
                {
                    "type": "input_audio",
                    "input_audio": {"format": "wav", "data": self.audio},
                }
            ],
        }


def encode_audio(pcm: bytearray) -> str:
    return base64.b64encode(pcm16_wav(bytes(pcm), 16000)).decode("ascii")


def spoken_reply(choice: dict) -> str:
    """Only final assistant text is speakable; unsupported tools or reasoning end silently."""
    message = choice["message"]
    if message.get("role", "assistant") != "assistant":
        raise ValueError("expected an assistant message from Fish Thinker")
    else:
        pass
    if (
        choice.get("finish_reason") not in ("stop", "length")
        or message.get("tool_calls")
        or message.get("function_call")
    ):
        return ""
    else:
        pass
    text = message.get("content")
    if text is None:
        return ""
    else:
        pass
    if not isinstance(text, str) or len(text) > 65536:
        raise ValueError("invalid Fish reply")
    else:
        pass
    # The raw Fish prompt can prefill <think>, so a closing delimiter in content marks the
    # start of the speakable answer. A thinker that calls speakable_text already returns only
    # that answer (and an empty string while still inside unfinished reasoning), so a non-empty
    # content is the final text to speak even when it was cut at the token budget.
    _, _closed, final = text.rpartition("</think>")
    tags = ("think", "tool", "function", "parameter")
    lowered = final.lower()
    if "<|" in lowered or any(
        prefix + tag in lowered for prefix in ("<", "</") for tag in tags
    ):
        return ""
    else:
        pass
    return final.strip()


class FishDialogConfig(ComponentConfig):
    """OpenAI-compatible base_url includes the API prefix, typically /v1."""

    kind: Literal["fish_audio_dialog"] = "fish_audio_dialog"
    base_url: str = Field(pattern=r"^https?://[^/]+")
    model: str = Field(min_length=1)
    api_key_env: str = "FISH_THINKER_API_KEY"
    system_prompt: str = "Answer the caller concisely in their language."
    temperature: float = Field(default=0.6, ge=0, le=2)
    max_tokens: int = Field(default=512, ge=1, le=2048)
    max_utterance_seconds: int = Field(default=60, ge=1, le=120)
    max_history_turns: int = Field(default=4, ge=1, le=16)
    lookback_ms: int = Field(default=960, ge=320, le=3200)
    # ATD leaves `turn` false for a backchannel, so it never arms its in-turn silence timeout.
    # The dialog applies the same timeout (in ATD frames) to a backchannel it opened as a turn.
    backchannel_silence_chunks: int = Field(default=6, ge=1, le=64)


class FishDialog(StreamComponent):
    """ATD owns speech boundaries; TTS owns the public end of an answered turn.

    A draft is never emitted before commit. Playback here means the interval
    from commit through graph delivery, not a sample-accurate playout report.
    Truncation is unsupported; interrupted answers are not put in history.
    """

    def __init__(
        self,
        config: FishDialogConfig,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.config = config
        self.client = httpx.AsyncClient(
            timeout=config.timeout_s,
            headers=bearer_headers(config.api_key_env),
            transport=transport,
        )
        self.history: deque[Exchange] = deque(maxlen=config.max_history_turns)
        self.pcm = bytearray()
        self.automatic = True
        self.speaking = False
        self.end_ms = 0.0
        self.turn = 0
        self.active = False
        # A turn opened from an idle backchannel: ATD will not end it, so the dialog counts
        # consecutive silent ATD frames here and commits once the silence timeout is reached.
        self.backchannel_turn = False
        self.silent_frames = 0
        # Bytes of committed audio the speculative eager-end draft was built from, so a forced
        # end can tell when ATD never saw the tail the draft is missing.
        self.draft_len = 0
        self.reply: str | None = None
        self.request: asyncio.Task[tuple[str, bool]] | None = None
        self.publication: asyncio.Task[None] | None = None
        self.emit: ChunkEmitter | None = None

    def internal(self, event: str, **fields: object) -> None:
        assert self.emit is not None
        chunk = control_chunk(event, turn=self.turn, **fields)
        self.emit(replace(chunk, format=SESSION_CONTROL_INTERNAL))

    def start_request(self, user: Exchange) -> asyncio.Task[tuple[str, bool]]:
        # Snapshot before committing user audio to history or mutating it on a later turn.
        messages: list[dict] = [
            {"role": "system", "content": self.config.system_prompt}
        ]
        for exchange in self.history:
            messages.append(exchange.user_message())
            if exchange.answer:
                messages.append({"role": "assistant", "content": exchange.answer})
            else:
                pass
        messages.append(user.user_message())
        return asyncio.create_task(self.complete(messages))

    async def complete(self, messages: list[dict]) -> tuple[str, bool]:
        # Bound the whole request, not only time between reads as in an HTTP client timeout.
        async with asyncio.timeout(self.config.timeout_s):
            response = await self.client.post(
                self.config.base_url.rstrip("/") + "/chat/completions",
                json={
                    "model": self.config.model,
                    "messages": messages,
                    "stream": False,
                    "max_tokens": self.config.max_tokens,
                    "temperature": self.config.temperature,
                },
            )
        response.raise_for_status()
        choice = response.json()["choices"][0]
        # A generation stopped at the token budget is incomplete; the flag rides its turn.done.
        return spoken_reply(choice), choice.get("finish_reason") == "length"

    async def cancel_request(self) -> None:
        # Drop a speculative draft the committed audio has outgrown, without touching publication.
        task = self.request
        self.request = None
        if task is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        else:
            pass

    async def discard_work(self) -> None:
        tasks = [task for task in (self.publication, self.request) if task is not None]
        self.publication = self.request = None
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        else:
            pass

    async def interrupt(self) -> None:
        if self.active:
            assert self.emit is not None
            self.active = False
            self.reply = None
            self.internal("fish.playback", playing=False)
            self.emit(control_chunk(INTERRUPT, turn=self.turn))
            self.emit(control_chunk(TURN_INTERRUPTED, turn=self.turn))
        else:
            pass
        await self.discard_work()

    async def control(self, event: TimedChunk) -> None:
        if control_type(event) == INTERRUPT and (
            event.turn is None or (self.active and event.turn == self.turn)
        ):
            await self.interrupt()
        else:
            pass

    async def publish(self, turn: int, request: asyncio.Task[tuple[str, bool]]) -> None:
        reply, truncated = await request
        if self.active and turn == self.turn:
            assert self.emit is not None
            self.reply = reply
            if reply:
                self.emit(text_chunk(reply, turn))
            else:
                pass
            # Forward truncation so the synthesizer repeats it and the client reports incomplete.
            self.internal(TURN_DONE, **({REPLY_TRUNCATED: True} if truncated else {}))
        else:
            pass

    async def commit(self, *, forced: bool = False) -> None:
        if not self.pcm or not self.speaking:
            return
        else:
            pass
        if self.active:
            await self.interrupt()
        else:
            pass
        assert self.emit is not None
        self.emit(control_chunk(SPEECH_STOPPED, self.end_ms, t_ms=self.end_ms))
        # A forced end flushes PCM the eager-end draft never saw; only a confirmed ATD end,
        # which ATD evaluated over the whole utterance, may reuse that speculative draft.
        if (
            self.request is not None
            and forced
            and len(self.pcm) != self.draft_len
        ):
            await self.cancel_request()
        else:
            pass
        user = Exchange(encode_audio(self.pcm))
        if self.request is None:
            self.request = self.start_request(user)
        else:
            pass
        # Keep the entire committed utterance even when barge-in cancels the HTTP request.
        # Leave its answer blank until the TTS owner confirms delivery.
        self.history.append(user)
        self.turn += 1
        self.active, self.speaking, self.reply = True, False, None
        self.backchannel_turn, self.silent_frames = False, 0
        self.pcm.clear()
        self.emit(control_chunk(TURN_QUEUED, turn=self.turn))
        self.emit(control_chunk(TURN_STARTED, turn=self.turn))
        self.internal("fish.playback", playing=True)
        self.publication = asyncio.create_task(self.publish(self.turn, self.request))

    def start_speech(self, t_ms: float) -> None:
        if not self.speaking:
            assert self.emit is not None
            self.speaking = True
            self.emit(control_chunk(SPEECH_STARTED, t_ms, t_ms=t_ms))
        else:
            pass

    async def handle(self, chunk: TimedChunk) -> None:
        event = control_type(chunk)
        if chunk.format == PCM16:
            pcm = audio_bytes(chunk)
            self.end_ms = chunk.t_start_ms + chunk.duration_ms
            if not self.automatic and pcm:
                self.start_speech(chunk.t_start_ms)
            else:
                pass
            limit = self.config.max_utterance_seconds * 1000 * BYTES_PER_MS
            if self.speaking:
                if len(self.pcm) + len(pcm) > limit:
                    raise ValueError("Fish utterance exceeds max_utterance_seconds")
                else:
                    pass
                self.pcm.extend(pcm)
            else:
                keep = min(limit, self.config.lookback_ms * BYTES_PER_MS)
                self.pcm.extend(pcm[-keep:])
                del self.pcm[: max(0, len(self.pcm) - keep)]
        elif event == SEGMENTATION_MODE:
            enabled = chunk.payload["enabled"]
            if not isinstance(enabled, bool):
                raise ValueError("segmentation.mode requires boolean enabled")
            else:
                pass
            if self.automatic != enabled:
                if enabled and self.speaking:
                    await self.commit(forced=True)
                elif not self.active:
                    await self.discard_work()
                else:
                    pass
                if not self.speaking:
                    self.pcm.clear()
                else:
                    pass
                self.automatic = enabled
            else:
                pass
        elif event == COMMIT:
            # A manual commit (turn_detection: null) opens the buffered utterance as a turn.
            # In automatic mode the open utterance is owned by ATD, so a commit must not promote
            # mere residual lookback left after ATD already ended the turn.
            if self.pcm and not self.speaking and not self.automatic:
                self.start_speech(max(0, self.end_ms - len(self.pcm) / BYTES_PER_MS))
            else:
                pass
            await self.commit(forced=True)
        elif (
            event == TURN_DONE
            and chunk.format == SESSION_CONTROL
            and self.active
            and chunk.turn == self.turn
            and self.reply is not None
        ):
            # The graph delivered this turn, not necessarily every word if synthesis failed.
            if SPEECH_ERROR not in chunk.payload:
                self.history[-1].answer = self.reply
            else:
                pass
            self.internal("fish.playback", playing=False)
            self.active = False
            self.reply = None
            self.request = None
        elif (
            event == "fish.atd"
            and chunk.format == SESSION_CONTROL_INTERNAL
            and self.automatic
        ):
            token = chunk.payload["token"]
            # Trust the playback state ATD sampled for this frame as well as self.active: a
            # turn.done arriving just before the backchannel can clear self.active while ATD
            # still saw playback, which otherwise opens a spurious extra reply.
            playing = self.active or bool(chunk.payload.get("playing"))
            if token == "<|user_backchannel|>" and playing:
                # Do not reintroduce the ignored acknowledgment as the next turn's lookback.
                self.pcm.clear()
            elif token == "<|user_turn_taken|>":
                await self.interrupt()
                self.start_speech(chunk.payload["t_ms"])
                self.backchannel_turn, self.silent_frames = False, 0
            elif token == "<|user_backchannel|>":
                await self.interrupt()
                self.start_speech(chunk.payload["t_ms"])
                self.backchannel_turn, self.silent_frames = True, 0
            elif (
                token == "<|user_turn_end_eager|>"
                and self.speaking
                and self.pcm
                and self.request is None
            ):
                self.request = self.start_request(Exchange(encode_audio(self.pcm)))
                self.draft_len = len(self.pcm)
            elif token == "<|user_turn_resumed|>" and self.speaking:
                await self.discard_work()
            elif token == "<|user_turn_end|>":
                self.end_ms = chunk.payload["t_ms"]
                # ATD confirms an end only after voice, but it can skip user_turn_taken (a turn
                # ended straight from background speech). Open the retained candidate as the turn.
                if not self.speaking and self.pcm:
                    self.start_speech(
                        max(0, self.end_ms - len(self.pcm) / BYTES_PER_MS)
                    )
                else:
                    pass
                self.backchannel_turn, self.silent_frames = False, 0
                await self.commit()
            elif token == BG_SILENT and self.speaking and self.backchannel_turn:
                # ATD never ends a backchannel turn; apply its silence timeout here instead.
                self.silent_frames += 1
                if self.silent_frames >= self.config.backchannel_silence_chunks:
                    self.end_ms = chunk.payload["t_ms"]
                    self.backchannel_turn, self.silent_frames = False, 0
                    await self.commit()
                else:
                    pass
            elif self.speaking and self.backchannel_turn:
                # Any voiced frame restarts the backchannel turn's silence window.
                self.silent_frames = 0
            else:
                pass
        else:
            pass

    async def process(
        self, inputs: AsyncIterator[TimedChunk], emit: ChunkEmitter
    ) -> None:
        self.emit = emit
        pending = asyncio.ensure_future(anext(inputs, None))
        try:
            while True:
                watched = {pending}
                if self.publication is not None:
                    watched.add(self.publication)
                else:
                    pass
                await asyncio.wait(watched, return_when=asyncio.FIRST_COMPLETED)
                if self.publication is not None and self.publication.done():
                    self.publication.result()
                    self.publication = None
                else:
                    pass
                if pending.done():
                    chunk = pending.result()
                    if chunk is None:
                        break
                    else:
                        pass
                    await self.handle(chunk)
                    pending = asyncio.ensure_future(anext(inputs, None))
                else:
                    pass
            if self.speaking:
                # End of input is a forced end: flush the full utterance, not a stale draft.
                await self.commit(forced=True)
            else:
                pass
            if self.publication is not None:
                # A concurrent client interrupt cancels the publication, not the input processor.
                await asyncio.wait({self.publication})
                if self.publication is not None and not self.publication.cancelled():
                    self.publication.result()
                else:
                    pass
            else:
                pass
        finally:
            pending.cancel()
            await asyncio.gather(pending, return_exceptions=True)
            await self.discard_work()

    async def close(self) -> None:
        self.active = False
        await self.discard_work()
        self.emit = None
        self.reply = None
        self.history.clear()
        self.pcm.clear()
        await self.client.aclose()

    def state_bytes(self) -> int:
        return len(self.pcm) + sum(
            len(entry.audio) + len(entry.answer) * 4 for entry in self.history
        )
