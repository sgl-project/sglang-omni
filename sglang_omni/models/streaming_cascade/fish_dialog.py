# SPDX-License-Identifier: Apache-2.0
"""Turn ownership and speculative audio prompts for Fish Realtime."""

import asyncio
import base64
from collections import deque
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass, replace
from typing import Literal, TypedDict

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
    FISH_ATD_BACKGROUND_USER_SILENT,
    FISH_ATD_BACKGROUND_USER_SPEAK,
    FISH_ATD_DECISION,
    FISH_ATD_USER_BACKCHANNEL,
    FISH_ATD_USER_TURN_END,
    FISH_ATD_USER_TURN_END_EAGER,
    FISH_ATD_USER_TURN_RESUMED,
    FISH_ATD_USER_TURN_TAKEN,
    FISH_PLAYBACK,
    INTERRUPT,
    PCM16,
    PCM16_BYTES_PER_SAMPLE,
    REPLY_TRUNCATED,
    SEGMENTATION_MODE,
    SESSION_CONTROL,
    SESSION_CONTROL_INTERNAL,
    SESSION_INPUT_SAMPLE_RATE_HZ,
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

BYTES_PER_MS = PCM16_BYTES_PER_SAMPLE * SESSION_INPUT_SAMPLE_RATE_HZ // 1000
MAX_REPLY_CHARACTERS = 65536
UTF8_MAX_BYTES_PER_CHARACTER = 4


class InputAudio(TypedDict):
    format: Literal["wav"]
    data: str


class InputAudioPart(TypedDict):
    type: Literal["input_audio"]
    input_audio: InputAudio


class ThinkerMessage(TypedDict):
    role: Literal["system", "user", "assistant"]
    content: str | list[InputAudioPart]


@dataclass(kw_only=True)
class Exchange:
    wav_base64: str
    answer: str = ""

    def user_message(self) -> ThinkerMessage:
        return {
            "role": "user",
            "content": [
                {
                    "type": "input_audio",
                    "input_audio": {"format": "wav", "data": self.wav_base64},
                }
            ],
        }


def encode_wav_base64(utterance_pcm: bytearray) -> str:
    return base64.b64encode(
        pcm16_wav(bytes(utterance_pcm), SESSION_INPUT_SAMPLE_RATE_HZ)
    ).decode("ascii")


def spoken_reply(choice: Mapping[str, object]) -> str:
    """Return final assistant text without reasoning or tool markup."""
    message = choice["message"]
    if (
        not isinstance(message, Mapping)
        or message.get("role", "assistant") != "assistant"
    ):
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
    if not isinstance(text, str) or len(text) > MAX_REPLY_CHARACTERS:
        raise ValueError("invalid Fish reply")
    else:
        pass
    # Note (wenyao): The Thinker may prefill <think> or return already parsed text.
    final = text.rpartition("</think>")[2]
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
    max_tokens: int = Field(default=2048, ge=1, le=2048)
    max_utterance_seconds: int = Field(default=60, ge=1, le=120)
    max_history_turns: int = Field(default=4, ge=1, le=16)
    lookback_ms: int = Field(default=960, ge=320, le=3200)
    # Note (wenyao): ATD never starts its silence timeout after an idle backchannel.
    backchannel_silence_chunks: int = Field(default=6, ge=1, le=64)


class FishDialog(StreamComponent):
    """ATD detects turns and TTS confirms delivery of each committed reply."""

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
        self.utterance_pcm = bytearray()
        self.is_automatic = True
        self.is_speaking = False
        self.background_speech_end_ms = 0.0
        self.speech_end_ms = 0.0
        self.turn = 0
        self.is_replying = False
        self.is_backchannel_turn = False
        self.silent_chunks = 0
        self.draft_pcm_bytes = 0
        self.reply: str | None = None
        self.reply_request: asyncio.Task[tuple[str, bool]] | None = None
        self.reply_publication: asyncio.Task[None] | None = None
        self.emit: ChunkEmitter | None = None

    def internal(self, event: str, **fields: bool) -> None:
        assert self.emit is not None
        chunk = control_chunk(event, turn=self.turn, **fields)
        self.emit(replace(chunk, format=SESSION_CONTROL_INTERNAL))

    def start_request(self, user: Exchange) -> asyncio.Task[tuple[str, bool]]:
        messages: list[ThinkerMessage] = [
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

    async def complete(self, messages: list[ThinkerMessage]) -> tuple[str, bool]:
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
        return spoken_reply(choice), choice.get("finish_reason") == "length"

    async def cancel_request(self) -> None:
        task = self.reply_request
        self.reply_request = None
        if task is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        else:
            pass

    async def discard_work(self) -> None:
        tasks = [
            task
            for task in (self.reply_publication, self.reply_request)
            if task is not None
        ]
        self.reply_publication = self.reply_request = None
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        else:
            pass

    async def interrupt(self) -> None:
        if self.is_replying:
            assert self.emit is not None
            self.is_replying = False
            self.reply = None
            self.internal(FISH_PLAYBACK, playing=False)
            self.emit(control_chunk(INTERRUPT, turn=self.turn))
            self.emit(control_chunk(TURN_INTERRUPTED, turn=self.turn))
        else:
            pass
        await self.discard_work()

    async def control(self, event: TimedChunk) -> None:
        if control_type(event) == INTERRUPT and (
            event.turn is None or (self.is_replying and event.turn == self.turn)
        ):
            await self.interrupt()
        else:
            pass

    async def publish(self, turn: int, request: asyncio.Task[tuple[str, bool]]) -> None:
        reply, truncated = await request
        if self.is_replying and turn == self.turn:
            assert self.emit is not None
            self.reply = reply
            if reply:
                self.emit(text_chunk(reply, turn))
            else:
                pass
            self.internal(TURN_DONE, **({REPLY_TRUNCATED: True} if truncated else {}))
        else:
            pass

    async def commit(self, *, forced: bool = False) -> None:
        if not self.utterance_pcm or not self.is_speaking:
            return
        else:
            pass
        if self.is_replying:
            await self.interrupt()
        else:
            pass
        assert self.emit is not None
        self.emit(
            control_chunk(SPEECH_STOPPED, self.speech_end_ms, t_ms=self.speech_end_ms)
        )
        if (
            self.reply_request is not None
            and forced
            and len(self.utterance_pcm) != self.draft_pcm_bytes
        ):
            await self.cancel_request()
        else:
            pass
        user = Exchange(wav_base64=encode_wav_base64(self.utterance_pcm))
        if self.reply_request is None:
            self.reply_request = self.start_request(user)
        else:
            pass
        self.history.append(user)
        self.turn += 1
        self.is_replying, self.is_speaking, self.reply = True, False, None
        self.is_backchannel_turn, self.silent_chunks = False, 0
        self.utterance_pcm.clear()
        self.emit(control_chunk(TURN_QUEUED, turn=self.turn))
        self.emit(control_chunk(TURN_STARTED, turn=self.turn))
        self.internal(FISH_PLAYBACK, playing=True)
        self.reply_publication = asyncio.create_task(
            self.publish(self.turn, self.reply_request)
        )

    def start_speech(self, t_ms: float) -> None:
        if not self.is_speaking:
            assert self.emit is not None
            self.is_speaking = True
            self.emit(control_chunk(SPEECH_STARTED, t_ms, t_ms=t_ms))
        else:
            pass

    async def handle(self, chunk: TimedChunk) -> None:
        event_type = control_type(chunk)
        if chunk.format == PCM16:
            chunk_pcm = audio_bytes(chunk)
            self.speech_end_ms = chunk.t_start_ms + chunk.duration_ms
            if not self.is_automatic and chunk_pcm:
                self.start_speech(chunk.t_start_ms)
            else:
                pass
            utterance_limit_bytes = (
                self.config.max_utterance_seconds * 1000 * BYTES_PER_MS
            )
            if self.is_speaking:
                remaining_bytes = utterance_limit_bytes - len(self.utterance_pcm)
                self.utterance_pcm.extend(chunk_pcm[:remaining_bytes])
                if len(self.utterance_pcm) == utterance_limit_bytes:
                    self.speech_end_ms = (
                        chunk.t_start_ms + remaining_bytes / BYTES_PER_MS
                    )
                    await self.commit(forced=True)
                    self.utterance_pcm.extend(chunk_pcm[remaining_bytes:])
                    self.speech_end_ms = chunk.t_start_ms + chunk.duration_ms
                else:
                    pass
            else:
                lookback_bytes = min(
                    utterance_limit_bytes, self.config.lookback_ms * BYTES_PER_MS
                )
                self.utterance_pcm.extend(chunk_pcm[-lookback_bytes:])
                del self.utterance_pcm[
                    : max(0, len(self.utterance_pcm) - lookback_bytes)
                ]
        elif event_type == SEGMENTATION_MODE:
            enabled = chunk.payload["enabled"]
            if not isinstance(enabled, bool):
                raise ValueError("segmentation.mode requires boolean enabled")
            else:
                pass
            if self.is_automatic != enabled:
                if enabled and self.is_speaking:
                    await self.commit(forced=True)
                elif not self.is_replying:
                    await self.discard_work()
                else:
                    pass
                if not self.is_speaking:
                    self.utterance_pcm.clear()
                else:
                    pass
                self.is_automatic = enabled
            else:
                pass
        elif event_type == COMMIT:
            if self.utterance_pcm and not self.is_speaking and not self.is_automatic:
                self.start_speech(
                    max(0, self.speech_end_ms - len(self.utterance_pcm) / BYTES_PER_MS)
                )
            else:
                pass
            await self.commit(forced=True)
        elif (
            event_type == TURN_DONE
            and chunk.format == SESSION_CONTROL
            and self.is_replying
            and chunk.turn == self.turn
            and self.reply is not None
        ):
            if SPEECH_ERROR not in chunk.payload:
                self.history[-1].answer = self.reply
            else:
                pass
            self.internal(FISH_PLAYBACK, playing=False)
            self.is_replying = False
            self.reply = None
            self.reply_request = None
        elif (
            event_type == FISH_ATD_DECISION
            and chunk.format == SESSION_CONTROL_INTERNAL
            and self.is_automatic
        ):
            token = chunk.payload["token"]
            # Note (wenyao): TTS completion can reach the dialog before an ATD decision made during playback.
            is_playing = self.is_replying or bool(chunk.payload.get("playing"))
            if token == FISH_ATD_USER_BACKCHANNEL and is_playing:
                self.utterance_pcm.clear()
            elif token == FISH_ATD_BACKGROUND_USER_SPEAK and not (
                is_playing or self.is_speaking
            ):
                self.background_speech_end_ms = chunk.payload["t_ms"]
            elif token == FISH_ATD_USER_TURN_TAKEN:
                await self.interrupt()
                self.start_speech(chunk.payload["t_ms"])
                self.is_backchannel_turn, self.silent_chunks = False, 0
            elif token == FISH_ATD_USER_BACKCHANNEL:
                await self.interrupt()
                self.start_speech(chunk.payload["t_ms"])
                self.is_backchannel_turn, self.silent_chunks = True, 0
            elif (
                token == FISH_ATD_USER_TURN_END_EAGER
                and self.is_speaking
                and self.utterance_pcm
                and self.reply_request is None
            ):
                self.reply_request = self.start_request(
                    Exchange(wav_base64=encode_wav_base64(self.utterance_pcm))
                )
                self.draft_pcm_bytes = len(self.utterance_pcm)
            elif token == FISH_ATD_USER_TURN_RESUMED and self.is_speaking:
                await self.discard_work()
            elif token == FISH_ATD_USER_TURN_END:
                self.speech_end_ms = chunk.payload["t_ms"]
                start_ms = max(
                    0, self.speech_end_ms - len(self.utterance_pcm) / BYTES_PER_MS
                )
                if not self.is_speaking and self.background_speech_end_ms > start_ms:
                    self.start_speech(start_ms)
                else:
                    pass
                self.is_backchannel_turn, self.silent_chunks = False, 0
                await self.commit()
            elif (
                token == FISH_ATD_BACKGROUND_USER_SILENT
                and self.is_speaking
                and self.is_backchannel_turn
            ):
                self.silent_chunks += 1
                if self.silent_chunks >= self.config.backchannel_silence_chunks:
                    self.speech_end_ms = chunk.payload["t_ms"]
                    self.is_backchannel_turn, self.silent_chunks = False, 0
                    await self.commit()
                else:
                    pass
            elif self.is_speaking and self.is_backchannel_turn:
                self.silent_chunks = 0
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
                if self.reply_publication is not None:
                    watched.add(self.reply_publication)
                else:
                    pass
                await asyncio.wait(watched, return_when=asyncio.FIRST_COMPLETED)
                if self.reply_publication is not None and self.reply_publication.done():
                    self.reply_publication.result()
                    self.reply_publication = None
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
            if self.is_speaking:
                await self.commit(forced=True)
            else:
                pass
            if self.reply_publication is not None:
                # Note (wenyao): Awaiting publication directly would propagate a client interrupt to the input processor.
                await asyncio.wait({self.reply_publication})
                if (
                    self.reply_publication is not None
                    and not self.reply_publication.cancelled()
                ):
                    self.reply_publication.result()
                else:
                    pass
            else:
                pass
        finally:
            pending.cancel()
            await asyncio.gather(pending, return_exceptions=True)
            await self.discard_work()

    async def close(self) -> None:
        self.is_replying = False
        await self.discard_work()
        self.emit = None
        self.reply = None
        self.history.clear()
        self.utterance_pcm.clear()
        await self.client.aclose()

    def state_bytes(self) -> int:
        return len(self.utterance_pcm) + sum(
            len(entry.wav_base64) + len(entry.answer) * UTF8_MAX_BYTES_PER_CHARACTER
            for entry in self.history
        )
