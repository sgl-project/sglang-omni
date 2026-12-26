# SPDX-License-Identifier: Apache-2.0
"""Turn ownership and speculative audio prompts for Fish Realtime."""

import asyncio
from collections import deque
from collections.abc import AsyncIterator
from dataclasses import replace

import httpx

from sglang_omni.models.fish_realtime.atd_node import (
    FISH_ATD_BACKGROUND_USER_SILENT,
    FISH_ATD_BACKGROUND_USER_SPEAK,
    FISH_ATD_DECISION,
    FISH_ATD_USER_BACKCHANNEL,
    FISH_ATD_USER_TURN_END,
    FISH_ATD_USER_TURN_END_EAGER,
    FISH_ATD_USER_TURN_RESUMED,
    FISH_ATD_USER_TURN_TAKEN,
    FISH_PLAYBACK,
)
from sglang_omni.models.fish_realtime.config import FishDialogConfig
from sglang_omni.models.fish_realtime.thinker_client import (
    Exchange,
    ThinkerMessage,
    encode_wav_base64,
    request_reply,
)
from sglang_omni.models.streaming_cascade.base import (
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
UTF8_MAX_BYTES_PER_CHARACTER = 4


class FishDialog(StreamComponent):
    """ATD detects turns and TTS confirms delivery of each committed reply."""

    def __init__(self, config: FishDialogConfig) -> None:
        self.config = config
        self.client = httpx.AsyncClient(
            timeout=config.timeout_s, headers=bearer_headers(config.api_key_env)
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

    def start_request(self, exchange: Exchange) -> asyncio.Task[tuple[str, bool]]:
        messages: list[ThinkerMessage] = [
            {"role": "system", "content": self.config.system_prompt}
        ]
        for previous in self.history:
            messages.append(previous.user_message())
            if previous.answer:
                messages.append({"role": "assistant", "content": previous.answer})
            else:
                pass
        messages.append(exchange.user_message())
        return asyncio.create_task(request_reply(self.client, self.config, messages))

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

    async def publish(
        self, turn: int, reply_request: asyncio.Task[tuple[str, bool]]
    ) -> None:
        reply, truncated = await reply_request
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
            reply_request = self.reply_request
            self.reply_request = None
            reply_request.cancel()
            await asyncio.gather(reply_request, return_exceptions=True)
        else:
            pass
        exchange = Exchange(wav_base64=encode_wav_base64(self.utterance_pcm))
        if self.reply_request is None:
            self.reply_request = self.start_request(exchange)
        else:
            pass
        self.history.append(exchange)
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
            # note (wenyao): TTS completion can reach the dialog before an ATD decision made during playback.
            playing = chunk.payload["playing"]
            assert isinstance(playing, bool)
            is_playing = self.is_replying or playing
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
                # note (wenyao): Awaiting publication directly would propagate a client interrupt to the input processor.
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
            len(exchange.wav_base64)
            + len(exchange.answer) * UTF8_MAX_BYTES_PER_CHARACTER
            for exchange in self.history
        )
