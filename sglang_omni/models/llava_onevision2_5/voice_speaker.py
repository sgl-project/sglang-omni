# SPDX-License-Identifier: Apache-2.0
"""Speaks the responses of a LLaVA-OneVision-2.5 voice session, and lets the session go on when the speech service fails."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from dataclasses import replace

import httpx
import numpy as np

from sglang_omni.models.llava_onevision2_5.voice_config import VoiceSpeakerConfig
from sglang_omni.models.streaming_cascade.base import control_chunk
from sglang_omni.models.streaming_cascade.synthesizers import OpenAISpeechSynthesizer
from sglang_omni.proto.session import TimedChunk
from sglang_omni.proto.streams import (
    PCM16_BYTES_PER_SAMPLE,
    REPLY_SYNTHESIZED,
    SPEECH_ERROR,
    TURN_DONE,
    control_type,
)
from sglang_omni.scheduling.session import ChunkEmitter

logger = logging.getLogger(__name__)


class SpeechServiceError(Exception):
    """The speech service answered with something other than the audio it was asked for."""


class SentenceAudio(httpx.AsyncByteStream):
    """The body of an answer of the speech service, which has to be whole samples and at least one."""

    def __init__(self, body: httpx.AsyncByteStream) -> None:
        self.body = body

    async def __aiter__(self) -> AsyncIterator[bytes]:
        byte_count = 0
        async for data in self.body:
            byte_count += len(data)
            yield data
        if byte_count == 0:
            raise SpeechServiceError("the speech service sent no audio")
        elif byte_count % PCM16_BYTES_PER_SAMPLE:
            raise SpeechServiceError(
                f"the audio of the speech service ends inside a sample, after {byte_count} bytes"
            )
        else:
            pass

    async def aclose(self) -> None:
        await self.body.aclose()


async def check_body(response: httpx.Response) -> None:
    response.stream = SentenceAudio(response.stream)


class VoiceSpeaker(OpenAISpeechSynthesizer):
    """A speech that fails ends its turn with the error, but only when the text of the turn has ended: the client gets the text from another node, and text after the end of a turn would open it again. The report of the failure makes that node end the text at once."""

    def __init__(self, config: VoiceSpeakerConfig) -> None:
        super().__init__(config)
        self.client.event_hooks = {"response": [check_body]}
        self.errors_by_turn: dict[int, str] = {}

    async def process(
        self, inputs: AsyncIterator[TimedChunk], emit: ChunkEmitter
    ) -> None:
        def emit_with_error(chunk: TimedChunk) -> None:
            if control_type(chunk) == TURN_DONE and chunk.turn in self.errors_by_turn:
                error = self.errors_by_turn.pop(chunk.turn)
                emit(replace(chunk, payload={**chunk.payload, SPEECH_ERROR: error}))
            else:
                emit(chunk)

        await super().process(inputs, emit_with_error)

    async def speak(
        self, sentence: str, language: str | None, style: str | None
    ) -> AsyncIterator[np.ndarray]:
        try:
            async for samples in super().speak(sentence, language, style):
                yield samples
        except ValueError as error:
            # note (Yanchuan): the base class raises this for a sample rate that is missing, no number or not the one it asked for.
            raise SpeechServiceError(str(error)) from error

    async def speak_reply(
        self, deltas: AsyncIterator[TimedChunk], turn: int, emit: ChunkEmitter
    ) -> None:
        try:
            await super().speak_reply(deltas, turn, emit)
        except (httpx.HTTPError, SpeechServiceError) as error:
            logger.error(f"The speech of turn {turn} failed: {error!r}")
            # note (Yanchuan): a failed turn that is interrupted before its text has ended never gets its turn.done.
            self.errors_by_turn = {turn: repr(error)}
            emit(
                control_chunk(
                    REPLY_SYNTHESIZED, turn=turn, **{SPEECH_ERROR: repr(error)}
                )
            )
            async for _ in deltas:
                pass
