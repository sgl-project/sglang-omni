# SPDX-License-Identifier: Apache-2.0
"""Speak the Thinker's replies: drive the Talker from each chunk's decision and stream its speech."""

from __future__ import annotations

import asyncio
import base64
import threading
from collections.abc import Coroutine
from dataclasses import dataclass
from typing import Literal, Protocol, TypedDict

import numpy as np

from sglang_omni.models.llada3_live.config import (
    DECISION_FORMAT,
    DELEGATION_FUNCTION,
    NATIVE_UNIT_MILLISECONDS,
    OUTPUT_SAMPLE_RATE_HZ,
    component_directory,
)
from sglang_omni.models.llada3_live.duplex_live.mtp_speech import MTPSpeech, Speech
from sglang_omni.proto import OmniRequest, StagePayload
from sglang_omni.proto.session import SessionIdentity, TimedChunk
from sglang_omni.proto.streams import (
    AUDIO,
    CONTROL,
    INTERRUPT,
    PCM16,
    SESSION_CONTROL,
    SPEECH_ERROR,
    TEXT,
    TEXT_DELTA,
    TURN_DONE,
    TURN_INTERRUPTED,
    TURN_STARTED,
    control_type,
)
from sglang_omni.proto.tools import ToolCall, tool_call_chunk
from sglang_omni.scheduling.session import (
    ChunkEmitter,
    SessionContext,
    SessionHooks,
    SessionScheduler,
)
from sglang_omni.utils.device import resolve_concrete_device

SPEAKING_STATES = ("response", "backchannel")
PCM16_SCALE = 32768
TRUNCATED_REPLY_ERROR = "the reply ended inside a UTF-8 character"


class OutputFailure(Protocol):
    def __call__(self, error: BaseException) -> None: ...


class Delegation(TypedDict):
    id: str
    content: str


class ChunkDecision(TypedDict):
    """What the Thinker decided for one 400 ms chunk, as far as speech reads it."""

    state: str
    text_token_ids: list[int]
    spoken_text: str
    attributes: list[str]
    turn_eos: bool
    delegation_started: bool
    delegations: list[Delegation]


@dataclass(kw_only=True)
class Reply:
    """One reply of the Thinker: its text, its calls and the speech streams that voice it."""

    turn: int
    open_stream_count: int = 0
    sample_count: int = 0
    first_frame_at: float | None = None
    is_closed: bool = False
    is_done_sent: bool = False
    speech_error: str | None = None


def control_chunk(kind: str, turn: int, **fields: object) -> TimedChunk:
    return TimedChunk(
        CONTROL, 0, 0, 0, {"type": kind, **fields}, format=SESSION_CONTROL, turn=turn
    )


class SpeechSession:
    """One call's speech, by the rules of the release's server (Harness.speak): a reply's first tokens open a stream, the end of its turn or a delegation closes the stream's input, and the model's listen or the client's stop drops what has not been played."""

    def __init__(self, service: MTPSpeech, speech_lead_ms: float) -> None:
        self.service = service
        self.speech_lead_ms = speech_lead_ms
        # The scheduler attaches both as it opens the session, before any chunk.
        self.emit: ChunkEmitter
        self.fail: OutputFailure
        # Every interruption starts a new epoch; commands and audio of an earlier one are dropped.
        self.epoch = 0
        self.is_muted = False
        self.is_input_open = False
        self.last_speech_epoch: int | None = None
        self.delegation_seq: int | None = None
        self.last_voiced_seq = -1
        self.last_state = "silence"
        self.attributes: list[str] = []
        self.spoken_text = ""
        self.reply: Reply | None = None
        # The replies the client may still be hearing: started, not interrupted, their turn.done not yet delivered.
        self.replies: dict[int, Reply] = {}
        self.turn_count = 0
        self.commands: asyncio.Queue[
            tuple[int, Literal["start", "tokens", "finish"], object]
        ] = asyncio.Queue()
        self.writer: asyncio.Task[None]
        self.readers: dict[str, asyncio.Task[None]] = {}
        self.cancellations: set[asyncio.Task[None]] = set()
        self.is_closing = False

    def start(self) -> None:
        self.writer = asyncio.create_task(self.write())
        self.writer.add_done_callback(self.finished)

    def finished(self, task: asyncio.Task[None]) -> None:
        if task.cancelled() or task.exception() is None or self.is_closing:
            pass
        else:
            self.fail(task.exception())

    async def step(self, decision: ChunkDecision, seq: int, is_voiced: bool) -> None:
        if is_voiced:
            self.last_voiced_seq = seq
        else:
            pass
        self.speak(decision, seq)
        if decision["delegations"]:
            reply = self.reply or self.start_reply()
            self.emit(
                tool_call_chunk(
                    [
                        ToolCall(
                            id=delegation["id"],
                            name=DELEGATION_FUNCTION,
                            arguments={"goal": delegation["content"]},
                        )
                        for delegation in decision["delegations"]
                    ],
                    reply.turn,
                )
            )
        else:
            pass
        if decision["turn_eos"]:
            self.close_reply()
        else:
            pass

    def speak(self, decision: ChunkDecision, seq: int) -> None:
        state = decision["state"]
        is_speaking = state in SPEAKING_STATES
        ends_turn = decision["turn_eos"] or decision["delegation_started"]
        if self.is_muted:
            # Note (Junnan Li): The Thinker goes on writing the turn the client stopped; none of it is spoken.
            self.is_muted = is_speaking and not ends_turn
            if is_speaking:
                return
            else:
                pass
        else:
            pass
        if decision["attributes"] and not self.is_input_open:
            self.attributes.extend(decision["attributes"])
        else:
            pass
        if state == "listen":
            if (
                self.delegation_seq is not None
                and self.last_voiced_seq <= self.delegation_seq
            ):
                # Note (Junnan Li): The user has not spoken since the delegation, so its acknowledgement plays to the end.
                self.finish_speech()
                self.close_reply()
            elif self.last_state != "listen" or self.delegation_seq is not None:
                self.interrupt()
            else:
                pass
            self.last_state = state
            return
        else:
            self.last_state = state
        if not is_speaking:
            if ends_turn:
                self.finish_speech()
            else:
                pass
            return
        else:
            pass
        tokens = decision["text_token_ids"]
        if tokens:
            if (
                not self.is_input_open
                and self.last_speech_epoch == self.epoch
                and self.delegation_seq is None
            ):
                # Note (Junnan Li): A new reply replaces the one before it, even if only its audio is left to play; a reply that follows a delegation queues behind the acknowledgement instead.
                attributes = self.attributes
                self.interrupt()
                self.attributes = attributes
            else:
                pass
            reply = self.reply or self.start_reply()
            self.spoken_text += decision["spoken_text"]
            if decision["spoken_text"]:
                self.emit(
                    TimedChunk(
                        TEXT,
                        0,
                        0,
                        0,
                        {"text": decision["spoken_text"]},
                        format=TEXT_DELTA,
                        turn=reply.turn,
                    )
                )
            else:
                pass
            if not self.is_input_open:
                language = (
                    "chinese"
                    if any("\u3400" <= char <= "\u9fff" for char in self.spoken_text)
                    else "english"
                )
                reply.open_stream_count += 1
                self.commands.put_nowait(
                    (self.epoch, "start", (reply, language, list(self.attributes)))
                )
                self.is_input_open = True
                self.last_speech_epoch = self.epoch
            else:
                pass
            self.commands.put_nowait((self.epoch, "tokens", list(tokens)))
        else:
            pass
        if decision["delegation_started"]:
            self.delegation_seq = seq
        else:
            pass
        if ends_turn:
            self.finish_speech()
        else:
            pass

    def start_reply(self) -> Reply:
        self.turn_count += 1
        self.reply = Reply(turn=self.turn_count)
        self.replies[self.reply.turn] = self.reply
        self.emit(control_chunk(TURN_STARTED, self.reply.turn))
        return self.reply

    def close_reply(self) -> None:
        reply = self.reply
        if reply is not None:
            reply.is_closed = True
            self.reply = None
            self.finish_reply(reply)
        else:
            pass

    def finish_reply(self, reply: Reply) -> None:
        """Send the reply's turn.done once the Thinker ended its turn and all its speech is synthesized."""
        if reply.is_closed and reply.open_stream_count == 0 and not reply.is_done_sent:
            reply.is_done_sent = True
            if reply.speech_error is not None:
                done = control_chunk(
                    TURN_DONE, reply.turn, **{SPEECH_ERROR: reply.speech_error}
                )
            else:
                done = control_chunk(TURN_DONE, reply.turn)
            self.emit(done)
        else:
            pass

    def finish_speech(self) -> None:
        if self.is_input_open:
            self.commands.put_nowait((self.epoch, "finish", None))
            self.is_input_open = False
        else:
            pass
        self.spoken_text = ""
        self.attributes = []

    def interrupt(self) -> None:
        """Stop every reply the client may still be hearing; the Thinker's state stays as it is."""
        self.epoch += 1
        self.delegation_seq = None
        self.is_input_open = False
        while not self.commands.empty():
            self.commands.get_nowait()
        self.spoken_text = ""
        self.attributes = []
        self.reply = None
        for turn in self.replies:
            self.emit(control_chunk(TURN_INTERRUPTED, turn))
        self.replies.clear()
        for speech_id in self.readers:
            cancellation = asyncio.create_task(self.service.cancel(speech_id))
            self.cancellations.add(cancellation)
            cancellation.add_done_callback(self.cancellations.discard)

    async def stop(self) -> None:
        """The client stopped the reply: what the Thinker still writes of that turn stays silent."""
        if self.is_input_open:
            self.is_muted = True
        else:
            # note (Junnan Li): A second stop finds the input already closed; the turn the first one muted stays muted until the Thinker ends it.
            pass
        self.interrupt()

    async def delivered(self, turn: int) -> None:
        self.replies.pop(turn, None)

    async def write(self) -> None:
        """Feed the Talker in order, one stream at a time, off the path of the chunk loop."""
        stream: tuple[Speech, Reply] | None = None
        while True:
            epoch, kind, value = await self.commands.get()
            if epoch != self.epoch:
                continue
            elif kind == "start":
                # Note (Junnan Li): A stream takes its slot only after the one before it has finished generating; that audio is already ahead of it on the reply's timeline.
                await asyncio.gather(*self.readers.values(), return_exceptions=True)
                stream = None
                if epoch == self.epoch:
                    reply, language, attributes = value
                    speech = await self.service.create(language, attributes)
                    if epoch == self.epoch:
                        stream = (speech, reply)
                        self.readers[speech.id] = asyncio.create_task(
                            self.read(speech, reply, epoch)
                        )
                        self.readers[speech.id].add_done_callback(self.finished)
                    else:
                        await self.service.cancel(speech.id)
                else:
                    pass
            elif stream is None:
                pass
            elif kind == "tokens":
                await stream[0].mapped.push(value)
            else:
                speech, reply = stream
                speech.input_done = True
                try:
                    await speech.mapped.finish()
                except UnicodeDecodeError:
                    # Note (Junnan Li): The router keeps a stream that ends inside a character open, and its synthesis thread would wait for the missing bytes for good.
                    reply.speech_error = TRUNCATED_REPLY_ERROR
                    await self.service.cancel(speech.id)

    async def read(self, speech: Speech, reply: Reply, epoch: int) -> None:
        loop = asyncio.get_running_loop()
        while (event := await speech.events.get())["type"] == "audio":
            start_ms = reply.sample_count * 1000 / OUTPUT_SAMPLE_RATE_HZ
            if epoch != self.epoch:
                pass
            elif reply.first_frame_at is None:
                reply.first_frame_at = loop.time()
            else:
                # note (Junnan Li): The Talker synthesizes faster than a client plays. A frame leaves once the reply has played to within the lead of it, so the unplayed audio of a long reply waits in the Talker's own bounded queue and not in the session's output budget.
                await asyncio.sleep(
                    reply.first_frame_at
                    + (start_ms - self.speech_lead_ms) / 1000
                    - loop.time()
                )
            if epoch == self.epoch:
                samples = np.frombuffer(
                    base64.b64decode(event["pcm_f32_base64"]), dtype="<f4"
                )
                self.emit(
                    TimedChunk(
                        AUDIO,
                        start_ms,
                        len(samples) * 1000 / OUTPUT_SAMPLE_RATE_HZ,
                        0,
                        np.clip(samples * PCM16_SCALE, -PCM16_SCALE, PCM16_SCALE - 1)
                        .astype("<i2")
                        .tobytes(),
                        format=PCM16,
                        turn=reply.turn,
                    )
                )
                reply.sample_count += len(samples)
            else:
                pass
        self.readers.pop(speech.id)
        if epoch == self.epoch:
            if event["type"] == "error":
                reply.speech_error = event["reason"]
            else:
                pass
            reply.open_stream_count -= 1
            self.finish_reply(reply)
        else:
            pass

    async def close(self) -> None:
        self.is_closing = True
        self.epoch += 1
        self.writer.cancel()
        await asyncio.gather(
            *(self.service.cancel(speech_id) for speech_id in list(self.readers))
        )
        await asyncio.gather(
            self.writer,
            *self.readers.values(),
            *self.cancellations,
            return_exceptions=True,
        )


class SpeechHooks(SessionHooks):
    """The Talker's sessions on one I/O loop: the Talker's service is asyncio over its own synthesis threads."""

    def __init__(self, service: MTPSpeech, speech_lead_ms: float) -> None:
        self.service = service
        self.speech_lead_ms = speech_lead_ms
        self.sessions: dict[SessionIdentity, SpeechSession] = {}
        self.loop = asyncio.new_event_loop()
        threading.Thread(
            target=self.loop.run_forever, name="talker-io", daemon=True
        ).start()

    def call(self, coroutine: Coroutine[None, None, None]) -> None:
        asyncio.run_coroutine_threadsafe(coroutine, self.loop).result()

    def open(self, session_identity: SessionIdentity, request: OmniRequest) -> None:
        self.sessions[session_identity] = SpeechSession(
            self.service, self.speech_lead_ms
        )

    def attach_output_stream(
        self, session_identity: SessionIdentity, emit: ChunkEmitter
    ) -> None:
        session = self.sessions[session_identity]
        session.emit = emit
        self.loop.call_soon_threadsafe(session.start)

    def attach_output_error_handler(
        self, session_identity: SessionIdentity, fail: OutputFailure
    ) -> None:
        self.sessions[session_identity].fail = fail

    def append(
        self, chunk: TimedChunk, payload: StagePayload, context: SessionContext
    ) -> StagePayload:
        if chunk.eos and not chunk.payload:
            # note (Junnan Li): Only the empty chunk that ends the caller's audio skips the Thinker; a last chunk that carries audio has a decision like any other.
            pass
        else:
            decision: ChunkDecision = payload.data
            # Note (Junnan Li): Sent on the append, so a client has every chunk's decision before that chunk is acknowledged.
            context.emit(
                TimedChunk(
                    TEXT,
                    chunk.t_start_ms,
                    chunk.duration_ms,
                    chunk.seq,
                    {
                        "state": decision["state"],
                        "text": decision["spoken_text"],
                        "attributes": decision["attributes"],
                        "turn_eos": decision["turn_eos"],
                        "delegation_started": decision["delegation_started"],
                        "delegations": [
                            delegation["content"]
                            for delegation in decision["delegations"]
                        ],
                    },
                    format=DECISION_FORMAT,
                )
            )
            self.call(
                self.sessions[context.session_identity].step(
                    decision, chunk.seq, any(chunk.payload)
                )
            )
        payload.data = {"accepted": True}
        return payload

    def control(self, session_identity: SessionIdentity, event: TimedChunk) -> None:
        session = self.sessions[session_identity]
        kind = control_type(event)
        if kind == INTERRUPT:
            self.call(session.stop())
        elif kind == TURN_DONE:
            # The coordinator returns a turn.done once the reply has reached the client.
            self.call(session.delivered(event.turn))
        else:
            pass

    def close(self, session_identity: SessionIdentity) -> None:
        session = self.sessions.pop(session_identity, None)
        if session is not None:
            self.call(session.close())
        else:
            pass


def create_talker_executor(
    model_path: str,
    *,
    max_sessions: int,
    max_output_lead_ms: float,
    device: str | None = None,
    gpu_id: int | None = None,
) -> SessionScheduler:
    # A session synthesizes one stream at a time, so a slot per session is enough.
    service = MTPSpeech(
        component_directory(model_path, "talker"),
        component_directory(model_path, "router"),
        device=str(resolve_concrete_device(device, gpu_id)),
        slots=max_sessions,
    )
    # note (Junnan Li): One chunk more than the coordinator lets out ahead of playback, so the pacer always has the next frames in hand.
    hooks = SpeechHooks(service, max_output_lead_ms + NATIVE_UNIT_MILLISECONDS)
    hooks.call(service.start())
    return SessionScheduler(hooks, max_open_sessions=max_sessions)
