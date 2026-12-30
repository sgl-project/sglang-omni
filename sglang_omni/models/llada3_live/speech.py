# SPDX-License-Identifier: Apache-2.0
"""Session-scoped MTP synthesis. Only the speech worker waits for text or playback."""

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from queue import Empty, Queue
from threading import Event, RLock
from time import monotonic
from typing import Protocol

import numpy as np

from sglang_omni.models.llada3_live.config import (
    BLOCK_MS,
    DECISION_FORMAT,
    OUTPUT_RATE_HZ,
    TOOL_NAME,
)
from sglang_omni.models.llada3_live.protocol import Decision
from sglang_omni.models.llada3_live.talker.instruct import select_instruct
from sglang_omni.models.llada3_live.talker.speech_text import SpeechTextNormalizer
from sglang_omni.proto.request import OmniRequest, StagePayload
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
from sglang_omni.scheduling.session import ChunkEmitter, SessionContext, SessionHooks


class Synthesizer(Protocol):
    def __call__(
        self, text: Iterator[str], /, *, language: str, instruct: str
    ) -> Iterator[np.ndarray]: ...


class SpeechFailure(Protocol):
    def __call__(self, error: BaseException, /) -> None: ...


def signal(kind: str, turn: int) -> TimedChunk:
    return TimedChunk(
        CONTROL, 0, 0, 0, {"type": kind}, format=SESSION_CONTROL, turn=turn
    )


@dataclass
class Reply:
    turn: int
    fragments: Queue[str | None] = field(default_factory=lambda: Queue(maxsize=256))
    stopped: Event = field(default_factory=Event)
    started: bool = False
    delegated: bool = False
    closed: bool = False
    drained: bool = False
    speech_error: str | None = None

    def stream(self, language: str = "chinese") -> Iterator[str]:
        normalizer = SpeechTextNormalizer(chinese=language == "chinese")
        timeout = None
        while not self.stopped.is_set():
            try:
                fragment = self.fragments.get(timeout=timeout)
            except Empty:
                # note (SolarisAdams): A pause longer than one input block commits the pending BPE suffix.
                timeout = None
                yield ""
                continue
            if self.stopped.is_set():
                return
            elif fragment is None:
                yield from filter(bool, (normalizer.finish(),))
                return
            elif text := normalizer.feed(fragment):
                timeout = 0.5
                yield text
            else:
                pass


class SpeechSession:
    def __init__(self, synthesize: Synthesizer, lead_ms: float = 400) -> None:
        self.synthesize = synthesize
        self.lead_ms = lead_ms + BLOCK_MS
        self.lock = RLock()
        self.worker = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="llada-live-speech"
        )
        self.emit: ChunkEmitter
        self.fail: SpeechFailure
        self.replies: dict[int, Reply] = {}
        self.current: Reply | None = None
        self.count = 0
        self.muted = False
        self.attributes: list[str] = []
        self.last_voice = -1
        self.delegation: int | None = None

    def speak(self, reply: Reply, language: str, instruct: str) -> None:
        try:
            if reply.stopped.is_set():
                return
            else:
                offset = 0
            for seq, frame in enumerate(
                self.synthesize(
                    reply.stream(language), language=language, instruct=instruct
                )
            ):
                # note (SolarisAdams): Bound production without blocking append. DeliveryPacer handles actual playback.
                if not seq:
                    start = monotonic()
                elif reply.stopped.wait(
                    start + (offset - self.lead_ms) / 1000 - monotonic()
                ):
                    return
                else:
                    pass
                if not np.isfinite(frame).all():
                    raise ValueError("Non-finite speech frame")
                else:
                    duration = len(frame) * 1000 / OUTPUT_RATE_HZ
                    pcm = np.clip(frame * 32768, -32768, 32767).astype("<i2").tobytes()
                with self.lock:
                    if reply.stopped.is_set():
                        return
                    else:
                        self.emit(
                            TimedChunk(
                                AUDIO,
                                offset,
                                duration,
                                seq,
                                pcm,
                                format=PCM16,
                                turn=reply.turn,
                            )
                        )
                offset += duration
            if not offset:
                raise ValueError("No audio generated")
            else:
                pass
        except ValueError as error:
            reply.speech_error = str(error)
        except Exception as error:
            if not reply.stopped.is_set():
                self.fail(error)
            else:
                pass
            return
        with self.lock:
            reply.drained = True
            self.finish(reply)

    def finish(self, reply: Reply) -> None:
        if (
            reply.closed
            and (not reply.started or reply.drained)
            and not reply.stopped.is_set()
        ):
            event = signal(TURN_DONE, reply.turn)
            if reply.speech_error:
                event.payload[SPEECH_ERROR] = reply.speech_error
            else:
                pass
            self.emit(event)
        else:
            pass

    def close_reply(self) -> None:
        self.attributes.clear()
        reply, self.current = self.current, None
        if reply:
            reply.closed = True
            if reply.started and not reply.delegated and not reply.drained:
                reply.fragments.put_nowait(None)
            else:
                pass
            self.finish(reply)
        else:
            pass

    def interrupt(
        self, mute: bool = False, closing: bool = False, turn: int | None = None
    ) -> None:
        with self.lock:
            # note (SolarisAdams): Stop all queued speech once. A duplicate stop for an old turn must not mute a new answer.
            if turn is not None and turn not in self.replies:
                return
            else:
                self.muted = mute and (self.muted or self.current is not None)
            self.attributes.clear()
            self.current = None
            self.delegation = None
            for reply in self.replies.values():
                reply.stopped.set()
                if not reply.fragments.full():
                    reply.fragments.put_nowait(None)
                else:
                    pass
                if not closing:
                    self.emit(signal(TURN_INTERRUPTED, reply.turn))
                else:
                    pass
            self.replies.clear()
        if closing:
            self.worker.shutdown(wait=True, cancel_futures=True)
        else:
            pass

    def step(
        self, decision: Decision, voiced: bool, sequence: int, request_id: str
    ) -> None:
        state = decision["state"]
        end = decision["turn_eos"]
        tasks = decision["delegations"]
        if voiced:
            self.last_voice = sequence
        else:
            pass
        if state == "listen":
            if self.delegation is not None and self.last_voice <= self.delegation:
                self.close_reply()
            else:
                self.interrupt()
            return
        elif self.muted:
            self.muted = not end and state in ("response", "backchannel")
            if not tasks:
                return
            else:
                # note (SolarisAdams): A completed call needs its own response after the spoken response has been cancelled.
                text = ""
                end = True
        else:
            text = decision["text"] if state in ("response", "backchannel") else ""
        if self.current is None and (text or tasks):
            if (
                text
                and self.replies
                and self.delegation is None
                and state == "response"
            ):
                # note (SolarisAdams): Style tags can precede the first word of the replacement by a full audio block.
                attributes = self.attributes.copy()
                self.interrupt()
                self.attributes = attributes
            else:
                pass
            self.count += 1
            self.current = Reply(self.count)
            self.replies[self.count] = self.current
            self.emit(signal(TURN_STARTED, self.count))
        else:
            pass
        reply = self.current
        if state in ("response", "backchannel") and (
            reply is None or not reply.started
        ):
            self.attributes.extend(decision["attributes"])
        else:
            pass
        if reply and text and not reply.delegated and not reply.drained:
            self.emit(
                TimedChunk(
                    TEXT, 0, 0, 0, {"text": text}, format=TEXT_DELTA, turn=reply.turn
                )
            )
            # note (SolarisAdams): Reserve one slot for the end marker even if a slow listener falls behind.
            if reply.fragments.qsize() >= reply.fragments.maxsize - 1:
                self.interrupt(mute=True)
                return
            else:
                reply.fragments.put_nowait(text)
            if not reply.started:
                reply.started = True
                language = (
                    "chinese"
                    if any("\u3400" <= c <= "\u9fff" for c in text)
                    else "english"
                )
                self.worker.submit(
                    self.speak, reply, language, select_instruct(self.attributes)
                )
            else:
                pass
        else:
            pass
        if reply and (tasks or decision["delegation_started"]):
            if not reply.delegated:
                self.delegation = sequence
                reply.delegated = True
                if reply.started and not reply.drained:
                    reply.fragments.put_nowait(None)
                else:
                    pass
            else:
                pass
            if tasks:
                calls = [
                    ToolCall(
                        id=f"{request_id}:{index}",
                        name=TOOL_NAME,
                        arguments={"content": task},
                    )
                    for index, task in enumerate(tasks)
                ]
                self.emit(tool_call_chunk(calls, reply.turn))
            else:
                pass
        else:
            pass
        if end:
            self.close_reply()
        else:
            pass


class SpeechHooks(SessionHooks):
    def __init__(
        self, synthesize: Synthesizer, max_output_lead_ms: float = 400
    ) -> None:
        self.max_output_lead_ms = max_output_lead_ms
        self.synthesize = synthesize
        self.sessions: dict[SessionIdentity, SpeechSession] = {}

    def open(self, session_identity: SessionIdentity, request: OmniRequest) -> None:
        self.sessions[session_identity] = SpeechSession(
            self.synthesize, self.max_output_lead_ms
        )

    def attach_output_stream(
        self, session_identity: SessionIdentity, emit: ChunkEmitter
    ) -> None:
        self.sessions[session_identity].emit = emit

    def attach_output_error_handler(
        self, session_identity: SessionIdentity, fail: SpeechFailure
    ) -> None:
        self.sessions[session_identity].fail = fail

    def append(
        self, chunk: TimedChunk, payload: StagePayload, context: SessionContext
    ) -> StagePayload:
        if chunk.payload:
            decision = payload.data
            summary = {
                "speak_probability": decision["speak_probability"],
                "is_listen": decision["state"] in ("listen", "silence"),
                "end_of_turn": decision["turn_eos"],
            }
            context.emit(
                TimedChunk(
                    TEXT,
                    chunk.t_start_ms,
                    chunk.duration_ms,
                    chunk.seq,
                    summary,
                    format=DECISION_FORMAT,
                )
            )
            identity = context.session_identity
            session = self.sessions[identity]
            with session.lock:
                session.step(
                    decision,
                    any(chunk.payload),
                    chunk.seq,
                    f"{identity.id}:{identity.open_index}:{chunk.seq}",
                )
        else:
            pass
        payload.data = {"accepted": True}
        return payload

    def control(self, session_identity: SessionIdentity, event: TimedChunk) -> None:
        session = self.sessions[session_identity]
        kind = control_type(event)
        if kind == INTERRUPT:
            session.interrupt(mute=True, turn=event.turn)
        elif kind == TURN_DONE:
            with session.lock:
                session.replies.pop(event.turn, None)
        else:
            pass

    def close(self, session_identity: SessionIdentity) -> None:
        self.sessions.pop(session_identity).interrupt(closing=True)
