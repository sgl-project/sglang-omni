# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import threading
from collections import deque
from concurrent.futures import Future
from dataclasses import dataclass, field
from functools import partial
from typing import Protocol

import numpy as np

from sglang_omni.models.musetalk.session import (
    ChunkGeometry,
    ChunkWork,
    SpeechSession,
    SpeechVideoHooks,
)
from sglang_omni.models.musetalk.timeline import ReplyTrack
from sglang_omni.proto.request import OmniRequest
from sglang_omni.proto.session import SessionIdentity, TimedChunk
from sglang_omni.proto.streams import INTERRUPT, control_type


class PipelinedRenderer(Protocol):
    geometry: ChunkGeometry
    idle_picture: bytes
    depth: int

    def submit(self, new_session: bool, speech: np.ndarray) -> Future: ...


@dataclass(kw_only=True)
class PipelinedSession(SpeechSession):
    started: bool = False
    primed: int = 0
    in_flight: deque[PipelinedWork] = field(default_factory=deque)


@dataclass(frozen=True, kw_only=True)
class PipelinedWork(ChunkWork):
    primer: bool
    result: Future


class PipelinedVideoHooks(SpeechVideoHooks):
    def __init__(
        self,
        renderer: PipelinedRenderer,
        speech_sample_rate_hz: int,
        *,
        prime_chunks: int,
        **kwargs,
    ) -> None:
        super().__init__(renderer, speech_sample_rate_hz, **kwargs)
        self.pipelined = renderer
        self.prime_chunks = prime_chunks

    def open(self, session_identity: SessionIdentity, request: OmniRequest) -> None:
        with self.lock:
            self.sessions[session_identity] = PipelinedSession(
                replies=ReplyTrack.at_rate(self.speech_sample_rate_hz)
            )
            if self.thread is None:
                self.thread = threading.Thread(
                    target=self.render_sessions, name="liveavatar", daemon=True
                )
                self.thread.start()
            else:
                pass

    def control(self, session_identity: SessionIdentity, event: TimedChunk) -> None:
        if control_type(event) == INTERRUPT:
            # Note (Junnan Li): Live Avatar's caches have moved on with the chunks rendered ahead, so the cut is at the next chunk to render rather than taken back.
            with self.lock:
                session = self.sessions[session_identity]
                session.replies.interrupt(
                    event.turn, at=0 if session.cursor is None else session.cursor
                )
                self.advance(session)
                self.wake.notify_all()
        else:
            pass

    def next_work(self) -> PipelinedWork | None:
        for session_identity, session in list(self.sessions.items()):
            if (
                session.cursor is None
                or session.error is not None
                or len(session.in_flight) >= self.pipelined.depth
            ):
                continue
            elif session.primed < self.prime_chunks:
                session.primed += 1
                work = ChunkWork(
                    session_identity=session_identity,
                    session=session,
                    start=session.cursor,
                    frame=session.frame,
                    turns=[],
                    speech=np.zeros(self.geometry.window_samples, dtype=np.float32),
                )
                primer = True
            else:
                work = self.next_chunk(session_identity, session)
                primer = False
            if work is None:
                continue
            else:
                pipelined = PipelinedWork(
                    session_identity=session_identity,
                    session=session,
                    start=work.start,
                    frame=work.frame,
                    turns=work.turns,
                    speech=work.speech,
                    primer=primer,
                    result=self.pipelined.submit(not session.started, work.speech),
                )
                session.started = True
                session.in_flight.append(pipelined)
                session.is_rendering = any(
                    not item.primer for item in session.in_flight
                )
                self.sessions[session_identity] = self.sessions.pop(session_identity)
                return pipelined
        return None

    def finish(self, work: PipelinedWork, result: Future) -> None:
        session = work.session
        assert isinstance(session, PipelinedSession)
        error = result.exception()
        with self.lock:
            session.in_flight.remove(work)
            if error is not None or work.primer or not self.is_open(work):
                pass
            else:
                try:
                    for index, turn in enumerate(work.turns):
                        self.emit_frame(
                            session,
                            work.start + index * self.frame_samples,
                            turn,
                            result.result()[index],
                        )
                except Exception as emit_error:
                    error = emit_error
            if error is not None:
                session.error = error
            else:
                pass
            session.is_rendering = any(not item.primer for item in session.in_flight)
            if self.is_open(work) and session.error is None:
                self.advance(session)
            else:
                pass
            self.wake.notify_all()
        if error is not None and session.fail is not None:
            session.fail(error)
        else:
            pass

    def render_sessions(self) -> None:
        while (work := self.take_work()) is not None:
            work.result.add_done_callback(partial(self.finish, work))


__all__ = [
    "PipelinedRenderer",
    "PipelinedSession",
    "PipelinedVideoHooks",
    "PipelinedWork",
]
