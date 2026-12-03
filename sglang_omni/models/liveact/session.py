# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from sglang_omni.models.liveact.formats import JPEG_FRAME, VIDEO
from sglang_omni.models.liveact.timeline import (
    TIMELINE_RATE_HZ,
    ReplyTrack,
    timeline_sample,
)
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import ResourceUsage, SessionIdentity, TimedChunk
from sglang_omni.proto.streams import (
    INTERRUPT,
    PCM16,
    PCM_F32,
    SESSION_CONTROL,
    SESSION_INPUT_SAMPLE_RATE_HZ,
    TURN_DONE,
    control_type,
)
from sglang_omni.scheduling.session import ChunkEmitter, SessionContext, SessionHooks


@dataclass(frozen=True)
class ChunkGeometry:
    fps: int
    chunk_frames: int
    context_samples: int
    lookahead_samples: int

    def __post_init__(self) -> None:
        if TIMELINE_RATE_HZ % self.fps:
            raise ValueError(
                f"a frame at {self.fps} fps is not a whole number of 16 kHz samples"
            )
        else:
            pass

    @property
    def frame_samples(self) -> int:
        return TIMELINE_RATE_HZ // self.fps

    @property
    def chunk_samples(self) -> int:
        return self.chunk_frames * self.frame_samples

    @property
    def window_samples(self) -> int:
        return self.context_samples + self.chunk_samples + self.lookahead_samples

    @property
    def chunk_ms(self) -> float:
        return self.chunk_frames * 1000 / self.fps

    @property
    def lookahead_ms(self) -> float:
        return self.lookahead_samples * 1000 / TIMELINE_RATE_HZ


class ChunkRenderer(Protocol):
    geometry: ChunkGeometry
    idle_picture: bytes

    def render(self, first_frame: int, speech: np.ndarray) -> list[bytes]: ...


@dataclass(kw_only=True)
class SpeechSession:
    replies: ReplyTrack
    emit: ChunkEmitter | None = None
    fail: Callable[[BaseException], None] | None = None
    frame: int = 0
    # Note (Junnan Li): Nothing else of the Session is published while a chunk renders, so its output stays in timeline order.
    is_rendering: bool = False
    # Note (Junnan Li): The user's audio is the Session's clock.
    user_end: int = 0
    # note (ratish): The clock when the user's audio last arrived, from which its position runs on between packets.
    user_end_at: float = 0.0
    user_ended: bool = False
    cursor: int | None = None
    error: BaseException | None = None
    shown: bool = False
    # Note (Junnan Li): The start and first frame of each chunk rendered ahead, so an interrupt can take back the chunks it cut.
    history: list[tuple[int, int]] = field(default_factory=list)
    pending_interrupts: list[int | None] = field(default_factory=list)


@dataclass(frozen=True, kw_only=True)
class ChunkWork:
    session_identity: SessionIdentity
    session: SpeechSession
    start: int
    frame: int
    turns: list[int | None]
    speech: np.ndarray


class SpeechVideoHooks(SessionHooks):
    def __init__(
        self,
        renderer: ChunkRenderer,
        speech_sample_rate_hz: int,
        *,
        render_lead_ms: float,
        max_output_lead_ms: float,
        tail_ms: float = 0.0,
        input_sample_rate_hz: int = SESSION_INPUT_SAMPLE_RATE_HZ,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.renderer = renderer
        self.geometry = renderer.geometry
        self.speech_sample_rate_hz = speech_sample_rate_hz
        self.input_sample_rate_hz = input_sample_rate_hz
        self.frame_samples = self.geometry.frame_samples
        self.idle_picture = renderer.idle_picture
        self.render_lead = timeline_sample(render_lead_ms)
        self.max_output_lead = timeline_sample(max_output_lead_ms)
        self.tail = timeline_sample(tail_ms)
        self.clock = clock
        self.sessions: dict[SessionIdentity, SpeechSession] = {}
        # Note (Junnan Li): advance, next_chunk and next_work run with the lock held.
        self.lock = threading.Lock()
        self.wake = threading.Condition(self.lock)
        self.thread: threading.Thread | None = None

    def open(self, session_identity: SessionIdentity, request: OmniRequest) -> None:
        with self.lock:
            self.sessions[session_identity] = SpeechSession(
                replies=ReplyTrack.at_rate(self.speech_sample_rate_hz)
            )
            if self.thread is None:
                self.thread = threading.Thread(
                    target=self.render_sessions, name="speech-video", daemon=True
                )
                self.thread.start()
            else:
                pass

    def attach_output_stream(
        self, session_identity: SessionIdentity, emit: ChunkEmitter
    ) -> None:
        with self.lock:
            self.sessions[session_identity].emit = emit

    def attach_output_error_handler(
        self, session_identity: SessionIdentity, fail: Callable[[BaseException], None]
    ) -> None:
        with self.lock:
            self.sessions[session_identity].fail = fail

    def close(self, session_identity: SessionIdentity) -> None:
        with self.lock:
            self.sessions.pop(session_identity)
            self.wake.notify_all()

    def usage(self, session_identity: SessionIdentity) -> ResourceUsage:
        with self.lock:
            session = self.sessions[session_identity]
            return ResourceUsage(bytes=session.replies.nbytes)

    def append(
        self, chunk: TimedChunk, payload: StagePayload, context: SessionContext
    ) -> StagePayload:
        with self.lock:
            session = self.sessions[context.session_identity]
            if chunk.format == PCM16 and isinstance(chunk.payload, bytes):
                start = round(chunk.t_start_ms * self.input_sample_rate_hz / 1000)
                session.user_end = max(
                    session.user_end,
                    (start + len(chunk.payload) // 2)
                    * TIMELINE_RATE_HZ
                    // self.input_sample_rate_hz,
                )
                session.user_end_at = self.clock()
                session.user_ended = session.user_ended or chunk.eos
                if session.cursor is None:
                    session.cursor = (
                        timeline_sample(chunk.t_start_ms)
                        // self.frame_samples
                        * self.frame_samples
                    )
                else:
                    pass
            elif chunk.format == PCM_F32 and isinstance(chunk.payload, bytes):
                session.replies.append(
                    chunk.turn,
                    np.frombuffer(chunk.payload, dtype="<f4"),
                    now=self.clock(),
                )
            elif control_type(chunk) == TURN_DONE:
                session.replies.finish(chunk.turn)
            elif chunk.format == SESSION_CONTROL:
                pass
            else:
                raise ValueError(
                    "a speech_video node takes the user's pcm16 audio (its clock), the agent's pcm_f32le speech, and session controls"
                )
            self.advance(session)
            self.wake.notify_all()
        payload.data = {"accepted": True}
        return payload

    def control(self, session_identity: SessionIdentity, event: TimedChunk) -> None:
        if control_type(event) == INTERRUPT:
            with self.lock:
                session = self.sessions[session_identity]
                session.pending_interrupts.append(event.turn)
                if not session.is_rendering:
                    self.apply_interrupts(session)
                else:
                    pass
                self.advance(session)
                self.wake.notify_all()
        else:
            pass

    def place(self, session: SpeechSession) -> None:
        assert session.cursor is not None
        replies = session.replies
        now = self.clock()
        min_length = self.geometry.chunk_samples + self.geometry.lookahead_samples
        # Note (Junnan Li): The render lead is the first chunk's render budget, so a reply's first frame comes on time.
        end = session.cursor + self.render_lead
        for reply in replies.replies:
            length = replies.length(reply)
            if reply.start is not None:
                end = max(end, reply.start + length)
            elif (
                length >= min_length
                or reply.is_done
                # Note (Junnan Li): The speech node ends a turn only once its audio played out, so a reply whose audio paused for a chunk starts before its turn ends.
                or now - reply.arrived_at >= self.geometry.chunk_ms / 1000
            ):
                reply.start = math.ceil(end / self.frame_samples) * self.frame_samples
                end = reply.start + length
            else:
                break

    def apply_interrupts(self, session: SpeechSession) -> None:
        while session.pending_interrupts:
            self.rewind(session, session.pending_interrupts.pop(0))

    def rewind(self, session: SpeechSession, turn: int | None) -> None:
        replies = session.replies
        if session.cursor is None:
            replies.interrupt(turn, at=0)
            return
        else:
            cut = [
                reply
                for reply in replies.replies
                if reply.start is not None and (turn is None or reply.turn == turn)
            ]
        # Note (Junnan Li): Chunks render ahead of their frames, and the client drops a cut reply's frames not yet due, so the node renders again from the first chunk it can still replace.
        floor = (
            math.ceil((session.user_end + self.render_lead) / self.frame_samples)
            * self.frame_samples
        )
        earliest = max(
            floor, min((reply.start for reply in cut), default=session.cursor)
        )
        back = [
            (start, frame)
            for start, frame in session.history
            if earliest <= start < session.cursor
        ]
        if back:
            start, frame = min(back)
            kept = [
                reply
                for reply in replies.replies
                if reply.start is not None
                and reply not in cut
                and reply.start < session.cursor
                and replies.end(reply) > start
            ]
        else:
            start, frame, kept = session.cursor, session.frame, []
        if not kept:
            session.cursor = start
            session.frame = frame
            session.history = [h for h in session.history if h[0] < start]
        else:
            pass
        replies.interrupt(turn, at=session.cursor)

    def speaks(self, session: SpeechSession, start: int) -> bool:
        return (
            session.replies.turn_at(
                start - self.tail, self.tail + self.geometry.chunk_samples
            )
            is not None
        )

    def lead_wait_s(self, session: SpeechSession) -> float:
        """Seconds until the chunk at the cursor is within the output lead of the user's audio; not above zero once it is."""
        assert session.cursor is not None
        # note (ratish): Between packets the user's audio runs on with the clock, so a stalled uplink does not stop a reply's picture.
        user_position = session.user_end + round(
            (self.clock() - session.user_end_at) * TIMELINE_RATE_HZ
        )
        chunk_end = session.cursor + self.geometry.chunk_samples
        return (chunk_end - self.max_output_lead - user_position) / TIMELINE_RATE_HZ

    def advance(self, session: SpeechSession) -> None:
        if session.cursor is None:
            return
        else:
            self.place(session)
        if session.error is not None or session.is_rendering or session.emit is None:
            return
        else:
            self.apply_interrupts(session)
        while session.cursor < session.user_end and not self.speaks(
            session, session.cursor
        ):
            self.emit_frame(session, session.cursor, None, b"")
            session.cursor += self.frame_samples
        # Note (Junnan Li): A chunk is longer than a reply's render lead, so a chunk started at the cursor would render the silence before a placed reply and its next chunk would come late; the frames up to the reply go out now and its first chunk starts on its first frame.
        upcoming = min(
            (
                reply.start
                for reply in session.replies.replies
                if reply.start is not None and reply.start > session.cursor
            ),
            default=None,
        )
        while (
            upcoming is not None
            and session.cursor < upcoming
            and session.replies.turn_at(
                session.cursor - self.tail, self.tail + self.frame_samples
            )
            is None
        ):
            self.emit_frame(session, session.cursor, None, b"")
            session.cursor += self.frame_samples

    def emit_frame(
        self, session: SpeechSession, start: int, turn: int | None, jpeg: bytes
    ) -> None:
        # Note (Junnan Li): An empty frame keeps the previous picture, so the Session's first picture cannot be one.
        if not jpeg and not session.shown:
            jpeg = self.idle_picture
        else:
            pass
        session.shown = session.shown or bool(jpeg)
        assert session.emit is not None
        session.emit(
            TimedChunk(
                VIDEO,
                start * 1000 / TIMELINE_RATE_HZ,
                1000 / self.geometry.fps,
                0,
                jpeg,
                format=JPEG_FRAME,
                turn=turn,
            )
        )

    def next_chunk(
        self, session_identity: SessionIdentity, session: SpeechSession
    ) -> ChunkWork | None:
        geometry = self.geometry
        replies = session.replies
        start = session.cursor
        assert start is not None
        until = start + geometry.chunk_samples + geometry.lookahead_samples
        last = next(
            (
                reply
                for reply in reversed(replies.replies)
                if reply.start is not None and reply.start < until
            ),
            None,
        )
        has_audio = last is None or last.is_done or replies.end(last) >= until
        if not self.speaks(session, start):
            return None
        # note (ratish): A chunk renders no further ahead than a reply's audio is delivered, so its frames leave at the rate they show and an interrupt takes back at most the lead.
        elif not session.user_ended and self.lead_wait_s(session) > 0:
            return None
        # Note (Junnan Li): A chunk waits for its audio only until the user's audio comes within the render lead of it, so its frames stay on time.
        elif (
            not session.user_ended
            and session.user_end < start - self.render_lead
            and not has_audio
        ):
            return None
        else:
            pass
        # Note (Junnan Li): A frame after a reply carries its turn, so a client that drops the reply drops the frame too.
        turns = []
        turn = replies.turn_at(start - self.tail, self.tail)
        for frame in range(start, start + geometry.chunk_samples, self.frame_samples):
            playing = replies.turn_at(frame, self.frame_samples)
            turn = turn if playing is None else playing
            # note (ratish): The frames of a cut reply are dropped on their way to the client, and the frames that close its mouth have to arrive.
            turns.append(None if turn in replies.interrupted_turns else turn)
        session.history = [
            (old, frame)
            for old, frame in session.history
            if old + geometry.chunk_samples > session.user_end
        ] + [(start, session.frame)]
        work = ChunkWork(
            session_identity=session_identity,
            session=session,
            start=start,
            frame=session.frame,
            turns=turns,
            speech=replies.window(
                start - geometry.context_samples, geometry.window_samples
            ),
        )
        session.cursor = start + geometry.chunk_samples
        replies.drop_finished(session.cursor - geometry.context_samples)
        return work

    def is_open(self, work: ChunkWork) -> bool:
        return self.sessions.get(work.session_identity) is work.session

    def next_work(self) -> ChunkWork | None:
        for session_identity, session in list(self.sessions.items()):
            if (
                session.cursor is None
                or session.error is not None
                or session.is_rendering
            ):
                continue
            else:
                work = self.next_chunk(session_identity, session)
            if work is None:
                continue
            else:
                # Note (Junnan Li): Moving the Session last takes the Sessions in turn.
                self.sessions[session_identity] = self.sessions.pop(session_identity)
                session.is_rendering = True
                return work
        return None

    def take_work(self) -> ChunkWork | None:
        with self.lock:
            work = self.next_work()
            while work is None:
                if not self.sessions:
                    self.thread = None
                    return None
                else:
                    # note (ratish): A chunk held back by the lead comes due with the clock, with or without new input.
                    lead_waits = [
                        self.lead_wait_s(session)
                        for session in self.sessions.values()
                        if session.cursor is not None and not session.user_ended
                    ]
                    self.wake.wait(
                        min((wait for wait in lead_waits if wait > 0), default=None)
                    )
                    work = self.next_work()
            return work

    def fail_session(self, work: ChunkWork, error: BaseException) -> None:
        with self.lock:
            work.session.error = error
            work.session.is_rendering = False
            self.wake.notify_all()
        assert work.session.fail is not None
        work.session.fail(error)

    def render_sessions(self) -> None:
        while (work := self.take_work()) is not None:
            try:
                jpegs = self.renderer.render(work.frame, work.speech)
                with self.lock:
                    session = work.session
                    session.frame = work.frame + self.geometry.chunk_frames
                    session.is_rendering = False
                    if self.is_open(work):
                        # Note (Junnan Li): An interrupt that came while the chunk rendered is applied first: the frames it takes back are rendered again, and the ones it keeps lose the cut turn, which would drop them on their way to the client and leave a gap of up to a chunk.
                        self.apply_interrupts(session)
                        assert session.cursor is not None
                        cut = session.replies.interrupted_turns
                        for index, turn in enumerate(work.turns):
                            start = work.start + index * self.frame_samples
                            if start < session.cursor:
                                self.emit_frame(
                                    session,
                                    start,
                                    None if turn in cut else turn,
                                    jpegs[index],
                                )
                            else:
                                pass
                        self.advance(session)
                    else:
                        pass
                    self.wake.notify_all()
            # Note (Junnan Li): One thread renders every Session, so an error fails the Session of its chunk and the thread serves the others.
            except Exception as error:
                self.fail_session(work, error)


__all__ = [
    "ChunkGeometry",
    "ChunkRenderer",
    "SpeechVideoHooks",
]
