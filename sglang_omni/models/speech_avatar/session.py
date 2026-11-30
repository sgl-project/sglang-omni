# SPDX-License-Identifier: Apache-2.0
"""A speech-driven talking head on the Session input timeline: a pool of chunk workers renders the agent's reply audio into pictures.

The model behind the node hears only the agent's speech. A worker renders a
chunk of `chunk_frames` from a window of that speech, `context_samples` before
the chunk and `lookahead_samples` after it, and a state that carries the
Session from one chunk to the next; the state goes with every chunk, so any
worker of the pool renders any Session's next chunk.
"""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from sglang_omni.models.speech_avatar.formats import JPEG_FRAME, VIDEO
from sglang_omni.models.speech_avatar.timeline import (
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
from sglang_omni.serve.services import POLL_INTERVAL_S

# A reply whose audio has not grown for this long is placed even when shorter than a chunk: the speech node marks a turn done only once its audio played out.
REPLY_QUIET_MS = 150.0


@dataclass(frozen=True)
class ChunkGeometry:
    """What a worker renders per request, in frames at its rate and in timeline samples."""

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


class WorkerUnavailable(Exception):
    """A worker could not render a chunk: it is down, restarting or overloaded, not the chunk's fault."""


class ChunkWorker(Protocol):
    """One worker of a talking-head model; it renders one chunk at a time, of any Session, since each chunk carries its Session's state."""

    def render(self, state: bytes, speech: np.ndarray) -> tuple[bytes, list[bytes]]:
        """Render one chunk from a float32 window of the geometry's window_samples at 16 kHz starting context_samples before the chunk; returns the Session's next state and the chunk's JPEGs. An empty state starts a Session. Raises WorkerUnavailable when the worker failed."""

    def is_healthy(self) -> bool:
        """Whether the worker serves again after a failure."""


@dataclass(kw_only=True)
class SpeechSession:
    replies: ReplyTrack
    emit: ChunkEmitter | None = None
    fail: Callable[[BaseException], None] | None = None
    # The worker's state after the Session's last rendered chunk.
    state: bytes = b""
    # A worker renders one of the Session's chunks; the next waits for its state, and nothing else is published meanwhile, so the Session's output stays in timeline order.
    is_rendering: bool = False
    # Chunks in a row whose worker failed; as many as there are workers fail the Session.
    failed_chunks: int = 0
    # The timeline sample after the user's latest audio, the Session's clock, and whether that audio ended.
    user_end: int = 0
    user_ended: bool = False
    # The timeline sample the node publishes next; None until the user's audio arrives.
    cursor: int | None = None
    error: BaseException | None = None
    # Whether a picture went out, so the next held frame may be empty.
    shown: bool = False
    # The start of each chunk rendered ahead and the state it rendered from, so an interrupt can take back the chunks it cut.
    history: list[tuple[int, bytes]] = field(default_factory=list)
    # Interrupts that came while a chunk rendered, applied once it is published.
    pending_interrupts: list[int | None] = field(default_factory=list)


@dataclass(frozen=True, kw_only=True)
class ChunkWork:
    session_identity: SessionIdentity
    session: SpeechSession
    start: int
    # The turn of the reply audio each frame shows; None while listening.
    turns: list[int | None]
    speech: np.ndarray


class SpeechVideoHooks(SessionHooks):
    """A talking head that moves only while the agent speaks.

    The node publishes an empty frame, which keeps the picture, for each
    frame the user's audio reaches while no reply plays there, the
    Session's first frame carrying the worker's idle picture. A reply starts
    on the first frame at or after `render_lead` past the frame the node has
    reached and the previous reply's end, once a chunk of it (plus the
    look-ahead) arrived, its turn ended, or its audio stopped arriving for
    `reply_quiet`: the lead is the render's time budget, so its first frame
    comes on time. Chunks render from there, back to back, each once the
    audio its window reads is in or, at the latest, once the user's audio
    comes within `render_lead` of its start, until a chunk starts `tail`
    past every reply; the frames of a chunk the reply does not reach show
    the model's silence. One thread per worker takes the next ready chunk of
    any Session.
    """

    def __init__(
        self,
        workers: list[ChunkWorker],
        geometry: ChunkGeometry,
        speech_sample_rate_hz: int,
        *,
        idle_picture: bytes,
        render_lead_ms: float,
        tail_ms: float = 0.0,
        reply_quiet_ms: float = REPLY_QUIET_MS,
        input_sample_rate_hz: int = SESSION_INPUT_SAMPLE_RATE_HZ,
        recovery_probe_s: float = POLL_INTERVAL_S,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not workers:
            raise ValueError("a speech_video stage needs at least one worker")
        else:
            pass
        self.workers = workers
        self.geometry = geometry
        self.speech_sample_rate_hz = speech_sample_rate_hz
        self.input_sample_rate_hz = input_sample_rate_hz
        self.recovery_probe_s = recovery_probe_s
        self.frame_samples = geometry.frame_samples
        self.idle_picture = idle_picture
        self.render_lead = timeline_sample(render_lead_ms)
        self.tail = timeline_sample(tail_ms)
        self.reply_quiet_s = reply_quiet_ms / 1000
        self.clock = clock
        self.sessions: dict[SessionIdentity, SpeechSession] = {}
        self.lock = threading.Lock()
        self.wake = threading.Condition(self.lock)
        self.threads: list[threading.Thread | None] = [None] * len(workers)

    def open(self, session_identity: SessionIdentity, request: OmniRequest) -> None:
        with self.lock:
            self.sessions[session_identity] = SpeechSession(
                replies=ReplyTrack.at_rate(self.speech_sample_rate_hz)
            )
            for index, thread in enumerate(self.threads):
                if thread is None:
                    self.threads[index] = threading.Thread(
                        target=self.render_sessions,
                        args=(index,),
                        name=f"speech-video-{index}",
                        daemon=True,
                    )
                    self.threads[index].start()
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
            return ResourceUsage(bytes=len(session.state) + session.replies.nbytes)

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
        """An interrupt cuts the replies of its turn, or every reply without one; chunks already published stay, and the client drops their frames by response."""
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
        """Start each unplaced reply, in arrival order, at the first frame at or after the render lead past the cursor and the previous reply's end, once a chunk (and the look-ahead) of it arrived, it is done, or its audio went quiet."""
        assert session.cursor is not None
        replies = session.replies
        now = self.clock()
        min_length = self.geometry.chunk_samples + self.geometry.lookahead_samples
        end = session.cursor + self.render_lead
        for reply in replies.replies:
            length = replies.length(reply)
            if reply.start is not None:
                end = max(end, reply.start + length)
            elif (
                length >= min_length
                or reply.is_done
                or now - reply.arrived_at >= self.reply_quiet_s
            ):
                reply.start = math.ceil(end / self.frame_samples) * self.frame_samples
                end = reply.start + length
            else:
                break

    def apply_interrupts(self, session: SpeechSession) -> None:
        while session.pending_interrupts:
            self.rewind(session, session.pending_interrupts.pop(0))

    def rewind(self, session: SpeechSession, turn: int | None) -> None:
        """Cut the replies of `turn` (every reply when None) where the client has not shown them yet.

        Chunks render ahead of their frames, so the cursor may be far past
        the frame the client shows when the interrupt comes. The client drops
        the cut reply's frames not yet due (every frame of a chunk from the
        reply's start on carries its turn), so the node moves its cursor back
        to the first chunk it rendered from at or after the reply's start and
        `render_lead` past the user's audio, renders on from that chunk's
        state, and the next reply starts there instead of after the cut one.
        It does not when a reply of another turn played in the chunks it
        would take back.
        """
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
        floor = (
            math.ceil((session.user_end + self.render_lead) / self.frame_samples)
            * self.frame_samples
        )
        earliest = max(
            floor, min((reply.start for reply in cut), default=session.cursor)
        )
        back = [
            (start, state)
            for start, state in session.history
            if earliest <= start < session.cursor
        ]
        if back:
            start, state = min(back)
            kept = [
                reply
                for reply in replies.replies
                if reply.start is not None
                and reply not in cut
                and reply.start < session.cursor
                and replies.end(reply) > start
            ]
        else:
            start, state, kept = session.cursor, session.state, []
        if not kept:
            session.cursor = start
            session.state = state
            session.history = [h for h in session.history if h[0] < start]
        else:
            pass
        replies.interrupt(turn, at=session.cursor)

    def speaks(self, session: SpeechSession, start: int) -> bool:
        """Whether the chunk from `start` renders: a reply plays in it or ended within the tail before it."""
        return (
            session.replies.turn_at(
                start - self.tail, self.tail + self.geometry.chunk_samples
            )
            is not None
        )

    def advance(self, session: SpeechSession) -> None:
        """Place replies and publish the listening frames, which need no worker; called with the lock held after anything changed."""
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

    def emit_frame(
        self, session: SpeechSession, start: int, turn: int | None, jpeg: bytes
    ) -> None:
        """Publish one frame; the Session's first carries the idle picture when it has none."""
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
        """The Session's next chunk to render, moving its cursor past it, or None; called with the lock held."""
        geometry = self.geometry
        replies = session.replies
        start = session.cursor
        assert start is not None
        until = start + geometry.chunk_samples + geometry.lookahead_samples
        # The replies the window reads are in once the last one placed before its end ended or reaches it.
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
        elif (
            not session.user_ended
            and session.user_end < start - self.render_lead
            and not has_audio
        ):
            return None
        else:
            pass
        # A frame after a reply in the chunk (its tail, or the silence after its end) carries that reply's turn, so a client dropping the reply drops it too; frames before the chunk's first reply listen.
        turns = []
        turn = replies.turn_at(start - self.tail, self.tail)
        for frame in range(start, start + geometry.chunk_samples, self.frame_samples):
            playing = replies.turn_at(frame, self.frame_samples)
            turn = turn if playing is None else playing
            turns.append(turn)
        session.history = [
            (old, state)
            for old, state in session.history
            if old + geometry.chunk_samples > session.user_end
        ] + [(start, session.state)]
        work = ChunkWork(
            session_identity=session_identity,
            session=session,
            start=start,
            turns=turns,
            speech=replies.window(
                start - geometry.context_samples, geometry.window_samples
            ),
        )
        session.cursor = start + geometry.chunk_samples
        replies.drop_finished(session.cursor - geometry.context_samples)
        return work

    def publish_rendered(self, work: ChunkWork, payloads: list[bytes]) -> None:
        """Publish a rendered chunk; raises WorkerUnavailable, publishing nothing, when the payloads do not make one. Called with the lock held while the Session is open."""
        if len(payloads) != self.geometry.chunk_frames or not all(payloads):
            raise WorkerUnavailable(
                f"the worker sent {len(payloads)} pictures for a {self.geometry.chunk_frames}-frame chunk"
            )
        else:
            for index, jpeg in enumerate(payloads):
                self.emit_frame(
                    work.session,
                    work.start + index * self.frame_samples,
                    work.turns[index],
                    jpeg,
                )

    def is_open(self, work: ChunkWork) -> bool:
        return self.sessions.get(work.session_identity) is work.session

    def next_work(self) -> ChunkWork | None:
        """Take the next chunk of the first Session with one ready and move that Session last; called with the lock held."""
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
                self.sessions[session_identity] = self.sessions.pop(session_identity)
                session.is_rendering = True
                return work
        return None

    def take_work(self, index: int) -> ChunkWork | None:
        """The worker's next chunk, waiting for one; None once the stage has no open Session, when the worker's thread stops."""
        with self.lock:
            work = self.next_work()
            while work is None:
                if not self.sessions:
                    self.threads[index] = None
                    return None
                else:
                    self.wake.wait()
                    work = self.next_work()
            return work

    def recover(self, index: int) -> bool:
        """Wait until the worker serves again; False once the stage has no open Session, when the worker's thread stops."""
        while True:
            with self.lock:
                if not self.sessions:
                    self.threads[index] = None
                    return False
                else:
                    pass
            time.sleep(self.recovery_probe_s)
            if self.workers[index].is_healthy():
                return True
            else:
                pass

    def fail_session(self, work: ChunkWork, error: BaseException) -> None:
        with self.lock:
            work.session.error = error
            work.session.is_rendering = False
            self.wake.notify_all()
        assert work.session.fail is not None
        work.session.fail(error)

    def render_sessions(self, index: int) -> None:
        """The thread of one worker; it stops once the stage has no open Session. A chunk's failure fails only its Session."""
        worker = self.workers[index]
        while (work := self.take_work(index)) is not None:
            try:
                state, payloads = worker.render(work.session.state, work.speech)
                with self.lock:
                    if self.is_open(work):
                        self.publish_rendered(work, payloads)
                    else:
                        pass
                    work.session.state = state
                    work.session.failed_chunks = 0
                    work.session.is_rendering = False
                    if self.is_open(work):
                        self.advance(work.session)
                    else:
                        pass
                    self.wake.notify_all()
            except WorkerUnavailable as error:
                try:
                    with self.lock:
                        # A chunk whose worker failed holds the last picture.
                        for frame, turn in enumerate(
                            work.turns if self.is_open(work) else ()
                        ):
                            self.emit_frame(
                                work.session,
                                work.start + frame * self.frame_samples,
                                turn,
                                b"",
                            )
                        work.session.is_rendering = False
                        work.session.failed_chunks += 1
                        if work.session.failed_chunks >= len(self.workers):
                            raise error
                        elif self.is_open(work):
                            self.advance(work.session)
                        else:
                            pass
                        self.wake.notify_all()
                except Exception as held_error:
                    self.fail_session(work, held_error)
                if not self.recover(index):
                    return
                else:
                    pass
            except Exception as error:
                self.fail_session(work, error)


__all__ = [
    "ChunkGeometry",
    "ChunkWorker",
    "SpeechVideoHooks",
    "WorkerUnavailable",
]
