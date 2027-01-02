# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import logging
import math
import threading
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass, field

import numpy as np

from sglang_omni.models.speech_video_common.formats import JPEG_FRAME, VIDEO
from sglang_omni.models.speech_video_common.timeline import (
    TIMELINE_RATE_HZ,
    ReplyTrack,
    timeline_sample,
)
from sglang_omni.proto.avatar import (
    MAX_AVATAR_PROMPT_CHARACTERS,
    MAX_AVATAR_SEED,
    AvatarSetting,
    avatar_image,
)
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import ResourceUsage, SessionIdentity, TimedChunk
from sglang_omni.proto.streams import (
    INTERRUPT,
    PCM16,
    PCM_F32,
    REPLY_SYNTHESIZED,
    SESSION_CONTROL,
    SESSION_INPUT_SAMPLE_RATE_HZ,
    TURN_DONE,
    control_type,
)
from sglang_omni.scheduling.session import ChunkEmitter, SessionContext, SessionHooks

logger = logging.getLogger(__name__)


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


class RendererState:
    """What a model's renderer carries from one chunk of a Session to its next; only that renderer reads it."""


# Note (Junnan Li): A Session's state until its preparation is done; a chunk taken from it renders from the prepared state.
PREPARING = RendererState()


@dataclass(frozen=True, kw_only=True)
class SessionSettings:
    """What a Session's request sets for its renderer; a setting it leaves out is None, and the renderer uses its own default."""

    image: bytes | None = None
    prompt: str | None = None
    seed: int | None = None

    @classmethod
    def from_request(
        cls, request: OmniRequest, avatar_settings: tuple[AvatarSetting, ...]
    ) -> SessionSettings:
        """The settings in the request's avatar, whose image is {"media_type", "data"} with data as bytes or base64 text; a field outside avatar_settings is refused."""
        avatar = request.params.get("avatar", {})
        if not isinstance(avatar, dict):
            raise ValueError("avatar must be an object")
        elif unrendered := sorted(set(avatar) - set(avatar_settings)):
            raise ValueError(
                f"this stage does not render by avatar settings {unrendered}"
            )
        else:
            image = avatar.get("image")
            prompt = avatar.get("prompt")
            seed = avatar.get("seed")
        if image is not None:
            image = avatar_image(image)
        else:
            pass
        if prompt is not None and not isinstance(prompt, str):
            raise ValueError("avatar.prompt must be text")
        elif prompt is not None and len(prompt) > MAX_AVATAR_PROMPT_CHARACTERS:
            raise ValueError(
                f"avatar.prompt exceeds {MAX_AVATAR_PROMPT_CHARACTERS} characters"
            )
        elif seed is not None and (
            type(seed) is not int or not 0 <= seed <= MAX_AVATAR_SEED
        ):
            raise ValueError(
                f"avatar.seed must be an integer from 0 to {MAX_AVATAR_SEED}"
            )
        else:
            return cls(image=image, prompt=prompt, seed=seed)


class ChunkRenderer:
    """One model's renderer behind the speech video session."""

    geometry: ChunkGeometry
    idle_picture: bytes
    # note (ratish): False for a model that keeps its own memory of the chunks before, which a state handed back cannot restore.
    can_render_again: bool = True
    avatar_settings: tuple[AvatarSetting, ...] = ()
    # Note (Junnan Li): A renderer that starts a chunk before the frames of the chunks before it are back implements submit and sets its depth, the most chunks it has in flight, above one.
    depth: int = 1

    def create_state(self) -> RendererState:
        """The state a Session's first chunk renders from."""
        raise NotImplementedError

    def idle_picture_for(self, settings: SessionSettings) -> bytes:
        """The picture a Session shows until its first reply."""
        return self.idle_picture

    def advance_idle(self, state: RendererState) -> tuple[RendererState, bytes]:
        """Return the next state and a cached JPEG under the session lock. An empty payload keeps the previous frame on screen."""
        return state, b""

    def prepare_state(self, settings: SessionSettings) -> Future[RendererState]:
        """The state a Session's first chunk renders from, for its settings; a renderer that prepares it on its device completes the Future there, and the Session's chunks wait for it, its open does not."""
        prepared: Future[RendererState] = Future()
        prepared.set_result(self.create_state())
        return prepared

    def render(
        self, state: RendererState, speech: np.ndarray
    ) -> tuple[RendererState, list[bytes]]:
        """A chunk's frames as JPEG bytes, and the state the Session's next chunk renders from."""
        raise NotImplementedError

    def submit(
        self, state: RendererState, speech: np.ndarray
    ) -> tuple[RendererState, Future[list[bytes]]]:
        """Start a chunk without waiting for it: the state the Session's next chunk renders from, and the Future of the chunk's frames as JPEG bytes."""
        raise NotImplementedError


@dataclass(kw_only=True)
class SpeechSession:
    replies: ReplyTrack
    # note (ratish): The renderer's state after the Session's last chunk; the session stores it and only the renderer reads it.
    state: RendererState
    prepared: Future[RendererState]
    idle_picture: bytes
    emit: ChunkEmitter | None = None
    fail: Callable[[BaseException], None] | None = None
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
    # Note (Junnan Li): The start of each chunk rendered ahead and the state it rendered from, so an interrupt can take back the chunks it cut.
    history: list[tuple[int, RendererState]] = field(default_factory=list)
    # note (ratish): Each interrupt's turn and the user's audio position when it came, which is where its reply was heard to end.
    pending_interrupts: list[tuple[int | None, int]] = field(default_factory=list)
    # note (ratish): The chunk at the cursor renders although no reply speaks in it, so the mouth of a reply cut on screen closes.
    should_close_mouth: bool = False
    # note (ratish): A failed preparation, kept until the Session's next append: the scheduler drops an error while no reader has attached, and an append comes after the reader.
    unreported_error: BaseException | None = None
    # Note (Junnan Li): The Session's chunks a pipelined renderer has not returned yet; an interrupt takes the chunks it cuts out, so their frames are dropped when they come.
    in_flight: list[ChunkWork] = field(default_factory=list)


@dataclass(frozen=True, kw_only=True)
class ChunkWork:
    session_identity: SessionIdentity
    session: SpeechSession
    start: int
    state: RendererState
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
        should_start_chunk_at_reply: bool = False,
        input_sample_rate_hz: int = SESSION_INPUT_SAMPLE_RATE_HZ,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.renderer = renderer
        self.geometry = renderer.geometry
        self.speech_sample_rate_hz = speech_sample_rate_hz
        self.input_sample_rate_hz = input_sample_rate_hz
        self.frame_samples = self.geometry.frame_samples
        self.render_lead = timeline_sample(render_lead_ms)
        self.max_output_lead = timeline_sample(max_output_lead_ms)
        self.tail = timeline_sample(tail_ms)
        self.should_start_chunk_at_reply = should_start_chunk_at_reply
        self.clock = clock
        self.sessions: dict[SessionIdentity, SpeechSession] = {}
        # Note (Junnan Li): advance, next_chunk and next_work run with the lock held.
        self.lock = threading.Lock()
        self.wake = threading.Condition(self.lock)
        self.thread: threading.Thread | None = None

    def open(self, session_identity: SessionIdentity, request: OmniRequest) -> None:
        settings = SessionSettings.from_request(request, self.renderer.avatar_settings)
        idle_picture = self.renderer.idle_picture_for(settings)
        with self.lock:
            prepared = self.renderer.prepare_state(settings)
            state = prepared.result() if prepared.done() else PREPARING
            session = SpeechSession(
                replies=ReplyTrack.at_rate(self.speech_sample_rate_hz),
                state=state,
                prepared=prepared,
                idle_picture=idle_picture,
            )
            self.sessions[session_identity] = session
            if self.thread is None:
                self.thread = threading.Thread(
                    target=(
                        self.render_sessions
                        if self.renderer.depth == 1
                        else self.pipeline_sessions
                    ),
                    name="speech-video",
                    daemon=True,
                )
                self.thread.start()
            else:
                pass
        # Note (Junnan Li): A Future already done runs a callback as it is added, so the callback, which takes the lock, is added after it.
        if state is PREPARING:
            prepared.add_done_callback(
                lambda _: self.finish_preparing(session_identity, session)
            )
        else:
            pass

    def finish_preparing(
        self, session_identity: SessionIdentity, session: SpeechSession
    ) -> None:
        error = session.prepared.exception()
        with self.lock:
            if (
                error is not None
                and session.error is None
                and self.sessions.get(session_identity) is session
            ):
                logger.error(f"preparing {session_identity} failed", exc_info=error)
                session.error = error
                # note (ratish): A chunk already taken renders from the failed preparation and reports the failure itself.
                session.unreported_error = None if session.is_rendering else error
            else:
                pass
            self.wake.notify_all()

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
            unreported, session.unreported_error = session.unreported_error, None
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
            # note (ratish): No audio follows reply.synthesized, so the rest of the reply's last chunk is silence and need not wait for the turn.done, which a graph holds for the audio's time.
            elif control_type(chunk) in (REPLY_SYNTHESIZED, TURN_DONE):
                session.replies.finish(chunk.turn)
            elif chunk.format == SESSION_CONTROL:
                pass
            else:
                raise ValueError(
                    "a speech_video node takes the user's pcm16 audio (its clock), the agent's pcm_f32le speech, and session controls"
                )
            self.advance(session)
            self.wake.notify_all()
        if unreported is not None:
            assert session.fail is not None
            session.fail(unreported)
        else:
            pass
        payload.data = {"accepted": True}
        return payload

    def control(self, session_identity: SessionIdentity, event: TimedChunk) -> None:
        if control_type(event) == INTERRUPT:
            with self.lock:
                session = self.sessions[session_identity]
                session.pending_interrupts.append(
                    (event.turn, self.user_position(session))
                )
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
            self.rewind(session, *session.pending_interrupts.pop(0))

    def rewind(self, session: SpeechSession, turn: int | None, position: int) -> None:
        replies = session.replies
        if session.cursor is None:
            replies.interrupt(turn, at=0)
            return
        else:
            heard = position // self.frame_samples * self.frame_samples
            unheard = [
                reply
                for reply in replies.replies
                if reply.start is not None
                and (turn is None or reply.turn == turn)
                and replies.end(reply) > max(heard, reply.start)
            ]
        if not unheard:
            replies.interrupt(turn, at=max(heard, session.cursor))
        elif self.renderer.can_render_again:
            # note (ratish): The client drops a cut reply's frames it has not shown and holds its last picture, so the chunk the cut falls in is rendered again with the reply ended where the user heard it end.
            cut = max(heard, min(reply.start for reply in unheard))
            back = [
                (start, state)
                for start, state in session.history
                if start + self.geometry.chunk_samples > cut
            ]
            if back:
                session.cursor, session.state = min(back, key=lambda entry: entry[0])
                session.history = [
                    entry for entry in session.history if entry[0] < session.cursor
                ]
            else:
                pass
            replies.interrupt(turn, at=max(cut, session.cursor))
        else:
            # note (ratish): No chunk of this renderer can be rendered again, so the reply ends where the user heard it end and the session goes on from the first frame that can still arrive in time; frames rendered again from the cut would come a render later, past due.
            was_on_screen = any(reply.start < heard for reply in unheard)
            replies.interrupt(
                turn, at=max(heard, min(reply.start for reply in unheard))
            )
            # note (ratish): A reply cut before its first frame has nothing left to show, so it leaves the timeline and no chunk renders for it.
            replies.replies = [
                reply
                for reply in replies.replies
                if (turn is not None and reply.turn != turn)
                or reply.start is None
                or replies.end(reply) > reply.start
            ]
            lead = self.render_lead if was_on_screen else 0
            in_time = (
                math.ceil((self.user_position(session) + lead) / self.frame_samples)
                * self.frame_samples
            )
            # note (ratish): A reply placed while the interrupt waited for a render stands a lead past the chunks rendered ahead, so it is placed again from where the session goes on.
            for reply in replies.replies:
                if reply.start is not None and reply.start >= session.cursor:
                    reply.start = None
                else:
                    pass
            session.cursor = min(session.cursor, in_time)
            session.history = []
            session.should_close_mouth = was_on_screen
            self.place(session)
        session.in_flight = [
            work for work in session.in_flight if work.start < session.cursor
        ]

    def user_position(self, session: SpeechSession) -> int:
        # note (ratish): Between packets the user's audio runs on with the clock, so a stalled uplink does not stop a reply's picture.
        return session.user_end + round(
            (self.clock() - session.user_end_at) * TIMELINE_RATE_HZ
        )

    def speaks(self, session: SpeechSession, start: int) -> bool:
        return (
            session.should_close_mouth
            or session.replies.turn_at(
                start - self.tail, self.tail + self.geometry.chunk_samples
            )
            is not None
        )

    def lead_wait_s(self, session: SpeechSession) -> float:
        """Seconds until the chunk at the cursor is within the output lead of the user's audio; not above zero once it is."""
        assert session.cursor is not None
        chunk_end = session.cursor + self.geometry.chunk_samples
        return (
            chunk_end - self.max_output_lead - self.user_position(session)
        ) / TIMELINE_RATE_HZ

    def advance(self, session: SpeechSession) -> None:
        if session.cursor is None:
            return
        else:
            self.place(session)
        if (
            session.error is not None
            or session.is_rendering
            or session.in_flight
            or session.emit is None
        ):
            return
        else:
            self.apply_interrupts(session)
        while session.cursor < session.user_end and not self.speaks(
            session, session.cursor
        ):
            self.emit_idle(session)
        upcoming = min(
            (
                reply.start
                for reply in session.replies.replies
                if reply.start is not None and reply.start > session.cursor
            ),
            default=None,
        )
        # Note (Junnan Li): The held frames up to the reply go out now, so the reply's first chunk starts on its first frame and the next one is on time.
        if (
            self.should_start_chunk_at_reply
            and upcoming is not None
            and session.replies.turn_at(
                session.cursor - self.tail, self.tail + upcoming - session.cursor
            )
            is None
        ):
            while session.cursor < upcoming:
                self.emit_idle(session)
        else:
            pass

    def emit_idle(self, session: SpeechSession) -> None:
        assert session.cursor is not None
        session.state, jpeg = self.renderer.advance_idle(session.state)
        self.emit_frame(session, session.cursor, None, jpeg)
        session.cursor += self.frame_samples

    def emit_frame(
        self, session: SpeechSession, start: int, turn: int | None, jpeg: bytes
    ) -> None:
        # Note (Junnan Li): An empty frame keeps the previous picture, so the Session's first picture cannot be one.
        if not jpeg and not session.shown:
            jpeg = session.idle_picture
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
        # note (ratish): A chunk renders no further ahead than a reply's audio is delivered, so its frames leave at the rate they show and an interrupt takes back at most the lead and the chunk it falls in.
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
        # note (ratish): An interrupt is heard at the user's position, which runs on with the clock, so a chunk that ends before it is never rendered again.
        heard = self.user_position(session)
        session.history = [
            (old, state)
            for old, state in session.history
            if old + geometry.chunk_samples > heard
        ] + [(start, session.state)]
        work = ChunkWork(
            session_identity=session_identity,
            session=session,
            start=start,
            state=session.state,
            turns=turns,
            speech=replies.window(
                start - geometry.context_samples, geometry.window_samples
            ),
        )
        session.cursor = start + geometry.chunk_samples
        session.should_close_mouth = False
        # note (ratish): A chunk taken back renders again with the same window, so a finished reply stays until no chunk still in the history reads it.
        replies.drop_finished(session.history[0][0] - geometry.context_samples)
        return work

    def is_open(self, work: ChunkWork) -> bool:
        return self.sessions.get(work.session_identity) is work.session

    def next_work(self) -> ChunkWork | None:
        for session_identity, session in list(self.sessions.items()):
            if (
                session.cursor is None
                or session.error is not None
                or session.is_rendering
                or not session.prepared.done()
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

    def renders_from(self, work: ChunkWork) -> RendererState:
        return work.session.prepared.result() if work.state is PREPARING else work.state

    def render_sessions(self) -> None:
        while (work := self.take_work()) is not None:
            try:
                state, jpegs = self.renderer.render(
                    self.renders_from(work), work.speech
                )
                with self.lock:
                    if self.is_open(work):
                        for index, turn in enumerate(work.turns):
                            self.emit_frame(
                                work.session,
                                work.start + index * self.frame_samples,
                                turn,
                                jpegs[index],
                            )
                    else:
                        pass
                    work.session.state = state
                    work.session.is_rendering = False
                    if self.is_open(work):
                        self.advance(work.session)
                    else:
                        pass
                    self.wake.notify_all()
            # Note (Junnan Li): One thread renders every Session, so an error fails the Session of its chunk and the thread serves the others.
            except Exception as error:
                # note (ratish): Only the error's text leaves the stage with the failed Session, so its traceback is logged here.
                logger.exception(f"a chunk of {work.session_identity} failed")
                self.fail_session(work, error)

    def next_submission(self) -> ChunkWork | None:
        for session_identity, session in list(self.sessions.items()):
            if (
                session.cursor is None
                or session.error is not None
                or not session.prepared.done()
            ):
                continue
            else:
                work = self.next_chunk(session_identity, session)
            if work is None:
                continue
            else:
                self.sessions[session_identity] = self.sessions.pop(session_identity)
                session.in_flight.append(work)
                return work
        return None

    def wake_renderer(self, frames: Future[list[bytes]]) -> None:
        with self.lock:
            self.wake.notify_all()

    def publish(self, work: ChunkWork, jpegs: list[bytes]) -> None:
        session = work.session
        if self.is_open(work) and any(entry is work for entry in session.in_flight):
            session.in_flight = [
                entry for entry in session.in_flight if entry is not work
            ]
            for index, turn in enumerate(work.turns):
                self.emit_frame(
                    session, work.start + index * self.frame_samples, turn, jpegs[index]
                )
            self.advance(session)
        else:
            pass

    def pipeline_sessions(self) -> None:
        # Note (Junnan Li): The renderer returns chunks in the order they were submitted, so the oldest one's frames go out first and a Session's frames stay in timeline order.
        in_flight: deque[tuple[ChunkWork, Future[list[bytes]]]] = deque()
        while True:
            submitted: list[Future[list[bytes]]] = []
            failed: list[tuple[ChunkWork, BaseException]] = []
            published = False
            with self.lock:
                while (
                    len(in_flight) < self.renderer.depth
                    and (work := self.next_submission()) is not None
                ):
                    try:
                        work.session.state, frames = self.renderer.submit(
                            self.renders_from(work), work.speech
                        )
                    except Exception as error:
                        failed.append((work, error))
                    else:
                        in_flight.append((work, frames))
                        submitted.append(frames)
                while in_flight and in_flight[0][1].done():
                    work, frames = in_flight.popleft()
                    published = True
                    try:
                        self.publish(work, frames.result())
                    except Exception as error:
                        failed.append((work, error))
                failing = []
                for work, error in failed:
                    if self.is_open(work) and work.session.error is None:
                        work.session.error = error
                        work.session.in_flight = []
                        failing.append((work, error))
                    else:
                        pass
                if not self.sessions:
                    self.thread = None
                    return
                elif not (submitted or failed or published):
                    lead_waits = [
                        self.lead_wait_s(session)
                        for session in self.sessions.values()
                        if session.cursor is not None and not session.user_ended
                    ]
                    self.wake.wait(
                        min((wait for wait in lead_waits if wait > 0), default=None)
                    )
                else:
                    pass
            # Note (Junnan Li): A Future already done runs a callback as it is added, so the callback, which takes the lock, is added after it.
            for frames in submitted:
                frames.add_done_callback(self.wake_renderer)
            for work, error in failing:
                logger.error(
                    f"a chunk of {work.session_identity} failed", exc_info=error
                )
                assert work.session.fail is not None
                work.session.fail(error)


__all__ = [
    "ChunkGeometry",
    "ChunkRenderer",
    "RendererState",
    "SessionSettings",
    "SpeechVideoHooks",
]
