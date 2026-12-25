# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import logging
import math
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass, field

import numpy as np
from pydantic import TypeAdapter, ValidationError

from sglang_omni.models.speech_video_common.formats import JPEG_FRAME, VIDEO
from sglang_omni.models.speech_video_common.timeline import (
    TIMELINE_RATE_HZ,
    ReplyTrack,
    TimedTrack,
    timeline_sample,
)
from sglang_omni.proto.avatar import (
    MAX_AVATAR_PROMPT_CHARACTERS,
    MAX_AVATAR_SEED,
    AvatarGuidance,
    AvatarNoise,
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

AVATAR_GUIDANCE = TypeAdapter(AvatarGuidance)
AVATAR_NOISE = TypeAdapter(AvatarNoise)
# Note (Junnan Li): A chunk waiting behind the one that renders is caught up by rendering both; a Session with more waiting does not keep real time.
MAX_WAITING_CHUNKS = 1


def pcm16_samples(pcm: bytes) -> np.ndarray:
    return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768


@dataclass(frozen=True)
class ChunkGeometry:
    fps: int
    chunk_frames: int
    context_samples: int
    lookahead_samples: int
    # Note (Junnan Li): A renderer that listens reads this much of the user's audio up to a render lead before each chunk, the last of it that has arrived when the chunk has to start, and renders every chunk, the agent speaking or not.
    listen_samples: int = 0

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
    # Note (Junnan Li): The names of a picture and a background the stage was started with.
    portrait: str | None = None
    background: str | None = None
    guidance: AvatarGuidance | None = None
    noise: AvatarNoise | None = None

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
            pass
        names = {
            name: avatar[name] for name in ("portrait", "background") if name in avatar
        }
        for name, value in names.items():
            if not isinstance(value, str):
                raise ValueError(f"avatar.{name} must be text")
            else:
                pass
        try:
            guidance = (
                AVATAR_GUIDANCE.validate_python(avatar["guidance"])
                if "guidance" in avatar
                else None
            )
            noise = (
                AVATAR_NOISE.validate_python(avatar["noise"])
                if "noise" in avatar
                else None
            )
        except ValidationError as error:
            raise ValueError(f"avatar guidance or noise: {error}") from error
        return cls(
            image=image,
            prompt=prompt,
            seed=seed,
            guidance=guidance,
            noise=noise,
            **names,
        )


@dataclass(frozen=True, kw_only=True)
class ChunkInput:
    """What one chunk renders from."""

    state: RendererState
    speech: np.ndarray
    # note (ratish): The listen_samples of the user's audio that end a render lead before the chunk, or the chunk's own window of it beside a full-duplex model; None for a renderer whose geometry does not listen.
    listen: np.ndarray | None


class ChunkRenderer:
    """One model's renderer behind the speech video session."""

    geometry: ChunkGeometry
    idle_picture: bytes
    # note (ratish): False for a model that keeps its own memory of the chunks before, which a state handed back cannot restore.
    can_render_again: bool = True
    avatar_settings: tuple[AvatarSetting, ...] = ()
    # Note (Junnan Li): Above 1, the chunks of different Sessions that are ready together render in one render_batch.
    max_batch_size: int = 1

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

    def render_batch(
        self, chunks: list[ChunkInput]
    ) -> list[tuple[RendererState, list[bytes]]]:
        """As render, for chunks of different Sessions at once; a renderer whose geometry listens overrides it to read each chunk's listen."""
        assert all(chunk.listen is None for chunk in chunks)
        return [self.render(chunk.state, chunk.speech) for chunk in chunks]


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
    listening: TimedTrack | None = None
    # Note (Junnan Li): A full-duplex model's speech, which plays at its own stamps with its silence in it, in place of replies.
    speaking: TimedTrack | None = None
    speech_end: int = 0
    speech_ended: bool = False


@dataclass(frozen=True, kw_only=True)
class ChunkWork:
    session_identity: SessionIdentity
    session: SpeechSession
    start: int
    state: RendererState
    turns: list[int | None]
    speech: np.ndarray
    listen: np.ndarray | None = None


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
        timed_speech_format: str | None = None,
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
        # Note (Junnan Li): The format of a full-duplex model's speech, {"pcm": PCM16} units stamped on the Session's input timeline.
        self.timed_speech_format = timed_speech_format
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
                listening=(
                    TimedTrack.at_rate(self.input_sample_rate_hz)
                    if self.geometry.listen_samples
                    else None
                ),
                speaking=(
                    None
                    if self.timed_speech_format is None
                    else TimedTrack.at_rate(self.speech_sample_rate_hz)
                ),
            )
            self.sessions[session_identity] = session
            if self.thread is None:
                self.thread = threading.Thread(
                    target=self.render_sessions, name="speech-video", daemon=True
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
            return ResourceUsage(
                bytes=session.replies.nbytes
                + sum(
                    track.audio.nbytes
                    for track in (session.listening, session.speaking)
                    if track is not None
                )
            )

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
                if session.listening is not None:
                    session.listening.write(start, pcm16_samples(chunk.payload))
                else:
                    pass
                if session.cursor is None:
                    session.cursor = (
                        timeline_sample(chunk.t_start_ms)
                        // self.frame_samples
                        * self.frame_samples
                    )
                else:
                    pass
            elif session.speaking is not None and (
                chunk.format == self.timed_speech_format
            ):
                start = round(chunk.t_start_ms * self.speech_sample_rate_hz / 1000)
                samples = pcm16_samples(chunk.payload["pcm"])
                session.speaking.write(start, samples)
                session.speech_end = max(
                    session.speech_end,
                    session.speaking.resampler.timeline_samples(start + samples.size),
                )
                session.speech_ended = session.speech_ended or chunk.eos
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
        if session.listening is None:
            # Note (Junnan Li): The render lead is the first chunk's render budget, so a reply's first frame comes on time.
            end = session.cursor + self.render_lead
        else:
            # Note (Junnan Li): The chunk at the cursor of a Session that listens starts its render lead early whether or not a reply speaks in it.
            end = max(session.cursor, session.user_end + self.render_lead)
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

    def user_position(self, session: SpeechSession) -> int:
        # note (ratish): Between packets the user's audio runs on with the clock, so a stalled uplink does not stop a reply's picture.
        return session.user_end + round(
            (self.clock() - session.user_end_at) * TIMELINE_RATE_HZ
        )

    def speaks(self, session: SpeechSession, start: int) -> bool:
        if session.speaking is not None:
            return not session.speech_ended or start < session.speech_end
        else:
            pass
        return (
            session.should_close_mouth
            or self.listens(session, start)
            or session.replies.turn_at(
                start - self.tail, self.tail + self.geometry.chunk_samples
            )
            is not None
        )

    def listens(self, session: SpeechSession, start: int) -> bool:
        """Whether a chunk renders to react to the user although no reply speaks in it."""
        if session.listening is None:
            return False
        elif session.user_ended:
            return start < session.user_end
        else:
            return start - self.render_lead <= session.user_end

    def listen_end(self, session: SpeechSession, start: int) -> int:
        """Where the user's audio a chunk hears ends."""
        if session.speaking is None:
            return start - self.render_lead
        else:
            # Note (Junnan Li): A chunk of a full-duplex model waits for the model's speech after it, and the user's audio of that time has arrived by then.
            return start + self.geometry.chunk_samples + self.geometry.lookahead_samples

    def waiting_chunks(self, session: SpeechSession) -> int:
        """How many chunks after the one at the cursor have all they render from."""
        if session.speaking is None:
            arrived = session.user_end
        else:
            arrived = session.speech_end
        return (
            arrived - self.listen_end(session, session.cursor)
        ) // self.geometry.chunk_samples

    def lead_wait_s(self, session: SpeechSession) -> float:
        """Seconds until the chunk at the cursor is within the output lead of the user's audio, and a chunk that listens has the audio it hears; not above zero once it is."""
        assert session.cursor is not None
        chunk_samples = self.geometry.chunk_samples
        due = session.cursor + chunk_samples - self.max_output_lead
        heard_end = self.listen_end(session, session.cursor)
        if session.listening is not None and session.user_end < heard_end:
            # Note (Junnan Li): What a chunk hears must not depend on when packets arrive, so it waits for them; a stalled uplink holds a reply's picture for one chunk, then the missing audio is silence.
            due = max(due, heard_end + chunk_samples)
        else:
            pass
        return (due - self.user_position(session)) / TIMELINE_RATE_HZ

    def advance(self, session: SpeechSession) -> None:
        if session.cursor is None:
            return
        else:
            self.place(session)
        if session.error is not None or session.is_rendering or session.emit is None:
            return
        else:
            self.apply_interrupts(session)
        # Note (Junnan Li): A Session that listens renders without a pause, so one that falls behind never catches up by itself: it goes on from its newest chunk and holds the picture for the others.
        if (
            session.listening is not None
            and not session.user_ended
            and self.waiting_chunks(session) > MAX_WAITING_CHUNKS
        ):
            for _ in range(self.waiting_chunks(session)):
                # note (ratish): A client times a reply from the first frame that names it, so a held chunk's frames carry the turns its rendered frames would.
                for turn in self.frame_turns(session, session.cursor):
                    self.emit_frame(session, session.cursor, turn, b"")
                    session.cursor += self.frame_samples
        else:
            pass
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

    def frame_turns(self, session: SpeechSession, start: int) -> list[int | None]:
        """The turn each frame of the chunk at start carries."""
        replies = session.replies
        # Note (Junnan Li): A frame after a reply carries its turn, so a client that drops the reply drops the frame too.
        turns = []
        turn = replies.turn_at(start - self.tail, self.tail)
        for frame in range(
            start, start + self.geometry.chunk_samples, self.frame_samples
        ):
            playing = replies.turn_at(frame, self.frame_samples)
            turn = turn if playing is None else playing
            # note (ratish): The frames of a cut reply are dropped on their way to the client, and the frames that close its mouth have to arrive.
            turns.append(None if turn in replies.interrupted_turns else turn)
        return turns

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
        elif (
            session.speaking is not None
            and not session.speech_ended
            and session.speech_end < until
        ):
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
        turns = self.frame_turns(session, start)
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
            speech=(replies if session.speaking is None else session.speaking).window(
                start - geometry.context_samples, geometry.window_samples
            ),
            listen=(
                None
                if session.listening is None
                else session.listening.window(
                    self.listen_end(session, start) - geometry.listen_samples,
                    geometry.listen_samples,
                )
            ),
        )
        session.cursor = start + geometry.chunk_samples
        session.should_close_mouth = False
        # note (ratish): A chunk taken back renders again with the same window, so a finished reply stays until no chunk still in the history reads it.
        replies.drop_finished(session.history[0][0] - geometry.context_samples)
        if session.listening is not None:
            session.listening.drop_before(
                self.listen_end(session, session.history[0][0])
                - geometry.listen_samples
            )
        else:
            pass
        if session.speaking is not None:
            session.speaking.drop_before(
                session.history[0][0] - geometry.context_samples
            )
        else:
            pass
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

    def take_works(self) -> list[ChunkWork]:
        """The next chunk and, up to the renderer's batch size, the other Sessions' that are ready too; empty once no Session is open."""
        work = self.take_work()
        if work is None:
            return []
        else:
            works = [work]
        with self.lock:
            while (
                len(works) < self.renderer.max_batch_size
                and (work := self.next_work()) is not None
            ):
                works.append(work)
        return works

    def chunk_input(self, work: ChunkWork) -> ChunkInput:
        return ChunkInput(
            state=self.renders_from(work), speech=work.speech, listen=work.listen
        )

    def publish(
        self, work: ChunkWork, rendered: tuple[RendererState, list[bytes]] | None
    ) -> None:
        """Emits a chunk's frames and goes on with its Session; a chunk no batch rendered renders alone first."""
        try:
            if rendered is None:
                (rendered,) = self.renderer.render_batch([self.chunk_input(work)])
            else:
                pass
            state, jpegs = rendered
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

    def render_together(
        self, works: list[ChunkWork]
    ) -> list[tuple[RendererState, list[bytes]] | None]:
        try:
            return self.renderer.render_batch(
                [self.chunk_input(work) for work in works]
            )
        # Note (Junnan Li): An error of a batch does not say whose chunk raised it, so each renders alone and only that Session fails.
        except Exception:
            logger.exception(f"a batch of {len(works)} chunks failed")
            return [None] * len(works)

    def render_sessions(self) -> None:
        while works := self.take_works():
            rendered = self.render_together(works) if len(works) > 1 else [None]
            for work, chunk in zip(works, rendered, strict=True):
                self.publish(work, chunk)


__all__ = [
    "ChunkGeometry",
    "ChunkInput",
    "ChunkRenderer",
    "RendererState",
    "SessionSettings",
    "SpeechVideoHooks",
]
