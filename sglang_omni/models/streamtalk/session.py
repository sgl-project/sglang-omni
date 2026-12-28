# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from sglang_omni.models.speech_video_common.session import SessionSettings
from sglang_omni.models.speech_video_common.timeline import ReplyTrack
from sglang_omni.models.streamtalk.formats import (
    AVATAR_SETTINGS,
    FPS,
    MOTION,
    SMPLX_MOTION,
    WINDOW_FRAMES,
    block_ms,
)
from sglang_omni.models.streamtalk.loading import load_runtime
from sglang_omni.models.streamtalk.runtime import (
    WINDOW_SAMPLES,
    MotionState,
    StreamTalkRuntime,
    frame_sample,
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
from sglang_omni.scheduling.session import (
    ChunkEmitter,
    SessionContext,
    SessionHooks,
    SessionScheduler,
)
from sglang_omni.utils.device import resolve_concrete_device

logger = logging.getLogger(__name__)

# Note (Junnan Li): 3 frames at 30 fps are the shortest whole number of 16 kHz samples, so a Session's frames start on a multiple of them.
FRAME_GROUP_SAMPLES = 3 * SESSION_INPUT_SAMPLE_RATE_HZ // FPS
WARM_UP_BLOCKS = 2


@dataclass(kw_only=True)
class MotionSession:
    replies: ReplyTrack
    state: MotionState
    emit: ChunkEmitter | None = None
    fail: Callable[[BaseException], None] | None = None
    # Note (Junnan Li): The timeline sample of the Session's frame 0, set by the user's first audio.
    origin: int | None = None
    block_index: int = 0
    user_end: int = 0
    # Note (Junnan Li): Whether the last block had speech, after which the body comes to rest.
    was_speaking: bool = False
    is_input_ended: bool = False
    error: BaseException | None = None


@dataclass(frozen=True, kw_only=True)
class BlockWork:
    session_identity: SessionIdentity
    session: MotionSession
    start_ms: float
    turn: int | None
    speech: np.ndarray


class StreamTalkHooks(SessionHooks):
    """Every block of every Session, listening included, generated in order on one worker, with the user's audio as the clock."""

    def __init__(self, runtime: StreamTalkRuntime, speech_sample_rate_hz: int) -> None:
        self.runtime = runtime
        self.block_frames = runtime.block_frames
        self.lookahead_frames = runtime.lookahead_frames
        self.speech_sample_rate_hz = speech_sample_rate_hz
        self.sessions: dict[SessionIdentity, MotionSession] = {}
        # Note (Junnan Li): start_worker, place, is_ready and next_work run with the lock held.
        self.lock = threading.Lock()
        self.wake = threading.Condition(self.lock)
        self.warmed_up = threading.Event()
        self.warm_up_error: Exception | None = None
        self.worker: threading.Thread | None = None
        self.is_closing = False

    def warm_up_serving_thread(self) -> None:
        # Note (Junnan Li): A thread's first blocks pay cuBLAS and attention set-up, so the long-lived worker runs a block with a key pose and one carried on from it before the stage reports ready.
        with self.lock:
            self.start_worker(warm_up=True)
        self.warmed_up.wait()
        error = self.warm_up_error
        if error is not None:
            raise error
        else:
            pass

    def start_worker(self, *, warm_up: bool) -> None:
        if self.worker is None:
            self.worker = threading.Thread(
                target=self.generate_blocks,
                args=(warm_up,),
                name="streamtalk-motion",
                daemon=True,
            )
            self.worker.start()
        else:
            pass

    def stop_worker(self) -> None:
        with self.lock:
            self.is_closing = True
            self.wake.notify_all()
            worker = self.worker
        if worker is not None:
            worker.join()
        else:
            pass

    def open(self, session_identity: SessionIdentity, request: OmniRequest) -> None:
        settings = SessionSettings.from_request(request, AVATAR_SETTINGS)
        session = MotionSession(
            replies=ReplyTrack.at_rate(self.speech_sample_rate_hz),
            state=self.runtime.create_state(settings.seed),
        )
        with self.lock:
            self.sessions[session_identity] = session
            self.start_worker(warm_up=False)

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

    def usage(self, session_identity: SessionIdentity) -> ResourceUsage:
        with self.lock:
            return ResourceUsage(bytes=self.sessions[session_identity].replies.nbytes)

    def append(
        self, chunk: TimedChunk, payload: StagePayload, context: SessionContext
    ) -> StagePayload:
        with self.lock:
            session = self.sessions[context.session_identity]
            if chunk.format == PCM16 and isinstance(chunk.payload, bytes):
                start = round(chunk.t_start_ms * SESSION_INPUT_SAMPLE_RATE_HZ / 1000)
                session.user_end = max(
                    session.user_end, start + len(chunk.payload) // 2
                )
                if session.origin is None:
                    session.origin = start // FRAME_GROUP_SAMPLES * FRAME_GROUP_SAMPLES
                else:
                    pass
                session.is_input_ended = session.is_input_ended or chunk.eos
            elif chunk.format == PCM_F32 and isinstance(chunk.payload, bytes):
                session.replies.append(
                    chunk.turn,
                    np.frombuffer(chunk.payload, dtype="<f4"),
                    now=time.monotonic(),
                )
            elif control_type(chunk) == TURN_DONE:
                session.replies.finish(chunk.turn)
            elif chunk.format == SESSION_CONTROL:
                pass
            else:
                raise ValueError(
                    "the StreamTalk node takes the user's pcm16 audio (its clock), the agent's pcm_f32le reply audio and session controls"
                )
            self.place(session)
            self.wake.notify_all()
        payload.data = {"accepted": True}
        return payload

    def block_start(self, session: MotionSession, block_index: int) -> int:
        assert session.origin is not None
        return session.origin + frame_sample(block_index * self.block_frames)

    def window_start(self, session: MotionSession) -> int:
        """Where the speech window of the next block starts: it ends the look-ahead past the block."""
        assert session.origin is not None
        return session.origin + frame_sample(
            (session.block_index + 1) * self.block_frames
            + self.lookahead_frames
            - WINDOW_FRAMES
        )

    def place(self, session: MotionSession) -> None:
        # Note (Junnan Li): A reply starts on a block boundary so a client that holds its audio until the first motion chunk of its turn plays both together.
        if session.origin is None:
            return
        else:
            end = self.block_start(session, session.block_index)
        for reply in session.replies.replies:
            if reply.start is None:
                blocks_before = -(
                    -(end - session.origin)
                    * FPS
                    // (SESSION_INPUT_SAMPLE_RATE_HZ * self.block_frames)
                )
                reply.start = self.block_start(session, blocks_before)
            else:
                pass
            end = max(end, session.replies.end(reply))

    def control(self, session_identity: SessionIdentity, event: TimedChunk) -> None:
        if control_type(event) == INTERRUPT:
            with self.lock:
                session = self.sessions[session_identity]
                # Note (Junnan Li): Cutting at the next block to generate keeps exactly what a client playing reply audio with its motion has played.
                session.replies.interrupt(
                    event.turn,
                    at=(
                        0
                        if session.origin is None
                        else self.block_start(session, session.block_index)
                    ),
                )
                # Note (Junnan Li): A reply cut before its first block would hold its place, and the next reply would wait behind it.
                session.replies.replies = [
                    reply for reply in session.replies.replies if reply.audio.size
                ]
                self.wake.notify_all()
        else:
            pass

    def is_ready(self, session: MotionSession) -> bool:
        if session.origin is None or session.error is not None:
            return False
        else:
            start = self.block_start(session, session.block_index)
            window_end = self.window_start(session) + WINDOW_SAMPLES
            replies = session.replies.replies
        if session.user_end >= window_end:
            return True
        elif session.is_input_ended:
            return start < max(
                [session.user_end] + [session.replies.end(reply) for reply in replies]
            )
        else:
            # Note (Junnan Li): A reply's speech comes faster than it plays, so its block runs once its speech is here and its first frame is due, as does the silent block after it; an interrupt then takes back at most one block.
            return (
                session.user_end >= start
                and (
                    session.was_speaking
                    or any(session.replies.end(reply) > start for reply in replies)
                )
                and all(
                    reply.is_done or session.replies.end(reply) >= window_end
                    for reply in replies[-1:]
                )
            )

    def next_work(self) -> BlockWork | None:
        # Note (Junnan Li): Every block runs, in order, since each is seeded with the motion before it.
        for session_identity, session in list(self.sessions.items()):
            if not self.is_ready(session):
                continue
            else:
                replies = session.replies
                start = self.block_start(session, session.block_index)
                end = self.block_start(session, session.block_index + 1)
            assert session.origin is not None
            work = BlockWork(
                session_identity=session_identity,
                session=session,
                start_ms=session.origin * 1000 / SESSION_INPUT_SAMPLE_RATE_HZ
                + block_ms(session.block_index * self.block_frames),
                turn=replies.turn_at(start, end - start),
                speech=replies.window(self.window_start(session), WINDOW_SAMPLES),
            )
            session.was_speaking = any(
                reply.start is not None
                and reply.start < end
                and replies.end(reply) > start
                for reply in replies.replies
            )
            # Note (Junnan Li): Moving the Session last takes the Sessions in turn.
            self.sessions[session_identity] = self.sessions.pop(session_identity)
            session.block_index += 1
            # Note (Junnan Li): Audio that comes after its reply ran out goes on from the next block, since the blocks before it are out.
            for reply in replies.replies:
                reply.is_done = reply.is_done or replies.end(reply) < end
            replies.drop_finished(self.window_start(session))
            return work
        return None

    def warm_up(self) -> None:
        silence = np.zeros(WINDOW_SAMPLES, dtype=np.float32)
        state = self.runtime.create_state(None)
        start = time.perf_counter()
        for _ in range(WARM_UP_BLOCKS):
            state, _ = self.runtime.generate_block(state, silence)
        logger.info(
            f"streamtalk warm-up blocks: {(time.perf_counter() - start) * 1000:.1f} ms"
        )

    def take_work(self) -> BlockWork | None:
        """The next block to generate, once there is one; None when the stage stops."""
        with self.lock:
            while not self.is_closing:
                work = self.next_work()
                if work is not None:
                    return work
                else:
                    self.wake.wait()
            return None

    def generate_blocks(self, warm_up: bool) -> None:
        if warm_up:
            try:
                self.warm_up()
            # Note (Junnan Li): The stage's start waits for this thread, so a failed warm-up is raised there and the thread ends.
            except Exception as error:
                self.warm_up_error = error
                self.warmed_up.set()
                return
        else:
            pass
        self.warmed_up.set()
        while (work := self.take_work()) is not None:
            try:
                # Note (Junnan Li): Runs without the lock: only this thread touches a Session's state.
                work.session.state, rows = self.runtime.generate_block(
                    work.session.state, work.speech
                )
                with self.lock:
                    if self.sessions.get(work.session_identity) is work.session:
                        assert work.session.emit is not None
                        work.session.emit(
                            TimedChunk(
                                MOTION,
                                work.start_ms,
                                block_ms(self.block_frames),
                                0,
                                rows.tobytes(),
                                format=SMPLX_MOTION,
                                turn=work.turn,
                            )
                        )
                    else:
                        pass
            # Note (Junnan Li): One thread serves every Session, so an error in a block or in its emit fails that Session and the thread serves the others.
            except Exception as error:
                logger.exception(f"a block of {work.session_identity} failed")
                with self.lock:
                    work.session.error = error
                assert work.session.fail is not None
                work.session.fail(error)


def create_scheduler(
    *,
    checkpoint: str,
    speaker: str,
    retrieval_data: str,
    cfg_scale: float,
    seed: int,
    block_frames: int,
    speech_sample_rate_hz: int,
    max_open_sessions: int,
    prompt_motion: str | None = None,
    device: str | None = None,
    gpu_id: int | None = None,
) -> SessionScheduler:
    runtime = load_runtime(
        checkpoint=checkpoint,
        speaker=speaker,
        prompt_motion=prompt_motion,
        retrieval_data=retrieval_data,
        cfg_scale=cfg_scale,
        seed=seed,
        block_frames=block_frames,
        device=resolve_concrete_device(device, gpu_id),
    )
    hooks = StreamTalkHooks(runtime, speech_sample_rate_hz)
    scheduler = SessionScheduler(hooks, max_open_sessions=max_open_sessions)

    def shutdown() -> None:
        try:
            scheduler.release_sessions_on_scheduler_stop()
        finally:
            hooks.stop_worker()

    scheduler.shutdown_callback = shutdown
    return scheduler


__all__ = ["StreamTalkHooks", "create_scheduler"]
