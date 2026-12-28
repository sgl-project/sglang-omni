# SPDX-License-Identifier: Apache-2.0
import queue
import threading
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pytest
import yaml

from sglang_omni.config.manager import ConfigManager
from sglang_omni.models.ellsa2.formats import SMPLH_FLAME_MOTION
from sglang_omni.models.ellsa2.node import MOTION_STAGE
from sglang_omni.models.streamtalk.formats import (
    FEATURES_PER_FRAME,
    MOTION,
    RELEASE_BLOCK_FRAMES,
    SMPLX_MOTION,
    SMPLX_MOTION_PORT,
    lookahead_frames,
)
from sglang_omni.models.streamtalk.node import STREAMTALK_STAGE
from sglang_omni.models.streamtalk.runtime import WINDOW_SAMPLES
from sglang_omni.models.streamtalk.session import StreamTalkHooks
from sglang_omni.proto import OmniRequest, StagePayload
from sglang_omni.proto.session import SessionIdentity, TimedChunk
from sglang_omni.proto.streams import AUDIO, INTERRUPT, PCM16, PCM_F32, TURN_DONE
from sglang_omni.scheduling.session import SessionContext
from tests.unit_test.fixtures.session_outputs import control_chunk

UNIT_MS = 100
UNIT_SAMPLES = 1600
SPEECH_RATE_HZ = 16000
WAIT_S = 10
ROOT = Path(__file__).resolve().parents[3]
STREAMTALK_PROFILE = (
    ROOT
    / "examples/streaming_cascade/profiles/qwen3-asr-qwen3-tts-base-clone-streamtalk/launch.yaml"
)
ELLSA2_PROFILE = (
    ROOT
    / "examples/streaming_cascade/profiles/qwen3-asr-qwen3-tts-base-clone-motion/launch.yaml"
)


@dataclass(frozen=True, kw_only=True)
class State:
    seed: int | None
    blocks: int = 0
    is_failing: bool = False


class SpeechHeard:
    """Stands in for the model: records each block's state and speech window, waits for may_generate, and fails a Session whose state is failing."""

    def __init__(self, block_frames: int) -> None:
        self.block_frames = block_frames
        self.lookahead_frames = lookahead_frames(block_frames)
        self.states: list[State] = []
        self.heard: list[np.ndarray] = []
        self.generating = threading.Event()
        self.may_generate = threading.Event()
        self.may_generate.set()

    def create_state(self, seed: int | None) -> State:
        return State(seed=seed)

    def generate_block(
        self, state: State, speech: np.ndarray
    ) -> tuple[State, np.ndarray]:
        self.generating.set()
        assert self.may_generate.wait(WAIT_S)
        if state.is_failing:
            raise RuntimeError("block failed")
        else:
            self.states.append(state)
            self.heard.append(speech.copy())
        return (
            replace(state, blocks=state.blocks + 1),
            np.zeros((self.block_frames, FEATURES_PER_FRAME), dtype="<f4"),
        )


class Session:
    def __init__(
        self, hooks: StreamTalkHooks, name: str = "a", seed: int | None = None
    ) -> None:
        self.hooks = hooks
        self.identity = SessionIdentity(name)
        self.outputs: queue.Queue[TimedChunk] = queue.Queue()
        self.errors: queue.Queue[BaseException] = queue.Queue()
        hooks.open(
            self.identity,
            OmniRequest(
                None, params={} if seed is None else {"avatar": {"seed": seed}}
            ),
        )
        hooks.attach_output_stream(self.identity, self.outputs.put)
        hooks.attach_output_error_handler(self.identity, self.errors.put)
        self.context = SessionContext(
            session_identity=self.identity,
            cancelled=threading.Event(),
            emit=self.outputs.put,
        )
        self.t_ms = 0

    def append(self, chunk: TimedChunk) -> None:
        self.hooks.append(
            chunk, StagePayload("x", OmniRequest(None), None), self.context
        )

    def user(self, until_ms: int) -> None:
        while self.t_ms < until_ms:
            samples = np.zeros(UNIT_SAMPLES, dtype="<i2")
            self.append(
                TimedChunk(
                    AUDIO, self.t_ms, UNIT_MS, 0, samples.tobytes(), format=PCM16
                )
            )
            self.t_ms += UNIT_MS

    def reply(self, turn: int | None, seconds: float) -> None:
        samples = np.full(int(seconds * SPEECH_RATE_HZ), 0.5, dtype="<f4")
        self.append(
            TimedChunk(AUDIO, 0.0, 0.0, 0, samples.tobytes(), format=PCM_F32, turn=turn)
        )

    def motion(self, count: int) -> list[TimedChunk]:
        return [self.outputs.get(timeout=WAIT_S) for _ in range(count)]


def session_on(block_frames: int) -> tuple[SpeechHeard, Session]:
    model = SpeechHeard(block_frames)
    return model, Session(StreamTalkHooks(model, SPEECH_RATE_HZ))


def test_each_block_waits_for_the_user_audio_up_to_its_window_end_and_becomes_one_chunk():
    model, session = session_on(15)
    session.user(1000)
    chunks = session.motion(2)
    session.hooks.close(session.identity)
    assert [(c.modality, c.format, c.t_start_ms, c.duration_ms) for c in chunks] == [
        (MOTION, SMPLX_MOTION, 0.0, 500.0),
        (MOTION, SMPLX_MOTION, 500.0, 500.0),
    ]
    assert all(len(c.payload) == 15 * FEATURES_PER_FRAME * 4 for c in chunks)
    assert all(window.size == WINDOW_SAMPLES for window in model.heard)


def test_a_reply_starts_at_the_next_block_and_each_window_ends_at_its_block():
    model, session = session_on(15)
    session.user(1000)
    session.motion(2)
    session.reply(turn=7, seconds=1.2)
    session.user(2500)
    chunks = session.motion(3)
    session.hooks.close(session.identity)
    assert [(c.t_start_ms, c.turn) for c in chunks] == [
        (1000.0, 7),
        (1500.0, 7),
        (2000.0, 7),
    ]
    first, _, third = model.heard[2:5]
    assert not first[:-8000].any() and np.allclose(first[-8000:], 0.5)
    assert np.allclose(third[-16000:-4800], 0.5) and not third[-4800:].any()


def test_at_the_release_stride_a_block_reads_eight_frames_of_speech_past_its_end():
    model, session = session_on(RELEASE_BLOCK_FRAMES)
    session.reply(turn=1, seconds=2.0)
    session.user(2000)
    (chunk,) = session.motion(1)
    session.hooks.close(session.identity)
    assert (chunk.t_start_ms, chunk.turn) == (0.0, 1)
    assert chunk.duration_ms == pytest.approx(RELEASE_BLOCK_FRAMES * 1000 / 30)
    assert np.allclose(model.heard[0], 0.5)


def test_a_replys_block_runs_once_its_speech_is_here_and_the_next_waits_until_it_is_due():
    model, session = session_on(RELEASE_BLOCK_FRAMES)
    session.user(100)
    session.reply(turn=1, seconds=5.0)
    (first,) = session.motion(1)
    assert (first.t_start_ms, first.turn) == (0.0, 1)
    session.user(1700)
    with pytest.raises(queue.Empty):
        session.outputs.get(timeout=0.2)
    session.user(1800)
    (second,) = session.motion(1)
    session.hooks.close(session.identity)
    assert second.turn == 1
    assert np.allclose(model.heard[1], 0.5)


def test_a_short_reply_runs_once_its_turn_is_done():
    model, session = session_on(RELEASE_BLOCK_FRAMES)
    session.user(100)
    session.reply(turn=1, seconds=1.0)
    with pytest.raises(queue.Empty):
        session.outputs.get(timeout=0.2)
    session.append(control_chunk(TURN_DONE, turn=1))
    (chunk,) = session.motion(1)
    session.hooks.close(session.identity)
    assert chunk.turn == 1
    assert np.allclose(model.heard[0][:15000], 0.5)
    assert not model.heard[0][17000:].any()


def test_the_body_comes_to_rest_right_after_a_cut_reply():
    _, session = session_on(RELEASE_BLOCK_FRAMES)
    session.user(100)
    session.reply(turn=1, seconds=5.0)
    session.motion(1)
    session.user(1700)
    session.hooks.control(session.identity, control_chunk(INTERRUPT, turn=1))
    session.user(1800)
    (rest,) = session.motion(1)
    assert rest.turn is None
    session.user(3600)
    with pytest.raises(queue.Empty):
        session.outputs.get(timeout=0.2)
    session.hooks.close(session.identity)


def test_an_interrupt_cuts_the_reply_at_the_next_block():
    model, session = session_on(15)
    session.user(500)
    session.motion(1)
    session.reply(turn=7, seconds=3.0)
    session.user(900)
    assert session.motion(1)[0].turn == 7
    session.hooks.control(session.identity, control_chunk(INTERRUPT, turn=7))
    session.reply(turn=7, seconds=1.0)
    session.user(2000)
    chunks = session.motion(2)
    session.hooks.close(session.identity)
    assert [c.turn for c in chunks] == [None, None]
    assert not any(window[-8000:].any() for window in model.heard[2:])


def test_a_failing_block_fails_its_session_and_the_others_keep_moving():
    model = SpeechHeard(15)
    hooks = StreamTalkHooks(model, SPEECH_RATE_HZ)
    broken, healthy = Session(hooks, "broken"), Session(hooks, "healthy")
    hooks.sessions[broken.identity].state = State(seed=None, is_failing=True)
    broken.user(500)
    healthy.user(1000)
    assert isinstance(broken.errors.get(timeout=WAIT_S), RuntimeError)
    assert [c.t_start_ms for c in healthy.motion(2)] == [0.0, 500.0]
    assert broken.outputs.empty()


def test_the_reply_after_a_queued_one_is_cut_starts_at_the_next_block():
    """A reply cut while it waited behind another kept its place, and the next reply moved that much later than it was heard."""
    model, session = session_on(15)
    session.user(500)
    session.motion(1)
    session.reply(turn=7, seconds=3.0)
    session.motion(1)
    session.reply(turn=8, seconds=3.0)
    session.hooks.control(session.identity, control_chunk(INTERRUPT))
    session.reply(turn=9, seconds=0.5)
    session.user(2000)
    chunks = session.motion(2)
    session.hooks.close(session.identity)
    assert [c.turn for c in chunks] == [9, None]
    assert np.allclose(model.heard[2][-8000:], 0.5)


def test_a_reply_without_a_turn_is_heard_after_an_interrupt_without_a_turn():
    model, session = session_on(15)
    session.user(500)
    session.motion(1)
    session.reply(turn=None, seconds=3.0)
    session.user(900)
    session.motion(1)
    session.hooks.control(session.identity, control_chunk(INTERRUPT))
    session.reply(turn=None, seconds=0.5)
    session.user(2000)
    session.motion(2)
    session.hooks.close(session.identity)
    assert np.allclose(model.heard[2][-8000:], 0.5)
    assert not model.heard[3][-8000:].any()


def test_reply_audio_that_comes_after_its_reply_ran_out_goes_on_from_the_next_block():
    model, session = session_on(15)
    session.reply(turn=7, seconds=0.25)
    session.user(1000)
    session.motion(2)
    session.reply(turn=7, seconds=0.5)
    session.user(1500)
    chunks = session.motion(1)
    session.hooks.close(session.identity)
    assert [(c.t_start_ms, c.turn) for c in chunks] == [(1000.0, 7)]
    assert np.allclose(model.heard[2][-8000:], 0.5)


def test_after_the_input_ends_blocks_run_through_the_reply():
    _, session = session_on(15)
    session.reply(turn=1, seconds=1.2)
    session.user(200)
    session.append(TimedChunk(AUDIO, session.t_ms, 0.0, 0, b"", format=PCM16, eos=True))
    chunks = session.motion(3)
    session.hooks.close(session.identity)
    assert [(c.t_start_ms, c.turn) for c in chunks] == [
        (0.0, 1),
        (500.0, 1),
        (1000.0, 1),
    ]


def test_a_block_that_ends_after_its_session_closed_reaches_no_session():
    model = SpeechHeard(15)
    model.may_generate.clear()
    hooks = StreamTalkHooks(model, SPEECH_RATE_HZ)
    closed = Session(hooks, seed=3)
    closed.user(500)
    assert model.generating.wait(WAIT_S)
    hooks.close(closed.identity)
    reopened = Session(hooks, seed=4)
    model.may_generate.set()
    reopened.user(1000)
    chunks = reopened.motion(2)
    hooks.close(reopened.identity)
    assert [c.t_start_ms for c in chunks] == [0.0, 500.0]
    assert closed.outputs.empty() and reopened.outputs.empty()
    assert model.states == [State(seed=3), State(seed=4), State(seed=4, blocks=1)]


def test_a_failed_warm_up_is_raised_where_the_stage_waits_for_it():
    class NoMemory(SpeechHeard):
        def create_state(self, seed: int | None) -> State:
            return State(seed=seed, is_failing=True)

    with pytest.raises(RuntimeError, match="block failed"):
        StreamTalkHooks(NoMemory(15), SPEECH_RATE_HZ).warm_up_serving_thread()


def test_the_worker_runs_from_the_warm_up_until_the_stage_stops():
    model = SpeechHeard(15)
    hooks = StreamTalkHooks(model, SPEECH_RATE_HZ)
    hooks.warm_up_serving_thread()
    worker = hooks.worker
    assert worker is not None and worker.is_alive()
    assert [state.blocks for state in model.states] == [0, 1]
    hooks.stop_worker()
    assert not worker.is_alive()


def test_the_profile_is_the_motion_profile_with_streamtalk_as_its_motion_node():
    streamtalk = yaml.safe_load(STREAMTALK_PROFILE.read_text())
    ellsa2 = yaml.safe_load(ELLSA2_PROFILE.read_text())
    assert streamtalk.pop("model_path") == str(
        STREAMTALK_PROFILE.parent.relative_to(ROOT)
    )
    ellsa2.pop("model_path")
    # Note (Junnan Li): A short reply's block runs on its turn's end, which the ELLSA 2 node does not read.
    streamtalk["session_nodes"]["motion"]["inputs"].remove("tts:session")
    for profile, stage, format in (
        (streamtalk, STREAMTALK_STAGE, SMPLX_MOTION),
        (ellsa2, MOTION_STAGE, SMPLH_FLAME_MOTION),
    ):
        profile["stages"].pop(stage)
        assert profile["session_nodes"]["motion"].pop("stages") == [stage]
        assert profile["session_publish"].pop("motion") == [format]
    assert streamtalk == ellsa2

    config = ConfigManager.from_file(str(STREAMTALK_PROFILE)).config
    assert SMPLX_MOTION_PORT in config.session_ports().plugin_output
    assert config.session_graph().nodes["motion"].stages == (STREAMTALK_STAGE,)
