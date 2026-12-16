# SPDX-License-Identifier: Apache-2.0

import threading
from dataclasses import dataclass

import numpy as np
import pytest
from scipy.signal import resample_poly

from sglang_omni.models.speech_video_common.session import (
    ChunkGeometry,
    ChunkRenderer,
    RendererState,
    SpeechVideoHooks,
)
from sglang_omni.models.speech_video_common.timeline import TimedTrack
from sglang_omni.proto import OmniRequest, StagePayload
from sglang_omni.proto.session import SessionIdentity, TimedChunk
from sglang_omni.proto.streams import AUDIO, PCM16, PCM_F32
from sglang_omni.scheduling.session import SessionContext
from tests.unit_test.fixtures.session_outputs import WAIT_S

SPEECH_RATE_HZ = 24000
USER_LEVEL = 1000
GEOMETRY = ChunkGeometry(
    fps=25,
    chunk_frames=5,
    context_samples=1600,
    lookahead_samples=640,
    listen_samples=3200,
)


@dataclass(frozen=True, kw_only=True)
class CountedState(RendererState):
    chunks: int


class ListeningRenderer(ChunkRenderer):
    geometry = GEOMETRY
    idle_picture = b"idle-picture"

    def __init__(self) -> None:
        self.listens: list[np.ndarray] = []
        self.speeches: list[np.ndarray] = []

    def create_state(self) -> CountedState:
        return CountedState(chunks=0)

    def render(
        self, state: RendererState, speech: np.ndarray
    ) -> tuple[CountedState, list[bytes]]:
        raise AssertionError(
            "a renderer that listens is always handed the user's audio"
        )

    def render_listening(
        self, state: RendererState, speech: np.ndarray, listen: np.ndarray
    ) -> tuple[CountedState, list[bytes]]:
        assert isinstance(state, CountedState)
        self.speeches.append(speech.copy())
        self.listens.append(listen.copy())
        return CountedState(chunks=state.chunks + 1), [
            f"c{state.chunks}:{k}".encode() for k in range(GEOMETRY.chunk_frames)
        ]


class Session:
    def __init__(self, hooks: SpeechVideoHooks, name: str = "session") -> None:
        self.hooks = hooks
        self.identity = SessionIdentity(name)
        self.outputs: list[TimedChunk] = []
        self.changed = threading.Condition()
        self.context = SessionContext(
            session_identity=self.identity, cancelled=threading.Event(), emit=self.emit
        )
        hooks.open(self.identity, OmniRequest(None))
        hooks.attach_output_error_handler(self.identity, self.fail)
        hooks.attach_output_stream(self.identity, self.emit)

    def emit(self, chunk: TimedChunk) -> None:
        with self.changed:
            self.outputs.append(chunk)
            self.changed.notify_all()

    def fail(self, error: BaseException) -> None:
        raise AssertionError(f"the Session failed: {error}")

    def wait_outputs(self, count: int) -> None:
        with self.changed:
            assert self.changed.wait_for(
                lambda: len(self.outputs) >= count, timeout=WAIT_S
            )

    def append(self, chunk: TimedChunk) -> None:
        self.hooks.append(
            chunk, StagePayload("x", OmniRequest(None), None), self.context
        )

    def user(
        self,
        t_ms: float,
        ms: float = 200,
        *,
        level: int = USER_LEVEL,
        eos: bool = False,
    ) -> None:
        pcm = np.full(int(ms * 16), level, dtype="<i2").tobytes()
        self.append(TimedChunk(AUDIO, t_ms, ms, 0, pcm, format=PCM16, eos=eos))

    def speech(self, ms: float) -> None:
        pcm = np.full(int(ms * SPEECH_RATE_HZ / 1000), 0.5, dtype="<f4").tobytes()
        self.append(TimedChunk(AUDIO, 0, ms, 0, pcm, format=PCM_F32, turn=1))


class Clock:
    now = 100.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def listening(clock):
    renderer = ListeningRenderer()
    hooks = SpeechVideoHooks(
        renderer,
        SPEECH_RATE_HZ,
        render_lead_ms=80,
        max_output_lead_ms=1000,
        clock=clock,
    )
    session = Session(hooks)
    yield renderer, session
    hooks.close(session.identity)
    if hooks.thread is not None:
        hooks.thread.join(WAIT_S)
    else:
        pass


def test_a_listening_renderer_renders_while_the_agent_is_silent_and_hears_the_user_up_to_a_render_lead_before_each_chunk(
    listening,
):
    renderer, session = listening
    session.user(0)
    session.wait_outputs(10)
    # Note (Junnan Li): With a render lead of 80 ms, the chunk at 200 ms hears the user from -80 to 120 ms, and the one at 400 ms waits for 320 ms.
    assert len(renderer.listens) == 2
    assert [chunk.payload for chunk in session.outputs[:10]] == [
        f"c{chunk}:{k}".encode() for chunk in range(2) for k in range(5)
    ]
    assert not renderer.listens[0].any()
    assert not renderer.listens[1][:1280].any()
    assert np.allclose(renderer.listens[1][1280:], USER_LEVEL / 32768)
    assert not any(speech.any() for speech in renderer.speeches)
    session.user(200)
    session.wait_outputs(15)
    assert len(renderer.listens) == 3
    assert np.allclose(renderer.listens[2], USER_LEVEL / 32768)


def test_a_chunk_of_a_reply_waits_for_the_user_audio_it_hears(listening):
    """The reply's audio is all there, so only the user's audio can hold its chunks back, and none may hear silence in its place."""
    renderer, session = listening
    session.user(0)
    session.wait_outputs(10)
    session.speech(2000)
    for t_ms in range(200, 1400, 200):
        for packet_ms in range(t_ms, t_ms + 200, 20):
            session.user(packet_ms, 20)
        session.wait_outputs(t_ms // 40 + 10)
    assert len(renderer.listens) == 8
    assert any(speech.any() for speech in renderer.speeches)
    for listen in renderer.listens[2:]:
        assert np.allclose(listen, USER_LEVEL / 32768)


def test_a_reply_goes_on_one_chunk_after_the_users_audio_stalls(listening, clock):
    renderer, session = listening
    session.user(0)
    session.wait_outputs(10)
    session.speech(2000)
    # Note (Junnan Li): The chunk at 400 ms hears the user up to 320 ms, and 200 ms have arrived.
    clock.now += 0.3
    session.speech(20)
    assert len(renderer.listens) == 2
    clock.now += 0.03
    session.speech(20)
    session.wait_outputs(15)
    assert len(renderer.listens) == 3
    assert np.allclose(renderer.listens[2][:1280], USER_LEVEL / 32768)
    assert not renderer.listens[2][1280:].any()


def test_a_listening_renderer_stops_where_the_users_audio_ends(listening):
    renderer, session = listening
    session.user(0)
    session.wait_outputs(10)
    session.user(200, 300, eos=True)
    session.wait_outputs(15)
    with session.hooks.lock:
        assert session.hooks.next_work() is None
    assert len(renderer.listens) == 3


def test_a_session_that_falls_behind_goes_on_from_its_newest_chunk(listening):
    """Two seconds of the user's audio arrive while one chunk renders, so the chunks before the newest hold the picture."""
    renderer, session = listening
    started, proceed = threading.Event(), threading.Event()
    render_listening = renderer.render_listening

    def slow(state, speech, listen):
        started.set()
        assert proceed.wait(WAIT_S)
        return render_listening(state, speech, listen)

    renderer.render_listening = slow
    session.user(0, 20)
    assert started.wait(WAIT_S)
    session.user(20, 1980)
    proceed.set()
    session.wait_outputs(55)
    assert [chunk.t_start_ms for chunk in session.outputs] == [
        40.0 * index for index in range(55)
    ]
    assert [bool(chunk.payload) for chunk in session.outputs] == (
        [True] * 5 + [False] * 45 + [True] * 5
    )
    assert len(renderer.listens) == 2


TIMED_SPEECH = "timed_speech"


def test_a_full_duplex_models_speech_and_the_user_are_heard_over_the_same_window():
    """A chunk waits for the model's speech past its end and then hears both sides at their own stamps, with no turn and no delay between them."""
    renderer = ListeningRenderer()
    renderer.geometry = ChunkGeometry(
        fps=25,
        chunk_frames=5,
        context_samples=1600,
        lookahead_samples=640,
        listen_samples=1600 + 3200 + 640,
    )
    hooks = SpeechVideoHooks(
        renderer,
        SPEECH_RATE_HZ,
        render_lead_ms=80,
        max_output_lead_ms=1000,
        timed_speech_format=TIMED_SPEECH,
        clock=lambda: 100.0,
    )
    session = Session(hooks)

    def unit(index: int, *, eos: bool = False) -> None:
        session.user(index * 80, 80, level=index + 1, eos=eos)
        pcm = np.full(1920, 100 * (index + 1), dtype="<i2").tobytes()
        session.append(
            TimedChunk(
                AUDIO,
                index * 80,
                80,
                index,
                {"text": "", "pcm": pcm},
                format=TIMED_SPEECH,
                eos=eos,
            )
        )

    for index in range(2):
        unit(index)
    with hooks.lock:
        assert hooks.next_work() is None
    unit(2)
    session.wait_outputs(5)
    unit(3)
    unit(4)
    unit(5, eos=True)
    session.wait_outputs(15)
    with hooks.lock:
        assert hooks.next_work() is None
    hooks.close(session.identity)
    assert [chunk.t_start_ms for chunk in session.outputs] == [
        40.0 * index for index in range(15)
    ]
    assert all(chunk.turn is None and chunk.payload for chunk in session.outputs)
    user = np.repeat(np.arange(1, 7), 1280) / 32768
    for chunk, listen in enumerate(renderer.listens):
        heard = np.zeros(1600 + user.size + 3200)
        heard[1600 : 1600 + user.size] = user
        assert np.allclose(listen, heard[chunk * 3200 : chunk * 3200 + 5440])
    # Note (Junnan Li): The middle of each unit is past the resampling filter's reach of its edges.
    middles = renderer.speeches[0][1600 + 640 :: 1280]
    assert np.allclose(middles, np.array([100, 200, 300]) / 32768, atol=2e-4)


def test_the_user_audio_heard_in_pieces_and_trimmed_is_the_whole_audio_resampled_once():
    """A listen window must not depend on how the user's audio arrived or how much of it was already let go."""
    rng = np.random.default_rng(0)
    native = rng.standard_normal(24000).astype(np.float32)
    whole = resample_poly(native, 2, 3).astype(np.float32)
    track = TimedTrack.at_rate(24000)
    for start, end in ((0, 7001), (7001, 15000), (15000, 24000)):
        track.write(start, native[start:end])
    windows = np.concatenate([track.window(low, 3200) for low in range(0, 16000, 3200)])
    assert np.allclose(windows, whole, atol=1e-5)
    before = track.window(9600, 3200)
    track.drop_before(9600)
    assert track.first > 0
    assert np.array_equal(track.window(9600, 3200), before)
    assert not track.window(-3200, 3200).any()
