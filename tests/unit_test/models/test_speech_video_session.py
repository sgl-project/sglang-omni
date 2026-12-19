# SPDX-License-Identifier: Apache-2.0

import base64
import io
import threading
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass

import numpy as np
import pytest
from PIL import Image
from scipy.signal import resample_poly

from sglang_omni.models.speech_video_common.formats import JPEG_FRAME, VIDEO
from sglang_omni.models.speech_video_common.session import (
    ChunkGeometry,
    ChunkRenderer,
    RendererState,
    SessionSettings,
    SpeechVideoHooks,
)
from sglang_omni.models.speech_video_common.timeline import ReplyTrack
from sglang_omni.proto import OmniRequest, StagePayload
from sglang_omni.proto.avatar import MAX_AVATAR_IMAGE_BYTES
from sglang_omni.proto.session import SessionIdentity, TimedChunk
from sglang_omni.proto.streams import (
    AUDIO,
    INTERRUPT,
    PCM16,
    PCM_F32,
    REPLY_SYNTHESIZED,
    TURN_DONE,
)
from sglang_omni.scheduling.session import SessionContext
from tests.unit_test.fixtures.session_outputs import WAIT_S, control_chunk

SPEECH_RATE_HZ = 24000
IDLE = b"idle-picture"
GEOMETRY = ChunkGeometry(
    fps=25, chunk_frames=5, context_samples=1600, lookahead_samples=640
)


@dataclass(frozen=True, kw_only=True)
class ScriptedState(RendererState):
    first_frame: int


class ScriptedRenderer(ChunkRenderer):
    geometry = GEOMETRY
    idle_picture = IDLE
    avatar_settings = ("image", "prompt", "seed")

    def __init__(self) -> None:
        self.windows: list[np.ndarray] = []
        self.first_frames: list[int] = []
        self.gate = threading.Event()
        self.gate.set()
        self.rendering = threading.Event()
        self.error: Exception | None = None

    def create_state(self) -> ScriptedState:
        return ScriptedState(first_frame=0)

    def render(
        self, state: RendererState, speech: np.ndarray
    ) -> tuple[ScriptedState, list[bytes]]:
        assert isinstance(state, ScriptedState)
        self.windows.append(speech.copy())
        self.first_frames.append(state.first_frame)
        self.rendering.set()
        self.gate.wait()
        if self.error is not None:
            error, self.error = self.error, None
            raise error
        else:
            pass
        call = len(self.windows)
        return ScriptedState(first_frame=state.first_frame + GEOMETRY.chunk_frames), [
            f"w{call}:{k}".encode() for k in range(GEOMETRY.chunk_frames)
        ]


class Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


class Session:
    def __init__(
        self, hooks, name: str = "session", params: dict[str, object] | None = None
    ) -> None:
        self.hooks = hooks
        self.identity = SessionIdentity(name)
        self.outputs: list[TimedChunk] = []
        self.errors: list[BaseException] = []
        self.broken = False
        self.changed = threading.Condition()
        self.context = SessionContext(
            session_identity=self.identity, cancelled=threading.Event(), emit=self.emit
        )
        hooks.open(self.identity, OmniRequest(None, params=params or {}))
        hooks.attach_output_error_handler(self.identity, self.fail)
        hooks.attach_output_stream(self.identity, self.emit)

    def emit(self, chunk: TimedChunk) -> None:
        if self.broken:
            raise RuntimeError("the output stream closed")
        else:
            pass
        with self.changed:
            self.outputs.append(chunk)
            self.changed.notify_all()

    def fail(self, error: BaseException) -> None:
        with self.changed:
            self.errors.append(error)
            self.changed.notify_all()

    def wait_for(self, condition) -> None:
        with self.changed:
            assert self.changed.wait_for(condition, timeout=WAIT_S)

    def wait_outputs(self, count: int) -> None:
        self.wait_for(lambda: len(self.outputs) >= count)

    def append(self, chunk: TimedChunk) -> None:
        self.hooks.append(
            chunk, StagePayload("x", OmniRequest(None), None), self.context
        )

    def user(self, t_ms: float, ms: float = 200, eos: bool = False) -> None:
        pcm = np.full(int(ms * 16), 1000, dtype="<i2").tobytes()
        self.append(TimedChunk(AUDIO, t_ms, ms, 0, pcm, format=PCM16, eos=eos))

    def speech(self, ms: float, turn: int | None, value: float = 0.5) -> None:
        pcm = np.full(int(ms * SPEECH_RATE_HZ / 1000), value, dtype="<f4").tobytes()
        self.append(TimedChunk(AUDIO, 0, ms, 0, pcm, format=PCM_F32, turn=turn))

    def turn_done(self, turn: int) -> None:
        self.append(control_chunk(TURN_DONE, turn=turn))

    def synthesized(self, turn: int) -> None:
        self.append(control_chunk(REPLY_SYNTHESIZED, turn=turn))

    def timeline(self) -> list[tuple[float, int | None]]:
        return [(chunk.t_start_ms, chunk.turn) for chunk in self.outputs]


def stop(hooks, renderer: ScriptedRenderer) -> None:
    renderer.gate.set()
    for session in list(hooks.sessions):
        hooks.close(session)
    if hooks.thread is not None:
        hooks.thread.join(WAIT_S)
    else:
        pass


def video_hooks(renderer, clock=None) -> SpeechVideoHooks:
    return SpeechVideoHooks(
        renderer,
        SPEECH_RATE_HZ,
        render_lead_ms=80,
        max_output_lead_ms=1000,
        clock=clock or Clock(),
    )


@pytest.fixture
def video():
    renderer = ScriptedRenderer()
    clock = Clock()
    session = Session(video_hooks(renderer, clock))
    yield renderer, session, clock
    stop(session.hooks, renderer)


def test_idle_frames_and_speech_share_the_session_cursor(video, monkeypatch) -> None:
    renderer, session, _ = video

    def advance_idle(state: ScriptedState) -> tuple[ScriptedState, bytes]:
        return (
            ScriptedState(first_frame=state.first_frame + 1),
            f"idle:{state.first_frame}".encode(),
        )

    monkeypatch.setattr(renderer, "advance_idle", advance_idle)
    session.user(0)
    session.wait_outputs(5)
    assert [chunk.payload for chunk in session.outputs] == [
        b"idle:0",
        b"idle:1",
        b"idle:2",
        b"idle:3",
        b"idle:4",
    ]
    assert session.timeline() == [(40 * k, None) for k in range(5)]
    assert not renderer.windows
    session.speech(500, turn=1)
    session.wait_outputs(15)
    assert renderer.first_frames == [5, 10]
    session.turn_done(1)
    session.wait_outputs(20)
    session.user(800)
    session.wait_outputs(25)
    assert session.outputs[20].payload == b"idle:20"
    assert session.timeline()[20:] == [(800 + 40 * k, None) for k in range(5)]


def test_while_the_agent_is_silent_the_node_publishes_held_frames_after_one_idle_picture(
    video,
):
    renderer, session, _ = video
    session.user(0)
    session.user(200)
    session.wait_outputs(10)
    assert session.timeline() == [(40 * k, None) for k in range(10)]
    assert all(
        chunk.modality == VIDEO and chunk.format == JPEG_FRAME
        for chunk in session.outputs
    )
    assert [chunk.payload for chunk in session.outputs] == [IDLE] + [b""] * 9
    assert renderer.windows == []


class PicturedRenderer(ScriptedRenderer):
    def idle_picture_for(self, settings: SessionSettings) -> bytes:
        return IDLE if settings.prompt is None else settings.prompt.encode()


def test_a_sessions_first_picture_is_its_own_idle_picture():
    """A Session's first picture is the one its renderer gives for the Session's settings, not the stage's."""
    renderer = PicturedRenderer()
    hooks = video_hooks(renderer)
    own = Session(hooks, "own", params={"avatar": {"prompt": "own-picture"}})
    plain = Session(hooks, "plain")
    try:
        own.user(0)
        plain.user(0)
        own.wait_outputs(5)
        plain.wait_outputs(5)
        assert [chunk.payload for chunk in own.outputs] == [b"own-picture"] + [b""] * 4
        assert [chunk.payload for chunk in plain.outputs] == [IDLE] + [b""] * 4
    finally:
        stop(hooks, renderer)


def test_a_reply_starts_a_render_lead_past_the_cursor_and_its_chunks_render_ahead_once_their_audio_is_in(
    video,
):
    renderer, session, _ = video
    session.user(0)
    session.wait_outputs(5)
    session.speech(500, turn=1)
    session.wait_outputs(15)
    # Note (Junnan Li): The reply starts at 280 ms, the 200 ms cursor plus the 80 ms lead.
    assert session.timeline() == [(40 * k, None) for k in range(5)] + [
        (200 + 40 * k, None if k < 2 else 1) for k in range(10)
    ]
    assert [chunk.payload for chunk in session.outputs[5:10]] == [
        f"w1:{k}".encode() for k in range(5)
    ]
    # Note (Junnan Li): The window is 100 ms of context, the chunk and 40 ms of look-ahead, with the reply from 280 ms.
    first = renderer.windows[0]
    assert first.size == GEOMETRY.window_samples
    assert not first[: 1600 + 1280 - 40].any()
    assert np.allclose(first[1600 + 1280 + 40 :], 0.5, atol=0.02)
    # Note (Junnan Li): The third chunk reads to 840 ms, past the reply's end at 780 ms, so it waits for the turn to end.
    assert len(renderer.windows) == 2
    session.turn_done(1)
    session.wait_outputs(20)
    assert [turn for _, turn in session.timeline()[15:]] == [1] * 5
    assert renderer.first_frames == [0, 5, 10]
    session.user(400)
    session.user(600)
    session.user(800)
    session.wait_outputs(25)
    assert session.timeline()[20:] == [(800 + 40 * k, None) for k in range(5)]
    assert all(chunk.payload == b"" for chunk in session.outputs[20:])


def test_a_reply_shorter_than_a_chunk_starts_once_its_audio_went_quiet_and_renders_by_its_deadline(
    video,
):
    renderer, session, clock = video
    session.user(0)
    session.wait_outputs(5)
    session.speech(100, turn=1)
    session.user(200)
    session.wait_outputs(10)
    assert renderer.windows == []
    clock.now += 0.2
    session.user(400)
    session.wait_outputs(15)
    # Note (Junnan Li): Placed at 480 ms and rendered once the user's audio reaches the chunk, though the turn is not done.
    assert session.timeline()[10:] == [
        (400 + 40 * k, None if k < 2 else 1) for k in range(5)
    ]
    assert len(renderer.windows) == 1


def test_a_reply_shorter_than_a_chunk_starts_when_its_audio_is_reported_whole(video):
    """A reply.synthesized places a reply shorter than a chunk at once, before any turn.done."""
    renderer, session, _ = video
    session.user(0)
    session.wait_outputs(5)
    session.speech(100, turn=1)
    session.synthesized(1)
    session.wait_outputs(10)
    assert session.timeline()[5:] == [
        (200 + 40 * k, None if k < 2 else 1) for k in range(5)
    ]
    assert len(renderer.windows) == 1


def test_a_replys_last_chunk_renders_when_its_audio_is_reported_whole_and_the_turn_done_after_it_changes_nothing(
    video,
):
    """The chunk that reads past a reply's end waits for audio that may still come until reply.synthesized says none does; the turn.done that follows renders nothing more."""
    renderer, session, _ = video
    session.user(0)
    session.wait_outputs(5)
    session.speech(500, turn=1)
    session.wait_outputs(15)
    assert len(renderer.windows) == 2
    session.synthesized(1)
    session.wait_outputs(20)
    assert [turn for _, turn in session.timeline()[15:]] == [1] * 5
    session.turn_done(1)
    session.user(400)
    session.user(600)
    session.user(800)
    session.wait_outputs(25)
    assert session.timeline()[20:] == [(800 + 40 * k, None) for k in range(5)]
    assert renderer.first_frames == [0, 5, 10]


def test_an_interrupt_before_a_replys_first_frame_renders_its_chunk_again_without_the_reply(
    video,
):
    renderer, session, _ = video
    renderer.gate.clear()
    session.user(0)
    session.wait_outputs(5)
    session.speech(2000, turn=1)
    assert renderer.rendering.wait(WAIT_S)
    session.hooks.control(session.identity, control_chunk(INTERRUPT, turn=1))
    session.user(200)
    renderer.gate.set()
    session.wait_outputs(15)
    assert session.timeline()[5:] == [
        (200 + 40 * k, None if k < 2 else 1) for k in range(5)
    ] + [(200 + 40 * k, None) for k in range(5)]
    assert [chunk.payload for chunk in session.outputs[10:]] == [
        f"w2:{k}".encode() for k in range(5)
    ]
    assert not renderer.windows[1].any()
    session.user(400)
    session.wait_outputs(20)
    assert len(renderer.windows) == 2
    assert all(chunk.payload == b"" for chunk in session.outputs[15:])


def test_an_interrupt_inside_a_chunk_renders_that_chunk_again_with_the_reply_ended_where_it_was_heard(
    video,
):
    """A reply cut while one of its chunks is on screen has that chunk rendered again, silent from the cut on, once."""
    renderer, session, _ = video
    session.user(0)
    session.wait_outputs(5)
    session.speech(2000, turn=1)
    session.wait_outputs(30)
    session.user(200, ms=120)
    session.hooks.control(session.identity, control_chunk(INTERRUPT, turn=1))
    session.wait_outputs(35)
    assert session.timeline()[30:] == [(200 + 40 * k, None) for k in range(5)]
    assert [chunk.payload for chunk in session.outputs[30:]] == [
        f"w6:{k}".encode() for k in range(5)
    ]
    assert renderer.first_frames[-1] == 0
    again = renderer.windows[-1]
    assert np.allclose(again[2880 + 40 : 3520 - 40], 0.5, atol=0.02)
    assert not again[3520:].any()
    session.hooks.control(session.identity, control_chunk(INTERRUPT, turn=1))
    assert session.hooks.sessions[session.identity].cursor == 6400
    assert len(renderer.windows) == 6


def test_a_second_interrupt_waiting_with_the_first_leaves_the_reply_ended_where_it_was_heard(
    video,
):
    """Two interrupts that wait for one render end the reply where the user heard it end, not at the chunk's start."""
    renderer, session, clock = video
    session.user(0)
    session.wait_outputs(5)
    session.speech(2000, turn=1)
    session.wait_outputs(30)
    renderer.rendering.clear()
    renderer.gate.clear()
    session.user(200)
    assert renderer.rendering.wait(WAIT_S)
    clock.now += 0.12
    session.hooks.control(session.identity, control_chunk(INTERRUPT, turn=1))
    session.hooks.control(session.identity, control_chunk(INTERRUPT, turn=1))
    renderer.gate.set()
    session.wait_outputs(40)
    assert session.timeline()[35:] == [(400 + 40 * k, None) for k in range(5)]
    again = renderer.windows[-1]
    assert np.allclose(again[40 : 3520 - 40], 0.5, atol=0.02)
    assert not again[3520:].any()


def test_the_chunk_after_a_cut_closes_the_mouth_with_frames_that_carry_no_turn():
    """With a tail, the chunk after the one a reply is cut in renders too, and its frames carry no turn, so no layer drops them with the reply."""
    renderer = ScriptedRenderer()
    hooks = SpeechVideoHooks(
        renderer,
        SPEECH_RATE_HZ,
        render_lead_ms=80,
        max_output_lead_ms=1000,
        tail_ms=200,
        clock=Clock(),
    )
    session = Session(hooks)
    try:
        session.user(0)
        session.wait_outputs(5)
        session.speech(2000, turn=1)
        session.wait_outputs(30)
        session.user(200, ms=120)
        hooks.control(session.identity, control_chunk(INTERRUPT, turn=1))
        session.wait_outputs(40)
        assert session.timeline()[30:] == [(200 + 40 * k, None) for k in range(10)]
        assert not renderer.windows[-1][320 + 40 :].any()
        session.user(320, ms=480)
        session.wait_outputs(45)
        assert len(renderer.windows) == 7
        assert all(chunk.payload == b"" for chunk in session.outputs[40:])
    finally:
        stop(hooks, renderer)


def test_a_finished_replys_audio_is_dropped_once_the_user_is_past_its_chunks(video):
    """While the user's audio is stalled, a reply whose chunks the user is past is dropped when the next one renders."""
    renderer, session, clock = video
    session.user(0)
    session.wait_outputs(5)
    session.speech(400, turn=1)
    session.turn_done(1)
    session.wait_outputs(20)
    clock.now += 5
    session.speech(500, turn=2)
    session.wait_outputs(25)
    replies = session.hooks.sessions[session.identity].replies.replies
    assert [reply.turn for reply in replies] == [2]


def test_a_chunk_rendered_again_after_an_interrupt_keeps_the_reply_that_ended_in_it(
    video,
):
    """A reply cut right after another one ends has their shared chunk rendered again with the earlier reply's audio."""
    renderer, session, _ = video
    renderer.gate.clear()
    session.user(0)
    session.wait_outputs(5)
    session.speech(200, turn=1)
    session.turn_done(1)
    assert renderer.rendering.wait(WAIT_S)
    session.speech(2000, turn=2, value=0.25)
    renderer.gate.set()
    session.wait_outputs(30)
    session.user(200, ms=160)
    session.hooks.control(session.identity, control_chunk(INTERRUPT, turn=2))
    session.wait_outputs(35)
    assert session.timeline()[30:] == [(400 + 40 * k, 1) for k in range(5)]
    assert renderer.first_frames[-1] == 5
    again = renderer.windows[-1]
    assert np.allclose(again[40 : 2880 - 40], 0.5, atol=0.02)
    assert not again[2880:].any()


def test_an_interrupt_takes_back_the_chunks_rendered_ahead_and_the_next_reply_starts_where_the_client_is(
    video,
):
    renderer, session, _ = video
    session.user(0)
    session.wait_outputs(5)
    session.speech(2000, turn=1)
    # note (ratish): The reply (280-2280 ms) has all its audio. The one second output lead lets five chunks render ahead of the user's 200 ms, to 1200 ms, and a sixth once the user's audio reaches 400 ms.
    session.wait_outputs(30)
    session.user(200)
    session.wait_outputs(35)
    session.hooks.control(session.identity, control_chunk(INTERRUPT, turn=1))
    assert session.hooks.sessions[session.identity].cursor == 6400
    session.speech(500, turn=2)
    session.wait_outputs(45)
    assert session.timeline()[35:] == [
        (400 + 40 * k, None if k < 2 else 2) for k in range(10)
    ]
    assert renderer.first_frames[-2] == renderer.first_frames[1] == 5


class GoingOnRenderer(ScriptedRenderer):
    """A renderer whose model keeps its own memory, so no chunk of it renders again."""

    can_render_again = False


def test_a_renderer_that_cannot_render_again_goes_on_from_the_lead_past_an_interrupt():
    """A reply cut on screen ends where it was heard, and one chunk renders from the first frame the lead allows, from the state the renderer has now."""
    renderer = GoingOnRenderer()
    session = Session(video_hooks(renderer))
    try:
        session.user(0)
        session.wait_outputs(5)
        session.speech(2000, turn=1)
        session.wait_outputs(30)
        session.user(200, ms=120)
        session.hooks.control(session.identity, control_chunk(INTERRUPT, turn=1))
        session.wait_outputs(35)
        assert session.timeline()[30:] == [(400 + 40 * k, None) for k in range(5)]
        assert renderer.first_frames[-1] == 25
        closing = renderer.windows[-1]
        assert not closing[320 + 40 :].any()
        session.user(320, ms=480)
        session.wait_outputs(40)
        assert len(renderer.windows) == 6
        assert all(chunk.payload == b"" for chunk in session.outputs[35:])
    finally:
        stop(session.hooks, renderer)


def test_an_interrupt_ends_both_replies_of_a_turn_for_a_renderer_that_cannot_render_again():
    """A turn's reply on screen ends where it was heard and its second reply, not yet shown, leaves the timeline."""
    renderer = GoingOnRenderer()
    session = Session(video_hooks(renderer))
    try:
        session.user(0)
        session.wait_outputs(5)
        session.speech(400, turn=1)
        session.turn_done(1)
        session.speech(400, turn=1)
        session.wait_outputs(25)
        session.user(200, ms=120)
        session.hooks.control(session.identity, control_chunk(INTERRUPT, turn=1))
        session.wait_outputs(30)
        track = session.hooks.sessions[session.identity].replies
        assert [(reply.start, track.length(reply)) for reply in track.replies] == [
            (280 * 16, 40 * 16)
        ]
    finally:
        stop(session.hooks, renderer)


def test_a_reply_cut_before_it_was_on_screen_leaves_the_next_reply_its_usual_start():
    """A renderer that cannot render again takes the cursor back to the user's audio, so the next reply starts one lead past it and no chunk renders for the cut one."""
    renderer = GoingOnRenderer()
    hooks = reply_start_hooks(renderer)
    session = Session(hooks)
    try:
        renderer.gate.clear()
        session.user(0)
        session.wait_outputs(5)
        session.speech(2000, turn=1)
        assert renderer.rendering.wait(WAIT_S)
        hooks.control(session.identity, control_chunk(INTERRUPT, turn=1))
        renderer.gate.set()
        session.wait_outputs(12)
        session.speech(500, turn=2)
        session.wait_outputs(19)
        assert session.timeline()[12:19] == [(200, None), (240, None)] + [
            (280 + 40 * k, 2) for k in range(5)
        ]
        first = renderer.windows[1]
        assert not first[:1600].any()
        assert np.allclose(first[1600 + 40 :], 0.5, atol=0.02)
    finally:
        stop(hooks, renderer)


def test_a_reply_that_arrives_while_an_interrupt_waits_for_a_render_starts_from_where_the_session_goes_on():
    """A reply placed past a chunk being rendered is placed again once the interrupt takes the cursor back, so it starts one lead past the user's audio."""
    renderer = GoingOnRenderer()
    hooks = reply_start_hooks(renderer)
    session = Session(hooks)
    try:
        renderer.gate.clear()
        session.user(0)
        session.wait_outputs(5)
        session.speech(2000, turn=1)
        assert renderer.rendering.wait(WAIT_S)
        hooks.control(session.identity, control_chunk(INTERRUPT, turn=1))
        session.speech(500, turn=2)
        replies = hooks.sessions[session.identity].replies.replies
        assert [reply.start for reply in replies if reply.turn == 2] == [2280 * 16]
        renderer.gate.set()
        session.wait_outputs(19)
        assert [reply.start for reply in replies if reply.turn == 2] == [280 * 16]
        assert session.timeline()[14:19] == [(280 + 40 * k, 2) for k in range(5)]
    finally:
        stop(hooks, renderer)


def test_a_reply_renders_no_further_ahead_than_the_output_lead_and_goes_on_with_the_clock():
    renderer = ScriptedRenderer()
    clock = Clock()
    hooks = video_hooks(renderer, clock)
    ahead = Session(hooks, "ahead")
    other = Session(hooks, "other")
    try:
        ahead.user(0)
        ahead.wait_outputs(5)
        ahead.speech(2000, turn=1)
        ahead.wait_outputs(30)
        other.user(0)
        other.speech(500, turn=1)
        other.turn_done(1)
        other.wait_outputs(20)
        assert len(ahead.outputs) == 30
        clock.now += 0.2
        ahead.wait_outputs(35)
        assert ahead.timeline()[30:] == [(1200 + 40 * k, 1) for k in range(5)]
    finally:
        stop(hooks, renderer)


def test_a_chunk_the_renderer_fails_fails_its_session_alone_and_the_renderer_serves_on(
    caplog,
):
    renderer = ScriptedRenderer()
    hooks = video_hooks(renderer)
    failed = Session(hooks, "failed")
    try:
        renderer.error = RuntimeError("out of memory")
        failed.user(0)
        failed.speech(500, turn=1)
        failed.wait_for(lambda: failed.errors)
        assert isinstance(failed.errors[0], RuntimeError)
        assert "out of memory" in caplog.text and "Traceback" in caplog.text
        assert [chunk.payload for chunk in failed.outputs] == [IDLE] + [b""] * 4
        other = Session(hooks, "other")
        other.user(0)
        other.speech(500, turn=1)
        other.wait_outputs(10)
        assert other.outputs[5].payload == b"w2:0"
        assert other.errors == []
    finally:
        stop(hooks, renderer)


def test_a_session_whose_output_fails_fails_alone_and_the_renderer_serves_on():
    renderer = ScriptedRenderer()
    hooks = video_hooks(renderer)
    broken = Session(hooks, "broken")
    try:
        broken.user(0)
        broken.wait_outputs(5)
        broken.broken = True
        broken.speech(500, turn=1)
        broken.wait_for(lambda: broken.errors)
        assert isinstance(broken.errors[0], RuntimeError)
        other = Session(hooks, "other")
        other.user(0)
        other.speech(500, turn=1)
        other.wait_outputs(10)
        assert other.outputs[5].payload == b"w2:0"
    finally:
        stop(hooks, renderer)


def test_an_interrupt_without_a_turn_cuts_the_replies_that_arrived_and_not_later_ones():
    track = ReplyTrack.at_rate(16000)
    track.append(None, np.ones(500, dtype=np.float32), now=0)
    track.interrupt(None, at=0)
    assert track.replies == []
    track.append(None, np.ones(500, dtype=np.float32), now=1)
    assert [track.length(reply) for reply in track.replies] == [500]


def test_an_interrupted_turns_later_audio_is_dropped_even_before_its_first_audio():
    track = ReplyTrack.at_rate(16000)
    track.interrupt(3, at=0)
    track.append(3, np.ones(500, dtype=np.float32), now=0)
    track.append(4, np.ones(500, dtype=np.float32), now=0)
    assert [reply.turn for reply in track.replies] == [4]


def test_windows_of_a_24_khz_reply_join_as_one_resampling_of_the_whole_reply():
    rng = np.random.default_rng(0)
    whole = rng.standard_normal(24 * 2000).astype(np.float32)
    track = ReplyTrack.at_rate(24000)
    track.append(1, whole, now=0)
    track.replies[0].start = 0
    reference = resample_poly(whole, 2, 3)
    for start in range(0, 32000 - 3200, 3200):
        window = track.window(start, 3200)
        assert np.abs(window - reference[start : start + 3200]).max() < 1e-4


def reply_start_hooks(renderer, tail_ms: float = 0.0) -> SpeechVideoHooks:
    return SpeechVideoHooks(
        renderer,
        SPEECH_RATE_HZ,
        render_lead_ms=80,
        max_output_lead_ms=1000,
        tail_ms=tail_ms,
        should_start_chunk_at_reply=True,
        clock=Clock(),
    )


def test_a_replys_first_chunk_starts_on_its_first_frame_when_the_chunk_is_longer_than_the_lead():
    """With should_start_chunk_at_reply, the held frames up to a reply placed 80 ms past the cursor go out at once and its 200 ms chunks start at the reply."""
    renderer = ScriptedRenderer()
    hooks = reply_start_hooks(renderer)
    session = Session(hooks)
    try:
        session.user(0)
        session.wait_outputs(5)
        session.speech(500, turn=1)
        session.wait_outputs(17)
        reply = hooks.sessions[session.identity].replies.replies[0]
        assert reply.start == 280 * 16
        assert session.timeline()[:17] == [(40 * k, None) for k in range(7)] + [
            (280 + 40 * k, 1) for k in range(10)
        ]
        assert [chunk.payload for chunk in session.outputs[5:12]] == [b"", b""] + [
            f"w1:{k}".encode() for k in range(5)
        ]
        first = renderer.windows[0]
        assert not first[:1600].any()
        assert np.allclose(first[1600 + 40 :], 0.5, atol=0.02)
    finally:
        stop(hooks, renderer)


def replies_after_a_short_one(tail_ms: float) -> tuple[ScriptedRenderer, Session]:
    """A 200 ms reply placed at 280 ms, then a long one that arrives while the first one's chunk renders and is placed at 560 ms, 80 ms past its end."""
    renderer = ScriptedRenderer()
    session = Session(reply_start_hooks(renderer, tail_ms))
    renderer.gate.clear()
    session.user(0)
    session.wait_outputs(5)
    session.speech(200, turn=1)
    session.turn_done(1)
    assert renderer.rendering.wait(WAIT_S)
    session.speech(2000, turn=2)
    renderer.gate.set()
    session.wait_outputs(17)
    return renderer, session


def test_a_reply_after_a_silent_gap_starts_a_chunk_of_its_own():
    renderer, session = replies_after_a_short_one(tail_ms=0)
    try:
        session.wait_outputs(19)
        assert session.timeline()[12:19] == [(480, None), (520, None)] + [
            (560 + 40 * k, 2) for k in range(5)
        ]
        assert [chunk.payload for chunk in session.outputs[12:19]] == [b"", b""] + [
            f"w2:{k}".encode() for k in range(5)
        ]
    finally:
        stop(session.hooks, renderer)


def test_a_reply_within_the_tail_of_the_one_before_goes_on_in_its_chunk():
    """The frames after a reply close its mouth, so a reply that starts within its tail is rendered in the chunk the tail starts."""
    renderer, session = replies_after_a_short_one(tail_ms=200)
    try:
        assert session.timeline()[12:17] == [(480, 1), (520, 1)] + [
            (560 + 40 * k, 2) for k in range(3)
        ]
        assert renderer.first_frames[:2] == [0, 5]
    finally:
        stop(session.hooks, renderer)


class PreparingRenderer(ScriptedRenderer):
    """A renderer whose Sessions' first state is the Future the test completes."""

    def __init__(self) -> None:
        super().__init__()
        self.prepared: Future[RendererState] = Future()
        self.settings: list[SessionSettings] = []

    def prepare_state(self, settings: SessionSettings) -> Future[RendererState]:
        self.settings.append(settings)
        return self.prepared


def test_a_session_opens_before_its_first_state_is_prepared_and_its_first_chunk_waits_for_it():
    renderer = PreparingRenderer()
    session = Session(video_hooks(renderer))
    try:
        session.user(0)
        session.wait_outputs(5)
        session.speech(500, turn=1)
        assert renderer.windows == []
        renderer.prepared.set_result(ScriptedState(first_frame=7))
        session.wait_outputs(10)
        assert [chunk.payload for chunk in session.outputs[5:10]] == [
            f"w1:{k}".encode() for k in range(5)
        ]
        assert renderer.first_frames[0] == 7
    finally:
        stop(session.hooks, renderer)


def picture_bytes(image_format: str) -> bytes:
    output = io.BytesIO()
    Image.new("RGB", (8, 8), "red").save(output, format=image_format)
    return output.getvalue()


def test_a_sessions_avatar_reaches_its_renderer_from_the_request():
    """The request's avatar is a setting of the Session, its image's data as bytes or base64 text; a request without one leaves the renderer's defaults."""
    renderer = PreparingRenderer()
    hooks = video_hooks(renderer)
    png, jpeg = picture_bytes("PNG"), picture_bytes("JPEG")
    try:
        hooks.open(
            SessionIdentity("bytes"),
            OmniRequest(
                None,
                params={
                    "avatar": {
                        "image": {"media_type": "image/png", "data": png},
                        "seed": 7,
                    }
                },
            ),
        )
        hooks.open(
            SessionIdentity("text"),
            OmniRequest(
                None,
                params={
                    "avatar": {
                        "image": {
                            "media_type": "image/jpeg",
                            "data": base64.b64encode(jpeg).decode("ascii"),
                        },
                        "prompt": "a person talking",
                    }
                },
            ),
        )
        hooks.open(SessionIdentity("default"), OmniRequest(None))
        assert renderer.settings == [
            SessionSettings(image=png, seed=7),
            SessionSettings(image=jpeg, prompt="a person talking"),
            SessionSettings(),
        ]
    finally:
        stop(hooks, renderer)


@pytest.mark.parametrize(
    "avatar",
    [
        pytest.param({"image": picture_bytes("PNG")}, id="image_not_an_object"),
        pytest.param(
            {"image": {"media_type": "image/png", "data": "%%%%"}}, id="not_base64"
        ),
        pytest.param(
            {"image": {"media_type": "image/png", "data": b"not a picture"}},
            id="not_an_image",
        ),
        pytest.param(
            {"image": {"media_type": "image/gif", "data": picture_bytes("GIF")}},
            id="gif",
        ),
        pytest.param(
            {"image": {"media_type": "image/jpeg", "data": picture_bytes("PNG")}},
            id="png_named_jpeg",
        ),
        pytest.param(
            {
                "image": {
                    "media_type": "image/png",
                    "data": bytes(MAX_AVATAR_IMAGE_BYTES + 1),
                }
            },
            id="over_limit",
        ),
        pytest.param({"prompt": 3}, id="prompt_not_text"),
        pytest.param({"seed": -1}, id="negative_seed"),
        pytest.param({"seed": True}, id="seed_not_integer"),
        pytest.param({"seed": 2**64}, id="seed_past_generator_range"),
        pytest.param({"prompt": "a" * 2001}, id="prompt_too_long"),
        pytest.param("portrait.png", id="not_an_object"),
    ],
)
def test_a_session_whose_avatar_is_malformed_is_refused_at_its_open(avatar):
    with pytest.raises(ValueError, match="avatar"):
        SessionSettings.from_request(
            OmniRequest(None, params={"avatar": avatar}), ("image", "prompt", "seed")
        )


def shaped_picture(width: int, height: int) -> dict[str, object]:
    output = io.BytesIO()
    Image.new("RGB", (width, height)).save(output, format="PNG")
    return {"media_type": "image/png", "data": output.getvalue()}


@pytest.mark.parametrize("size", [(401, 100), (100, 401), (4000, 25)])
def test_an_avatar_picture_with_one_side_over_4_times_the_other_is_refused_at_its_open(
    size,
):
    """A picture a stage would scale to many times its own size to cover its frame is refused by its shape, inside the byte and pixel limits."""
    with pytest.raises(ValueError, match="longer side"):
        SessionSettings.from_request(
            OmniRequest(None, params={"avatar": {"image": shaped_picture(*size)}}),
            ("image",),
        )


def test_an_avatar_picture_with_one_side_4_times_the_other_is_taken():
    image = shaped_picture(400, 100)
    settings = SessionSettings.from_request(
        OmniRequest(None, params={"avatar": {"image": image}}), ("image",)
    )
    assert settings.image == image["data"]


def test_a_session_that_sets_an_avatar_field_its_stage_does_not_render_by_is_refused_at_its_open():
    """A stage that renders by no avatar field refuses a Session that sets a valid picture, and opens one that sets no avatar."""
    renderer = ScriptedRenderer()
    renderer.avatar_settings = ()
    hooks = video_hooks(renderer)
    try:
        with pytest.raises(ValueError, match="'image'"):
            hooks.open(
                SessionIdentity("pictured"),
                OmniRequest(
                    None,
                    params={
                        "avatar": {
                            "image": {
                                "media_type": "image/png",
                                "data": picture_bytes("PNG"),
                            }
                        }
                    },
                ),
            )
        assert SessionIdentity("pictured") not in hooks.sessions
        hooks.open(SessionIdentity("plain"), OmniRequest(None))
        assert list(hooks.sessions) == [SessionIdentity("plain")]
    finally:
        stop(hooks, renderer)


def test_a_failed_preparation_fails_its_session_at_its_next_audio():
    """A preparation that fails is reported with the Session's next audio, when a reader is there to take the error, and no chunk renders."""
    renderer = PreparingRenderer()
    session = Session(video_hooks(renderer))
    try:
        renderer.prepared.set_exception(RuntimeError("no portrait"))
        assert session.errors == []
        session.user(0)
        assert [str(error) for error in session.errors] == ["no portrait"]
        session.speech(500, turn=1)
        session.user(200)
        assert len(session.errors) == 1
        assert renderer.windows == [] and session.outputs == []
    finally:
        stop(session.hooks, renderer)


class HeldFuture(Future):
    """A Future whose done callbacks the test runs, and whose result the render thread waits for until the test lets it go."""

    def __init__(self) -> None:
        super().__init__()
        self.callbacks: list[Callable[[Future[RendererState]], None]] = []
        self.is_taken = threading.Event()
        self.is_released = threading.Event()

    def add_done_callback(self, fn: Callable[[Future[RendererState]], None]) -> None:
        self.callbacks.append(fn)

    def result(self, timeout: float | None = None) -> RendererState:
        self.is_taken.set()
        assert self.is_released.wait(WAIT_S)
        return super().result(timeout)


def test_a_preparation_that_fails_as_its_first_chunk_is_taken_is_reported_once():
    """The failure reaches the Session once when the preparation's callback and an append both run between the render thread taking the first chunk and failing on it."""
    renderer = PreparingRenderer()
    renderer.prepared = HeldFuture()
    session = Session(video_hooks(renderer))
    try:
        session.user(0)
        session.speech(500, turn=1)
        renderer.prepared.set_exception(RuntimeError("no portrait"))
        session.user(200)
        assert renderer.prepared.is_taken.wait(WAIT_S)
        for callback in renderer.prepared.callbacks:
            callback(renderer.prepared)
        session.user(300)
        assert session.errors == []
        renderer.prepared.is_released.set()
        session.wait_for(lambda: len(session.errors) == 1)
        session.user(400)
        assert [str(error) for error in session.errors] == ["no portrait"]
    finally:
        stop(session.hooks, renderer)


def test_a_first_chunk_rendered_again_after_an_interrupt_renders_from_the_prepared_state():
    renderer = PreparingRenderer()
    session = Session(video_hooks(renderer))
    try:
        renderer.gate.clear()
        session.user(0)
        session.wait_outputs(5)
        session.speech(2000, turn=1)
        renderer.prepared.set_result(ScriptedState(first_frame=7))
        assert renderer.rendering.wait(WAIT_S)
        session.hooks.control(session.identity, control_chunk(INTERRUPT, turn=1))
        session.user(200)
        renderer.gate.set()
        session.wait_outputs(15)
        assert renderer.first_frames[:2] == [7, 7]
        assert not renderer.windows[1].any()
    finally:
        stop(session.hooks, renderer)


class PipelinedRenderer(ScriptedRenderer):
    """A renderer with two chunks in flight, whose chunks' frames come back when the test finishes them."""

    depth = 2

    def __init__(self) -> None:
        super().__init__()
        self.pending: list[tuple[int, Future[list[bytes]]]] = []
        self.submitted = threading.Condition()

    def submit(
        self, state: RendererState, speech: np.ndarray
    ) -> tuple[ScriptedState, Future[list[bytes]]]:
        assert isinstance(state, ScriptedState)
        self.windows.append(speech.copy())
        self.first_frames.append(state.first_frame)
        frames: Future[list[bytes]] = Future()
        with self.submitted:
            self.pending.append((len(self.windows), frames))
            self.submitted.notify_all()
        return (
            ScriptedState(first_frame=state.first_frame + GEOMETRY.chunk_frames),
            frames,
        )

    def wait_submitted(self, count: int) -> None:
        with self.submitted:
            assert self.submitted.wait_for(
                lambda: len(self.pending) >= count, timeout=WAIT_S
            )

    def finish(self, index: int) -> None:
        call, frames = self.pending[index]
        frames.set_result(
            [f"w{call}:{k}".encode() for k in range(GEOMETRY.chunk_frames)]
        )


@pytest.fixture
def pipelined():
    renderer = PipelinedRenderer()
    session = Session(video_hooks(renderer))
    yield renderer, session
    stop(session.hooks, renderer)


def test_a_pipelined_renderer_has_up_to_its_depth_of_chunks_in_flight_and_their_frames_go_out_in_order(
    pipelined,
):
    renderer, session = pipelined
    session.user(0)
    session.wait_outputs(5)
    session.speech(2000, turn=1)
    renderer.wait_submitted(2)
    assert len(renderer.pending) == 2
    assert renderer.first_frames == [0, 5]
    renderer.finish(1)
    renderer.finish(0)
    session.wait_outputs(15)
    assert session.timeline()[5:15] == [
        (200 + 40 * k, None if k < 2 else 1) for k in range(10)
    ]
    assert [chunk.payload for chunk in session.outputs[5:15]] == [
        f"w{call}:{k}".encode() for call in (1, 2) for k in range(5)
    ]
    renderer.wait_submitted(3)


def test_an_interrupt_drops_the_frames_of_the_chunks_in_flight_it_cuts_and_renders_them_again(
    pipelined,
):
    """The chunks in flight when an interrupt cuts them are not published when they come back; the cut chunk renders again from its state."""
    renderer, session = pipelined
    session.user(0)
    session.wait_outputs(5)
    session.speech(2000, turn=1)
    renderer.wait_submitted(2)
    session.hooks.control(session.identity, control_chunk(INTERRUPT, turn=1))
    renderer.finish(0)
    renderer.finish(1)
    renderer.wait_submitted(3)
    assert renderer.first_frames == [0, 5, 0]
    assert not renderer.windows[2].any()
    renderer.finish(2)
    session.wait_outputs(10)
    assert session.timeline()[5:10] == [(200 + 40 * k, None) for k in range(5)]
    assert [chunk.payload for chunk in session.outputs[5:]] == [
        f"w3:{k}".encode() for k in range(5)
    ]


class GoingOnPipelinedRenderer(PipelinedRenderer):
    can_render_again = False


def test_an_interrupt_drops_the_chunks_in_flight_past_where_a_renderer_that_cannot_render_again_goes_on():
    """The chunk in flight before the first frame still in time is published, the one after it is dropped, and the next chunk goes on from the state the renderer has now."""
    renderer = GoingOnPipelinedRenderer()
    session = Session(video_hooks(renderer))
    try:
        session.user(0)
        session.wait_outputs(5)
        session.speech(2000, turn=1)
        renderer.wait_submitted(2)
        session.user(200, ms=120)
        session.hooks.control(session.identity, control_chunk(INTERRUPT, turn=1))
        renderer.finish(0)
        renderer.finish(1)
        renderer.wait_submitted(3)
        assert renderer.first_frames == [0, 5, 10]
        renderer.finish(2)
        session.wait_outputs(15)
        assert session.timeline()[10:] == [(400 + 40 * k, None) for k in range(5)]
        assert [chunk.payload for chunk in session.outputs[5:]] == [
            f"w{call}:{k}".encode() for call in (1, 3) for k in range(5)
        ]
    finally:
        stop(session.hooks, renderer)


def test_a_chunk_a_pipelined_renderer_fails_fails_its_session(pipelined):
    renderer, session = pipelined
    session.user(0)
    session.wait_outputs(5)
    session.speech(500, turn=1)
    renderer.wait_submitted(1)
    renderer.pending[0][1].set_exception(RuntimeError("out of memory"))
    session.wait_for(lambda: session.errors)
    assert str(session.errors[0]) == "out of memory"
    assert len(session.outputs) == 5
