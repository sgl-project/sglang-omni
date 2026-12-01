# SPDX-License-Identifier: Apache-2.0
"""The speech_video node of a Session graph (MuseTalk): pictures on the input timeline from the agent's speech, rendered by a pool of chunk workers."""

import socket
import struct
import sys
import threading
from pathlib import Path

import httpx
import numpy as np
import pytest
import yaml
from scipy.signal import resample_poly

from sglang_omni.config.manager import ConfigManager
from sglang_omni.models.qwen3_omni.config import Qwen3OmniSessionPipelineConfig
from sglang_omni.models.speech_avatar.formats import JPEG_FRAME, VIDEO
from sglang_omni.models.speech_avatar.node import SPEECH_VIDEO_STAGE
from sglang_omni.models.speech_avatar.session import (
    ChunkGeometry,
    SpeechVideoHooks,
    WorkerUnavailable,
)
from sglang_omni.models.speech_avatar.timeline import ReplyTrack
from sglang_omni.models.speech_avatar.worker import (
    HttpChunkWorker,
    connect_workers,
    create_scheduler,
)
from sglang_omni.proto import OmniRequest, StagePayload
from sglang_omni.proto.session import ControlEdge, SessionIdentity, TimedChunk
from sglang_omni.proto.streams import (
    AUDIO,
    INTERRUPT,
    PCM16,
    PCM_F32,
    SESSION_CONTROL,
    TURN_DONE,
)
from sglang_omni.scheduling.session import SessionContext
from tests.unit_test.fixtures.session_outputs import WAIT_S, control_chunk

ROOT = Path(__file__).parents[3]
INKLING_PROFILE = (
    ROOT
    / "examples/streaming_cascade/profiles/qwen3-asr-inkling-2-mini-vivian-tts-tool/launch.yaml"
)
MUSETALK_PROFILE = (
    ROOT
    / "examples/streaming_cascade/profiles/qwen3-asr-inkling-2-mini-vivian-tts-tool-musetalk/launch.yaml"
)
WORKERS = ROOT / "examples/speech_avatar_workers"
SPEECH_RATE_HZ = 24000
IDLE = b"idle-picture"
# Five 40 ms frames a chunk (3200 samples at 16 kHz), 100 ms of context and 40 ms of look-ahead.
GEOMETRY = ChunkGeometry(
    fps=25, chunk_frames=5, context_samples=1600, lookahead_samples=640
)
SPEECH_VIDEO_NODE = {
    "stages": [SPEECH_VIDEO_STAGE],
    "inputs": [
        "input:pcm16",
        "tts:pcm_f32le",
        "tts:session",
        {"kind": "control", "source": "dialog", "event": INTERRUPT},
    ],
}
SPEECH_VIDEO_FACTORY = {
    "worker_urls": ["http://127.0.0.1:8032"],
    "speech_sample_rate_hz": SPEECH_RATE_HZ,
    "fps": 25,
    "width": 512,
    "height": 512,
    "chunk_ms": 200,
    "lookahead_ms": 80,
    "render_lead_ms": 130,
}


def profile_with_speech_video(tmp_path: Path, factory: dict) -> Path:
    """The Inkling cascade profile with a speech_video node reading the tts node's speech."""
    profile = yaml.safe_load(INKLING_PROFILE.read_text())
    profile["stages"] = {SPEECH_VIDEO_STAGE: {"factory": factory}}
    profile["session_nodes"]["speech_video"] = SPEECH_VIDEO_NODE
    profile["session_publish"]["speech_video"] = [JPEG_FRAME]
    path = tmp_path / "launch.yaml"
    path.write_text(yaml.safe_dump(profile))
    return path


def test_a_cascade_feeds_the_agents_speech_to_the_node_and_publishes_an_input_timeline_port(
    tmp_path,
):
    config = ConfigManager.from_file(
        str(profile_with_speech_video(tmp_path, SPEECH_VIDEO_FACTORY))
    ).config
    graph = config.session_graph()
    assert "speech_video" in graph.reading_nodes("input", PCM16)
    assert "speech_video" in graph.reading_nodes("tts", PCM_F32)
    assert "speech_video" in graph.reading_nodes("tts", SESSION_CONTROL)
    assert ("speech_video", ControlEdge("dialog", INTERRUPT)) in graph.control_targets(
        "dialog", INTERRUPT
    )
    assert graph.publish["speech_video"] == (JPEG_FRAME,)
    assert graph.plugin_streams == frozenset({("speech_video", JPEG_FRAME)})
    (port,) = config.session_ports().plugin_output
    assert (port.modality, port.format) == (VIDEO, JPEG_FRAME)
    assert port.params["follows_replies"]
    assert (port.params["fps"], port.params["width"], port.params["height"]) == (
        25,
        512,
        512,
    )
    assert port.params["chunk_ms"] == 200
    # A reply's first frame is due a chunk and its look-ahead of audio plus the render lead after it.
    assert port.params["reply_media_wait_ms"] == 200 + 80 + 130


def test_without_a_render_lead_a_reply_starts_one_chunk_ahead(tmp_path):
    factory = {
        key: value
        for key, value in SPEECH_VIDEO_FACTORY.items()
        if key != "render_lead_ms"
    }
    config = ConfigManager.from_file(
        str(profile_with_speech_video(tmp_path, factory))
    ).config
    (port,) = config.session_ports().plugin_output
    assert port.params["reply_media_wait_ms"] == 200 + 80 + 200


def test_the_musetalk_profile_is_the_inkling_profile_with_a_speech_video_node_on_its_speech():
    musetalk = yaml.safe_load(MUSETALK_PROFILE.read_text())
    inkling = yaml.safe_load(INKLING_PROFILE.read_text())
    assert musetalk.pop("stages").keys() == {SPEECH_VIDEO_STAGE}
    assert musetalk["session_nodes"].pop("speech_video") == SPEECH_VIDEO_NODE
    assert musetalk["session_publish"].pop("speech_video") == [JPEG_FRAME]
    assert musetalk.pop("model_path") == str(MUSETALK_PROFILE.parent.relative_to(ROOT))
    inkling.pop("model_path")
    assert musetalk == inkling
    config = ConfigManager.from_file(str(MUSETALK_PROFILE)).config
    assert "speech_video" in config.session_graph().reading_nodes("tts", PCM_F32)
    (port,) = config.session_ports().plugin_output
    assert (port.params["width"], port.params["height"]) == (512, 512)
    assert port.params["reply_media_wait_ms"] == 200 + 80 + 130


def test_only_the_streaming_cascade_offers_the_speech_video_stage():
    assert SPEECH_VIDEO_STAGE not in Qwen3OmniSessionPipelineConfig.groups_by_stage()


class ScriptedWorker:
    """Records each chunk's window and state; answers frames naming the call and a state naming the worker; a render waits while `gate` is clear."""

    def __init__(self, name: str = "w", requests: list | None = None) -> None:
        self.name = name
        self.windows: list[np.ndarray] = []
        self.requests = [] if requests is None else requests
        self.gate = threading.Event()
        self.gate.set()
        self.rendering = threading.Event()
        self.error: Exception | None = None
        self.healthy = threading.Event()
        self.healthy.set()

    def render(self, state: bytes, speech: np.ndarray):
        self.windows.append(speech.copy())
        self.rendering.set()
        self.gate.wait()
        if self.error is not None:
            error, self.error = self.error, None
            raise error
        else:
            pass
        call = len(self.windows)
        next_state = f"{self.name}{call}".encode()
        self.requests.append((self.name, state, next_state))
        payloads = [
            f"{self.name}{call}:{k}".encode() for k in range(GEOMETRY.chunk_frames)
        ]
        return next_state, payloads

    def is_healthy(self) -> bool:
        return self.healthy.is_set()


class Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


class Session:
    """One Session of the hooks, appended and read the way the Session scheduler does; with `broken` set its output stream raises."""

    def __init__(self, hooks, name: str = "session") -> None:
        self.hooks = hooks
        self.identity = SessionIdentity(name)
        self.outputs: list[TimedChunk] = []
        self.errors: list[BaseException] = []
        self.broken = False
        self.changed = threading.Condition()
        self.context = SessionContext(
            session_identity=self.identity, cancelled=threading.Event(), emit=self.emit
        )
        hooks.open(self.identity, OmniRequest(None))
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

    def timeline(self) -> list[tuple[float, int | None]]:
        return [(chunk.t_start_ms, chunk.turn) for chunk in self.outputs]


def stop(hooks, workers: list[ScriptedWorker]) -> None:
    for worker in workers:
        worker.gate.set()
        worker.healthy.set()
    for session in list(hooks.sessions):
        hooks.close(session)
    for thread in list(hooks.threads):
        if thread is not None:
            thread.join(WAIT_S)
        else:
            pass


def video_hooks(workers, clock=None) -> SpeechVideoHooks:
    return SpeechVideoHooks(
        workers,
        GEOMETRY,
        SPEECH_RATE_HZ,
        idle_picture=IDLE,
        render_lead_ms=80,
        recovery_probe_s=0.01,
        clock=clock or Clock(),
    )


@pytest.fixture
def video():
    worker = ScriptedWorker()
    clock = Clock()
    session = Session(video_hooks([worker], clock))
    yield worker, session, clock
    stop(session.hooks, [worker])


def test_while_the_agent_is_silent_the_node_publishes_held_frames_after_one_idle_picture(
    video,
):
    worker, session, _ = video
    session.user(0)
    session.user(200)
    session.wait_outputs(10)
    assert session.timeline() == [(40 * k, None) for k in range(10)]
    assert all(
        chunk.modality == VIDEO and chunk.format == JPEG_FRAME
        for chunk in session.outputs
    )
    assert [chunk.payload for chunk in session.outputs] == [IDLE] + [b""] * 9
    assert worker.windows == []


def test_a_reply_starts_a_render_lead_past_the_cursor_and_its_chunks_render_ahead_once_their_audio_is_in(
    video,
):
    worker, session, _ = video
    session.user(0)
    session.wait_outputs(5)
    session.speech(500, turn=1)
    session.wait_outputs(15)
    # The reply plays from 280 ms (200 + the 80 ms lead): the first chunk opens with two listening frames.
    assert session.timeline() == [(40 * k, None) for k in range(5)] + [
        (200 + 40 * k, None if k < 2 else 1) for k in range(10)
    ]
    assert [chunk.payload for chunk in session.outputs[5:10]] == [
        f"w1:{k}".encode() for k in range(5)
    ]
    # The window reads the 100 ms before the chunk, the chunk and 40 ms after it; the reply's audio from 280 ms.
    first = worker.windows[0]
    assert first.size == GEOMETRY.window_samples
    assert not first[: 1600 + 1280 - 40].any()
    assert np.allclose(first[1600 + 1280 + 40 :], 0.5, atol=0.02)
    # The third chunk (600-800 ms) reads to 840 ms, past the reply's end (780 ms): it waits for the turn to end.
    assert len(worker.windows) == 2
    session.turn_done(1)
    session.wait_outputs(20)
    assert [turn for _, turn in session.timeline()[15:]] == [1] * 5
    assert [(s_in, s_out) for _, s_in, s_out in worker.requests] == [
        (b"", b"w1"),
        (b"w1", b"w2"),
        (b"w2", b"w3"),
    ]
    session.user(400)
    session.user(600)
    session.user(800)
    session.wait_outputs(25)
    assert session.timeline()[20:] == [(800 + 40 * k, None) for k in range(5)]
    assert all(chunk.payload == b"" for chunk in session.outputs[20:])


def test_a_reply_shorter_than_a_chunk_starts_once_its_audio_went_quiet_and_renders_by_its_deadline(
    video,
):
    worker, session, clock = video
    session.user(0)
    session.wait_outputs(5)
    session.speech(100, turn=1)
    session.user(200)
    session.wait_outputs(10)
    assert worker.windows == []
    clock.now += 0.2
    session.user(400)
    session.wait_outputs(15)
    # Placed at 480 ms (400 + the lead), rendered with the user's audio at the chunk's start though the turn is not done.
    assert session.timeline()[10:] == [
        (400 + 40 * k, None if k < 2 else 1) for k in range(5)
    ]
    assert len(worker.windows) == 1


def test_an_interrupt_cuts_the_reply_at_the_next_chunk_and_the_head_holds_its_last_picture(
    video,
):
    worker, session, _ = video
    worker.gate.clear()
    session.user(0)
    session.wait_outputs(5)
    session.speech(2000, turn=1)
    assert worker.rendering.wait(WAIT_S)
    session.hooks.control(session.identity, control_chunk(INTERRUPT, turn=1))
    worker.gate.set()
    session.wait_outputs(10)
    session.user(200)
    session.user(400)
    session.wait_outputs(15)
    assert [turn for _, turn in session.timeline()] == [None] * 7 + [1] * 3 + [None] * 5
    assert len(worker.windows) == 1
    assert all(chunk.payload == b"" for chunk in session.outputs[10:])


def test_an_interrupt_takes_back_the_chunks_rendered_ahead_and_the_next_reply_starts_where_the_client_is(
    video,
):
    worker, session, _ = video
    session.user(0)
    session.wait_outputs(5)
    session.speech(2000, turn=1)
    # The reply (280-2280 ms) has all its audio, so ten chunks render ahead, to 2200 ms.
    session.wait_outputs(55)
    session.user(200)
    session.hooks.control(session.identity, control_chunk(INTERRUPT, turn=1))
    # The first chunk at or after 480 ms (the user's audio plus the render lead) starts at 600 ms: the cursor goes back there.
    assert session.hooks.sessions[session.identity].cursor == 9600
    session.speech(500, turn=2)
    session.wait_outputs(60)
    assert session.timeline()[55:] == [
        (600 + 40 * k, None if k < 2 else 2) for k in range(5)
    ]
    # It renders from the state the chunk at 600 ms rendered from, not the last chunk's.
    assert worker.requests[-1][1] == worker.requests[1][2] == b"w2"


def test_a_failed_worker_holds_the_chunk_and_the_next_one_renders_on_another_from_the_last_state():
    requests: list = []
    workers = [
        ScriptedWorker("a", requests=requests),
        ScriptedWorker("b", requests=requests),
    ]
    session = Session(video_hooks(workers))
    try:
        for worker in workers:
            worker.error = WorkerUnavailable("down")
        workers[1].error = None
        workers[0].healthy.clear()
        session.user(0)
        session.wait_outputs(5)
        session.speech(1000, turn=1)
        session.turn_done(1)
        # The reply (280-1280 ms) takes six chunks from 200 ms.
        session.wait_outputs(35)
        rendered = [chunk.payload for chunk in session.outputs[5:]]
        held = [payload for payload in rendered if payload == b""]
        assert len(rendered) == 30 and len(held) in (0, 5)
        assert session.errors == []
        states_in = [s_in for _, s_in, _ in requests]
        assert states_in[0] == b""
        assert all(s_in == prev for (_, _, prev), s_in in zip(requests, states_in[1:]))
    finally:
        stop(session.hooks, workers)


def test_with_one_worker_a_failed_chunk_holds_the_picture_and_the_session_renders_on_once_the_worker_serves(
    video,
):
    worker, session, _ = video
    worker.error = WorkerUnavailable("down")
    worker.healthy.clear()
    session.user(0)
    session.speech(500, turn=1)
    session.wait_outputs(5)
    assert [chunk.payload for chunk in session.outputs[:5]] == [IDLE] + [b""] * 4
    worker.healthy.set()
    session.user(200)
    session.wait_for(
        lambda: any(chunk.payload.startswith(b"w") for chunk in session.outputs)
    )
    assert session.errors == []


def test_a_session_whose_output_fails_while_its_picture_is_held_fails_alone_and_the_worker_serves_on():
    worker = ScriptedWorker()
    hooks = video_hooks([worker])
    broken = Session(hooks, "broken")
    try:
        broken.user(0)
        broken.wait_outputs(5)
        worker.error = WorkerUnavailable("down")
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
        stop(hooks, [worker])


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


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


class FakeModel:
    """A chunk_server model of 2 frames at 25 fps with 160 samples of context and 80 of look-ahead; its state counts chunks."""

    info = {
        "fps": 25,
        "chunk_frames": 2,
        "context_samples": 160,
        "lookahead_samples": 80,
        "width": 8,
        "height": 8,
    }

    def __init__(self) -> None:
        self.speech: list[np.ndarray] = []
        self.fail = False

    def idle_jpeg(self) -> bytes:
        return IDLE

    def window_samples(self) -> int:
        return 160 + 2 * 640 + 80

    def render(self, state: bytes, speech: np.ndarray):
        if self.fail:
            raise RuntimeError("model failed")
        else:
            self.speech.append(speech)
        count = int(state or b"0") + 1
        return str(count).encode(), [b"frame-a%d" % count, b"frame-bb%d" % count]


@pytest.fixture(scope="module")
def served():
    sys.path.insert(0, str(WORKERS))
    import chunk_server

    model = FakeModel()
    url = f"http://127.0.0.1:{free_port()}"
    threading.Thread(
        target=chunk_server.serve,
        args=(lambda: model, "127.0.0.1", int(url.rsplit(":", 1)[1])),
        daemon=True,
    ).start()
    (worker,) = connect_workers([url], startup_timeout_s=WAIT_S)
    yield model, worker, url
    sys.path.remove(str(WORKERS))


def test_the_worker_service_reports_its_geometry_and_idle_picture(served):
    _, worker, _ = served
    assert worker.geometry == ChunkGeometry(
        fps=25, chunk_frames=2, context_samples=160, lookahead_samples=80
    )
    assert worker.idle_picture() == IDLE
    assert worker.is_healthy()


def test_a_render_round_trip_carries_the_state_and_splits_the_payloads(served):
    model, worker, _ = served
    speech = np.linspace(-0.5, 0.5, worker.geometry.window_samples, dtype=np.float32)
    state, payloads = worker.render(b"", speech)
    assert (state, payloads) == (b"1", [b"frame-a1", b"frame-bb1"])
    state, payloads = worker.render(state, speech)
    assert (state, payloads) == (b"2", [b"frame-a2", b"frame-bb2"])
    assert np.allclose(model.speech[-1], speech, atol=1 / 32768)


def test_a_bad_window_is_the_requests_fault_and_a_model_error_the_workers_without_its_traceback(
    served,
):
    model, worker, _ = served
    with pytest.raises(httpx.HTTPStatusError):
        worker.render(b"", np.zeros(10, dtype=np.float32))
    model.fail = True
    try:
        with pytest.raises(WorkerUnavailable) as failed:
            worker.render(
                b"", np.zeros(worker.geometry.window_samples, dtype=np.float32)
            )
    finally:
        model.fail = False
    assert "model failed" in str(failed.value)
    assert "Traceback" not in str(failed.value)


def test_a_stage_configured_unlike_its_workers_fails_its_start(served):
    _, _, url = served
    with pytest.raises(ValueError, match="configured for 512x512"):
        create_scheduler(
            worker_urls=[url],
            speech_sample_rate_hz=SPEECH_RATE_HZ,
            render_lead_ms=80,
            chunk_ms=80,
            lookahead_ms=5,
        )


def test_a_worker_that_does_not_answer_is_unavailable():
    worker = HttpChunkWorker(
        httpx.Client(base_url=f"http://127.0.0.1:{free_port()}", timeout=1),
        dict(FakeModel.info),
    )
    with pytest.raises(WorkerUnavailable):
        worker.render(b"", np.zeros(worker.geometry.window_samples, dtype=np.float32))
    assert not worker.is_healthy()


def test_the_request_body_is_the_state_length_the_state_and_int16_speech():
    seen = []

    def answer(request: httpx.Request) -> httpx.Response:
        seen.append(request.content)
        return httpx.Response(
            200,
            content=b"st" + b"xyz",
            headers={"X-State-Length-Bytes": "2", "X-Payload-Lengths": "1,2"},
        )

    worker = HttpChunkWorker(
        httpx.Client(base_url="http://worker", transport=httpx.MockTransport(answer)),
        dict(FakeModel.info),
    )
    speech = np.zeros(worker.geometry.window_samples, dtype=np.float32)
    speech[0] = 0.5
    assert worker.render(b"abc", speech) == (b"st", [b"x", b"yz"])
    (body,) = seen
    assert struct.unpack_from("<I", body)[0] == 3 and body[4:7] == b"abc"
    pcm = np.frombuffer(body[7:], dtype="<i2")
    assert pcm.size == speech.size and pcm[0] == 16384 and not pcm[1:].any()
