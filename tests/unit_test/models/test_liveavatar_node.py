# SPDX-License-Identifier: Apache-2.0

import threading
from concurrent.futures import Future
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from sglang_omni.config.manager import ConfigManager
from sglang_omni.models.liveavatar.node import LIVEAVATAR_STAGE
from sglang_omni.models.liveavatar.renderer import reference_picture
from sglang_omni.models.liveavatar.session import PipelinedVideoHooks
from sglang_omni.models.musetalk.formats import JPEG_FRAME, VIDEO
from sglang_omni.models.musetalk.session import ChunkGeometry
from sglang_omni.models.qwen3_omni.config import Qwen3OmniSessionPipelineConfig
from sglang_omni.proto import OmniRequest, StagePayload
from sglang_omni.proto.session import SessionIdentity, TimedChunk
from sglang_omni.proto.streams import AUDIO, INTERRUPT, PCM16, PCM_F32
from sglang_omni.scheduling.session import SessionContext
from tests.unit_test.fixtures.session_outputs import WAIT_S, control_chunk

ROOT = Path(__file__).parents[3]
INKLING_PROFILE = (
    ROOT
    / "examples/streaming_cascade/profiles/qwen3-asr-inkling-2-mini-vivian-tts-tool/launch.yaml"
)
LIVEAVATAR_PROFILE = (
    ROOT
    / "examples/streaming_cascade/profiles/qwen3-asr-inkling-2-mini-vivian-tts-tool-liveavatar/launch.yaml"
)
SPEECH_RATE_HZ = 24000
IDLE = b"idle-picture"
GEOMETRY = ChunkGeometry(
    fps=25, chunk_frames=5, context_samples=1600, lookahead_samples=640
)
LIVEAVATAR_NODE = {
    "stages": [LIVEAVATAR_STAGE],
    "inputs": [
        "input:pcm16",
        "tts:pcm_f32le",
        "tts:session",
        {"kind": "control", "source": "dialog", "event": INTERRUPT},
    ],
}


def portrait(tmp_path: Path) -> Path:
    path = tmp_path / "portrait.png"
    Image.new("RGB", (400, 720), (120, 90, 60)).save(path)
    return path


def profile_with_liveavatar(tmp_path: Path, factory: dict) -> Path:
    profile = yaml.safe_load(INKLING_PROFILE.read_text())
    profile["stages"] = {LIVEAVATAR_STAGE: {"factory": factory}}
    profile["session_nodes"]["liveavatar"] = LIVEAVATAR_NODE
    profile["session_publish"]["liveavatar"] = [JPEG_FRAME]
    path = tmp_path / "launch.yaml"
    path.write_text(yaml.safe_dump(profile))
    return path


def test_a_cascade_runs_live_avatar_on_five_gpus_and_publishes_frames_of_the_portraits_size(
    tmp_path,
):
    factory = {
        "image": str(portrait(tmp_path)),
        "prompt": "A woman speaks to the camera.",
        "speech_sample_rate_hz": SPEECH_RATE_HZ,
        "width": 384,
        "height": 704,
        "render_lead_ms": 1600,
    }
    config = ConfigManager.from_file(
        str(profile_with_liveavatar(tmp_path, factory))
    ).config
    graph = config.session_graph()
    assert "liveavatar" in graph.reading_nodes("tts", PCM_F32)
    assert graph.plugin_streams == frozenset({("liveavatar", JPEG_FRAME)})
    stage = config.stage_named(LIVEAVATAR_STAGE)
    assert stage.runtime_gpu_ids == [0, 1, 2, 3, 4]
    assert stage.allow_child_processes
    (port,) = config.session_ports().plugin_output
    assert (port.modality, port.format) == (VIDEO, JPEG_FRAME)
    assert (port.params["fps"], port.params["width"], port.params["height"]) == (
        25,
        384,
        704,
    )
    assert port.params["chunk_ms"] == 480
    assert port.params["reply_media_wait_ms"] == 480 + 240 + 1600
    assert config.stage_factory_kwargs(LIVEAVATAR_STAGE) == {
        "max_output_lead_ms": config.max_output_lead_ms
    }


def test_the_liveavatar_profile_is_the_inkling_profile_with_a_liveavatar_node_on_its_speech():
    liveavatar = yaml.safe_load(LIVEAVATAR_PROFILE.read_text())
    inkling = yaml.safe_load(INKLING_PROFILE.read_text())
    assert liveavatar.pop("stages").keys() == {LIVEAVATAR_STAGE}
    assert liveavatar["session_nodes"].pop("liveavatar") == LIVEAVATAR_NODE
    assert liveavatar["session_publish"].pop("liveavatar") == [JPEG_FRAME]
    assert liveavatar.pop("max_output_lead_ms") > inkling.get(
        "max_output_lead_ms", 1000
    )
    for profile in (liveavatar, inkling):
        profile.pop("model_path")
        for service in profile["services"]:
            service.pop("env")
    assert liveavatar == inkling


def test_only_the_streaming_cascade_offers_the_liveavatar_stage():
    assert LIVEAVATAR_STAGE not in Qwen3OmniSessionPipelineConfig.groups_by_stage()


def test_the_reference_is_scaled_by_its_short_side_and_cropped_at_its_center_as_live_avatar_does(
    tmp_path,
):
    path = tmp_path / "wide.png"
    pixels = np.zeros((720, 400, 3), dtype=np.uint8)
    pixels[:, 200:] = 255
    Image.fromarray(pixels).save(path)
    picture = reference_picture(str(path), 384, 704)
    assert picture.shape == (704, 384, 3)
    # Note (Junnan Li): The 400x720 reference scales to 384x691, and the crop pads its 13 missing rows with black.
    assert picture[:6].max() == 0 and picture[-6:].max() == 0
    assert picture[20:-20, :180].max() == 0 and picture[20:-20, 200:].min() == 255


class PipelinedRenderer:
    geometry = GEOMETRY
    idle_picture = IDLE
    depth = 3

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.submitted: list[tuple[bool, np.ndarray, Future]] = []
        self.changed = threading.Condition(self.lock)
        self.calls = 0

    def submit(self, new_session: bool, speech: np.ndarray) -> Future:
        future: Future = Future()
        with self.changed:
            self.submitted.append((new_session, speech.copy(), future))
            self.changed.notify_all()
        return future

    def wait_submitted(self, count: int) -> None:
        with self.changed:
            assert self.changed.wait_for(
                lambda: len(self.submitted) >= count, timeout=WAIT_S
            )

    def finish(self, index: int, error: Exception | None = None) -> None:
        future = self.submitted[index][2]
        if error is None:
            future.set_result(
                [f"b{index}:{k}".encode() for k in range(GEOMETRY.chunk_frames)]
            )
        else:
            future.set_exception(error)


class Session:
    def __init__(self, hooks, name: str = "session") -> None:
        self.hooks = hooks
        self.identity = SessionIdentity(name)
        self.outputs: list[TimedChunk] = []
        self.errors: list[BaseException] = []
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

    def user(self, t_ms: float, ms: float = 200) -> None:
        pcm = np.full(int(ms * 16), 1000, dtype="<i2").tobytes()
        self.append(TimedChunk(AUDIO, t_ms, ms, 0, pcm, format=PCM16))

    def speech(self, ms: float, turn: int | None, value: float = 0.5) -> None:
        pcm = np.full(int(ms * SPEECH_RATE_HZ / 1000), value, dtype="<f4").tobytes()
        self.append(TimedChunk(AUDIO, 0, ms, 0, pcm, format=PCM_F32, turn=turn))

    def timeline(self) -> list[tuple[float, int | None]]:
        return [(chunk.t_start_ms, chunk.turn) for chunk in self.outputs]


class Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def pipelined():
    renderer = PipelinedRenderer()
    hooks = PipelinedVideoHooks(
        renderer,
        SPEECH_RATE_HZ,
        prime_chunks=2,
        render_lead_ms=80,
        max_output_lead_ms=1000,
        clock=Clock(),
    )
    session = Session(hooks)
    yield renderer, session
    for future in [item[2] for item in renderer.submitted]:
        if not future.done():
            future.set_result([b""] * GEOMETRY.chunk_frames)
        else:
            pass
    for identity in list(hooks.sessions):
        hooks.close(identity)
    if hooks.thread is not None:
        hooks.thread.join(WAIT_S)
    else:
        pass


def test_primers_render_silence_first_and_publish_nothing(pipelined):
    renderer, session = pipelined
    session.user(0)
    renderer.wait_submitted(2)
    assert [new for new, _, _ in renderer.submitted] == [True, False]
    assert all(not speech.any() for _, speech, _ in renderer.submitted)
    renderer.finish(0)
    renderer.finish(1)
    session.wait_outputs(5)
    assert [chunk.payload for chunk in session.outputs] == [IDLE] + [b""] * 4


def test_a_replys_chunks_render_up_to_the_depth_in_flight_and_publish_in_order(
    pipelined,
):
    renderer, session = pipelined
    session.user(0)
    renderer.wait_submitted(2)
    renderer.finish(0)
    renderer.finish(1)
    session.wait_outputs(5)
    session.speech(2000, turn=1)
    renderer.wait_submitted(5)
    assert len(renderer.submitted) == 5
    renderer.finish(2)
    session.wait_outputs(10)
    assert [chunk.payload for chunk in session.outputs[5:10]] == [
        f"b2:{k}".encode() for k in range(5)
    ]
    renderer.wait_submitted(6)
    renderer.finish(3)
    renderer.finish(4)
    session.wait_outputs(20)
    assert [chunk.t_start_ms for chunk in session.outputs[5:20]] == [
        200 + 40 * k for k in range(15)
    ]
    assert [chunk.payload[:2] for chunk in session.outputs[10:20]] == [b"b3"] * 5 + [
        b"b4"
    ] * 5


def test_an_interrupt_cuts_the_reply_at_the_next_chunk_to_render_and_frames_past_it_carry_no_turn(
    pipelined,
):
    renderer, session = pipelined
    session.user(0)
    renderer.wait_submitted(2)
    renderer.finish(0)
    renderer.finish(1)
    session.wait_outputs(5)
    session.speech(2000, turn=1)
    renderer.wait_submitted(5)
    cursor = session.hooks.sessions[session.identity].cursor
    session.hooks.control(session.identity, control_chunk(INTERRUPT, turn=1))
    for index in (2, 3, 4):
        renderer.finish(index)
    session.wait_outputs(20)
    assert [turn for _, turn in session.timeline()[5:20]] == [None] * 2 + [1] * 13
    assert session.outputs[19].t_start_ms + 40 == cursor / 16
    if len(renderer.submitted) > 5:
        renderer.finish(5)
        session.wait_outputs(25)
        assert {turn for _, turn in session.timeline()[20:25]} == {None}
    else:
        pass


def test_a_chunk_the_engine_fails_fails_the_session(pipelined):
    renderer, session = pipelined
    session.user(0)
    renderer.wait_submitted(2)
    renderer.finish(0, RuntimeError("rank 2 died"))
    session.wait_for(lambda: session.errors)
    assert isinstance(session.errors[0], RuntimeError)
