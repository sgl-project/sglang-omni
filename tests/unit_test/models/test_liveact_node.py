# SPDX-License-Identifier: Apache-2.0

import threading
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from sglang_omni.config.manager import ConfigManager
from sglang_omni.models.liveact.formats import JPEG_FRAME, VIDEO
from sglang_omni.models.liveact.node import LIVEACT_STAGE
from sglang_omni.models.liveact.renderer import GEOMETRY, LiveActRenderer
from sglang_omni.models.liveact.session import ChunkGeometry, SpeechVideoHooks
from sglang_omni.models.qwen3_omni.config import Qwen3OmniSessionPipelineConfig
from sglang_omni.proto import OmniRequest, StagePayload
from sglang_omni.proto.session import SessionIdentity, TimedChunk
from sglang_omni.proto.streams import AUDIO, INTERRUPT, PCM16, PCM_F32, TURN_DONE
from sglang_omni.scheduling.session import SessionContext
from tests.unit_test.fixtures.session_outputs import WAIT_S, control_chunk

ROOT = Path(__file__).parents[3]
INKLING_PROFILE = (
    ROOT
    / "examples/streaming_cascade/profiles/qwen3-asr-inkling-2-mini-vivian-tts-tool/launch.yaml"
)
LIVEACT_PROFILE = (
    ROOT
    / "examples/streaming_cascade/profiles/qwen3-asr-inkling-2-mini-vivian-tts-tool-liveact/launch.yaml"
)
SPEECH_RATE_HZ = 24000
IDLE = b"idle-picture"
# Note (Junnan Li): 400 ms chunks at 20 fps against a 500 ms render lead, a chunk longer than the gap the lead leaves before a reply.
SMALL = ChunkGeometry(
    fps=20, chunk_frames=8, context_samples=800, lookahead_samples=1600
)
LIVEACT_NODE = {
    "stages": [LIVEACT_STAGE],
    "inputs": [
        "input:pcm16",
        "tts:pcm_f32le",
        "tts:session",
        {"kind": "control", "source": "dialog", "event": INTERRUPT},
    ],
}


def test_a_cascade_with_the_liveact_stage_publishes_its_frames_on_the_input_timeline(
    tmp_path,
):
    profile = yaml.safe_load(INKLING_PROFILE.read_text())
    profile["max_output_lead_ms"] = 4500
    profile["stages"] = {
        LIVEACT_STAGE: {
            "gpu": 2,
            "factory": {
                "speech_sample_rate_hz": SPEECH_RATE_HZ,
                "render_lead_ms": 2900,
            },
        }
    }
    profile["session_nodes"]["speech_video"] = LIVEACT_NODE
    profile["session_publish"]["speech_video"] = [JPEG_FRAME]
    path = tmp_path / "launch.yaml"
    path.write_text(yaml.safe_dump(profile))
    config = ConfigManager.from_file(str(path)).config
    assert "speech_video" in config.session_graph().reading_nodes("tts", PCM_F32)
    assert config.stage_factory_kwargs(LIVEACT_STAGE) == {"max_output_lead_ms": 4500}
    (port,) = config.session_ports().plugin_output
    assert (port.modality, port.format) == (VIDEO, JPEG_FRAME)
    assert (port.params["fps"], port.params["width"], port.params["height"]) == (
        20,
        416,
        720,
    )
    assert port.params["chunk_ms"] == 1600
    assert port.params["reply_media_wait_ms"] == 1600 + 100 + 2900


def test_the_liveact_profile_is_the_inkling_profile_with_a_speech_video_node_on_the_liveact_stage():
    liveact = yaml.safe_load(LIVEACT_PROFILE.read_text())
    inkling = yaml.safe_load(INKLING_PROFILE.read_text())
    assert liveact.pop("stages").keys() == {LIVEACT_STAGE}
    assert liveact.pop("max_output_lead_ms") > 1600
    assert liveact["session_nodes"].pop("speech_video") == LIVEACT_NODE
    assert liveact["session_publish"].pop("speech_video") == [JPEG_FRAME]
    assert liveact.pop("model_path") == str(LIVEACT_PROFILE.parent.relative_to(ROOT))
    inkling.pop("model_path")
    assert liveact == inkling
    config = ConfigManager.from_file(str(LIVEACT_PROFILE)).config
    assert "speech_video" in config.session_graph().reading_nodes("tts", PCM_F32)
    assert config.stage_factory_kwargs(LIVEACT_STAGE) == {
        "max_output_lead_ms": config.max_output_lead_ms
    }
    (port,) = config.session_ports().plugin_output
    assert (port.modality, port.format) == (VIDEO, JPEG_FRAME)
    assert (port.params["fps"], port.params["width"], port.params["height"]) == (
        20,
        416,
        720,
    )
    assert port.params["chunk_ms"] == 1600
    assert port.params["reply_media_wait_ms"] == 1600 + 100 + 1200


def test_only_the_streaming_cascade_offers_the_liveact_stage():
    assert LIVEACT_STAGE not in Qwen3OmniSessionPipelineConfig.groups_by_stage()


def test_a_chunk_is_one_model_block_and_its_window_the_blocks_speech():
    # Note (Junnan Li): generate.py --steam_audio makes a block's 32 new frames from the speech of the 53 frames it reads and 2 past them, at 20 fps.
    assert GEOMETRY.chunk_ms == 1600
    assert GEOMETRY.window_samples == (53 + 2) * 800
    assert GEOMETRY.lookahead_ms == 100


class ScriptedRenderer:
    geometry = SMALL
    idle_picture = IDLE

    def __init__(self) -> None:
        self.windows: list[np.ndarray] = []
        self.first_frames: list[int] = []
        self.gate = threading.Event()
        self.gate.set()
        self.rendering = threading.Event()

    def render(self, first_frame: int, speech: np.ndarray) -> list[bytes]:
        self.windows.append(speech.copy())
        self.first_frames.append(first_frame)
        self.rendering.set()
        self.gate.wait()
        call = len(self.windows)
        return [f"w{call}:{k}".encode() for k in range(SMALL.chunk_frames)]


class Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


class Session:
    def __init__(self, hooks, name: str = "session") -> None:
        self.hooks = hooks
        self.identity = SessionIdentity(name)
        self.outputs: list[TimedChunk] = []
        self.changed = threading.Condition()
        self.context = SessionContext(
            session_identity=self.identity, cancelled=threading.Event(), emit=self.emit
        )
        hooks.open(self.identity, OmniRequest(None))
        hooks.attach_output_error_handler(self.identity, lambda error: None)
        hooks.attach_output_stream(self.identity, self.emit)

    def emit(self, chunk: TimedChunk) -> None:
        with self.changed:
            self.outputs.append(chunk)
            self.changed.notify_all()

    def wait_outputs(self, count: int) -> None:
        with self.changed:
            assert self.changed.wait_for(lambda: len(self.outputs) >= count, WAIT_S)

    def append(self, chunk: TimedChunk) -> None:
        self.hooks.append(
            chunk, StagePayload("x", OmniRequest(None), None), self.context
        )

    def user(self, t_ms: float, ms: float = 400) -> None:
        pcm = np.full(int(ms * 16), 1000, dtype="<i2").tobytes()
        self.append(TimedChunk(AUDIO, t_ms, ms, 0, pcm, format=PCM16))

    def speech(self, ms: float, turn: int | None) -> None:
        pcm = np.full(int(ms * SPEECH_RATE_HZ / 1000), 0.5, dtype="<f4").tobytes()
        self.append(TimedChunk(AUDIO, 0, ms, 0, pcm, format=PCM_F32, turn=turn))

    def timeline(self) -> list[tuple[float, int | None]]:
        return [(chunk.t_start_ms, chunk.turn) for chunk in self.outputs]


@pytest.fixture
def video():
    renderer = ScriptedRenderer()
    hooks = SpeechVideoHooks(
        renderer,
        SPEECH_RATE_HZ,
        render_lead_ms=500,
        max_output_lead_ms=3000,
        clock=Clock(),
    )
    session = Session(hooks)
    yield renderer, session
    renderer.gate.set()
    for identity in list(hooks.sessions):
        hooks.close(identity)
    if hooks.thread is not None:
        hooks.thread.join(WAIT_S)
    else:
        pass


def test_the_frames_before_a_placed_reply_go_out_at_once_and_its_first_chunk_starts_on_its_first_frame(
    video,
):
    renderer, session = video
    session.user(0)
    session.wait_outputs(8)
    session.speech(1000, turn=1)
    # Note (Junnan Li): The reply starts at 900 ms, the 400 ms cursor plus the 500 ms lead, so the 10 frames from 400 ms hold the picture and the chunk renders from 900 ms.
    session.wait_outputs(8 + 10 + 8)
    assert session.timeline()[8:18] == [(400 + 50 * k, None) for k in range(10)]
    assert session.timeline()[18:26] == [(900 + 50 * k, 1) for k in range(8)]
    assert [chunk.payload for chunk in session.outputs[18:26]] == [
        f"w1:{k}".encode() for k in range(8)
    ]
    assert renderer.first_frames[0] == 0
    first = renderer.windows[0]
    assert not first[:800].any()
    assert np.allclose(first[800 + 40 : 800 + SMALL.chunk_samples], 0.5, atol=0.02)


def test_the_frames_that_close_the_mouth_past_an_interrupted_replys_cut_carry_no_turn():
    renderer = ScriptedRenderer()
    hooks = SpeechVideoHooks(
        renderer,
        SPEECH_RATE_HZ,
        render_lead_ms=500,
        max_output_lead_ms=3000,
        tail_ms=400,
        clock=Clock(),
    )
    session = Session(hooks)
    try:
        renderer.gate.clear()
        session.user(0)
        session.wait_outputs(8)
        session.speech(3000, turn=1)
        assert renderer.rendering.wait(WAIT_S)
        hooks.control(session.identity, control_chunk(INTERRUPT, turn=1))
        renderer.gate.set()
        session.wait_outputs(8 + 10 + 8)
        # Note (Junnan Li): The interrupt takes the chunk back to the reply's start, which is the Session's first chunk again, and the frames rendered there close the mouth.
        assert session.timeline()[18:26] == [(900 + 50 * k, None) for k in range(8)]
        assert [chunk.payload for chunk in session.outputs[18:26]] == [
            f"w2:{k}".encode() for k in range(8)
        ]
        assert renderer.first_frames == [0, 0]
    finally:
        renderer.gate.set()
        hooks.close(session.identity)


def test_a_chunk_the_interrupt_cannot_take_back_reaches_the_client_without_the_cut_turn():
    """An interrupt while a chunk renders, once the user's audio has passed its start, keeps the chunk and must not drop its frames."""
    renderer = ScriptedRenderer()
    hooks = SpeechVideoHooks(
        renderer,
        SPEECH_RATE_HZ,
        render_lead_ms=500,
        max_output_lead_ms=3000,
        clock=Clock(),
    )
    session = Session(hooks)
    try:
        renderer.gate.clear()
        session.user(0)
        session.wait_outputs(8)
        session.speech(3000, turn=1)
        assert renderer.rendering.wait(WAIT_S)
        session.user(400, ms=800)
        hooks.control(session.identity, control_chunk(INTERRUPT, turn=1))
        renderer.gate.set()
        session.wait_outputs(8 + 10 + 8)
        stamps = [t for t, _ in session.timeline()]
        assert stamps == [50 * k for k in range(len(stamps))]
        assert session.timeline()[18:26] == [(900 + 50 * k, None) for k in range(8)]
        assert [chunk.payload for chunk in session.outputs[18:26]] == [
            f"w1:{k}".encode() for k in range(8)
        ]
    finally:
        renderer.gate.set()
        hooks.close(session.identity)


class FakeModel:
    device = torch.device("cpu")

    def __init__(self) -> None:
        self.restarts: list[bool] = []

    def render(self, restart: bool, speech: np.ndarray) -> torch.Tensor:
        self.restarts.append(restart)
        return torch.zeros((GEOMETRY.chunk_frames, 3, 8, 8), dtype=torch.uint8)


def test_a_sessions_first_chunk_restarts_the_model_and_its_later_chunks_continue_it():
    model = FakeModel()
    renderer = LiveActRenderer(model, [])
    window = np.zeros(GEOMETRY.window_samples, dtype=np.float32)
    for first_frame in (0, 32, 64, 0, 32):
        pictures = renderer.render(first_frame, window)
        assert len(pictures) == GEOMETRY.chunk_frames
        assert all(picture.startswith(b"\xff\xd8") for picture in pictures)
    assert model.restarts == [True, False, False, True, False]


def test_a_turn_done_reply_renders_to_its_end():
    renderer = ScriptedRenderer()
    hooks = SpeechVideoHooks(
        renderer, SPEECH_RATE_HZ, render_lead_ms=500, max_output_lead_ms=3000
    )
    session = Session(hooks)
    try:
        session.user(0)
        session.wait_outputs(8)
        session.speech(500, turn=1)
        session.append(control_chunk(TURN_DONE, turn=1))
        session.wait_outputs(8 + 10 + 16)
        assert [turn for _, turn in session.timeline()[18:28]] == [1] * 10
        assert len(renderer.windows) == 2
    finally:
        hooks.close(session.identity)
