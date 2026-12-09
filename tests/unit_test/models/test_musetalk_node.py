# SPDX-License-Identifier: Apache-2.0

import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image
from scipy.signal import resample_poly

from sglang_omni.config.manager import ConfigManager
from sglang_omni.config.schema import PipelineConfig, ServiceConfig
from sglang_omni.models.musetalk.node import SPEECH_VIDEO_STAGE
from sglang_omni.models.qwen3_omni.config import Qwen3OmniSessionPipelineConfig
from sglang_omni.models.speech_video_common.formats import JPEG_FRAME, VIDEO
from sglang_omni.models.speech_video_common.session import (
    ChunkGeometry,
    ChunkRenderer,
    RendererState,
    SpeechVideoHooks,
)
from sglang_omni.models.speech_video_common.timeline import ReplyTrack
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
from sglang_omni.serve import launcher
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
MUSETALK_ONE_GPU_PROFILE = (
    ROOT
    / "examples/streaming_cascade/profiles/qwen3-asr-inkling-2-mini-vivian-tts-tool-musetalk-one-gpu/launch.yaml"
)
DRAMA3_PROFILE = (
    ROOT
    / "examples/streaming_cascade/profiles/qwen3-asr-inkling-2-mini-drama3-vivian-tts-tool/launch.yaml"
)
DRAMA3_MUSETALK_PROFILE = (
    ROOT
    / "examples/streaming_cascade/profiles/qwen3-asr-inkling-2-mini-drama3-vivian-tts-tool-musetalk/launch.yaml"
)
SPEECH_RATE_HZ = 24000
IDLE = b"idle-picture"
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
    "speech_sample_rate_hz": SPEECH_RATE_HZ,
    "width": 512,
    "height": 512,
    "chunk_ms": 200,
    "render_lead_ms": 130,
}


def profile_with_speech_video(tmp_path: Path, factory: dict) -> Path:
    profile = yaml.safe_load(INKLING_PROFILE.read_text())
    profile["stages"] = {SPEECH_VIDEO_STAGE: {"gpu": 1, "factory": factory}}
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
    assert (port.params["fps"], port.params["width"], port.params["height"]) == (
        25,
        512,
        512,
    )
    assert port.params["chunk_ms"] == 200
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


@pytest.mark.parametrize(
    "musetalk_profile, audio_profile",
    [(MUSETALK_PROFILE, INKLING_PROFILE), (DRAMA3_MUSETALK_PROFILE, DRAMA3_PROFILE)],
)
def test_the_musetalk_profile_is_the_inkling_profile_with_a_speech_video_node_on_its_speech(
    musetalk_profile: Path, audio_profile: Path
):
    musetalk = yaml.safe_load(musetalk_profile.read_text())
    inkling = yaml.safe_load(audio_profile.read_text())
    assert musetalk.pop("stages").keys() == {SPEECH_VIDEO_STAGE}
    assert musetalk["session_nodes"].pop("speech_video") == SPEECH_VIDEO_NODE
    assert musetalk["session_publish"].pop("speech_video") == [JPEG_FRAME]
    assert musetalk.pop("model_path") == str(musetalk_profile.parent.relative_to(ROOT))
    inkling.pop("model_path")
    assert musetalk == inkling
    config = ConfigManager.from_file(str(musetalk_profile)).config
    assert "speech_video" in config.session_graph().reading_nodes("tts", PCM_F32)
    (port,) = config.session_ports().plugin_output
    assert (port.params["width"], port.params["height"]) == (512, 512)
    assert port.params["reply_media_wait_ms"] == 200 + 80 + 80


def test_the_one_gpu_musetalk_profile_is_the_two_gpu_profile_with_every_model_on_gpu_0():
    one_gpu = yaml.safe_load(MUSETALK_ONE_GPU_PROFILE.read_text())
    two_gpu = yaml.safe_load(MUSETALK_PROFILE.read_text())
    assert one_gpu.pop("model_path") == str(
        MUSETALK_ONE_GPU_PROFILE.parent.relative_to(ROOT)
    )
    two_gpu.pop("model_path")
    assert one_gpu["stages"][SPEECH_VIDEO_STAGE].pop("gpu") == 0
    two_gpu["stages"][SPEECH_VIDEO_STAGE].pop("gpu")
    one_gpu_services = {
        service.pop("name"): service for service in one_gpu.pop("services")
    }
    two_gpu_services = {
        service.pop("name"): service for service in two_gpu.pop("services")
    }
    # note (wenyao): The speech models start before the chat model, so their fractions of the free memory buy the budgets they have on the two-GPU profile's second GPU.
    assert list(one_gpu_services) == ["asr", "tts", "chat"]
    for name, one_gpu_service in one_gpu_services.items():
        assert one_gpu_service.pop("env") == {"CUDA_VISIBLE_DEVICES": "0"}
        two_gpu_services[name].pop("env")
    one_gpu_chat = one_gpu_services["chat"]["command"]
    two_gpu_chat = two_gpu_services["chat"]["command"]
    # note (wenyao): The one-GPU memory fit was measured with chat at 0.70.
    assert one_gpu_chat.pop(one_gpu_chat.index("--mem-fraction-static") + 1) == "0.70"
    two_gpu_chat.pop(two_gpu_chat.index("--mem-fraction-static") + 1)
    assert one_gpu_services == two_gpu_services
    assert one_gpu == two_gpu


def test_the_drama3_profile_is_the_inkling_profile_with_drama3_as_its_speech():
    # note (Wenyao Gao): the two profiles are an A/B of the speech model, so anything else they set must stay the same.
    drama3 = yaml.safe_load(DRAMA3_PROFILE.read_text())
    inkling = yaml.safe_load(INKLING_PROFILE.read_text())
    for profile in (drama3, inkling):
        profile.pop("model_path")
        profile["services"] = [s for s in profile["services"] if s["name"] != "tts"]
        for field in ("model", "language"):
            profile["session_nodes"]["tts"].pop(field)
    assert drama3 == inkling


def test_only_the_streaming_cascade_offers_the_speech_video_stage():
    assert SPEECH_VIDEO_STAGE not in Qwen3OmniSessionPipelineConfig.groups_by_stage()


class StageProcessesStarted(Exception):
    """Stops run_server where the stage processes, and with them the speech_video factory, would start."""


@pytest.fixture
def started_services(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The names of the services a run_server call starts before its stage processes."""
    started: list[str] = []

    @asynccontextmanager
    async def record_services(services: list[ServiceConfig]) -> AsyncIterator[None]:
        started.extend(service.name for service in services)
        yield

    def start_stage_processes(pipeline_config: PipelineConfig) -> None:
        raise StageProcessesStarted(f"after the services {started}")

    monkeypatch.setattr(launcher, "find_available_port", lambda host, port: port)
    monkeypatch.setattr(launcher, "export_server_port", lambda port: None)
    monkeypatch.setattr(launcher, "ServiceProcesses", record_services)
    monkeypatch.setattr(launcher, "MultiProcessPipelineRunner", start_stage_processes)
    return started


def avatar_directory(directory: Path, frame_size: tuple[int, int] | None) -> str:
    (directory / "full_imgs").mkdir(parents=True)
    if frame_size is not None:
        Image.new("RGB", frame_size).save(directory / "full_imgs" / "00000000.png")
    else:
        pass
    return str(directory)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("has_avatar_dir", "frame_size", "refusal"),
    [
        (True, (64, 96), "is 512x768 at width 512, not 512x512"),
        (True, None, "is not a complete prepared MuseTalk avatar"),
        (False, None, "needs factory.avatar_dir"),
    ],
    ids=["another-aspect-ratio", "no-frames", "no-avatar"],
)
async def test_a_launch_refuses_an_avatar_the_profile_cannot_show_before_any_service_starts(
    tmp_path: Path,
    started_services: list[str],
    has_avatar_dir: bool,
    frame_size: tuple[int, int] | None,
    refusal: str,
) -> None:
    """A portrait of another aspect ratio was refused by the speech_video stage only after the launch had booted every service, 17 minutes on a cold start."""
    factory = dict(SPEECH_VIDEO_FACTORY)
    if has_avatar_dir:
        factory["avatar_dir"] = avatar_directory(tmp_path / "avatar", frame_size)
    else:
        pass
    config = ConfigManager.from_file(
        str(profile_with_speech_video(tmp_path, factory))
    ).config
    with pytest.raises(ValueError, match=refusal):
        await launcher.run_server(config)
    assert started_services == []


@pytest.mark.asyncio
async def test_a_launch_starts_the_services_for_an_avatar_of_the_profiles_aspect_ratio_at_another_resolution(
    tmp_path: Path, started_services: list[str]
) -> None:
    factory = {
        **SPEECH_VIDEO_FACTORY,
        "avatar_dir": avatar_directory(tmp_path / "avatar", (64, 64)),
    }
    config = ConfigManager.from_file(
        str(profile_with_speech_video(tmp_path, factory))
    ).config
    with pytest.raises(StageProcessesStarted):
        await launcher.run_server(config)
    assert started_services == ["chat", "asr", "tts"]


@dataclass(frozen=True, kw_only=True)
class ScriptedState(RendererState):
    first_frame: int


class ScriptedRenderer(ChunkRenderer):
    geometry = GEOMETRY
    idle_picture = IDLE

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


def test_an_interrupt_cuts_the_reply_at_the_next_chunk_and_the_head_holds_its_last_picture(
    video,
):
    renderer, session, _ = video
    renderer.gate.clear()
    session.user(0)
    session.wait_outputs(5)
    session.speech(2000, turn=1)
    assert renderer.rendering.wait(WAIT_S)
    session.hooks.control(session.identity, control_chunk(INTERRUPT, turn=1))
    renderer.gate.set()
    session.wait_outputs(10)
    session.user(200)
    session.user(400)
    session.wait_outputs(15)
    assert [turn for _, turn in session.timeline()] == [None] * 7 + [1] * 3 + [None] * 5
    assert len(renderer.windows) == 1
    assert all(chunk.payload == b"" for chunk in session.outputs[10:])


def test_the_frames_that_close_the_mouth_past_an_interrupted_replys_cut_carry_no_turn():
    """The pictures rendered past an interrupted reply's cut carry no turn, so no layer drops them with the reply."""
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
        renderer.gate.clear()
        session.user(0)
        session.wait_outputs(5)
        session.speech(2000, turn=1)
        assert renderer.rendering.wait(WAIT_S)
        hooks.control(session.identity, control_chunk(INTERRUPT, turn=1))
        renderer.gate.set()
        session.wait_outputs(15)
        assert session.timeline()[10:] == [(400 + 40 * k, None) for k in range(5)]
        assert [chunk.payload for chunk in session.outputs[10:]] == [
            f"w2:{k}".encode() for k in range(5)
        ]
    finally:
        stop(hooks, renderer)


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
    # Note (Junnan Li): The first chunk at or after 480 ms, the user's audio plus the lead, starts at 600 ms.
    assert session.hooks.sessions[session.identity].cursor == 9600
    session.speech(500, turn=2)
    session.wait_outputs(40)
    assert session.timeline()[35:] == [
        (600 + 40 * k, None if k < 2 else 2) for k in range(5)
    ]
    assert renderer.first_frames[-1] == renderer.first_frames[2] == 10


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


def test_a_chunk_the_renderer_fails_fails_its_session_alone_and_the_renderer_serves_on():
    renderer = ScriptedRenderer()
    hooks = video_hooks(renderer)
    failed = Session(hooks, "failed")
    try:
        renderer.error = RuntimeError("out of memory")
        failed.user(0)
        failed.speech(500, turn=1)
        failed.wait_for(lambda: failed.errors)
        assert isinstance(failed.errors[0], RuntimeError)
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
