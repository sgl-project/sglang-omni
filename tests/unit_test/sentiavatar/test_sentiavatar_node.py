# SPDX-License-Identifier: Apache-2.0

import math
import threading
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from sglang_omni.config.manager import ConfigManager
from sglang_omni.models.qwen3_omni.config import Qwen3OmniSessionPipelineConfig
from sglang_omni.models.sentiavatar import renderer as renderer_module
from sglang_omni.models.sentiavatar.audio import SpeechFeatures
from sglang_omni.models.sentiavatar.formats import (
    BVH_MOTION,
    FACE_CHANNELS,
    FEATURES_PER_FRAME,
    JOINTS,
    MOTION,
)
from sglang_omni.models.sentiavatar.node import (
    CHUNK_FRAMES,
    FPS,
    SENTIAVATAR_STAGE,
    sentiavatar_stage,
)
from sglang_omni.models.sentiavatar.renderer import (
    SentiAvatarRenderer,
    SentiAvatarState,
)
from sglang_omni.models.speech_video_common.session import (
    ChunkGeometry,
    SessionSettings,
    SpeechVideoHooks,
)
from sglang_omni.proto import OmniRequest, StagePayload
from sglang_omni.proto.session import SessionIdentity, TimedChunk
from sglang_omni.proto.streams import AUDIO, INTERRUPT, PCM16, PCM_F32
from sglang_omni.scheduling.session import SessionContext
from tests.unit_test.fixtures.session_outputs import WAIT_S, control_chunk

ROOT = Path(__file__).parents[3]
PROFILES = ROOT / "examples/streaming_cascade/profiles"
SENTIAVATAR_PROFILE = (
    PROFILES / "qwen3-asr-qwen3-tts-base-clone-sentiavatar/launch.yaml"
)
MOTION_PROFILE = PROFILES / "qwen3-asr-qwen3-tts-base-clone-motion/launch.yaml"
SPEECH_RATE_HZ = 24000
IDENTITY = (1.0, 0.0, 0.0, 0.0)
QUARTER_TURN = (math.cos(math.pi / 4), 0.0, math.sin(math.pi / 4), 0.0)
PLAN = [[1, 2, 3, 4], [5, 6, 7, 8]]


def geometry_with(lookahead_ms: int) -> ChunkGeometry:
    return ChunkGeometry(
        fps=FPS,
        chunk_frames=CHUNK_FRAMES,
        context_samples=51200,
        lookahead_samples=16 * lookahead_ms,
    )


GEOMETRY = geometry_with(400)
CONTEXT_FRAMES = GEOMETRY.context_samples // GEOMETRY.frame_samples
LOOKAHEAD_FRAMES = GEOMETRY.lookahead_samples // GEOMETRY.frame_samples
SPEECH = np.zeros(GEOMETRY.window_samples, dtype=np.float32)


class FakeEncoder:
    def encode(self, speech: np.ndarray) -> SpeechFeatures:
        frames = len(speech) // 1600
        return SpeechFeatures(
            body_features=torch.zeros(frames, 768),
            audio_tokens=torch.arange(frames),
            face_features=torch.zeros(1, 5 * frames, 768),
        )


class FakePlanner:
    def __init__(self, keyframes: list[list[int]]) -> None:
        self.keyframes = keyframes
        self.seeds: list[int] = []
        self.threads: set[int] = set()
        self.is_closed = False
        self.error: Exception | None = None

    def plan(
        self, action_text: str, audio_tokens: list[int], seed: int
    ) -> list[list[int]]:
        self.seeds.append(seed)
        self.threads.add(threading.get_ident())
        if self.error is not None:
            raise self.error
        else:
            return self.keyframes

    def close(self) -> None:
        self.is_closed = True


class FakeInfill:
    def infill(
        self, keyframes: torch.Tensor, audio_features: torch.Tensor, steps: int
    ) -> torch.Tensor:
        return torch.zeros(4 * (len(keyframes) - 1) + 1, 4, dtype=torch.long)


Window = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


class ScriptedDecoder:
    """Gives the scripted windows in turn and repeats the last one."""

    def __init__(self, windows: list[Window]) -> None:
        self.windows = windows

    def decode(self, codes: torch.Tensor, face_features: torch.Tensor) -> Window:
        return self.windows.pop(0) if len(self.windows) > 1 else self.windows[0]


def window(
    *,
    root_step_cm: float = 0.0,
    height_cm: float = 100.0,
    rotation: tuple[float, ...] = IDENTITY,
    face: float = 0.0,
    geometry: ChunkGeometry = GEOMETRY,
) -> Window:
    """A window of constant root speed, whose frames past the chunk have the rotation and the face."""
    window_frames = geometry.window_samples // geometry.frame_samples
    frames = torch.arange(window_frames, dtype=torch.float32)
    root = torch.stack(
        [
            root_step_cm * frames,
            torch.full_like(frames, height_cm),
            -root_step_cm * frames,
        ],
        dim=1,
    )
    rotations = torch.tensor(IDENTITY).repeat(window_frames, len(JOINTS), 1)
    faces = torch.zeros(window_frames, len(FACE_CHANNELS))
    rotations[CONTEXT_FRAMES + CHUNK_FRAMES :] = torch.tensor(rotation)
    faces[CONTEXT_FRAMES + CHUNK_FRAMES :] = face
    return root, rotations, faces


def renderer_with(
    planner: FakePlanner,
    windows: list[Window] | None = None,
    geometry: ChunkGeometry = GEOMETRY,
) -> SentiAvatarRenderer:
    """A renderer warmed up on a window that stands still at 100 cm."""
    renderer = SentiAvatarRenderer(
        planner=FakePlanner(PLAN),
        encoder=FakeEncoder(),
        decoder=ScriptedDecoder([window(geometry=geometry)]),
        infill_model=FakeInfill(),
        geometry=geometry,
        action_text="动作：说话",
        device=torch.device("cpu"),
    )
    renderer.warm_up()
    renderer.planner = planner
    renderer.decoder = ScriptedDecoder(windows or [window(geometry=geometry)])
    return renderer


def first_state(
    renderer: SentiAvatarRenderer, seed: int | None = None
) -> SentiAvatarState:
    return renderer.prepare_state(SessionSettings(seed=seed)).result()


def frames_of(rows: list[bytes]) -> np.ndarray:
    return np.stack([np.frombuffer(row, dtype="<f4") for row in rows])


def test_the_stage_advertises_the_skeleton_the_wait_and_the_seed_of_its_port():
    stage = sentiavatar_stage()
    (port,) = stage.session_ports().plugin_output
    assert (port.modality, port.format, port.params["fps"]) == (MOTION, BVH_MOTION, 20)
    assert len(port.params["joints"]) == len(port.params["parents"]) == 63
    assert port.params["features"] == 3 + 4 * 63 + 52
    assert port.params["reply_media_wait_ms"] == 800 + 400 + 800
    assert port.params["avatar_settings"] == ["seed"]
    stage.factory.lookahead_ms = 800
    stage.factory.render_lead_ms = 500
    (port,) = stage.session_ports().plugin_output
    assert port.params["reply_media_wait_ms"] == 800 + 800 + 500


def test_a_stage_without_a_speech_sample_rate_fails_before_launch():
    stage = sentiavatar_stage()
    with pytest.raises(ValueError, match="factory.speech_sample_rate_hz"):
        stage.check_launch_inputs()
    stage.factory.speech_sample_rate_hz = SPEECH_RATE_HZ
    stage.check_launch_inputs()


def test_only_the_streaming_cascade_offers_the_sentiavatar_stage():
    assert SENTIAVATAR_STAGE not in Qwen3OmniSessionPipelineConfig.groups_by_stage()


def test_a_sessions_first_chunk_leaves_the_idle_pose_without_a_jump():
    renderer = renderer_with(
        FakePlanner(PLAN), [window(root_step_cm=1.0, height_cm=108.0)]
    )
    idle = frames_of([renderer.idle_picture])[0]
    _, rows = renderer.render(first_state(renderer), SPEECH)
    frames = frames_of(rows)
    assert frames.shape == (CHUNK_FRAMES, FEATURES_PER_FRAME)
    assert np.allclose(frames[0, :3] - idle[:3], [1 / 8, 1.0, -1 / 8])
    assert np.allclose(frames[LOOKAHEAD_FRAMES - 1 :, 1], 108.0)
    assert np.allclose(np.diff(frames[LOOKAHEAD_FRAMES - 1 :, 0]), 1.0)


def test_chunks_join_the_previous_windows_look_ahead_and_carry_the_horizontal_root():
    renderer = renderer_with(
        FakePlanner(PLAN),
        [
            window(root_step_cm=1.0, rotation=QUARTER_TURN, face=1.0),
            window(root_step_cm=2.0, height_cm=92.0),
        ],
    )
    state, first_rows = renderer.render(first_state(renderer), SPEECH)
    _, second_rows = renderer.render(state, SPEECH)
    first, second = frames_of(first_rows), frames_of(second_rows)
    steps = np.arange(1, CHUNK_FRAMES + 1)
    weights = np.minimum(steps / LOOKAHEAD_FRAMES, 1.0)
    assert np.allclose(
        second[:, 0], first[-1, 0] + (1 - weights) * steps + weights * 2 * steps
    )
    assert np.allclose(second[:, 2] - first[-1, 2], first[-1, 0] - second[:, 0])
    assert np.allclose(second[:, 1], 100.0 - 8.0 * weights)
    angle = 2 * np.degrees(np.arccos(second[:, 3].clip(-1, 1)))
    assert np.allclose(angle, 90.0 * (1 - weights), atol=0.1)
    assert np.allclose(second[:, 3 + 4 * len(JOINTS)], 1 - weights)


def test_a_look_ahead_longer_than_a_chunk_blends_the_whole_chunk():
    geometry = geometry_with(1200)
    renderer = renderer_with(FakePlanner(PLAN), geometry=geometry)
    speech = np.zeros(geometry.window_samples, dtype=np.float32)
    state, _ = renderer.render(first_state(renderer), speech)
    _, rows = renderer.render(state, speech)
    assert frames_of(rows).shape == (CHUNK_FRAMES, FEATURES_PER_FRAME)


def test_a_plan_without_two_keyframes_holds_the_pose_and_the_next_chunk_leaves_it():
    planner = FakePlanner(PLAN)
    renderer = renderer_with(planner, [window(root_step_cm=1.0, height_cm=108.0)])
    state, rows = renderer.render(first_state(renderer), SPEECH)
    shown = frames_of(rows)[-1]
    planner.keyframes = PLAN[:1]
    held, held_rows = renderer.render(state, SPEECH)
    assert held_rows == [b""] * CHUNK_FRAMES
    planner.keyframes = PLAN
    _, rows = renderer.render(held, SPEECH)
    assert np.allclose(frames_of(rows)[0, :3] - shown[:3], [1 / 8, 0.0, -1 / 8])


def test_a_chunk_rendered_again_repeats_and_a_sessions_seed_sets_its_plans():
    planner = FakePlanner(PLAN)
    renderer = renderer_with(planner, [window(root_step_cm=1.0)])
    state = first_state(renderer, seed=7)
    next_state, rows = renderer.render(state, SPEECH)
    renderer.render(next_state, SPEECH)
    _, again = renderer.render(state, SPEECH)
    assert rows == again
    renderer.render(first_state(renderer, seed=8), SPEECH)
    renderer.render(first_state(renderer), SPEECH)
    first, second, repeated, other, default = planner.seeds
    assert first == repeated
    assert len({first, second, other, default}) == 4
    renderer.render(first_state(renderer), SPEECH)
    assert planner.seeds[-1] == default


class Session:
    def __init__(
        self,
        hooks: SpeechVideoHooks,
        name: str,
        params: dict[str, object] | None = None,
    ) -> None:
        self.hooks = hooks
        self.identity = SessionIdentity(name)
        self.outputs: list[TimedChunk] = []
        self.errors: list[BaseException] = []
        self.changed = threading.Condition()
        hooks.open(self.identity, OmniRequest(None, params=params or {}))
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

    def append(self, chunk: TimedChunk) -> None:
        self.hooks.append(
            chunk,
            StagePayload("x", OmniRequest(None), None),
            SessionContext(
                session_identity=self.identity,
                cancelled=threading.Event(),
                emit=self.emit,
            ),
        )

    def user(self, t_ms: float) -> None:
        pcm = np.zeros(1600, dtype="<i2").tobytes()
        self.append(TimedChunk(AUDIO, t_ms, 100, 0, pcm, format=PCM16))

    def speech(self, ms: int) -> None:
        pcm = np.zeros(ms * SPEECH_RATE_HZ // 1000, dtype="<f4").tobytes()
        self.append(TimedChunk(AUDIO, 0, ms, 0, pcm, format=PCM_F32, turn=1))

    def wait_for(self, condition) -> None:
        with self.changed:
            assert self.changed.wait_for(condition, timeout=WAIT_S)


def hooks_with(renderer: SentiAvatarRenderer) -> SpeechVideoHooks:
    return SpeechVideoHooks(
        renderer,
        SPEECH_RATE_HZ,
        render_lead_ms=800,
        max_output_lead_ms=1600,
        clock=lambda: 100.0,
        should_start_chunk_at_reply=True,
    )


def test_a_reply_starts_a_chunk_of_poses_after_held_frames():
    hooks = hooks_with(renderer_with(FakePlanner(PLAN), [window(root_step_cm=1.0)]))
    session = Session(hooks, "session", {"avatar": {"seed": 7}})
    session.user(0)
    session.speech(2000)
    session.wait_for(lambda: len(session.outputs) >= 2 * CHUNK_FRAMES)
    hooks.close(session.identity)
    assert {(chunk.modality, chunk.format) for chunk in session.outputs} == {
        (MOTION, BVH_MOTION)
    }
    first_pose = next(
        index for index, chunk in enumerate(session.outputs) if chunk.turn == 1
    )
    held, poses = session.outputs[:first_pose], session.outputs[first_pose:]
    assert held[0].payload == hooks.renderer.idle_picture
    assert {chunk.payload for chunk in held[1:]} == {b""}
    assert all(chunk.payload for chunk in poses[:CHUNK_FRAMES])


def test_a_failed_plan_fails_its_session_and_the_next_one_renders():
    planner = FakePlanner(PLAN)
    hooks = hooks_with(renderer_with(planner))
    planner.error = RuntimeError("the motion plan did not complete")
    failed = Session(hooks, "failed")
    failed.user(0)
    failed.speech(2000)
    failed.wait_for(lambda: failed.errors)
    planner.error = None
    other = Session(hooks, "other")
    other.user(0)
    other.speech(2000)
    other.wait_for(lambda: any(chunk.turn == 1 for chunk in other.outputs))
    for session in (failed, other):
        hooks.close(session.identity)
    assert other.errors == []


def test_an_interrupted_reply_renders_its_cut_chunk_again_with_the_same_plan():
    planner = FakePlanner(PLAN)
    hooks = hooks_with(renderer_with(planner))
    session = Session(hooks, "session")
    session.user(0)
    session.speech(2000)
    session.wait_for(lambda: any(chunk.turn == 1 for chunk in session.outputs))
    for t_ms in range(100, 1100, 100):
        session.user(t_ms)
    published = len(session.outputs)
    hooks.control(session.identity, control_chunk(INTERRUPT, turn=1))
    session.wait_for(
        lambda: any(
            chunk.turn is None and chunk.payload
            for chunk in session.outputs[published:]
        )
    )
    hooks.close(session.identity)
    assert planner.seeds[-1] == planner.seeds[0]


@pytest.fixture
def stage_planner(monkeypatch) -> FakePlanner:
    """The planner of a create_scheduler that loads no checkpoint."""
    planner = FakePlanner(PLAN)
    for name, value in {
        "resolve_concrete_device": torch.device("cpu", 0),
        "load_release_meta": None,
        "checkpoint_dir": Path("checkpoint"),
        "MotionPlanner": planner,
        "SpeechEncoder": FakeEncoder(),
        "load_body_codec": None,
        "load_face_codec": None,
        "load_infill_model": FakeInfill(),
        "MotionDecoder": ScriptedDecoder([window()]),
    }.items():
        monkeypatch.setattr(
            renderer_module, name, lambda *args, value=value, **options: value
        )
    return planner


def test_a_stopped_stage_closes_its_planner_and_plans_off_the_main_thread(
    stage_planner,
):
    scheduler = renderer_module.create_scheduler(
        speech_sample_rate_hz=SPEECH_RATE_HZ, max_output_lead_ms=400
    )
    assert len(stage_planner.threads) == 1
    assert threading.main_thread().ident not in stage_planner.threads
    assert not stage_planner.is_closed
    scheduler.stop()
    assert stage_planner.is_closed


def test_a_warm_up_that_plans_no_motion_fails_the_start_and_closes_the_planner(
    stage_planner,
):
    stage_planner.keyframes = []
    with pytest.raises(RuntimeError, match="warm-up"):
        renderer_module.create_scheduler(
            speech_sample_rate_hz=SPEECH_RATE_HZ, max_output_lead_ms=400
        )
    assert stage_planner.is_closed


def test_the_sentiavatar_profile_is_the_motion_profile_with_the_sentiavatar_stage():
    sentiavatar = yaml.safe_load(SENTIAVATAR_PROFILE.read_text())
    motion = yaml.safe_load(MOTION_PROFILE.read_text())
    stages = sentiavatar.pop("stages")
    assert stages.pop(SENTIAVATAR_STAGE)["factory"]["speech_sample_rate_hz"] == 24000
    motion_stages = motion.pop("stages")
    motion_stages.pop("ellsa2_motion")
    assert stages == motion_stages
    assert sentiavatar["session_nodes"].pop("motion") == {
        "stages": [SENTIAVATAR_STAGE],
        "inputs": [
            "input:pcm16",
            "tts:pcm_f32le",
            "tts:session",
            {"kind": "control", "source": "dialog", "event": INTERRUPT},
        ],
    }
    assert sentiavatar["session_publish"].pop("motion") == [BVH_MOTION]
    assert sentiavatar.pop("model_path") == str(
        SENTIAVATAR_PROFILE.parent.relative_to(ROOT)
    )
    motion["session_nodes"].pop("motion")
    motion["session_publish"].pop("motion")
    motion.pop("model_path")
    assert sentiavatar == motion
    config = ConfigManager.from_file(str(SENTIAVATAR_PROFILE)).config
    assert "motion" in config.session_graph().reading_nodes("tts", PCM_F32)
    assert config.stage_factory_kwargs(SENTIAVATAR_STAGE) == {
        "max_output_lead_ms": config.max_output_lead_ms
    }
    assert config.stage_named(SENTIAVATAR_STAGE).allow_child_processes
    (port,) = config.session_ports().plugin_output
    assert (port.modality, port.format) == (MOTION, BVH_MOTION)
