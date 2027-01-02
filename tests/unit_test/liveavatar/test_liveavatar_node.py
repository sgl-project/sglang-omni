# SPDX-License-Identifier: Apache-2.0

import io
import random
from concurrent.futures import Future
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from sglang_omni.config.manager import ConfigManager
from sglang_omni.models.liveavatar.engine import (
    EngineSettings,
    SessionJob,
    reference_picture,
)
from sglang_omni.models.liveavatar.model import REF_DISTANCE
from sglang_omni.models.liveavatar.node import (
    LIVEAVATAR_STAGE,
    STEPS,
    LiveAvatarFactoryArgs,
    frame_size,
    liveavatar_stage,
)
from sglang_omni.models.liveavatar.renderer import PRIME_BLOCKS, LiveAvatarRenderer
from sglang_omni.models.qwen3_omni.config import Qwen3OmniSessionPipelineConfig
from sglang_omni.models.speech_video_common.formats import JPEG_FRAME, VIDEO
from sglang_omni.models.speech_video_common.session import (
    ChunkGeometry,
    SessionSettings,
)
from sglang_omni.proto.avatar import MAX_AVATAR_SEED
from sglang_omni.proto.streams import INTERRUPT, PCM_F32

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
SEED = 420
EXIF_ORIENTATION = 0x0112
GEOMETRY = ChunkGeometry(
    fps=25, chunk_frames=12, context_samples=16000, lookahead_samples=3840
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


def test_a_cascade_runs_live_avatar_and_publishes_frames_of_the_portraits_size(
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
    assert port.params["avatar_settings"] == ["image", "prompt", "seed"]
    assert port.params["chunk_ms"] == 480
    assert port.params["reply_media_wait_ms"] == 480 + 240 + 1600
    assert config.stage_factory_kwargs(LIVEAVATAR_STAGE) == {
        "max_output_lead_ms": config.max_output_lead_ms
    }


def test_a_landscape_reference_publishes_landscape_frames(tmp_path):
    path = tmp_path / "landscape.png"
    Image.new("RGB", (720, 400), (120, 90, 60)).save(path)
    factory = {
        "image": str(path),
        "prompt": "A man speaks to the camera.",
        "speech_sample_rate_hz": SPEECH_RATE_HZ,
    }
    config = ConfigManager.from_file(
        str(profile_with_liveavatar(tmp_path, factory))
    ).config
    (port,) = config.session_ports().plugin_output
    assert (port.params["width"], port.params["height"]) == (704, 384)


def test_the_liveavatar_profile_is_the_inkling_profile_with_a_liveavatar_node_on_its_speech():
    liveavatar = yaml.safe_load(LIVEAVATAR_PROFILE.read_text())
    inkling = yaml.safe_load(INKLING_PROFILE.read_text())
    liveavatar["stages"].pop(LIVEAVATAR_STAGE)
    assert liveavatar["session_nodes"].pop("liveavatar") == LIVEAVATAR_NODE
    assert liveavatar["session_publish"].pop("liveavatar") == [JPEG_FRAME]
    for profile in (liveavatar, inkling):
        profile.pop("model_path")
        for service in profile["services"]:
            service.pop("env")
    assert liveavatar == inkling


def test_the_liveavatar_profiles_component_nodes_open_a_session_that_sets_an_avatar():
    settings = ConfigManager.from_file(str(LIVEAVATAR_PROFILE)).config.component_graph()
    assert settings.apply({"avatar": {"prompt": "smile", "seed": 7}}) == settings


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


@pytest.mark.parametrize(
    ("picture_size", "frames"),
    [
        # Note (Junnan Li): The sizes of the authors' examples fashion_blogger.jpg, dwarven_blacksmith.jpg, livestream_2.jpg and llya.png, and the frames their get_gen_size makes of them under --size 720*400.
        ((400, 720), (384, 704)),
        ((720, 400), (704, 384)),
        ((764, 733), (512, 512)),
        ((2412, 1529), (640, 448)),
    ],
)
def test_the_frames_fit_the_pictures_shape_into_the_authors_area(
    tmp_path, picture_size, frames
):
    path = tmp_path / "picture.png"
    Image.new("RGB", picture_size).save(path)
    assert frame_size(str(path), None, None) == frames
    assert frame_size(str(path), 448, 448) == (448, 448)


def test_a_reference_stored_on_its_side_is_turned_upright(tmp_path):
    stored = np.zeros((400, 720, 3), dtype=np.uint8)
    stored[:, :360] = 255
    picture = Image.fromarray(stored)
    exif = picture.getexif()
    exif[EXIF_ORIENTATION] = 6
    path = tmp_path / "sideways.jpg"
    picture.save(path, exif=exif)
    assert frame_size(str(path), None, None) == (384, 704)
    upright = reference_picture(str(path), 384, 704)
    assert upright.shape == (704, 384, 3)
    assert upright[40:300].min() > 200 and upright[-300:-40].max() < 50


class Engine:
    def __init__(self) -> None:
        self.jobs: list[tuple[int, list[int], np.ndarray]] = []
        self.epochs: list[int] = []
        self.sessions: list[SessionJob] = []

    def open_session(self, job: SessionJob) -> int:
        self.sessions.append(job)
        return len(self.sessions)

    def submit(
        self, epoch: int, block: int, distances: list[int], speech: np.ndarray
    ) -> Future:
        self.jobs.append((block, distances, speech.copy()))
        self.epochs.append(epoch)
        future: Future = Future()
        future.set_result([f"b{block}:{k}".encode() for k in range(12)])
        return future


def live_avatar_renderer(
    prime_session: bool, seed: int = SEED
) -> tuple[Engine, LiveAvatarRenderer]:
    engine = Engine()
    settings = EngineSettings(
        picture=np.zeros((64, 64, 3), dtype=np.uint8),
        prompt="A woman speaks to the camera.",
        seed=seed,
        context_samples=GEOMETRY.context_samples,
        lookahead_samples=GEOMETRY.lookahead_samples,
        jpeg_quality=80,
        devices=(0, 1),
        fp8=True,
    )
    return engine, LiveAvatarRenderer(engine, settings, GEOMETRY, prime_session)


def authors_distances(blocks: int, seed: int = SEED) -> list[list[int]]:
    generators = [random.Random(seed * STEPS + step) for step in range(STEPS)]
    return [
        [generator.randint(*REF_DISTANCE) for generator in generators]
        for _ in range(blocks)
    ]


def test_a_primed_session_sends_its_silent_blocks_before_its_first_chunk():
    engine, renderer = live_avatar_renderer(prime_session=True)
    state = renderer.prepare_state(SessionSettings()).result()
    assert state.block == PRIME_BLOCKS
    assert [block for block, _, _ in engine.jobs] == list(range(PRIME_BLOCKS))
    assert all(not speech.any() for _, _, speech in engine.jobs)
    speech = np.full(GEOMETRY.window_samples, 0.5, dtype=np.float32)
    state, jpegs = renderer.render(state, speech)
    assert jpegs == [f"b{PRIME_BLOCKS}:{k}".encode() for k in range(12)]
    assert engine.jobs[-1][0] == PRIME_BLOCKS
    assert [distances for _, distances, _ in engine.jobs] == authors_distances(
        PRIME_BLOCKS + 1
    )


def test_an_unprimed_session_renders_its_first_chunk_as_its_first_block():
    engine, renderer = live_avatar_renderer(prime_session=False)
    state = renderer.prepare_state(SessionSettings()).result()
    assert engine.jobs == []
    renderer.render(state, np.zeros(GEOMETRY.window_samples, dtype=np.float32))
    assert [block for block, _, _ in engine.jobs] == [0]


def test_the_seed_option_seeds_the_reference_distances():
    engine, renderer = live_avatar_renderer(prime_session=True, seed=7)
    renderer.prepare_state(SessionSettings()).result()
    assert engine.sessions == [SessionJob(image=None, prompt=None, seed=7)]
    assert [distances for _, distances, _ in engine.jobs] == authors_distances(
        PRIME_BLOCKS, seed=7
    )
    for seed in (-1, MAX_AVATAR_SEED + 1):
        with pytest.raises(ValueError, match="seed"):
            LiveAvatarFactoryArgs(seed=seed)


def test_a_session_renders_from_its_own_avatar_and_the_next_from_the_stages():
    engine, renderer = live_avatar_renderer(prime_session=True)
    picture = io.BytesIO()
    Image.new("RGB", (96, 64), (200, 30, 30)).save(picture, format="PNG")
    own = SessionSettings(image=picture.getvalue(), prompt="A man smiles.", seed=7)
    speech = np.zeros(GEOMETRY.window_samples, dtype=np.float32)
    renderer.render(renderer.prepare_state(own).result(), speech)
    renderer.render(renderer.prepare_state(SessionSettings()).result(), speech)
    assert engine.sessions == [
        SessionJob(image=own.image, prompt="A man smiles.", seed=7),
        SessionJob(image=None, prompt=None, seed=SEED),
    ]
    assert engine.epochs == [1] * (PRIME_BLOCKS + 1) + [2] * (PRIME_BLOCKS + 1)
    assert [distances for _, distances, _ in engine.jobs] == authors_distances(
        PRIME_BLOCKS + 1, seed=7
    ) + authors_distances(PRIME_BLOCKS + 1)
    with Image.open(io.BytesIO(renderer.idle_picture_for(own))) as idle:
        assert idle.size == (64, 64)
        assert idle.getpixel((32, 32))[0] > 150
    assert renderer.idle_picture_for(SessionSettings()) == renderer.idle_picture


def launch_stage(tmp_path: Path, **changes):
    factory = {
        "image": str(portrait(tmp_path)),
        "prompt": "A woman speaks to the camera.",
        "speech_sample_rate_hz": SPEECH_RATE_HZ,
    }
    factory.update(changes.pop("factory", {}))
    stage = liveavatar_stage()
    return stage.model_copy(
        update={"factory": LiveAvatarFactoryArgs(**factory), **changes}
    )


def test_the_launch_check_accepts_the_default_layout(tmp_path):
    launch_stage(tmp_path).check_launch_inputs()


def test_the_launch_check_refuses_a_missing_prompt(tmp_path):
    with pytest.raises(ValueError, match="factory.prompt"):
        launch_stage(tmp_path, factory={"prompt": None}).check_launch_inputs()


def test_the_launch_check_takes_any_number_of_dit_gpus_that_divides_the_heads(
    tmp_path,
):
    launch_stage(tmp_path, runtime_gpu_ids=[0, 1, 2]).check_launch_inputs()
    for gpus in ([0], [0, 1, 2, 3]):
        with pytest.raises(ValueError, match="runtime_gpu_ids"):
            launch_stage(tmp_path, runtime_gpu_ids=gpus).check_launch_inputs()


def test_the_launch_check_refuses_a_missing_speech_sample_rate(tmp_path):
    with pytest.raises(ValueError, match="factory.speech_sample_rate_hz"):
        launch_stage(
            tmp_path, factory={"speech_sample_rate_hz": None}
        ).check_launch_inputs()


def test_the_launch_check_refuses_a_width_without_a_height(tmp_path):
    with pytest.raises(ValueError, match="factory.width and factory.height together"):
        launch_stage(tmp_path, factory={"width": 384}).check_launch_inputs()


def test_the_launch_check_refuses_a_picture_cut_short(tmp_path):
    path = tmp_path / "portrait.jpg"
    pixels = np.random.default_rng(0).integers(0, 256, (256, 256, 3), dtype=np.uint8)
    Image.fromarray(pixels).save(path, quality=95)
    stage = launch_stage(tmp_path, factory={"image": str(path)})
    stage.check_launch_inputs()
    whole = path.read_bytes()
    path.write_bytes(whole[: len(whole) // 2])
    with pytest.raises(OSError, match="truncated"):
        stage.check_launch_inputs()
