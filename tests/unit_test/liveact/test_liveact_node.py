# SPDX-License-Identifier: Apache-2.0

import inspect
import io
import threading
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from PIL import Image, UnidentifiedImageError
from pydantic import ValidationError

from sglang_omni.config.manager import ConfigManager
from sglang_omni.models.liveact import renderer
from sglang_omni.models.liveact.model import AvatarEncoding, LiveActState
from sglang_omni.models.liveact.node import (
    LIVEACT_STAGE,
    LiveActFactoryArgs,
    liveact_stage,
)
from sglang_omni.models.liveact.renderer import (
    GEOMETRY,
    FirstStateStep,
    LiveActRenderer,
    RenderStep,
    create_scheduler,
    load_model,
    watch_follower,
)
from sglang_omni.models.qwen3_omni.config import Qwen3OmniSessionPipelineConfig
from sglang_omni.models.speech_video_common.formats import JPEG_FRAME, VIDEO
from sglang_omni.models.speech_video_common.session import SessionSettings
from sglang_omni.proto.streams import INTERRUPT, PCM_F32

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


def test_the_liveact_profiles_component_nodes_open_a_session_that_sets_an_avatar():
    """The bundled profile's component nodes take a Session's avatar and keep their settings."""
    settings = ConfigManager.from_file(str(LIVEACT_PROFILE)).config.component_graph()
    assert settings.apply({"avatar": {"prompt": "smile", "seed": 7}}) == settings


def test_only_the_streaming_cascade_offers_the_liveact_stage():
    assert LIVEACT_STAGE not in Qwen3OmniSessionPipelineConfig.groups_by_stage()


def test_a_stage_without_a_readable_portrait_fails_before_launch(tmp_path):
    stage = liveact_stage()
    stage.factory.speech_sample_rate_hz = SPEECH_RATE_HZ
    with pytest.raises(ValueError, match="factory.image"):
        stage.check_launch_inputs()
    image = tmp_path / "portrait.png"
    Image.new("RGB", (64, 64)).save(image)
    stage.factory.image = str(image)
    stage.check_launch_inputs()
    image.write_bytes(b"not a picture")
    with pytest.raises(UnidentifiedImageError):
        stage.check_launch_inputs()


def test_a_stage_without_a_speech_sample_rate_fails_before_launch(tmp_path):
    """A profile that leaves out the speech sample rate is refused by the launch check."""
    stage = liveact_stage()
    image = tmp_path / "portrait.png"
    Image.new("RGB", (64, 64)).save(image)
    stage.factory.image = str(image)
    with pytest.raises(ValueError, match="factory.speech_sample_rate_hz"):
        stage.check_launch_inputs()


def test_a_portrait_cut_short_fails_before_launch(tmp_path):
    """A JPEG that ends inside its pixel data is refused by the launch check."""
    stage = liveact_stage()
    stage.factory.speech_sample_rate_hz = SPEECH_RATE_HZ
    image = tmp_path / "portrait.jpg"
    pixels = np.random.default_rng(0).integers(0, 256, (256, 256, 3), dtype=np.uint8)
    Image.fromarray(pixels).save(image, quality=95)
    stage.factory.image = str(image)
    stage.check_launch_inputs()
    whole = image.read_bytes()
    image.write_bytes(whole[: len(whole) // 2])
    with pytest.raises(OSError, match="truncated"):
        stage.check_launch_inputs()


def test_a_frame_side_that_is_no_multiple_of_16_is_refused_by_the_config():
    """A width or height the transformer cannot tile is refused when the profile is read, not after the model has loaded."""
    assert LiveActFactoryArgs(width=448, height=448).width == 448
    for size in ({"width": 424}, {"height": 730}):
        with pytest.raises(ValidationError):
            LiveActFactoryArgs(**size)


def test_a_chunk_is_one_model_block_and_its_window_the_blocks_speech():
    # Note (Junnan Li): generate.py --steam_audio makes a block's 32 new frames from the speech of the 53 frames it reads and 2 past them, at 20 fps.
    assert GEOMETRY.chunk_ms == 1600
    assert GEOMETRY.window_samples == (53 + 2) * 800
    assert GEOMETRY.lookahead_ms == 100


def test_the_output_changing_options_are_factory_arguments_on_by_default():
    """fp8 and prime reach create_scheduler under their own names, and both are on unless a profile turns them off."""
    parameters = inspect.signature(create_scheduler).parameters
    for option in ("fp8", "prime"):
        assert LiveActFactoryArgs.model_fields[option].default is None
        assert parameters[option].default is True
    assert LiveActFactoryArgs(fp8=False, prime=False).model_dump(exclude_none=True) == {
        "fp8": False,
        "prime": False,
    }


def test_the_encoder_options_keep_t5_on_the_cpu_and_clip_on_the_gpu_by_default():
    """t5_device and clip_offload reach create_scheduler under their own names, and a t5_device other than cpu or gpu is refused."""
    parameters = inspect.signature(create_scheduler).parameters
    assert parameters["t5_device"].default == "cpu"
    assert parameters["clip_offload"].default is False
    for option in ("t5_device", "clip_offload"):
        assert LiveActFactoryArgs.model_fields[option].default is None
    assert LiveActFactoryArgs(t5_device="gpu", clip_offload=True).model_dump(
        exclude_none=True
    ) == {"t5_device": "gpu", "clip_offload": True}
    with pytest.raises(ValidationError):
        LiveActFactoryArgs(t5_device="cuda")


@pytest.mark.parametrize(
    "fp8, prime, t5_device, clip_offload",
    [(True, True, "cpu", False), (False, False, "gpu", True)],
)
def test_the_model_is_loaded_with_the_stages_options(
    monkeypatch, tmp_path, fp8, prime, t5_device, clip_offload
):
    class Model:
        def __init__(self, device, image, **kwargs) -> None:
            self.kwargs = kwargs

        def compile(self) -> None:
            pass

    monkeypatch.setattr(renderer, "LiveActModel", Model)
    image = tmp_path / "portrait.png"
    Image.new("RGB", (64, 64)).save(image)
    model = load_model(
        torch.device("cpu"),
        None,
        str(image),
        64,
        64,
        "prompt",
        fp8,
        prime,
        t5_device,
        clip_offload,
    )
    assert model.kwargs["fp8"] is fp8
    assert model.kwargs["prime"] is prime
    assert model.kwargs["t5_device"] == t5_device
    assert model.kwargs["clip_offload"] is clip_offload


def test_a_sessions_first_state_is_drawn_from_its_seed_or_42():
    class Model:
        device = torch.device("cpu")

        def __init__(self) -> None:
            self.seeds: list[int] = []

        def first_state(self, seed: int, avatar: AvatarEncoding | None) -> int:
            self.seeds.append(seed)
            return seed

    model = Model()
    liveact = LiveActRenderer(model, [], threading.Event())
    assert liveact.prepare_state(SessionSettings(seed=7)).result() == 7
    assert liveact.prepare_state(SessionSettings()).result() == 42
    assert model.seeds == [7, 42]


def test_a_sessions_own_picture_is_its_idle_picture_at_the_stages_frame_size():
    """A Session with its own picture shows it, cropped to the stage's frame, until its first reply, and one without shows the stage's."""

    class Model:
        device = torch.device("cpu")
        width = 64
        height = 96

    liveact = LiveActRenderer(Model(), [], threading.Event())
    liveact.idle_picture = b"stage-picture"
    image = io.BytesIO()
    Image.new("RGB", (300, 100), "red").save(image, format="PNG")
    picture = liveact.idle_picture_for(SessionSettings(image=image.getvalue()))
    assert picture != liveact.idle_picture
    with Image.open(io.BytesIO(picture)) as shown:
        assert (shown.format, shown.size) == ("JPEG", (64, 96))
        red, green, blue = shown.convert("RGB").getpixel((32, 48))
    assert red > 240 and green < 16 and blue < 16
    assert liveact.idle_picture_for(SessionSettings()) == b"stage-picture"


class AvatarModel:
    """Stands in for LiveActModel on the first GPU: encode_avatar encodes a prompt or fails as told."""

    device = torch.device("cpu")

    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.encoded: list[tuple[bytes | None, str | None]] = []
        self.avatars: list[AvatarEncoding | None] = []

    def encode_avatar(self, image: bytes | None, prompt: str | None) -> AvatarEncoding:
        self.encoded.append((image, prompt))
        if self.error is not None:
            raise self.error
        else:
            return AvatarEncoding(text=torch.zeros(3, 4096), clip=None, pixels=None)

    def first_state(self, seed: int, avatar: AvatarEncoding | None) -> int:
        self.avatars.append(avatar)
        return seed


class Pipe:
    def __init__(self) -> None:
        self.sent: list[FirstStateStep | RenderStep | None] = []

    def send(self, step: FirstStateStep | RenderStep | None) -> None:
        self.sent.append(step)


class StoppingPipe(Pipe):
    """The other GPU's end of the pipe: its process exits when it is told to stop."""

    def __init__(self, process: "OtherGpuProcess") -> None:
        super().__init__()
        self.process = process

    def send(self, step: FirstStateStep | RenderStep | None) -> None:
        super().send(step)
        if step is None:
            self.process.exit(0)
        else:
            pass


class OtherGpuProcess:
    """Stands in for the other GPU's process: it runs until the test lets it exit with a code."""

    pid = 4242

    def __init__(self) -> None:
        self.exited = threading.Event()
        self.exitcode: int | None = None

    def join(self, timeout: float | None = None) -> None:
        self.exited.wait(timeout)

    def exit(self, code: int) -> None:
        self.exitcode = code
        self.exited.set()


def test_a_sessions_avatar_is_encoded_on_the_first_gpu_and_the_other_gets_its_encoding():
    """The other GPU is sent the prompt's encoding, not the context made from it, and a Session that sets nothing sends none."""
    model, pipe = AvatarModel(), Pipe()
    liveact = LiveActRenderer(model, [(OtherGpuProcess(), pipe)], threading.Event())
    assert liveact.prepare_state(SessionSettings(prompt="smile", seed=7)).result() == 7
    assert liveact.prepare_state(SessionSettings()).result() == 42
    assert model.encoded == [(None, "smile")]
    assert [step.seed for step in pipe.sent] == [7, 42]
    assert pipe.sent[0].avatar is model.avatars[0]
    assert pipe.sent[1].avatar is None and model.avatars[1] is None


def test_a_session_whose_avatar_fails_to_encode_fails_its_first_state_alone():
    model, pipe = AvatarModel(ValueError("broken portrait")), Pipe()
    liveact = LiveActRenderer(model, [(OtherGpuProcess(), pipe)], threading.Event())
    prepared = liveact.prepare_state(SessionSettings(image=b"png"))
    assert str(prepared.exception(timeout=5)) == "broken portrait"
    assert pipe.sent == [] and model.avatars == []
    assert liveact.prepare_state(SessionSettings()).result() == 42


class SlowAvatarModel(AvatarModel):
    """Its encoding waits for the test, as T5 takes seconds on the CPU."""

    def __init__(self) -> None:
        super().__init__()
        self.encoding = threading.Event()
        self.release = threading.Event()

    def encode_avatar(self, image: bytes | None, prompt: str | None) -> AvatarEncoding:
        self.encoding.set()
        assert self.release.wait(5)
        return super().encode_avatar(image, prompt)


def test_a_session_opened_during_another_ones_encoding_takes_its_first_state_after_it():
    """Every GPU takes first states in the order their Sessions opened, so a Session that closed while its avatar was encoding does not replace the next one's."""
    model, pipe = SlowAvatarModel(), Pipe()
    liveact = LiveActRenderer(model, [(OtherGpuProcess(), pipe)], threading.Event())
    closed = liveact.prepare_state(SessionSettings(prompt="smile", seed=7))
    assert model.encoding.wait(5)
    current = liveact.prepare_state(SessionSettings())
    model.release.set()
    assert (closed.result(5), current.result(5)) == (7, 42)
    assert [step.seed for step in pipe.sent] == [7, 42]
    assert model.avatars[1] is None


class SessionModel:
    """Stands in for LiveActModel: it holds the Session that opened last and fails a first state when told."""

    device = torch.device("cpu")

    def __init__(self, error: Exception | None = None) -> None:
        self.session = 2
        self.error = error

    def first_state(self, seed: int, avatar: AvatarEncoding | None) -> int:
        assert self.error is not None
        raise self.error


def test_a_chunk_of_a_session_the_model_has_left_starts_on_no_gpu():
    """The model's memory is the last opened Session's, so a chunk of an earlier one is refused before any GPU is sent it."""
    pipe = Pipe()
    liveact = LiveActRenderer(
        SessionModel(), [(OtherGpuProcess(), pipe)], threading.Event()
    )
    state = LiveActState(generator_state=torch.zeros(1), first=False, session=1)
    with pytest.raises(RuntimeError, match="Session"):
        liveact.render(state, np.zeros(1, dtype=np.float32))
    assert pipe.sent == []


def test_a_step_that_fails_on_a_stage_of_two_gpus_stops_the_stage(monkeypatch):
    """The other GPU is inside the step that failed here, so the stage ends; on one GPU the Session alone fails."""
    stopped = threading.Event()
    monkeypatch.setattr(renderer, "terminate_gpu_worker", stopped.set)
    split = LiveActRenderer(
        SessionModel(RuntimeError("out of memory")),
        [(OtherGpuProcess(), Pipe())],
        threading.Event(),
    )
    assert str(split.prepare_state(SessionSettings()).exception(5)) == "out of memory"
    assert stopped.is_set()
    stopped.clear()
    alone = LiveActRenderer(
        SessionModel(RuntimeError("out of memory")), [], threading.Event()
    )
    assert str(alone.prepare_state(SessionSettings()).exception(5)) == "out of memory"
    assert not stopped.is_set()


def test_the_stage_stops_when_the_other_gpus_process_exits(monkeypatch):
    """The first GPU would wait for a process that is gone, so the stage ends when one exits; after a close its exit is an orderly stop."""
    stopped = threading.Event()
    monkeypatch.setattr(renderer, "terminate_gpu_worker", stopped.set)
    monkeypatch.setattr(renderer.dist, "destroy_process_group", lambda: None)
    closing, is_closing = OtherGpuProcess(), threading.Event()
    watcher = threading.Thread(target=watch_follower, args=(closing, is_closing))
    watcher.start()
    liveact = LiveActRenderer(
        SessionModel(), [(closing, StoppingPipe(closing))], is_closing
    )
    liveact.close()
    watcher.join(5)
    assert not watcher.is_alive() and not stopped.is_set()
    with pytest.raises(RuntimeError, match="closing"):
        liveact.render(
            LiveActState(generator_state=torch.zeros(1), first=False, session=2),
            np.zeros(1, dtype=np.float32),
        )
    lost = OtherGpuProcess()
    lost.exit(1)
    watch_follower(lost, threading.Event())
    assert stopped.is_set()
