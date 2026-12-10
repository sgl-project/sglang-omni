# SPDX-License-Identifier: Apache-2.0

import inspect
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from PIL import Image, UnidentifiedImageError

from sglang_omni.config.manager import ConfigManager
from sglang_omni.models.liveact import renderer
from sglang_omni.models.liveact.node import (
    LIVEACT_STAGE,
    LiveActFactoryArgs,
    liveact_stage,
)
from sglang_omni.models.liveact.renderer import (
    GEOMETRY,
    LiveActRenderer,
    create_scheduler,
    load_model,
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


@pytest.mark.parametrize("fp8, prime", [(True, True), (False, False)])
def test_the_model_is_loaded_with_the_stages_fp8_and_prime_options(
    monkeypatch, tmp_path, fp8, prime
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
        torch.device("cpu"), None, str(image), 64, 64, "prompt", fp8, prime
    )
    assert model.kwargs["fp8"] is fp8
    assert model.kwargs["prime"] is prime


def test_a_sessions_first_state_is_drawn_from_its_seed_or_42():
    class Model:
        device = torch.device("cpu")

        def __init__(self) -> None:
            self.seeds: list[int] = []

        def first_state(self, seed: int) -> int:
            self.seeds.append(seed)
            return seed

    model = Model()
    liveact = LiveActRenderer(model, [])
    assert liveact.prepare_state(SessionSettings(seed=7)).result() == 7
    assert liveact.prepare_state(SessionSettings()).result() == 42
    assert model.seeds == [7, 42]
