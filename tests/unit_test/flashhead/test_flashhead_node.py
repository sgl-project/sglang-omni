# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image, UnidentifiedImageError

from sglang_omni.config.manager import ConfigManager
from sglang_omni.models.flashhead.node import FLASHHEAD_STAGE
from sglang_omni.models.qwen3_omni.config import Qwen3OmniSessionPipelineConfig
from sglang_omni.models.speech_video_common.formats import JPEG_FRAME, VIDEO
from sglang_omni.proto.session import ControlEdge
from sglang_omni.proto.streams import INTERRUPT, PCM16, PCM_F32, SESSION_CONTROL

ROOT = Path(__file__).parents[3]
INKLING_PROFILE = (
    ROOT
    / "examples/streaming_cascade/profiles/qwen3-asr-inkling-2-mini-vivian-tts-tool/launch.yaml"
)
FLASHHEAD_PROFILE = (
    ROOT
    / "examples/streaming_cascade/profiles/qwen3-asr-inkling-2-mini-vivian-tts-tool-flashhead/launch.yaml"
)
SPEECH_RATE_HZ = 24000
SPEECH_VIDEO_NODE = {
    "stages": [FLASHHEAD_STAGE],
    "inputs": [
        "input:pcm16",
        "tts:pcm_f32le",
        "tts:session",
        {"kind": "control", "source": "dialog", "event": INTERRUPT},
    ],
}
SPEECH_VIDEO_FACTORY = {
    "speech_sample_rate_hz": SPEECH_RATE_HZ,
    "render_lead_ms": 130,
}


def profile_with_speech_video(tmp_path: Path, factory: dict) -> Path:
    profile = yaml.safe_load(INKLING_PROFILE.read_text())
    profile["stages"] = {FLASHHEAD_STAGE: {"gpu": 1, "factory": factory}}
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
    assert port.params["chunk_ms"] == 960
    assert port.params["reply_media_wait_ms"] == 960 + 130
    assert config.stage_factory_kwargs(FLASHHEAD_STAGE) == {
        "max_output_lead_ms": config.max_output_lead_ms
    }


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
    assert port.params["reply_media_wait_ms"] == 960 + 960


def test_the_flashhead_profile_is_the_inkling_profile_with_a_speech_video_node_on_its_speech():
    flashhead = yaml.safe_load(FLASHHEAD_PROFILE.read_text())
    inkling = yaml.safe_load(INKLING_PROFILE.read_text())
    stages = flashhead.pop("stages")
    stages.pop(FLASHHEAD_STAGE)
    assert stages == inkling.pop("stages", {})
    assert flashhead["session_nodes"].pop("speech_video") == SPEECH_VIDEO_NODE
    assert flashhead["session_publish"].pop("speech_video") == [JPEG_FRAME]
    assert flashhead.pop("model_path") == str(
        FLASHHEAD_PROFILE.parent.relative_to(ROOT)
    )
    inkling.pop("model_path")
    assert flashhead == inkling
    config = ConfigManager.from_file(str(FLASHHEAD_PROFILE)).config
    assert "speech_video" in config.session_graph().reading_nodes("tts", PCM_F32)
    (port,) = config.session_ports().plugin_output
    assert (port.params["width"], port.params["height"]) == (512, 512)
    assert port.params["avatar_settings"] == ["image", "seed"]
    assert port.params["reply_media_wait_ms"] == 960 + 350


def test_only_the_streaming_cascade_offers_the_flashhead_stage():
    assert FLASHHEAD_STAGE not in Qwen3OmniSessionPipelineConfig.groups_by_stage()


def test_a_stage_without_a_readable_portrait_fails_before_launch(tmp_path):
    stage = ConfigManager.from_file(
        str(profile_with_speech_video(tmp_path, SPEECH_VIDEO_FACTORY))
    ).config.stage_named(FLASHHEAD_STAGE)
    with pytest.raises(ValueError, match="factory.portrait"):
        stage.check_launch_inputs()
    portrait = tmp_path / "portrait.png"
    Image.new("RGB", (64, 64)).save(portrait)
    stage.factory.portrait = str(portrait)
    stage.check_launch_inputs()
    portrait.write_bytes(b"not a picture")
    with pytest.raises(UnidentifiedImageError):
        stage.check_launch_inputs()


def test_a_stage_without_a_speech_sample_rate_fails_before_launch(tmp_path):
    """A profile that leaves out the speech sample rate is refused by the launch check."""
    portrait = tmp_path / "portrait.png"
    Image.new("RGB", (64, 64)).save(portrait)
    stage = ConfigManager.from_file(
        str(profile_with_speech_video(tmp_path, {"portrait": str(portrait)}))
    ).config.stage_named(FLASHHEAD_STAGE)
    with pytest.raises(ValueError, match="factory.speech_sample_rate_hz"):
        stage.check_launch_inputs()


def test_a_portrait_cut_short_fails_before_launch(tmp_path):
    """A JPEG that ends inside its pixel data is refused by the launch check."""
    stage = ConfigManager.from_file(
        str(profile_with_speech_video(tmp_path, SPEECH_VIDEO_FACTORY))
    ).config.stage_named(FLASHHEAD_STAGE)
    portrait = tmp_path / "portrait.jpg"
    pixels = np.random.default_rng(0).integers(0, 256, (256, 256, 3), dtype=np.uint8)
    Image.fromarray(pixels).save(portrait, quality=95)
    stage.factory.portrait = str(portrait)
    stage.check_launch_inputs()
    whole = portrait.read_bytes()
    portrait.write_bytes(whole[: len(whole) // 2])
    with pytest.raises(OSError, match="truncated"):
        stage.check_launch_inputs()
