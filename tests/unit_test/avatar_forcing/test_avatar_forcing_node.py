# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest
import yaml
from PIL import Image

from sglang_omni.config.manager import ConfigManager
from sglang_omni.models.avatar_forcing.node import (
    AVATAR_FORCING_STAGE,
    avatar_forcing_stage,
)
from sglang_omni.models.qwen3_omni.config import Qwen3OmniSessionPipelineConfig
from sglang_omni.models.speech_video_common.formats import JPEG_FRAME, VIDEO
from sglang_omni.proto.streams import INTERRUPT, PCM16, PCM_F32

ROOT = Path(__file__).parents[3]
INKLING_PROFILE = (
    ROOT
    / "examples/streaming_cascade/profiles/qwen3-asr-inkling-2-mini-vivian-tts-tool/launch.yaml"
)
AVATAR_FORCING_PROFILE = (
    ROOT
    / "examples/streaming_cascade/profiles/qwen3-asr-inkling-2-mini-vivian-tts-tool-avatar-forcing/launch.yaml"
)
SPEECH_RATE_HZ = 24000
AVATAR_FORCING_NODE = {
    "stages": [AVATAR_FORCING_STAGE],
    "inputs": [
        "input:pcm16",
        "tts:pcm_f32le",
        "tts:session",
        {"kind": "control", "source": "dialog", "event": INTERRUPT},
    ],
}


def test_a_cascade_with_the_stage_publishes_its_frames_on_the_input_timeline(tmp_path):
    profile = yaml.safe_load(INKLING_PROFILE.read_text())
    profile["stages"] = {
        AVATAR_FORCING_STAGE: {
            "gpu": 1,
            "factory": {"speech_sample_rate_hz": SPEECH_RATE_HZ, "render_lead_ms": 900},
        }
    }
    profile["session_nodes"]["speech_video"] = AVATAR_FORCING_NODE
    profile["session_publish"]["speech_video"] = [JPEG_FRAME]
    path = tmp_path / "launch.yaml"
    path.write_text(yaml.safe_dump(profile))
    config = ConfigManager.from_file(str(path)).config
    graph = config.session_graph()
    assert "speech_video" in graph.reading_nodes("input", PCM16)
    assert "speech_video" in graph.reading_nodes("tts", PCM_F32)
    assert config.stage_factory_kwargs(AVATAR_FORCING_STAGE) == {
        "max_output_lead_ms": config.max_output_lead_ms
    }
    (port,) = config.session_ports().plugin_output
    assert (port.modality, port.format) == (VIDEO, JPEG_FRAME)
    assert port.params["fps"] == 25
    assert port.params["chunk_ms"] == 640
    assert port.params["reply_media_wait_ms"] == 640 + 2240 + 900
    assert port.params["avatar_settings"] == ["image", "prompt", "seed"]


@pytest.mark.parametrize(
    "size, expected",
    [((600, 800), (480, 832)), ((800, 600), (832, 480)), ((700, 700), (480, 832))],
)
def test_the_frames_take_the_portraits_orientation(tmp_path, size, expected):
    stage = avatar_forcing_stage()
    image = tmp_path / "portrait.png"
    Image.new("RGB", size).save(image)
    stage.factory.image = str(image)
    (port,) = stage.session_ports().plugin_output
    assert (port.params["width"], port.params["height"]) == expected


def test_a_portrait_stored_on_its_side_gives_upright_frames(tmp_path):
    """A camera's portrait is stored wide with an EXIF tag that turns it upright."""
    image = tmp_path / "portrait.jpg"
    exif = Image.Exif()
    exif[0x0112] = 6
    Image.new("RGB", (800, 600)).save(image, exif=exif)
    stage = avatar_forcing_stage()
    stage.factory.image = str(image)
    (port,) = stage.session_ports().plugin_output
    assert (port.params["width"], port.params["height"]) == (480, 832)


def test_a_stage_without_a_whole_portrait_or_a_speech_sample_rate_fails_before_launch(
    tmp_path,
):
    stage = avatar_forcing_stage()
    stage.factory.speech_sample_rate_hz = SPEECH_RATE_HZ
    with pytest.raises(ValueError, match="factory.image"):
        stage.check_launch_inputs()
    image = tmp_path / "portrait.jpg"
    Image.effect_noise((256, 256), 64).convert("RGB").save(image, quality=95)
    stage.factory.image = str(image)
    stage.check_launch_inputs()
    stage.factory.speech_sample_rate_hz = None
    with pytest.raises(ValueError, match="factory.speech_sample_rate_hz"):
        stage.check_launch_inputs()
    stage.factory.speech_sample_rate_hz = SPEECH_RATE_HZ
    whole = image.read_bytes()
    image.write_bytes(whole[: len(whole) // 2])
    with pytest.raises(OSError, match="truncated"):
        stage.check_launch_inputs()


def test_the_profile_is_the_inkling_profile_with_a_speech_video_node_on_the_stage():
    avatar = yaml.safe_load(AVATAR_FORCING_PROFILE.read_text())
    inkling = yaml.safe_load(INKLING_PROFILE.read_text())
    stages = avatar.pop("stages")
    stages.pop(AVATAR_FORCING_STAGE)
    assert stages == inkling.pop("stages", {})
    # Note (Junnan Li): The stage's own lead, a chunk and its default render lead.
    assert avatar.pop("max_output_lead_ms") == 640 + 1280
    assert avatar["session_nodes"].pop("speech_video") == AVATAR_FORCING_NODE
    assert avatar["session_publish"].pop("speech_video") == [JPEG_FRAME]
    assert avatar.pop("model_path") == str(
        AVATAR_FORCING_PROFILE.parent.relative_to(ROOT)
    )
    inkling.pop("model_path")
    assert avatar == inkling
    config = ConfigManager.from_file(str(AVATAR_FORCING_PROFILE)).config
    (port,) = config.session_ports().plugin_output
    assert port.params["reply_media_wait_ms"] == 640 + 2240 + 1280


def test_the_profiles_component_nodes_open_a_session_that_sets_an_avatar():
    config = ConfigManager.from_file(str(AVATAR_FORCING_PROFILE)).config
    settings = config.component_graph()
    assert settings.apply({"avatar": {"prompt": "smile", "seed": 7}}) == settings


def test_only_the_streaming_cascade_offers_the_stage():
    assert AVATAR_FORCING_STAGE not in Qwen3OmniSessionPipelineConfig.groups_by_stage()
