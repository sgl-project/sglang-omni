# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest
import yaml
from PIL import Image

from sglang_omni.config.manager import ConfigManager
from sglang_omni.models.dystream.node import DYSTREAM_STAGE, dystream_stage
from sglang_omni.models.qwen3_omni.config import Qwen3OmniSessionPipelineConfig
from sglang_omni.models.speech_video_common.formats import JPEG_FRAME, VIDEO
from sglang_omni.proto.streams import INTERRUPT, PCM16, PCM_F32

ROOT = Path(__file__).parents[3]
PROFILES = ROOT / "examples/streaming_cascade/profiles"
INKLING_PROFILE = PROFILES / "qwen3-asr-inkling-2-mini-vivian-tts-tool/launch.yaml"
DYSTREAM_PROFILE = (
    PROFILES / "qwen3-asr-inkling-2-mini-vivian-tts-tool-dystream/launch.yaml"
)
SPEECH_RATE_HZ = 24000
EXIF_ORIENTATION = 0x0112


def test_the_port_waits_for_a_chunk_its_look_ahead_the_render_lead_and_the_chunk_being_listened_through():
    stage = dystream_stage()
    stage.factory.render_lead_ms = 300
    (port,) = stage.session_ports().plugin_output
    assert (port.modality, port.format) == (VIDEO, JPEG_FRAME)
    assert port.params == {
        "fps": 25,
        "width": 512,
        "height": 512,
        "chunk_ms": 400,
        "reply_media_wait_ms": 400 + 80 + 300 + 400,
        "avatar_settings": ["image", "seed"],
    }


def test_a_stage_without_a_whole_portrait_or_a_speech_sample_rate_fails_before_launch(
    tmp_path,
):
    stage = dystream_stage()
    stage.factory.speech_sample_rate_hz = SPEECH_RATE_HZ
    with pytest.raises(ValueError, match="factory.portrait"):
        stage.check_launch_inputs()
    portrait = tmp_path / "portrait.jpg"
    Image.effect_noise((256, 256), 64).convert("RGB").save(portrait, quality=95)
    stage.factory.portrait = str(portrait)
    stage.check_launch_inputs()
    stage.factory.speech_sample_rate_hz = None
    with pytest.raises(ValueError, match="factory.speech_sample_rate_hz"):
        stage.check_launch_inputs()
    stage.factory.speech_sample_rate_hz = SPEECH_RATE_HZ
    whole = portrait.read_bytes()
    portrait.write_bytes(whole[: len(whole) // 2])
    with pytest.raises(OSError, match="truncated"):
        stage.check_launch_inputs()


def test_a_portrait_taken_whole_must_be_square_before_launch(tmp_path):
    stage = dystream_stage()
    stage.factory.speech_sample_rate_hz = SPEECH_RATE_HZ
    portrait = tmp_path / "portrait.jpg"
    exif = Image.Exif()
    exif[EXIF_ORIENTATION] = 6
    Image.new("RGB", (80, 60)).save(portrait, exif=exif)
    stage.factory.portrait = str(portrait)
    stage.check_launch_inputs()
    stage.factory.crop_portrait = False
    with pytest.raises(ValueError, match="needs a square factory.portrait, not 60x80"):
        stage.check_launch_inputs()


def test_only_the_streaming_cascade_offers_the_stage():
    assert DYSTREAM_STAGE not in Qwen3OmniSessionPipelineConfig.groups_by_stage()


def test_the_profile_is_the_inkling_profile_with_a_speech_video_node_on_the_stage():
    """The node reads both parties: the user's audio from the input and the agent's speech from the tts node."""
    dystream = yaml.safe_load(DYSTREAM_PROFILE.read_text())
    inkling = yaml.safe_load(INKLING_PROFILE.read_text())
    dystream["stages"].pop(DYSTREAM_STAGE)
    assert dystream.pop("stages") == inkling.pop("stages", {})
    assert dystream["session_nodes"].pop("speech_video") == {
        "stages": [DYSTREAM_STAGE],
        "inputs": [
            "input:pcm16",
            "tts:pcm_f32le",
            "tts:session",
            {"kind": "control", "source": "dialog", "event": INTERRUPT},
        ],
    }
    assert dystream["session_publish"].pop("speech_video") == [JPEG_FRAME]
    assert dystream.pop("model_path") == str(DYSTREAM_PROFILE.parent.relative_to(ROOT))
    inkling.pop("model_path")
    assert dystream == inkling
    config = ConfigManager.from_file(str(DYSTREAM_PROFILE)).config
    graph = config.session_graph()
    assert "speech_video" in graph.reading_nodes("input", PCM16)
    assert "speech_video" in graph.reading_nodes("tts", PCM_F32)
    assert config.stage_factory_kwargs(DYSTREAM_STAGE) == {
        "max_output_lead_ms": config.max_output_lead_ms
    }
    (port,) = config.session_ports().plugin_output
    assert port.params["reply_media_wait_ms"] == 400 + 80 + 400 + 400
