# SPDX-License-Identifier: Apache-2.0

import pytest
from PIL import Image

from sglang_omni.models.dystream.node import DYSTREAM_STAGE, dystream_stage
from sglang_omni.models.qwen3_omni.config import Qwen3OmniSessionPipelineConfig
from sglang_omni.models.speech_video_common.formats import JPEG_FRAME, VIDEO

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
