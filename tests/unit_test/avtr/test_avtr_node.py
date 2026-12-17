# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image
from safetensors import SafetensorError
from safetensors.numpy import save_file

from sglang_omni.config.manager import ConfigManager
from sglang_omni.models.avtr.node import AVATAR_FILE, AVTR_STAGE
from sglang_omni.models.speech_video_common.formats import JPEG_FRAME
from sglang_omni.proto.streams import INTERRUPT, PCM16, PCM_F32, AudioPort

ROOT = Path(__file__).parents[3]
PROFILES = ROOT / "examples/streaming_cascade/profiles"
INKLING_PROFILE = PROFILES / "qwen3-asr-inkling-2-mini-vivian-tts-tool/launch.yaml"
AVTR_PROFILE = PROFILES / "qwen3-asr-inkling-2-mini-vivian-tts-tool-avtr/launch.yaml"


def test_the_avtr_profile_is_the_inkling_profile_with_a_speech_video_node_on_its_speech():
    avtr = yaml.safe_load(AVTR_PROFILE.read_text())
    inkling = yaml.safe_load(INKLING_PROFILE.read_text())
    avtr["stages"].pop(AVTR_STAGE)
    avtr_stages = avtr.pop("stages")
    inkling_stages = inkling.pop("stages", {})
    assert avtr_stages == inkling_stages
    speech_video_node = avtr["session_nodes"].pop("speech_video")
    assert speech_video_node == {
        "stages": [AVTR_STAGE],
        "inputs": [
            "input:pcm16",
            "tts:pcm_f32le",
            "tts:session",
            {"kind": "control", "source": "dialog", "event": INTERRUPT},
        ],
    }
    speech_video_publish = avtr["session_publish"].pop("speech_video")
    assert speech_video_publish == [JPEG_FRAME]
    model_path = avtr.pop("model_path")
    assert model_path == str(AVTR_PROFILE.parent.relative_to(ROOT))
    inkling.pop("model_path")
    assert avtr == inkling


def test_the_avtr_port_offers_no_picture_or_prompt():
    config = ConfigManager.from_file(str(AVTR_PROFILE)).config
    assert "speech_video" in config.session_graph().reading_nodes("tts", PCM_F32)
    (port,) = config.session_ports().plugin_output
    assert (port.params["fps"], port.params["width"], port.params["height"]) == (
        25,
        1280,
        720,
    )
    assert port.params["avatar_settings"] == ["seed", "guidance", "noise"]
    # Note (Junnan Li): a 200 ms chunk, its 205 ms look-ahead, the default render lead of one chunk and the chunk that listens as the reply arrives.
    assert port.params["reply_media_wait_ms"] == 805
    stage = config.stage_named(AVTR_STAGE)
    assert stage.session_ports().input == (AudioPort(PCM16, 16000),)
    stage.factory.listen = False
    (port,) = stage.session_ports().plugin_output
    assert port.params["reply_media_wait_ms"] == 605


def test_a_stage_without_a_prepared_avatar_or_a_background_fails_before_launch(
    tmp_path,
):
    stage = ConfigManager.from_file(str(AVTR_PROFILE)).config.stage_named(AVTR_STAGE)
    with pytest.raises(ValueError, match="factory.avatar_dir"):
        stage.check_launch_inputs()
    stage.factory.avatar_dir = str(tmp_path)
    with pytest.raises(ValueError, match="factory.background"):
        stage.check_launch_inputs()
    stage.factory.background = "transparent"
    with pytest.raises(ValueError, match=AVATAR_FILE):
        stage.check_launch_inputs()
    save_file({"kp": np.zeros(64, dtype=np.float32)}, tmp_path / AVATAR_FILE)
    stage.check_launch_inputs()
    stage.factory.background = str(tmp_path / "background.png")
    with pytest.raises(ValueError, match="is not a file"):
        stage.check_launch_inputs()
    Image.new("RGB", (1280, 720)).save(stage.factory.background)
    stage.check_launch_inputs()


def test_a_stage_with_named_portraits_and_backgrounds_offers_them_by_name():
    stage = ConfigManager.from_file(str(AVTR_PROFILE)).config.stage_named(AVTR_STAGE)
    stage.factory.portraits = {"maria": "maria", "arnold": "arnold"}
    stage.factory.backgrounds = {"office": "office.png"}
    stage.factory.width, stage.factory.height = 640, 360
    (port,) = stage.session_ports().plugin_output
    assert port.params["avatar_settings"] == [
        "seed",
        "guidance",
        "noise",
        "portrait",
        "background",
    ]
    assert port.params["portraits"] == ["arnold", "maria"]
    assert port.params["backgrounds"] == ["office"]
    assert (port.params["width"], port.params["height"]) == (640, 360)


def test_a_frame_that_is_not_16_by_9_fails_before_launch(tmp_path):
    stage = ConfigManager.from_file(str(AVTR_PROFILE)).config.stage_named(AVTR_STAGE)
    stage.factory.avatar_dir = str(tmp_path)
    stage.factory.background = "transparent"
    stage.factory.width, stage.factory.height = 512, 512
    with pytest.raises(ValueError, match="16:9"):
        stage.check_launch_inputs()


def test_a_background_or_an_avatar_cut_short_fails_before_launch(tmp_path):
    stage = ConfigManager.from_file(str(AVTR_PROFILE)).config.stage_named(AVTR_STAGE)
    avatar = tmp_path / AVATAR_FILE
    save_file({"kp": np.zeros(64, dtype=np.float32)}, avatar)
    background = tmp_path / "background.jpg"
    pixels = np.random.default_rng(0).integers(0, 256, (256, 256, 3), dtype=np.uint8)
    Image.fromarray(pixels).save(background, quality=95)
    stage.factory.avatar_dir = str(tmp_path)
    stage.factory.background = str(background)
    stage.check_launch_inputs()
    whole = background.read_bytes()
    background.write_bytes(whole[: len(whole) // 2])
    with pytest.raises(OSError, match="truncated"):
        stage.check_launch_inputs()
    background.write_bytes(whole)
    avatar.write_bytes(avatar.read_bytes()[:-16])
    with pytest.raises(SafetensorError):
        stage.check_launch_inputs()
