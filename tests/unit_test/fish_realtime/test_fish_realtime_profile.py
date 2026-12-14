# SPDX-License-Identifier: Apache-2.0
"""The Fish turn-based profile wires raw input and reply controls exactly once."""

import json
from pathlib import Path

import pytest

from sglang_omni.config.manager import ConfigManager, resolve_config_cls_for_model_path
from sglang_omni.proto.streams import (
    COMMIT,
    INTERRUPT,
    PCM16,
    PCM_F32,
    SEMANTIC_VAD,
    SERVER_VAD,
    SESSION_CONTROL,
    SESSION_CONTROL_INTERNAL,
    TEXT_DELTA,
    TRUNCATE,
)
from sglang_omni.serve.realtime.session_bridge import capabilities_of

PROFILE = Path(__file__).resolve().parents[3] / "examples/fish_realtime/session.yaml"


def test_fish_profile_is_turn_based_and_has_one_speech_owner():
    config = ConfigManager.from_file(str(PROFILE)).config
    graph = config.session_graph()
    assert config.is_realtime_only and config.max_sessions == 1
    assert graph.reply_owner == "dialog"
    assert graph.order() == ("fish_atd", "dialog", "tts")
    assert graph.reading_nodes("input", PCM16) == ("fish_atd",)
    assert graph.reading_nodes("fish_atd", PCM16) == ("dialog",)
    assert graph.reading_nodes("dialog", TEXT_DELTA) == ("tts",)
    assert graph.reading_nodes("dialog", SESSION_CONTROL_INTERNAL) == ("tts",)
    assert graph.nodes["dialog"].bound("tts").feedback
    assert graph.control_targets("input", INTERRUPT)[0][0] == "dialog"
    assert {name for name, _ in graph.control_targets("dialog", INTERRUPT)} == {
        "fish_atd",
        "tts",
    }
    assert graph.control_targets("dialog", "fish.playback")[0][0] == "fish_atd"
    assert not graph.is_published("dialog", SESSION_CONTROL_INTERNAL)
    assert graph.is_published("tts", SESSION_CONTROL)
    ports = config.session_ports()
    granted = capabilities_of(ports).to_granted_capabilities()
    assert granted["turn_control"] == [SEMANTIC_VAD, SERVER_VAD, None]
    assert granted["supports_turn_detection_overrides"] is False
    assert ports.audio_input.sample_rate_hz == 16000
    assert (ports.output.format, ports.output.sample_rate_hz) == (PCM_F32, 24000)
    assert {COMMIT, INTERRUPT} <= ports.controls and TRUNCATE not in ports.controls
    with pytest.raises(ValueError, match="deployment-only"):
        config.component_graph().apply(
            {"nodes": {"dialog": {"base_url": "http://other"}}}
        )


def test_fish_audio_thinker_is_not_routed_to_drama_tts(tmp_path):
    checkpoint = tmp_path / "config.json"
    metadata = {
        "architectures": ["FishOmniModel"],
        "model_type": "fish_omni",
        "audio_encoder_config": {"model_type": "fish_qwen3_audio_encoder"},
        "audio_decoder_config": None,
    }
    checkpoint.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="turn-based session config"):
        resolve_config_cls_for_model_path(str(tmp_path))
    config = ConfigManager.from_model_path(str(tmp_path), variant="thinker").config
    assert type(config).__name__ == "FishThinkerPipelineConfig"
    metadata.update(audio_encoder_config=None, audio_decoder_config={})
    checkpoint.write_text(json.dumps(metadata))
    assert (
        resolve_config_cls_for_model_path(str(tmp_path)).__name__
        == "Drama3PipelineConfig"
    )
