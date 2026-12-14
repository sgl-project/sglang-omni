# SPDX-License-Identifier: Apache-2.0
"""The turn mode a Fish session takes from its merged turn_detection setting."""

import pytest

from sglang_omni.models.fish_realtime.atd import FishAtdHooks
from sglang_omni.serve.realtime.negotiation import merge_config
from sglang_omni.serve.realtime.session_bridge import session_params


def session_with(*turn_detections: dict) -> dict:
    config = {"type": "realtime"}
    for turn_detection in turn_detections:
        config = merge_config(
            config, {"audio": {"input": {"turn_detection": turn_detection}}}
        )
    return session_params(config)


def test_a_tuned_server_vad_session_switches_to_semantic_vad():
    settings = session_with(
        {"type": "server_vad", "silence_duration_ms": 600}, {"type": "semantic_vad"}
    )
    assert FishAtdHooks.turn_settings(settings)[0] == "semantic_vad"


def test_server_vad_fields_without_a_type_select_server_vad():
    mode, vad_config = FishAtdHooks.turn_settings(
        session_with({"threshold": 0.7, "min_speech_duration_ms": 96})
    )
    assert (mode, vad_config.threshold, vad_config.min_speech_duration_ms) == (
        "server_vad",
        0.7,
        96,
    )


def test_semantic_vad_rejects_eagerness():
    with pytest.raises(ValueError):
        FishAtdHooks.turn_settings(
            session_with({"type": "semantic_vad", "eagerness": "high"})
        )
