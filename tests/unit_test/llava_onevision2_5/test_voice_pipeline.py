# SPDX-License-Identifier: Apache-2.0
"""The launch file of the LLaVA-OneVision-2.5 voice assistant: what it offers, and which changes to it are refused before a conversation could stop without a word."""

from __future__ import annotations

from pathlib import Path

import pytest

from sglang_omni.config.manager import ConfigManager
from sglang_omni.utils.imports import import_string
from tests.unit_test.fixtures.llava_onevision_voice import LAUNCH_FILE, launched_config
from tests.unit_test.fixtures.session_client import FakeSessionClient


@pytest.mark.parametrize("is_proactive", [True, False])
def test_the_launch_file_offers_what_the_assistant_can_do(is_proactive: bool) -> None:
    config = launched_config(
        {"session_nodes.voice.is_proactive": str(is_proactive).lower()}, "unused"
    )
    build_deployment = import_string(config.realtime_deployment_factory)
    capabilities = build_deployment(FakeSessionClient(), config).capabilities

    assert capabilities.input_modalities == ("audio", "image")
    assert capabilities.supports_cancel and capabilities.supports_client_commit
    # note (Yanchuan): the model reads its instructions when a conversation opens and could not follow new ones.
    assert not capabilities.supports_instruction_updates
    assert capabilities.to_granted_capabilities()["proactive_output"] is is_proactive


@pytest.mark.parametrize(
    ("old", "new", "error"),
    [
        (
            '"turn_detection:pcm16"',
            '{source: "model:pcm16", feedback: true, overflow: drop_oldest}',
            "'asr' must read turn_detection:pcm16",
        ),
        (
            '"model:llava_onevision.event"',
            '"turn_detection:llava_onevision.event"',
            "'voice' must read model:llava_onevision.event",
        ),
        (
            '"asr:transcript"',
            '{source: "asr:transcript", overflow: drop_oldest}',
            "'voice' must read asr:transcript, with overflow: block",
        ),
        (
            '"voice:text_delta"',
            '"turn_detection:text_delta"',
            "'tts' must read voice:text_delta",
        ),
        (
            "- {kind: control, source: input, event: interrupt}",
            "",
            "'voice' must take interrupt from 'input'",
        ),
        (", preempt: true", "", "'model' must take .* with preempt: true"),
        (
            "session_nodes:",
            'session_nodes:\n  vad: {stages: [vad], inputs: ["input:pcm16"]}',
            "none with vad",
        ),
        (
            "  voice:\n    kind: llava_onevision_voice\n    inputs:",
            '  second: {kind: openai_transcription, inputs: ["turn_detection:pcm16"], base_url: "http://asr/v1", model: asr}\n'
            '  voice:\n    kind: llava_onevision_voice\n    inputs:\n      - "second:transcript"',
            "transcripts of one recognizer",
        ),
        (
            'openai_transcription\n    inputs:\n      - "turn_detection:pcm16"\n      - "turn_detection:session"\n      - "turn_detection:session_internal"\n    base_url: "http://127.0.0.1:8002/v1"\n    model: Qwen/Qwen3-ASR-1.7B\n',
            'running_transcript\n    inputs: ["turn_detection:pcm16", {source: "model:text", feedback: true, overflow: drop_oldest}]\n',
            "'asr' cannot be a running_transcript",
        ),
        ("detection: [session]", "detection: [session, session_internal]", "not send"),
        ("asr: [transcript]", "asr: []", "must send asr:transcript"),
    ],
)
def test_a_graph_in_which_a_conversation_could_stop_is_refused(
    tmp_path: Path, old: str, new: str, error: str
) -> None:
    """A route is missing, may lose something, or comes from the wrong node, there are two detectors, or the client gets too little or too much."""
    declaration = LAUNCH_FILE.read_text()
    assert old in declaration
    launch_file = tmp_path / "voice.yaml"
    launch_file.write_text(declaration.replace(old, new, 1))

    with pytest.raises(ValueError, match=error):
        ConfigManager.from_file(str(launch_file), model_path_override="unused")
