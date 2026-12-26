# SPDX-License-Identifier: Apache-2.0
"""The standalone Fish ATD model: registry, ports, factory and decision stream."""

from __future__ import annotations

import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from sglang_omni.config.manager import ConfigManager
from sglang_omni.config.runtime import resolve_stage_factory_args
from sglang_omni.models.fish_atd import stages
from sglang_omni.models.fish_atd.config import FishAtdPipelineConfig
from sglang_omni.models.fish_atd.hooks import FishAtdStandaloneHooks
from sglang_omni.models.fish_atd.node import (
    FISH_ATD_DECISION,
    FISH_ATD_DECISION_FORMAT,
    FISH_ATD_TURN_TOKENS,
    FISH_ATD_USER_TURN_END,
)
from sglang_omni.models.registry import PIPELINE_CONFIG_REGISTRY
from sglang_omni.proto import OmniRequest
from sglang_omni.proto.session import SessionIdentity, TimedChunk
from sglang_omni.proto.streams import (
    AUDIO,
    PCM16,
    SEGMENTATION_MODE,
    SEMANTIC_VAD,
    SERVER_VAD,
    SESSION_CONTROL_INTERNAL,
    control_type,
)
from sglang_omni.scheduling.session import SessionContext

REPO_ROOT = Path(__file__).parents[3]
ATD_FRAME_BYTES = 5120 * 2
ATD_LOOKAHEAD_BYTES = 240 * 2
BYTES_PER_MS = 32


def test_registry_resolves_the_checkpoint_architecture() -> None:
    assert (
        PIPELINE_CONFIG_REGISTRY.get_config("FishAtdForConditionalGeneration")
        is FishAtdPipelineConfig
    )


def test_one_stage_and_decision_only_ports() -> None:
    config = FishAtdPipelineConfig(model_path="checkpoint")
    stage = config.stages[0]
    ports = config.session_ports()

    assert config.is_realtime_only
    assert config.resolved_entry_stage == "fish_atd"
    assert config.terminal_stages == ["fish_atd"]
    assert stage.gpu == 0
    assert ports.output is None
    assert ports.unit_ms == 40
    assert ports.turn_detection_types == (SEMANTIC_VAD, SERVER_VAD)
    assert [port.format for port in ports.plugin_output] == [FISH_ATD_DECISION_FORMAT]
    assert ports.plugin_output[0].params["tokens"] == list(FISH_ATD_TURN_TOKENS)
    assert config.session_graph() is None


def test_factory_gets_the_model_path_and_typed_options() -> None:
    config_path = REPO_ROOT / "examples/configs/fish_atd.yaml"
    config = ConfigManager.from_file(str(config_path)).config
    args = resolve_stage_factory_args(config.stages[0], config)

    assert isinstance(config, FishAtdPipelineConfig)
    assert args["model_path"] == "fishaudio/realtime1-mini-atd"
    assert args["attn_implementation"] == "sdpa"
    assert args["preroll_chunks"] == 4
    assert args["trust_checkpoint_code"] is False


def test_untrusted_checkpoint_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(stages, "resolve_concrete_device", lambda device, gpu_id: "cpu")
    with pytest.raises(ValueError, match="trust_checkpoint_code"):
        stages.create_scheduler(model_path="unused", trust_checkpoint_code=False)


def session_hooks(engine: object) -> FishAtdStandaloneHooks:
    hooks = FishAtdStandaloneHooks(engine)  # type: ignore[arg-type]
    hooks.open(SessionIdentity("atd", 0), OmniRequest(inputs=None))
    return hooks


def test_decisions_are_published_without_graph_internal_chunks() -> None:
    token = FISH_ATD_USER_TURN_END
    engine = SimpleNamespace(
        reset=lambda: None,
        step=lambda samples, playing=False: SimpleNamespace(decoded_token=token),
    )
    hooks = session_hooks(engine)
    identity = SessionIdentity("atd", 0)
    outputs: list[TimedChunk] = []
    context = SessionContext(
        session_identity=identity, cancelled=threading.Event(), emit=outputs.append
    )
    pcm = bytes(ATD_FRAME_BYTES + ATD_LOOKAHEAD_BYTES)
    try:
        hooks.append(
            TimedChunk(
                AUDIO,
                0.0,
                len(pcm) / BYTES_PER_MS,
                0,
                pcm,
                format=PCM16,
            ),
            SimpleNamespace(),
            context,
        )
    finally:
        hooks.close(identity)

    assert [control_type(chunk) for chunk in outputs] == [None]
    assert [chunk.format for chunk in outputs] == [FISH_ATD_DECISION_FORMAT]
    assert outputs[0].payload["token"] == token
    assert outputs[0].payload["t_ms"] == 320.0
    assert outputs[0].payload["playing"] is False
    assert all(chunk.modality != AUDIO for chunk in outputs)
    assert all(chunk.format != SESSION_CONTROL_INTERNAL for chunk in outputs)
    assert all(chunk.payload.get("type") != SEGMENTATION_MODE for chunk in outputs)  # type: ignore[union-attr]
    assert FISH_ATD_DECISION == "fish.atd"
