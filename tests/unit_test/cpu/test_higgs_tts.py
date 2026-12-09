# SPDX-License-Identifier: Apache-2.0
"""CPU platform adaptation tests for Higgs TTS."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from sglang_omni.cli.serve import patches_from_broadcast_flags
from sglang_omni.config.resolver import ConfigResolver
from sglang_omni.config.sources import patches_from_dotted_cli
from sglang_omni.models.higgs_tts import config as higgs_config
from sglang_omni.models.higgs_tts.config import HiggsTtsPipelineConfig


@pytest.mark.parametrize("is_cpu", [True, False])
def test_tts_engine_engine_defaults_follow_the_platform(
    monkeypatch: pytest.MonkeyPatch, is_cpu: bool
) -> None:
    """A CPU engine sized its KV pool from the stage's gpu_memory_fraction and
    took 85% of host RAM, and its first decode step failed because async decode
    stages tokens in pinned host memory that needs an accelerator allocator."""
    monkeypatch.setattr(
        higgs_config, "current_platform", SimpleNamespace(is_cpu=lambda: is_cpu)
    )

    tts_engine = HiggsTtsPipelineConfig(model_path="unused").stage_named("tts_engine")

    if is_cpu:
        assert tts_engine.factory.enable_async_decode is False
        assert isinstance(tts_engine.engine.kv_cache_bytes, int)
        assert tts_engine.engine.kv_cache_bytes > 0
    else:
        assert tts_engine.factory.enable_async_decode is True
        assert tts_engine.engine.kv_cache_bytes is None


def test_written_stages_keep_their_engine_values_on_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The CPU values are defaults: an operator who writes the tts_engine stage
    keeps the async decode and KV pool size they asked for."""
    monkeypatch.setattr(
        higgs_config, "current_platform", SimpleNamespace(is_cpu=lambda: True)
    )
    written = HiggsTtsPipelineConfig(model_path="unused").model_dump()
    engine_stage = next(
        stage for stage in written["stages"] if stage["name"] == "tts_engine"
    )
    engine_stage["factory"]["enable_async_decode"] = True
    engine_stage["engine"]["kv_cache_bytes"] = 1024**3

    rebuilt = HiggsTtsPipelineConfig(**written).stage_named("tts_engine")

    assert rebuilt.factory.enable_async_decode is True
    assert rebuilt.engine.kv_cache_bytes == 1024**3


def test_mem_fraction_static_needs_the_byte_budget_nulled_on_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        higgs_config, "current_platform", SimpleNamespace(is_cpu=lambda: True)
    )
    config = HiggsTtsPipelineConfig(model_path="unused")
    with pytest.raises(ValueError, match="keep exactly one"):
        ConfigResolver(config).resolve(
            patches_from_broadcast_flags(config, mem_fraction_static=0.5)
        )

    patches = patches_from_dotted_cli(
        {"tts_engine.engine.kv_cache_bytes": "null"}, config
    ).merge(patches_from_broadcast_flags(config, mem_fraction_static=0.5))
    engine = (
        ConfigResolver(config).resolve(patches).config.stage_named("tts_engine").engine
    )

    assert engine.mem_fraction_static == 0.5
    assert engine.kv_cache_bytes is None
