# SPDX-License-Identifier: Apache-2.0
"""CPU platform adaptation tests for dots.tts."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from sglang_omni.models.dots_tts import engine_builder
from sglang_omni.models.dots_tts.engine_builder import DotsTTSEngineBuilder
from tests.unit_test.dots_tts.test_flow_head import (
    LATENT_DIM,
    LLM_HIDDEN,
    NFE,
    PATCH_SIZE,
    flow_head,
)

HAS_DOTS_TTS = importlib.util.find_spec("dots_tts") is not None


@pytest.mark.parametrize(
    ("is_cpu", "max_running_requests", "explicit_tokens", "kv_bytes", "expected"),
    [
        (True, 16, None, None, 16 * 2048),
        (True, 8, None, None, 8 * 2048),
        (True, 8, 4096, None, 4096),
        (True, 8, None, 2 * 1024**3, None),
        (False, 16, None, None, None),
    ],
)
def test_cpu_caps_kv_cache_tokens_unless_explicitly_sized(
    monkeypatch: pytest.MonkeyPatch,
    is_cpu: bool,
    max_running_requests: int,
    explicit_tokens: int | None,
    kv_bytes: int | None,
    expected: int | None,
) -> None:
    monkeypatch.setattr(
        engine_builder,
        "current_platform",
        SimpleNamespace(is_cpu=lambda: is_cpu, is_cuda=lambda: not is_cpu),
    )
    monkeypatch.setattr(
        engine_builder,
        "peek_stage_kv_cache_bytes",
        lambda: kv_bytes,
    )
    overrides: dict[str, object] = {
        "tp_size": 1,
        "max_running_requests": max_running_requests,
    }
    if explicit_tokens is not None:
        overrides["max_total_tokens"] = explicit_tokens
    else:
        pass

    DotsTTSEngineBuilder().adjust_overrides(overrides)

    assert overrides.get("max_total_tokens") == expected


@pytest.mark.skipif(not HAS_DOTS_TTS, reason="dots.tts package is not installed")
@pytest.mark.parametrize("meanflow", [True, False], ids=["meanflow", "flow-matching"])
def test_single_request_bf16_flow_head_runs_on_cpu(
    tmp_path: Path, meanflow: bool
) -> None:
    torch.manual_seed(7)
    flow = flow_head(tmp_path, meanflow=meanflow).to(torch.bfloat16)
    state, _ = flow.new_request(
        max_audio_patch_count=8,
        prompt_latents=None,
        speaker_embedding=torch.randn(1, 512),
        speaker_scale=1.5,
        rng=42,
    )
    flow.append_hidden(state, torch.randn(1, 1, LLM_HIDDEN, dtype=torch.bfloat16))

    [step] = flow.decode_batch(
        [state],
        hidden_states=torch.randn(1, LLM_HIDDEN, dtype=torch.bfloat16),
        num_steps=[NFE],
        ode_methods=["euler"],
        guidance_scales=[1.2],
        eos_thresholds=[2.0],
        append_hidden=False,
    )

    assert step.latent_patch.device.type == "cpu"
    assert step.latent_patch.shape == (1, PATCH_SIZE, LATENT_DIM)
    assert bool(step.latent_patch.isfinite().all())
    assert step.feedback_embedding.shape[-1] == LLM_HIDDEN
    assert bool(step.feedback_embedding.isfinite().all())
