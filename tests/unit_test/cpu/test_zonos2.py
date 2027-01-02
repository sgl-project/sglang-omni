# SPDX-License-Identifier: Apache-2.0
"""CPU platform adaptation tests for ZONOS2."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from sglang_omni.models.zonos2 import engine_builder as zonos2_engine_builder
from sglang_omni.models.zonos2.engine_builder import Zonos2EngineBuilder
from sglang_omni.models.zonos2.model_runner import Zonos2ModelRunner
from sglang_omni.platforms.cpu import CPUOmniPlatform
from sglang_omni.scheduling.stage_kv_budget import (
    consume_stage_kv_cache_bytes,
    stage_kv_cache_budget,
)

CONTEXT_LENGTH = 6144  # the checkpoint's params.json max_seqlen
N_CODEBOOKS = 9


def test_cpu_engine_serves_bf16_experts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(zonos2_engine_builder, "current_platform", CPUOmniPlatform())

    defaults = Zonos2EngineBuilder(fp8=True).generation_defaults(dtype="bfloat16")

    assert "quantization" not in defaults


@pytest.mark.parametrize(
    ("is_cpu", "operator_max_total_tokens", "kv_cache_bytes", "expected"),
    [
        (True, None, None, 4 * CONTEXT_LENGTH),
        (True, 4096, None, 4096),
        (True, None, 2 * 1024**3, None),
        (False, None, None, None),
    ],
)
def test_cpu_kv_pool_holds_one_context_per_running_request(
    monkeypatch: pytest.MonkeyPatch,
    is_cpu: bool,
    operator_max_total_tokens: int | None,
    kv_cache_bytes: int | None,
    expected: int | None,
) -> None:
    monkeypatch.setattr(
        zonos2_engine_builder,
        "current_platform",
        SimpleNamespace(is_cpu=lambda: is_cpu),
    )
    builder = Zonos2EngineBuilder(max_running_requests=16)
    builder.context_length = CONTEXT_LENGTH
    overrides: dict[str, object] = {
        "max_running_requests": 4,
        "cuda_graph_max_bs": 4,
        "max_total_tokens": operator_max_total_tokens,
    }

    if kv_cache_bytes is None:
        builder.adjust_overrides(overrides)
    else:
        with stage_kv_cache_budget("tts_engine", kv_cache_bytes):
            builder.adjust_overrides(overrides)
            consume_stage_kv_cache_bytes()

    assert overrides["max_total_tokens"] == expected


def test_resolve_reads_cpu_codes_without_a_device_stream() -> None:
    codes = torch.arange(2 * N_CODEBOOKS).reshape(2, N_CODEBOOKS)
    eos_frame_set = torch.tensor([[0], [1]])
    eos_frame_value = torch.tensor([[0], [7]])
    packed = torch.cat((codes, eos_frame_set, eos_frame_value), dim=1)
    requests = [
        SimpleNamespace(
            data=SimpleNamespace(
                output_codes=[],
                eos_frame=None,
                req=SimpleNamespace(finished=lambda: False, is_retracted=False),
            )
        )
        for _ in range(2)
    ]
    next_token_ids = torch.tensor([11, 12])
    result = SimpleNamespace(next_token_ids=None)
    runner = Zonos2ModelRunner.__new__(Zonos2ModelRunner)
    runner.copy_stream = None

    runner.collect_resolve(
        (requests, packed, N_CODEBOOKS, next_token_ids, torch.cpu.Event()), result
    )

    assert torch.equal(
        torch.stack([request.data.output_codes[0] for request in requests]), codes
    )
    assert [request.data.eos_frame for request in requests] == [None, 7]
    assert result.next_token_ids is next_token_ids
