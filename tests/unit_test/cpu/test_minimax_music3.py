# SPDX-License-Identifier: Apache-2.0
"""CPU platform adaptation tests for MiniMax Music 3."""

from __future__ import annotations

import pytest
import torch
from sglang.srt.utils import cpu_has_amx_support
from torch import nn

from sglang_omni.models.minimax_music3 import amx_linear, config, engine_builder
from sglang_omni.models.minimax_music3.amx_linear import (
    AMXPackedLinear,
    pack_linear_layers,
)
from sglang_omni.models.minimax_music3.chunking import ChunkWindow
from sglang_omni.models.minimax_music3.engine_builder import MiniMaxMusic3EngineBuilder
from sglang_omni.models.minimax_music3.model_runner import (
    MiniMaxMusic3ARState,
    MiniMaxMusic3ModelRunner,
)
from sglang_omni.platforms.cpu import CPUOmniPlatform
from sglang_omni.platforms.cuda import CUDAOmniPlatform

CONTEXT_LENGTH = MiniMaxMusic3EngineBuilder.context_length

requires_amx = pytest.mark.skipif(
    not cpu_has_amx_support(), reason="needs an AMX CPU and the SGLang CPU kernels"
)


@pytest.mark.parametrize(
    ("platform", "expected_deterministic", "expected_memory_fraction"),
    [(CPUOmniPlatform(), False, None), (CUDAOmniPlatform(), True, 0.50)],
    ids=["cpu", "cuda"],
)
def test_generation_defaults_follow_the_platform(
    monkeypatch: pytest.MonkeyPatch,
    platform: CPUOmniPlatform | CUDAOmniPlatform,
    expected_deterministic: bool,
    expected_memory_fraction: float | None,
) -> None:
    monkeypatch.setattr(engine_builder, "current_platform", platform)
    builder = MiniMaxMusic3EngineBuilder(enable_async_decode=True)

    defaults = builder.generation_defaults(dtype="bfloat16")

    assert defaults["enable_deterministic_inference"] is expected_deterministic
    assert defaults.get("mem_fraction_static") == expected_memory_fraction


@pytest.mark.parametrize(
    ("platform", "operator_max_total_tokens", "kv_cache_bytes", "expected_tokens"),
    [
        # Each request decodes as a conditioned and an unconditioned row.
        (CPUOmniPlatform(), None, None, 2 * 3 * CONTEXT_LENGTH),
        (CPUOmniPlatform(), 8192, None, 8192),
        (CPUOmniPlatform(), None, 1 << 30, None),
        (CUDAOmniPlatform(), None, None, None),
    ],
    ids=["cpu", "cpu-token-cap", "cpu-kv-bytes", "cuda"],
)
def test_cpu_kv_pool_holds_one_context_per_cfg_row(
    monkeypatch: pytest.MonkeyPatch,
    platform: CPUOmniPlatform | CUDAOmniPlatform,
    operator_max_total_tokens: int | None,
    kv_cache_bytes: int | None,
    expected_tokens: int | None,
) -> None:
    monkeypatch.setattr(engine_builder, "current_platform", platform)
    monkeypatch.setattr(
        engine_builder, "peek_stage_kv_cache_bytes", lambda: kv_cache_bytes
    )
    overrides: dict[str, object] = {
        "max_running_requests": 3,
        "max_total_tokens": operator_max_total_tokens,
    }

    MiniMaxMusic3EngineBuilder(enable_async_decode=True).adjust_overrides(overrides)

    assert overrides["max_total_tokens"] == expected_tokens


@pytest.mark.parametrize(
    ("platform", "expected"),
    [(CPUOmniPlatform(), False), (CUDAOmniPlatform(), True)],
    ids=["cpu", "cuda"],
)
def test_acoustic_compile_defaults_off_only_on_cpu(
    monkeypatch: pytest.MonkeyPatch,
    platform: CPUOmniPlatform | CUDAOmniPlatform,
    expected: bool,
) -> None:
    monkeypatch.setattr(config, "current_platform", platform)

    acoustic_stage = config.colocated_stages()[-1]

    assert acoustic_stage.factory.compile_acoustic is expected


def test_window_is_emitted_from_cpu_hidden_states() -> None:
    runner = MiniMaxMusic3ModelRunner.__new__(MiniMaxMusic3ModelRunner)
    runner.dump_dir = None
    ar_state = MiniMaxMusic3ARState(sampling_seed=1, seed=7, decode_limit=3)
    frames = torch.arange(3 * 4, dtype=torch.float32).reshape(3, 1, 4)
    for frame_hidden in frames:
        ar_state.frames.append(frame_hidden)

    runner.emit_window(
        "song", ar_state, ChunkWindow(0, 0, 3, True, True), is_final=True
    )

    (chunk, metadata) = ar_state.pending_chunks[0]
    torch.testing.assert_close(chunk, frames.transpose(0, 1))
    assert (metadata["start_frame"], metadata["end_frame"]) == (0, 3)
    assert metadata["is_final"] is True


@requires_amx
@pytest.mark.parametrize("has_bias", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_packed_linear_matches_the_bf16_product(
    has_bias: bool, dtype: torch.dtype
) -> None:
    torch.manual_seed(0)
    linear = nn.Linear(64, 96, bias=has_bias)
    x = torch.randn(2, 5, 64)
    expected = linear(x)

    projected = AMXPackedLinear(linear)(x.to(dtype))

    assert projected.dtype is dtype
    assert projected.shape == expected.shape
    relative_error = (projected.float() - expected).norm() / expected.norm()
    assert relative_error < 1e-2


@requires_amx
def test_packing_skips_layers_the_kernel_cannot_run() -> None:
    module = nn.Sequential(nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 24))

    assert pack_linear_layers(module) == 1

    assert isinstance(module[0], AMXPackedLinear)
    assert isinstance(module[2], nn.Linear)


def test_packing_is_a_no_op_without_amx(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(amx_linear, "cpu_has_amx_support", lambda: False)
    module = nn.Sequential(nn.Linear(64, 32))

    assert pack_linear_layers(module) == 0
    assert isinstance(module[0], nn.Linear)
