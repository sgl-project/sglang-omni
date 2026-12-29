# SPDX-License-Identifier: Apache-2.0
"""CPU platform adaptation tests for Fish Audio Drama 3."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
import torch
from sglang.srt.layers.linear import LinearBase
from sglang.srt.layers.moe import MoeRunnerConfig
from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
from sglang.srt.layers.quantization import CPU_QUANTIZATION_METHODS
from sglang.srt.utils import cpu_has_amx_support

from sglang_omni.models.fishaudio_drama3 import config as drama3_config
from sglang_omni.models.fishaudio_drama3 import engine_builder, quantization
from sglang_omni.models.fishaudio_drama3.config import Drama3PipelineConfig
from sglang_omni.models.fishaudio_drama3.engine_builder import Drama3EngineBuilder
from sglang_omni.models.fishaudio_drama3.quantization import (
    ExpertDenseInt4Config,
    ExpertFp8Config,
)
from sglang_omni.platforms import current_platform
from sglang_omni.platforms.cpu import CPUOmniPlatform
from sglang_omni.scheduling.stage_kv_budget import (
    consume_stage_kv_cache_bytes,
    stage_kv_cache_budget,
)
from sglang_omni.utils import cpu as cpu_utils

CONTEXT_LENGTH = 1024
GROUP_SIZE = 128
INT4_QUANTIZATION = {
    "quant_method": "drama3-int4",
    "experts": {"quant_method": "gptq", "bits": 4, "group_size": 128, "sym": True},
    "dense": {
        "quant_method": "gptq_marlin",
        "bits": 4,
        "group_size": 128,
        "sym": True,
        "desc_act": False,
        "targets": ["linear_attn.out_proj"],
    },
}

requires_amx = pytest.mark.skipif(
    not cpu_has_amx_support(), reason="the int4 CPU kernels need AMX"
)


class ExpertLayer(FusedMoE):
    """FusedMoE for isinstance dispatch; its own __init__ needs an SGLang runtime."""

    def __init__(self) -> None:
        torch.nn.Module.__init__(self)


class ProjectionLayer(LinearBase):
    """LinearBase for isinstance dispatch, without building weights."""

    def __init__(self) -> None:
        torch.nn.Module.__init__(self)


@pytest.fixture
def int4_config(monkeypatch: pytest.MonkeyPatch) -> ExpertDenseInt4Config:
    monkeypatch.setattr(quantization, "current_platform", CPUOmniPlatform())
    return ExpertDenseInt4Config.from_config(INT4_QUANTIZATION)


def pack_int4(
    codes: torch.Tensor, scales: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The checkpoint's packed qweight of uint4 codes, and the weight Marlin reads from it."""
    shifts = 4 * torch.arange(8).view(1, 8, 1)
    packed = (codes.view(-1, 8, codes.shape[1]) << shifts).sum(dim=1).to(torch.int32)
    weight = (codes - 8).float() * scales.repeat_interleave(GROUP_SIZE, dim=0)
    return packed, weight


def relative_error(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return ((actual.float() - expected).norm() / expected.norm()).item()


@pytest.mark.parametrize(
    ("is_cpu", "written_tokens", "kv_cache_bytes", "expected"),
    [
        (True, None, None, 3 * CONTEXT_LENGTH),
        (True, 4096, None, 4096),
        (True, None, 2 * 1024**3, None),
        (False, None, None, None),
    ],
)
def test_cpu_kv_pool_holds_one_context_per_running_request(
    monkeypatch: pytest.MonkeyPatch,
    is_cpu: bool,
    written_tokens: int | None,
    kv_cache_bytes: int | None,
    expected: int | None,
) -> None:
    monkeypatch.setattr(engine_builder.current_platform, "is_cpu", lambda: is_cpu)
    builder = Drama3EngineBuilder(context_length=CONTEXT_LENGTH, max_running_requests=8)
    overrides: dict[str, object] = {
        "max_running_requests": 3,
        "max_total_tokens": written_tokens,
    }

    with stage_kv_cache_budget("tts_engine", kv_cache_bytes):
        builder.adjust_overrides(overrides)
        consume_stage_kv_cache_bytes()

    assert overrides["max_total_tokens"] == expected


def test_sglangs_cpu_registry_resolves_both_checkpoints(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for method_name in ("bsgemm-moe", "drama3-int4"):
        monkeypatch.setitem(CPU_QUANTIZATION_METHODS, method_name, None)

    Drama3EngineBuilder(
        context_length=CONTEXT_LENGTH, max_running_requests=1
    ).pre_infra_setup("unused")

    assert CPU_QUANTIZATION_METHODS["bsgemm-moe"] is ExpertFp8Config
    assert CPU_QUANTIZATION_METHODS["drama3-int4"] is ExpertDenseInt4Config


@requires_amx
def test_int4_linear_centers_its_weights_as_marlin_does(
    int4_config: ExpertDenseInt4Config,
) -> None:
    torch.manual_seed(0)
    codes = torch.randint(0, 16, (2 * GROUP_SIZE, 64))
    scales = torch.rand(2, 64) * 0.01 + 0.01
    packed, weight = pack_int4(codes, scales)
    layer = ProjectionLayer()
    method = int4_config.get_quant_method(layer, "layers.0.linear_attn.out_proj")
    layer.qweight = torch.nn.Parameter(packed, requires_grad=False)
    # The checkpoint stores zero point 8 in every nibble.
    layer.qzeros = torch.nn.Parameter(
        torch.full((2, 8), -0x77777778, dtype=torch.int32), requires_grad=False
    )
    layer.scales = torch.nn.Parameter(scales.bfloat16(), requires_grad=False)
    hidden_states = torch.rand(4, 2 * GROUP_SIZE).bfloat16()

    method.process_weights_after_loading(layer)
    output = method.apply(layer, hidden_states)

    assert relative_error(output, hidden_states.float() @ weight) < 0.05


@requires_amx
def test_int4_experts_run_without_checkpoint_zero_points(
    int4_config: ExpertDenseInt4Config,
) -> None:
    torch.manual_seed(0)
    expert_count, hidden_size, intermediate_size = 2, 256, 128
    layer = ExpertLayer()
    int4_config.get_quant_method(layer, "layers.0.mlp.experts")
    layer.scheme.create_weights(
        layer, expert_count, hidden_size, intermediate_size, torch.bfloat16
    )
    for parameter in (layer.w13_qzeros, layer.w2_qzeros):
        parameter.data.zero_()
    weights = []
    for expert_index in range(expert_count):
        gate_up_scales = torch.full((2, 2 * intermediate_size), 0.01)
        down_scales = torch.full((1, hidden_size), 0.02)
        gate_up_packed, gate_up = pack_int4(
            torch.randint(0, 16, (hidden_size, 2 * intermediate_size)), gate_up_scales
        )
        down_packed, down = pack_int4(
            torch.randint(0, 16, (intermediate_size, hidden_size)), down_scales
        )
        layer.w13_qweight.data[expert_index] = gate_up_packed
        layer.w13_scales.data[expert_index] = gate_up_scales
        layer.w2_qweight.data[expert_index] = down_packed
        layer.w2_scales.data[expert_index] = down_scales
        weights.append((gate_up, down))
    hidden_states = torch.randn(4, hidden_size).bfloat16()
    expert_ids = torch.tensor([[0, 1], [1, 0], [0, 1], [1, 0]], dtype=torch.int32)
    expert_shares = torch.tensor([[0.75, 0.25]]).repeat(4, 1)
    expected = torch.zeros(4, hidden_size)
    for row in range(4):
        for share, expert_id in zip(expert_shares[row], expert_ids[row]):
            gate_up, down = weights[expert_id]
            gate, up = (hidden_states[row].float() @ gate_up).chunk(2)
            expected[row] += share * (torch.nn.functional.silu(gate) * up) @ down

    layer.scheme.process_weights_after_loading(layer)
    layer.scheme.create_moe_runner(layer, MoeRunnerConfig(activation="silu"))
    output = layer.scheme.apply_weights(
        layer,
        SimpleNamespace(
            hidden_states=hidden_states, topk_output=(expert_shares, expert_ids, None)
        ),
    )

    assert relative_error(output.hidden_states, expected) < 0.05


@pytest.mark.parametrize("section_name", ["experts", "dense"])
def test_asymmetric_int4_weights_are_refused(
    int4_config: ExpertDenseInt4Config, section_name: str
) -> None:
    checkpoint_quantization = copy.deepcopy(INT4_QUANTIZATION)
    checkpoint_quantization[section_name]["sym"] = False

    with pytest.raises(ValueError, match="sym=true"):
        type(int4_config).from_config(checkpoint_quantization)


@pytest.mark.skipif(
    not current_platform.is_cpu(), reason="the config picks its defaults at import"
)
def test_default_pipeline_needs_no_accelerator() -> None:
    config = Drama3PipelineConfig(model_path="unused")
    engine_defaults = Drama3EngineBuilder(
        context_length=CONTEXT_LENGTH, max_running_requests=1
    ).generation_defaults(dtype="bfloat16")

    assert {(stage.gpu, stage.gpu_memory_fraction) for stage in config.stages} == {
        (None, None)
    }
    assert config.stage_named("preprocessing").factory.reference_encode_dtype == (
        "float32"
    )
    assert config.stage_named("vocoder").factory.decode_dtype == "float32"
    assert config.stage_named("vocoder").factory.window_cuda_graphs is False
    assert engine_defaults["attention_backend"] == "intel_amx"


@pytest.mark.parametrize(
    ("is_cpu", "node_cores", "allowed_cores", "written", "engine_env", "expected"),
    [
        (True, 128, 512, {}, {}, ["32", "32", "32"]),
        (True, 48, 192, {}, {}, ["16", "16", "16"]),
        (True, 128, 12, {}, {}, ["4", "4", "4"]),
        (True, 2, 2, {}, {}, ["1", "1", "1"]),
        (True, 128, 512, {"OMP_NUM_THREADS": "7"}, {}, ["7", "7", "7"]),
        (True, 128, 512, {}, {"OMP_NUM_THREADS": "16"}, ["32", "16", None]),
        (False, None, 512, {}, {}, [None, None, None]),
    ],
)
def test_the_engine_process_openmp_teams_fit_one_numa_node(
    monkeypatch: pytest.MonkeyPatch,
    is_cpu: bool,
    node_cores: int | None,
    allowed_cores: int,
    written: dict[str, str],
    engine_env: dict[str, str],
    expected: list[str | None],
) -> None:
    monkeypatch.setattr(
        drama3_config,
        "current_platform",
        SimpleNamespace(
            is_cpu=lambda: is_cpu, get_process_thread_budget=lambda: node_cores
        ),
    )
    monkeypatch.setattr(cpu_utils, "effective_cpu_count", lambda: allowed_cores)
    config = Drama3PipelineConfig(model_path="unused", env_defaults=written)
    config.stage_named("tts_engine").env = engine_env

    threads = [
        config.resolved_stage_env_defaults(stage.name).get("OMP_NUM_THREADS")
        for stage in config.stages
    ]

    assert threads == expected
