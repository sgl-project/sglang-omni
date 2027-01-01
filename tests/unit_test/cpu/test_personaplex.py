# SPDX-License-Identifier: Apache-2.0
"""Intel CPU execution of the PersonaPlex pipelines."""

from __future__ import annotations

import os
from dataclasses import replace

import pytest
import torch
from sglang.srt.server_args import ServerArgs

from sglang_omni.models.personaplex import config as personaplex_config
from sglang_omni.models.personaplex import engine_builder, sglang_model
from sglang_omni.models.personaplex.architecture import AUDIO_CARD, DEPFORMER
from sglang_omni.models.personaplex.components import depformer as depformer_module
from sglang_omni.models.personaplex.components.depformer import Depformer
from sglang_omni.models.personaplex.config import (
    PersonaPlexPipelineConfig,
    PersonaPlexSessionPipelineConfig,
)
from sglang_omni.models.personaplex.engine_builder import PersonaPlexEngineBuilder
from sglang_omni.models.personaplex.sampling import AudioSampling
from sglang_omni.models.personaplex.sglang_model import (
    PersonaPlexForCausalLM,
    int8_backbone_weights,
)
from sglang_omni.scheduling.stage_kv_budget import (
    consume_stage_kv_cache_bytes,
    stage_kv_cache_budget,
)
from sglang_omni.utils import cpu as cpu_utils

if os.environ.get("SGLANG_USE_CPU_ENGINE") != "1":
    pytest.skip(
        "SGLang picks its CPU layer kernels from SGLANG_USE_CPU_ENGINE at import time",
        allow_module_level=True,
    )
else:
    pass

CONFIG_CLASSES = [PersonaPlexPipelineConfig, PersonaPlexSessionPipelineConfig]
MODEL_STAGES = ("mimi_encode", "lm", "code2wav")


def make_builder(*, context_length: int | None = None) -> PersonaPlexEngineBuilder:
    return PersonaPlexEngineBuilder(
        enable_async_decode=False,
        depformer_cuda_graph_batch_sizes=[],
        depformer_cuda_graph_sampling=AudioSampling(0.8, 250),
        context_length=context_length,
    )


@pytest.mark.parametrize(
    ("is_cpu", "written_tokens", "kv_cache_bytes", "expected"),
    [
        (True, None, None, 3 * 2048),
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
    overrides: dict[str, object] = {
        "max_running_requests": 3,
        "max_total_tokens": written_tokens,
    }

    with stage_kv_cache_budget("lm", kv_cache_bytes):
        make_builder(context_length=2048).adjust_overrides(overrides)
        consume_stage_kv_cache_bytes()

    assert overrides["max_total_tokens"] == expected


@pytest.mark.parametrize(
    ("has_amx", "dtype", "message"),
    [(False, "bfloat16", "with AMX"), (True, "float32", "requires a bfloat16 LM")],
)
def test_cpu_engine_refuses_what_its_kernels_cannot_run(
    monkeypatch: pytest.MonkeyPatch, has_amx: bool, dtype: str, message: str
) -> None:
    monkeypatch.setattr(engine_builder, "cpu_has_amx_support", lambda: has_amx)
    server_args = ServerArgs(model_path="unused", dtype=dtype, disable_radix_cache=True)

    with pytest.raises(ValueError, match=message):
        make_builder().validate_before_infrastructure(server_args)
    monkeypatch.setattr(engine_builder.current_platform, "is_cpu", lambda: False)
    make_builder().validate_before_infrastructure(server_args)


def test_only_cpu_sessions_default_to_int8() -> None:
    offline = PersonaPlexPipelineConfig(model_path="unused")
    session = PersonaPlexSessionPipelineConfig(model_path="unused")

    assert offline.stage_named("lm").engine.quantization is None
    assert session.stage_named("lm").engine.quantization == "w8a8_int8"


@pytest.mark.parametrize("config_class", CONFIG_CLASSES)
def test_cpu_lm_takes_no_host_memory_share_and_no_shared_process(
    config_class: type[PersonaPlexPipelineConfig],
) -> None:
    config = config_class(model_path="unused")

    assert config.stage_named("lm").engine.mem_fraction_static is None
    assert len({config.stage_named(name).process for name in MODEL_STAGES}) == 3


@pytest.mark.parametrize("config_class", CONFIG_CLASSES)
@pytest.mark.parametrize("stage_name", MODEL_STAGES)
@pytest.mark.parametrize(
    ("usable_cpus", "node_cores", "threads"),
    [(512, 128, "32"), (192, 48, "12"), (24, 128, "6"), (64, None, "16"), (2, 2, "1")],
)
def test_cpu_stage_threads_leave_room_for_every_openmp_pool(
    monkeypatch: pytest.MonkeyPatch,
    config_class: type[PersonaPlexPipelineConfig],
    stage_name: str,
    usable_cpus: int,
    node_cores: int | None,
    threads: str,
) -> None:
    monkeypatch.setattr(cpu_utils, "effective_cpu_count", lambda: usable_cpus)
    monkeypatch.setattr(
        personaplex_config.current_platform,
        "get_process_thread_budget",
        lambda: node_cores,
    )
    config = config_class(model_path="unused")

    assert config.resolved_stage_env_defaults(stage_name)["OMP_NUM_THREADS"] == threads
    assert "OMP_NUM_THREADS" not in config.resolved_stage_env_defaults("preprocessing")
    config.stage_named(stage_name).env["OMP_NUM_THREADS"] = "48"
    assert config.resolved_stage_env_defaults(stage_name)["OMP_NUM_THREADS"] == "48"


def reference_weights(depformer: Depformer) -> dict[str, torch.Tensor]:
    spec = depformer.spec
    dim, ffn = spec.dim, spec.ffn_hidden

    def random(*shape: int) -> torch.Tensor:
        return (torch.randn(shape) / shape[-1] ** 0.5).to(torch.bfloat16)

    weights = {
        "depformer_text_emb.weight": random(*depformer.depformer_text_emb.weight.shape)
    }
    for step in range(spec.steps):
        weights[f"depformer_in.{step}.weight"] = random(dim, spec.input_dim)
        weights[f"linears.{step}.weight"] = random(AUDIO_CARD, dim)
        weights[f"depformer_emb.{step}.weight"] = random(AUDIO_CARD + 1, dim)
    for index in range(spec.num_layers):
        layer = f"depformer.layers.{index}"
        weights[f"{layer}.self_attn.in_proj_weight"] = random(spec.steps * 3 * dim, dim)
        weights[f"{layer}.self_attn.out_proj.weight"] = random(spec.steps * dim, dim)
        for norm in ("norm1", "norm2"):
            weights[f"{layer}.{norm}.alpha"] = torch.ones(1, 1, dim).to(torch.bfloat16)
        for step in range(spec.steps):
            gating = f"{layer}.gating.{step}"
            weights[f"{gating}.linear_in.weight"] = random(2 * ffn, dim)
            weights[f"{gating}.linear_out.weight"] = random(dim, ffn)
    return weights


@torch.inference_mode()
def test_packed_depformer_matches_unpacked_weights(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(0)
    spec = replace(
        DEPFORMER, dim=64, num_heads=4, num_layers=2, ffn_hidden=96, input_dim=128
    )
    packed = Depformer(spec).to(torch.bfloat16)
    unpacked = Depformer(spec).to(torch.bfloat16)
    weights = reference_weights(packed)
    packed.load_reference_weights(weights)
    monkeypatch.setattr(depformer_module.current_platform, "is_cpu", lambda: False)
    unpacked.load_reference_weights(weights)
    assert packed.linear is depformer_module.packed_linear
    assert unpacked.linear is torch.nn.functional.linear

    text_tokens = torch.tensor([3, 5, 7])
    hidden_states = torch.randn(3, spec.input_dim, dtype=torch.bfloat16)
    forced_codes = torch.randint(AUDIO_CARD, (3, spec.steps))
    logits: dict[Depformer, list[torch.Tensor]] = {packed: [], unpacked: []}
    for depformer, step_logits in logits.items():

        def record(step_logits_BV: torch.Tensor) -> torch.Tensor:
            step_logits.append(step_logits_BV)
            return step_logits_BV.argmax(dim=-1)

        depformer.generate(text_tokens, hidden_states, forced_codes, record)

    assert len(logits[packed]) == spec.steps
    torch.testing.assert_close(
        torch.stack(logits[packed]),
        torch.stack(logits[unpacked]),
        atol=0.05,
        rtol=0.02,
    )


@torch.inference_mode()
def test_int8_backbone_multiplies_like_its_bf16_weights() -> None:
    torch.manual_seed(0)
    projection = torch.randn(64, 128, dtype=torch.bfloat16)
    projection[3] *= 50
    norm = torch.randn(128, dtype=torch.bfloat16)
    hidden = torch.randn(2, 128, dtype=torch.bfloat16)
    names = {
        "model.layers.0.self_attn.q_proj.weight": projection,
        "model.layers.0.input_layernorm.weight": norm,
        "lm_head.weight": projection,
    }

    loaded = dict(int8_backbone_weights(names.items()))

    assert loaded.keys() == names.keys() | {
        "model.layers.0.self_attn.q_proj.weight_scale"
    }
    assert torch.equal(loaded["model.layers.0.input_layernorm.weight"], norm)
    assert torch.equal(loaded["lm_head.weight"], projection)
    outputs = torch.ops.sgl_kernel.int8_scaled_mm_with_quant(
        hidden,
        torch.ops.sgl_kernel.convert_weight_packed(
            loaded["model.layers.0.self_attn.q_proj.weight"]
        ),
        loaded["model.layers.0.self_attn.q_proj.weight_scale"],
        None,
        torch.bfloat16,
        True,
    )
    expected = hidden.float() @ projection.float().T
    error = (outputs.float() - expected).norm(dim=0) / projection.float().norm(dim=1)
    assert error.max() < 0.05


def test_only_cpu_refuses_weight_updates(monkeypatch: pytest.MonkeyPatch) -> None:
    model = PersonaPlexForCausalLM.__new__(PersonaPlexForCausalLM)

    assert "disabled on CPU" in model.weight_update_blocked_reason
    monkeypatch.setattr(sglang_model.current_platform, "is_cpu", lambda: False)
    assert model.weight_update_blocked_reason is None
