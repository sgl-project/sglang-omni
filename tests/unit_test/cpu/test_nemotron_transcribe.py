# SPDX-License-Identifier: Apache-2.0
"""CPU engine contracts for Nemotron Transcribe."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from sglang.srt.layers.amx_utils import amx_process_weight_after_loading
from sglang.srt.models.nemotron_h import NemotronHMoE
from sglang.srt.utils import cpu_has_amx_support

from sglang_omni.models.nemotron_transcribe import config as pipeline_config
from sglang_omni.models.nemotron_transcribe import engine_builder, sglang_model
from sglang_omni.models.nemotron_transcribe.config import (
    NemotronTranscribePipelineConfig,
)
from sglang_omni.models.nemotron_transcribe.cpu_moe import (
    route_and_run_experts,
    use_cpu_experts,
)
from sglang_omni.models.nemotron_transcribe.engine_builder import (
    NemotronTranscribeEngineBuilder,
)
from sglang_omni.models.nemotron_transcribe.sglang_model import (
    NemotronTranscribeForConditionalGeneration,
)
from sglang_omni.platforms.cpu import CPUOmniPlatform
from sglang_omni.platforms.cuda import CUDAOmniPlatform
from sglang_omni.platforms.xpu import XPUOmniPlatform
from sglang_omni.scheduling.engine_factory import AsrEngineBuilder
from sglang_omni.scheduling.stage_kv_budget import (
    consume_stage_kv_cache_bytes,
    stage_kv_cache_budget,
)
from sglang_omni.utils import cpu as cpu_utils

CONTEXT_LENGTH = 4096
EXPERTS = 16
EXPERTS_PER_TOKEN = 3
HIDDEN = 32
INTERMEDIATE = 16
ROUTED_SCALING_FACTOR = 2.5
BF16_TOLERANCE = 0.02
TOKENS = 7


def make_builder(tp_size: int = 1) -> NemotronTranscribeEngineBuilder:
    configuration = NemotronTranscribePipelineConfig(model_path="unused")
    parameters = configuration.stages[0].factory.model_dump(exclude_none=True)
    parameters.pop("dtype")
    parameters.update(
        context_length=CONTEXT_LENGTH,
        mem_fraction_static=None,
        checkpoint_revision=None,
        tp_rank=0,
        tp_size=tp_size,
        nccl_port=None,
        mm_embedding_cache_size_bytes=None,
    )
    return NemotronTranscribeEngineBuilder(**parameters)


class RecordingMambaBackend:
    def __init__(self, model_runner: SimpleNamespace) -> None:
        self.model_runner = model_runner


def make_moe(*, pack_gate: bool, with_shared_expert: bool) -> SimpleNamespace:
    generator = torch.Generator().manual_seed(0)
    gate_weight = torch.randn(EXPERTS, HIDDEN, generator=generator).bfloat16()
    shared_weight = torch.randn(HIDDEN, HIDDEN, generator=generator).bfloat16()
    return SimpleNamespace(
        gate=SimpleNamespace(
            weight=(
                amx_process_weight_after_loading(gate_weight)
                if pack_gate
                else gate_weight
            ),
            use_intel_amx_backend=pack_gate,
            dense_weight=gate_weight,
        ),
        shared_experts=(
            (lambda hidden_states: hidden_states @ shared_weight.T)
            if with_shared_expert
            else None
        ),
        topk=SimpleNamespace(
            topk_config=SimpleNamespace(
                correction_bias=torch.randn(EXPERTS, generator=generator),
                top_k=EXPERTS_PER_TOKEN,
                renormalize=True,
                num_expert_group=1,
                topk_group=1,
            )
        ),
        routed_scaling_factor=ROUTED_SCALING_FACTOR,
        experts=SimpleNamespace(
            num_experts=EXPERTS,
            w13_weight=torch.randn(
                EXPERTS, INTERMEDIATE, HIDDEN, generator=generator
            ).bfloat16(),
            w2_weight=torch.randn(
                EXPERTS, HIDDEN, INTERMEDIATE, generator=generator
            ).bfloat16(),
        ),
    )


def reference_routed_output(
    moe: SimpleNamespace, hidden_states: torch.Tensor
) -> torch.Tensor:
    routing = moe.topk.topk_config
    outputs = torch.zeros(hidden_states.shape)
    for token, hidden in enumerate(hidden_states.float()):
        scores = (moe.gate.dense_weight.float() @ hidden).sigmoid()
        chosen = (scores + routing.correction_bias).topk(routing.top_k).indices
        weights = scores[chosen] / scores[chosen].sum() * moe.routed_scaling_factor
        for expert, weight in zip(chosen.tolist(), weights, strict=True):
            activations = (
                (moe.experts.w13_weight[expert].float() @ hidden).relu().square()
            )
            outputs[token] += weight * (
                moe.experts.w2_weight[expert].float() @ activations
            )
    return outputs


@pytest.mark.parametrize(
    ("platform", "overrides", "expected_tokens"),
    [
        (CPUOmniPlatform(), {"max_running_requests": 64}, 64 * CONTEXT_LENGTH),
        (CPUOmniPlatform(), {"max_running_requests": 3}, 3 * CONTEXT_LENGTH),
        (
            CPUOmniPlatform(),
            {"max_running_requests": 64, "max_total_tokens": 1024},
            1024,
        ),
        (CUDAOmniPlatform(), {"max_running_requests": 64}, None),
        (XPUOmniPlatform(), {"max_running_requests": 64}, None),
    ],
    ids=["cpu-default", "cpu-fewer-requests", "cpu-token-budget", "cuda", "xpu"],
)
def test_cpu_kv_pool_holds_a_full_context_per_running_request(
    monkeypatch: pytest.MonkeyPatch,
    platform: CPUOmniPlatform | CUDAOmniPlatform | XPUOmniPlatform,
    overrides: dict[str, object],
    expected_tokens: int | None,
) -> None:
    monkeypatch.setattr(engine_builder, "current_platform", platform)

    make_builder().adjust_overrides(overrides)

    assert overrides.get("max_total_tokens") == expected_tokens


def test_cpu_kv_pool_cap_yields_to_a_byte_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(engine_builder, "current_platform", CPUOmniPlatform())
    overrides: dict[str, object] = {"max_running_requests": 64}

    with stage_kv_cache_budget("asr", 2 * 1024**3):
        make_builder().adjust_overrides(overrides)
        consume_stage_kv_cache_bytes()

    assert overrides == {"max_running_requests": 64}


@pytest.mark.parametrize(
    ("usable_cpus", "node_cores", "threads"),
    [(256, 128, "32"), (48, None, "12"), (512, 16, "4")],
    ids=["one-socket", "small-host", "small-node"],
)
def test_cpu_stage_threads_leave_room_for_every_openmp_pool(
    monkeypatch: pytest.MonkeyPatch,
    usable_cpus: int,
    node_cores: int | None,
    threads: str,
) -> None:
    monkeypatch.setattr(pipeline_config, "current_platform", CPUOmniPlatform())
    monkeypatch.setattr(cpu_utils, "effective_cpu_count", lambda: usable_cpus)
    monkeypatch.setattr(
        CPUOmniPlatform, "get_process_thread_budget", lambda platform: node_cores
    )
    config = NemotronTranscribePipelineConfig(model_path="unused")

    assert config.resolved_stage_env_defaults("asr")["OMP_NUM_THREADS"] == threads
    config.stage_named("asr").env["OMP_NUM_THREADS"] = "48"
    assert config.resolved_stage_env_defaults("asr")["OMP_NUM_THREADS"] == "48"


def test_accelerator_stages_keep_the_shared_thread_plan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(pipeline_config, "current_platform", CUDAOmniPlatform())
    config = NemotronTranscribePipelineConfig(model_path="unused")

    assert "OMP_NUM_THREADS" not in config.resolved_stage_env_defaults("asr")


@pytest.mark.parametrize(
    ("has_amx", "tp_size", "dtype", "speculative_algorithm", "mixed_chunk", "message"),
    [
        (False, 1, "bfloat16", None, False, "requires an Intel Xeon with AMX"),
        (True, 1, "float32", None, False, "requires dtype=bfloat16"),
        (True, 1, "float16", None, False, "requires dtype=bfloat16"),
        (True, 2, "bfloat16", None, False, "set tp_size 1, not 2"),
        (True, 1, "bfloat16", "NEXTN", False, "leave speculative_algorithm unset"),
        (True, 1, "bfloat16", None, True, "leave enable_mixed_chunk off"),
    ],
    ids=["no-amx", "float32", "float16", "two-ranks", "mtp-draft", "mixed-chunk"],
)
def test_cpu_server_refuses_unsupported_settings_at_startup(
    monkeypatch: pytest.MonkeyPatch,
    has_amx: bool,
    tp_size: int,
    dtype: str,
    speculative_algorithm: str | None,
    mixed_chunk: bool,
    message: str,
) -> None:
    monkeypatch.setattr(engine_builder, "current_platform", CPUOmniPlatform())
    monkeypatch.setattr(engine_builder, "cpu_has_amx_support", lambda: has_amx)
    server_args = SimpleNamespace(
        dtype=dtype,
        speculative_algorithm=speculative_algorithm,
        enable_mixed_chunk=mixed_chunk,
    )

    with pytest.raises(ValueError, match=message):
        make_builder(tp_size).validate_before_infrastructure(server_args)


@pytest.mark.parametrize(
    ("platform", "has_amx", "tp_size", "dtype", "speculative_algorithm", "mixed_chunk"),
    [
        (CPUOmniPlatform(), True, 1, "bfloat16", None, False),
        (CUDAOmniPlatform(), False, 1, "float32", "NEXTN", True),
        (XPUOmniPlatform(), False, 4, "bfloat16", "NEXTN", True),
    ],
    ids=["cpu-default", "cuda-float32-mtp", "xpu-four-ranks-mtp"],
)
def test_supported_settings_reach_the_shared_validation(
    monkeypatch: pytest.MonkeyPatch,
    platform: CPUOmniPlatform | CUDAOmniPlatform | XPUOmniPlatform,
    has_amx: bool,
    tp_size: int,
    dtype: str,
    speculative_algorithm: str | None,
    mixed_chunk: bool,
) -> None:
    monkeypatch.setattr(engine_builder, "current_platform", platform)
    monkeypatch.setattr(engine_builder, "cpu_has_amx_support", lambda: has_amx)
    validated: list[SimpleNamespace] = []
    monkeypatch.setattr(
        AsrEngineBuilder,
        "validate_before_infrastructure",
        lambda builder, server_args: validated.append(server_args),
    )
    server_args = SimpleNamespace(
        dtype=dtype,
        speculative_algorithm=speculative_algorithm,
        enable_mixed_chunk=mixed_chunk,
    )

    make_builder(tp_size).validate_before_infrastructure(server_args)

    assert validated == [server_args]


@pytest.mark.parametrize(
    ("platform", "replaces_backend"),
    [
        (CPUOmniPlatform(), True),
        (CUDAOmniPlatform(), False),
        (XPUOmniPlatform(), False),
    ],
    ids=["cpu", "cuda", "xpu"],
)
def test_only_cpu_replaces_the_mamba_backend(
    monkeypatch: pytest.MonkeyPatch,
    platform: CPUOmniPlatform | CUDAOmniPlatform | XPUOmniPlatform,
    replaces_backend: bool,
) -> None:
    monkeypatch.setattr(engine_builder, "current_platform", platform)
    monkeypatch.setattr(
        engine_builder, "CPUMamba2Backend", RecordingMambaBackend, raising=False
    )
    attention_backend = SimpleNamespace(
        linear_attn_backend="native", attn_backend_list=["full", "native"]
    )
    model_runner = SimpleNamespace(attn_backend=attention_backend)

    make_builder().setup_model(
        model_worker=SimpleNamespace(model_runner=model_runner),
        checkpoint_dir="unused",
        device="cpu",
        gpu_id=0,
        server_args=SimpleNamespace(),
    )

    linear_backend = attention_backend.linear_attn_backend
    assert isinstance(linear_backend, RecordingMambaBackend) is replaces_backend
    assert attention_backend.attn_backend_list == ["full", linear_backend]
    if replaces_backend:
        assert linear_backend.model_runner is model_runner
    else:
        pass


@pytest.mark.parametrize(
    ("platform", "uses_cpu_experts"),
    [
        (CPUOmniPlatform(), True),
        (CUDAOmniPlatform(), False),
        (XPUOmniPlatform(), False),
    ],
    ids=["cpu", "cuda", "xpu"],
)
def test_only_cpu_decoders_take_the_cpu_expert_path(
    monkeypatch: pytest.MonkeyPatch,
    platform: CPUOmniPlatform | CUDAOmniPlatform | XPUOmniPlatform,
    uses_cpu_experts: bool,
) -> None:
    monkeypatch.setattr(sglang_model, "current_platform", platform)
    monkeypatch.setattr(
        sglang_model, "build_perception", lambda config: torch.nn.Identity()
    )
    monkeypatch.setattr(
        sglang_model,
        "NemotronHForCausalLM",
        lambda config, quant_config, prefix: torch.nn.Identity(),
    )
    cpu_decoders: list[torch.nn.Module] = []
    monkeypatch.setattr(sglang_model, "use_cpu_experts", cpu_decoders.append)

    model = NemotronTranscribeForConditionalGeneration(
        SimpleNamespace(audio_token_id=7)
    )

    assert cpu_decoders == ([model.language_model] if uses_cpu_experts else [])


@pytest.mark.parametrize(
    ("pack_gate", "with_shared_expert"),
    [
        (False, True),
        (False, False),
        pytest.param(
            True,
            True,
            marks=pytest.mark.skipif(
                not cpu_has_amx_support(),
                reason="needs an AMX CPU and the SGLang CPU kernels",
            ),
        ),
    ],
    ids=["dense-gate", "no-shared-expert", "amx-packed-gate"],
)
def test_cpu_experts_match_the_routed_reference(
    pack_gate: bool, with_shared_expert: bool
) -> None:
    moe = make_moe(pack_gate=pack_gate, with_shared_expert=with_shared_expert)
    hidden_states = torch.randn(
        TOKENS, HIDDEN, generator=torch.Generator().manual_seed(1)
    ).bfloat16()

    routed_output, shared_output = route_and_run_experts(moe, hidden_states)

    expected = reference_routed_output(moe, hidden_states)
    torch.testing.assert_close(
        routed_output.float(),
        expected,
        atol=BF16_TOLERANCE * expected.abs().max().item(),
        rtol=0,
    )
    if with_shared_expert:
        assert torch.equal(shared_output, moe.shared_experts(hidden_states))
    else:
        assert shared_output is None


def test_cpu_decoder_keeps_expert_weights_dense_and_routes_through_them() -> None:
    fields = make_moe(pack_gate=False, with_shared_expert=True)
    dense_weight = fields.experts.w13_weight.clone()
    fields.experts.moe_runner_config = SimpleNamespace(activation="relu2")
    fields.experts.quant_method = SimpleNamespace(
        process_weights_after_loading=lambda layer: layer.w13_weight.zero_()
    )
    moe = NemotronHMoE.__new__(NemotronHMoE)
    torch.nn.Module.__init__(moe)
    for name, value in vars(fields).items():
        setattr(moe, name, value)
    moe.use_latent_moe = False
    hidden_states = torch.randn(
        TOKENS, HIDDEN, generator=torch.Generator().manual_seed(1)
    ).bfloat16()

    use_cpu_experts(torch.nn.ModuleList([moe]))
    moe.experts.quant_method.process_weights_after_loading(moe.experts)
    routed_output, shared_output = (
        moe._forward_core_normal(  # noqa: leading-underscore  # upstream name
            hidden_states
        )
    )

    assert torch.equal(moe.experts.w13_weight, dense_weight)
    expected = reference_routed_output(moe, hidden_states)
    torch.testing.assert_close(
        routed_output.float(),
        expected,
        atol=BF16_TOLERANCE * expected.abs().max().item(),
        rtol=0,
    )
    assert torch.equal(shared_output, moe.shared_experts(hidden_states))
