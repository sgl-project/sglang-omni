# SPDX-License-Identifier: Apache-2.0
"""CPU platform adaptation tests for Zonos3."""

from __future__ import annotations

import math
import os
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F
from sglang.srt.layers.radix_linear_attention import RadixLinearAttention

from sglang_omni.models.zonos3 import config as zonos3_config
from sglang_omni.models.zonos3 import engine_builder, mixers
from sglang_omni.models.zonos3.backbone_kernels import (
    mix_blocks,
    mix_running_block,
    select_experts,
    store_and_mix_values,
)
from sglang_omni.models.zonos3.config import Zonos3PipelineConfig
from sglang_omni.models.zonos3.engine_builder import Zonos3EngineBuilder
from sglang_omni.models.zonos3.mixers import Zonos3GatedDeltaNet
from sglang_omni.models.zonos3.sampling_kernels import (
    NO_CODE,
    philox_uniform,
    sample_code_rows,
)
from sglang_omni.models.zonos3.sglang_model import Zonos3SGLangModel
from sglang_omni.pipeline import stage_workers
from sglang_omni.pipeline.stage_workers import (
    StageLaunchConfig,
    StageWorkerProcessSpec,
    patched_spawn_env,
)
from sglang_omni.platforms.cpu import CPUOmniPlatform
from sglang_omni.utils import cpu as cpu_utils
from tests.unit_test.fixtures.accelerator import require_device_streams

HIDDEN_SIZE = 64
CODEBOOK_COUNT = 3
CODEBOOK_SIZE = 16
VOCABULARY_SIZE = CODEBOOK_SIZE + 2
PAD_ID = VOCABULARY_SIZE - 1
WINDOW_ROWS = 4
SLOT_COUNT = 3


def sampler_state(
    *,
    temperature: float,
    top_k: int,
    top_p: float = 1.0,
    repetition_penalty: float = 1.0,
    codebook_size: int = CODEBOOK_SIZE,
) -> dict[str, torch.Tensor]:
    return {
        "knobs": torch.tensor([[temperature], [top_p], [repetition_penalty]]).repeat(
            1, SLOT_COUNT
        ),
        "top_k": torch.full((SLOT_COUNT,), top_k, dtype=torch.int32),
        "seeds": torch.tensor([11, 22, 33]),
        "steps": torch.zeros(SLOT_COUNT, dtype=torch.int64),
        "windows": torch.full(
            (SLOT_COUNT, CODEBOOK_COUNT, WINDOW_ROWS), NO_CODE, dtype=torch.int64
        ),
        "window_counts": torch.zeros(
            (SLOT_COUNT, CODEBOOK_COUNT, codebook_size), dtype=torch.int32
        ),
    }


def draw(
    logits: torch.Tensor, slots: torch.Tensor, state: dict[str, torch.Tensor]
) -> torch.Tensor:
    return sample_code_rows(
        logits,
        slots,
        state["knobs"],
        state["top_k"],
        state["seeds"],
        state["steps"],
        state["windows"],
        state["window_counts"],
        max_top_k=int(state["top_k"].max()),
        pad_id=logits.shape[-1] - 1,
        codebook_size=state["window_counts"].shape[-1],
        softcap=15.0,
    )


def test_philox_stream_starts_at_the_reference_value() -> None:
    uniforms = philox_uniform(torch.zeros(1, dtype=torch.int64), torch.arange(2))

    assert uniforms[0].item() == pytest.approx(0x6627E8D5 * 4.6566127342e-10)
    assert 0.0 <= uniforms[1].item() < 1.0
    assert uniforms[1] != uniforms[0]


@pytest.mark.parametrize(("temperature", "top_k"), [(0.0, 8), (1.0, 1)])
def test_cpu_draw_takes_the_best_code_that_is_not_the_pad(
    temperature: float, top_k: int
) -> None:
    logits = torch.randn(
        2, CODEBOOK_COUNT, VOCABULARY_SIZE, generator=torch.Generator().manual_seed(0)
    ).bfloat16()
    logits[:, :, PAD_ID] = 100.0
    state = sampler_state(temperature=temperature, top_k=top_k)

    codes = draw(logits, torch.tensor([2, 0]), state)

    assert torch.equal(codes, logits[:, :, :PAD_ID].float().argmax(dim=2))


def test_cpu_draw_repeats_for_a_seed_and_records_the_window() -> None:
    logits = torch.randn(
        2, CODEBOOK_COUNT, VOCABULARY_SIZE, generator=torch.Generator().manual_seed(1)
    ).bfloat16()
    slots = torch.tensor([1, 2])
    first_state = sampler_state(temperature=1.0, top_k=VOCABULARY_SIZE)
    second_state = sampler_state(temperature=1.0, top_k=VOCABULARY_SIZE)

    first = [draw(logits, slots, first_state)]
    second = [draw(logits, slots, second_state)]
    for state, codes in ((first_state, first), (second_state, second)):
        state["steps"][slots] += 1
        codes.append(draw(logits, slots, state))

    assert torch.equal(torch.stack(first), torch.stack(second))
    assert not torch.equal(first[0], first[1])
    held = torch.stack(first, dim=2)
    held = torch.where(held < CODEBOOK_SIZE, held, NO_CODE)
    assert torch.equal(first_state["windows"][slots, :, :2], held)
    assert first_state["windows"][0].eq(NO_CODE).all()
    assert first_state["window_counts"][slots].sum().item() == held.ne(NO_CODE).sum()
    assert first_state["window_counts"][0].sum().item() == 0


def test_cpu_draw_penalizes_the_codes_its_window_holds() -> None:
    logits = torch.zeros(1, CODEBOOK_COUNT, VOCABULARY_SIZE)
    logits[:, :, 5] = 4.0
    logits[:, :, 9] = 3.0
    state = sampler_state(temperature=0.0, top_k=8, repetition_penalty=2.0)
    slots = torch.tensor([0])

    first = draw(logits, slots, state)
    state["steps"][slots] += 1
    second = draw(logits, slots, state)

    assert first.eq(5).all()
    assert second.eq(9).all()


@pytest.mark.accelerator
def test_cpu_draw_matches_the_triton_kernel() -> None:
    device = require_device_streams(frozenset({"cuda", "xpu"}))
    generator = torch.Generator().manual_seed(4)
    slots = torch.tensor([2, 0])
    host_state = sampler_state(
        temperature=1.0,
        top_k=80,
        top_p=0.7,
        repetition_penalty=1.5,
        codebook_size=4096,
    )
    device_state = {name: value.to(device) for name, value in host_state.items()}
    for _ in range(32):
        logits = 2 * torch.randn(2, CODEBOOK_COUNT, 4098, generator=generator)
        host_codes = draw(logits, slots, host_state)
        device_codes = draw(logits.to(device), slots.to(device), device_state)
        torch.get_device_module(device).synchronize()
        assert torch.equal(host_codes, device_codes.cpu())
        for state in (host_state, device_state):
            state["steps"] += 1

    for name in ("windows", "window_counts"):
        assert torch.equal(host_state[name], device_state[name].cpu())


def test_cpu_expert_selection_breaks_ties_by_id_and_renormalizes() -> None:
    router_logits = torch.tensor([[1.0, 3.0, 3.0, 0.0], [0.0, 0.0, 2.0, 5.0]])
    balancing_biases = torch.tensor([0.0, 0.0, 0.0, 4.0])

    weights, ids = select_experts(
        router_logits, balancing_biases, top_k=2, is_chat_format=False
    )

    assert ids.dtype == torch.int32
    assert ids.tolist() == [[1, 2], [2, 3]]
    probabilities = torch.softmax(router_logits, dim=1)
    expected = probabilities.gather(1, ids.long())
    assert torch.allclose(weights, expected / expected.sum(dim=1, keepdim=True))


def test_cpu_residual_mix_averages_the_stored_values_under_zero_queries() -> None:
    generator = torch.Generator().manual_seed(2)
    rows = torch.randn(3, 2, HIDDEN_SIZE, generator=generator).bfloat16()
    values = torch.full((2, 3, HIDDEN_SIZE), torch.nan, dtype=torch.bfloat16)
    value_logits = torch.full((2, 3, 3), torch.nan)
    norm_weight = torch.rand(HIDDEN_SIZE, generator=generator)
    for index, row in enumerate(rows):
        mixed = store_and_mix_values(
            row,
            values,
            torch.zeros(3, HIDDEN_SIZE),
            value_logits,
            norm_weight,
            value_index=index,
            store_epsilon=1e-6,
            mix_epsilon=1e-6,
            output_dtype=torch.bfloat16,
        )
        expected = F.rms_norm(
            rows[: index + 1].float().mean(dim=0), (HIDDEN_SIZE,), norm_weight, 1e-6
        )
        assert mixed.dtype == torch.bfloat16
        assert torch.allclose(mixed.float(), expected, atol=2e-2)

    assert torch.equal(values, rows.transpose(0, 1))


def test_cpu_block_mix_joins_the_running_block_by_its_share() -> None:
    generator = torch.Generator().manual_seed(3)
    block_count = 3
    blocks = torch.randn(2, 5, HIDDEN_SIZE, generator=generator).bfloat16()
    running_block = torch.randn(2, HIDDEN_SIZE, generator=generator).bfloat16()
    queries = torch.zeros(2, HIDDEN_SIZE)
    norm_weight = torch.ones(HIDDEN_SIZE)

    mixed, log_weight_sums = mix_blocks(blocks, block_count, queries, epsilon=1e-6)
    outputs = [
        mix_running_block(
            block,
            queries[1],
            mixed,
            log_weight_sums,
            norm_weight,
            query_index=1,
            source_epsilon=1e-6,
            norm_epsilon=1e-6,
            output_dtype=torch.bfloat16,
            is_chat_format=True,
        )
        for block in (None, running_block)
    ]

    block_mean = blocks[:, :block_count].float().mean(dim=1)
    assert torch.allclose(mixed[:, 1], block_mean, atol=1e-5)
    assert torch.allclose(
        log_weight_sums, torch.full((2, 2), math.log(block_count)), atol=1e-5
    )
    joined = (block_count * block_mean + running_block.float()) / (block_count + 1)
    for output, source in zip(outputs, (block_mean, joined)):
        assert output.dtype == torch.bfloat16
        assert torch.allclose(
            output.float(),
            F.rms_norm(source, (HIDDEN_SIZE,), norm_weight, 1e-6),
            atol=2e-2,
        )


def test_cpu_mixes_weight_sources_by_their_query_logits() -> None:
    generator = torch.Generator().manual_seed(5)
    scales = torch.tensor([0.5, 1.0, 3.0, 2.0])[:, None, None]
    sources = scales * torch.randn(4, 2, HIDDEN_SIZE, generator=generator)
    queries = 0.2 * torch.randn(4, HIDDEN_SIZE, generator=generator)
    norm_weight = torch.ones(HIDDEN_SIZE)
    logits = F.rms_norm(sources, (HIDDEN_SIZE,), None, 1e-6) @ queries.T
    values = torch.zeros(2, 4, HIDDEN_SIZE)
    value_logits = torch.zeros(2, 4, 4)

    for index, source in enumerate(sources):
        stored_mix = store_and_mix_values(
            source,
            values,
            queries,
            value_logits,
            norm_weight,
            value_index=index,
            store_epsilon=1e-6,
            mix_epsilon=1e-6,
            output_dtype=torch.float32,
        )
    block_mix, log_weight_sums = mix_blocks(
        sources[:3].transpose(0, 1), 3, queries, epsilon=1e-6
    )
    running_mix = mix_running_block(
        sources[3],
        queries[3],
        block_mix,
        log_weight_sums,
        norm_weight,
        query_index=3,
        source_epsilon=1e-6,
        norm_epsilon=1e-6,
        output_dtype=torch.float32,
        is_chat_format=True,
    )

    block_reference = torch.einsum(
        "stq,sth->tqh", torch.softmax(logits[:3], dim=0), sources[:3]
    )
    torch.testing.assert_close(block_mix, block_reference)
    torch.testing.assert_close(log_weight_sums, logits[:3].exp().sum(dim=0).log())
    reference = torch.einsum(
        "st,sth->th", torch.softmax(logits[:, :, 3], dim=0), sources
    )
    reference = F.rms_norm(reference, (HIDDEN_SIZE,), norm_weight, 1e-6)
    torch.testing.assert_close(stored_mix, reference)
    torch.testing.assert_close(running_mix, reference)


def test_gated_delta_net_packs_the_loaded_weight_on_each_load(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def pack(weight: torch.Tensor, is_conv: bool) -> torch.Tensor:
        assert is_conv and weight.shape == (8, 1, 4)
        return weight.flatten(1) * 2

    monkeypatch.setattr(mixers, "amx_process_weight_after_loading", pack)
    mixer = SimpleNamespace(
        conv=torch.nn.Conv1d(8, 8, 4, groups=8, bias=False),
        attn=RadixLinearAttention(
            layer_id=0,
            num_q_heads=1,
            num_k_heads=1,
            num_v_heads=1,
            head_q_dim=1,
            head_k_dim=1,
            head_v_dim=1,
        ),
    )

    for seed in range(2):
        loaded = torch.randn(8, 1, 4, generator=torch.Generator().manual_seed(seed))
        mixer.conv.weight.data.copy_(loaded)
        Zonos3GatedDeltaNet.prepare_for_inference(mixer)
        assert torch.equal(mixer.attn.conv_weights, loaded.flatten(1) * 2)


def test_every_mixer_prepares_for_inference() -> None:
    layers = [SimpleNamespace(attention=Mock()) for _ in range(3)]
    model = SimpleNamespace(
        model=SimpleNamespace(layers=layers),
        multi_output=torch.nn.Linear(4, 6, bias=False),
    )

    Zonos3SGLangModel.prepare_for_inference(model)

    for layer in layers:
        layer.attention.prepare_for_inference.assert_called_once_with()
    assert model.padded_multi_output_weight is None


def test_cpu_decode_gives_the_kernels_contiguous_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    head_count, head_dimension, token_count = 2, 4, 3
    value_dimension = head_count * head_dimension
    convolution_dimension = 3 * value_dimension
    recorded: dict[str, torch.Tensor] = {}

    def attend(_forward_batch: object, **inputs: torch.Tensor) -> torch.Tensor:
        recorded.update(inputs)
        return torch.zeros(token_count, head_count, head_dimension)

    def gated_norm(states: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        recorded["states"], recorded["gate"] = states, gate
        return states

    monkeypatch.setattr(
        mixers, "tensor_model_parallel_all_reduce", lambda tensor: tensor
    )
    mixer = SimpleNamespace(
        in_proj=torch.nn.Linear(
            HIDDEN_SIZE,
            convolution_dimension + value_dimension + 2 * head_count,
            bias=False,
        ),
        ab_proj=None,
        convolution_dimension=convolution_dimension,
        value_dimension=value_dimension,
        value_head_count=head_count,
        head_dimension=head_dimension,
        attn=attend,
        norm=gated_norm,
        wo=torch.nn.Linear(value_dimension, HIDDEN_SIZE, bias=False),
    )
    forward_mode = Mock()
    forward_mode.is_decode.return_value = True
    hidden_states = torch.randn(token_count, HIDDEN_SIZE)

    output = Zonos3GatedDeltaNet.forward(
        mixer, hidden_states, SimpleNamespace(forward_mode=forward_mode)
    )

    assert output.shape == (token_count, HIDDEN_SIZE)
    for name in ("mixed_qkv", "a", "b"):
        assert recorded[name].is_contiguous()
    assert recorded["gate"].shape == recorded["states"].shape


@pytest.mark.parametrize(
    ("node_cores", "expected"),
    [(128, "32"), (8, "2"), (None, None)],
)
def test_cpu_stages_share_the_node_between_their_openmp_teams(
    monkeypatch: pytest.MonkeyPatch, node_cores: int | None, expected: str | None
) -> None:
    monkeypatch.setattr(
        zonos3_config,
        "current_platform",
        SimpleNamespace(
            is_cpu=lambda: node_cores is not None,
            get_process_thread_budget=lambda: node_cores,
        ),
    )
    monkeypatch.setattr(cpu_utils, "effective_cpu_count", lambda: 512)
    config = Zonos3PipelineConfig(model_path="Zyphra/ZONOS3-Mini")

    for stage_name in ("preprocessing", "tts_engine", "vocoder"):
        env_defaults = config.resolved_stage_env_defaults(stage_name)
        assert env_defaults.get("OMP_NUM_THREADS") == expected

    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    monkeypatch.setattr(stage_workers, "current_platform", CPUOmniPlatform())
    config.stage_named("vocoder").env = {"OMP_NUM_THREADS": "7"}
    spec = StageWorkerProcessSpec(
        process_name="pipeline",
        stage_specs=[
            StageLaunchConfig(
                stage_name=stage.name,
                env_defaults=config.resolved_stage_env_defaults(stage.name),
                written_env=frozenset(stage.env),
            )
            for stage in config.stages
        ],
    )
    with patched_spawn_env(spec):
        assert os.environ["OMP_NUM_THREADS"] == "7"


def test_cpu_engine_keeps_one_process_on_a_cuda_host(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        zonos3_config, "current_platform", SimpleNamespace(is_cpu=lambda: True)
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(
        zonos3_config, "chat_weight_directory", lambda _model_path: "lm/zonos3"
    )
    monkeypatch.setattr(zonos3_config, "checkpoint_weight_bytes", lambda _path: 2**37)
    monkeypatch.setattr(
        zonos3_config,
        "get_gpu_device_info",
        lambda _gpu_id: SimpleNamespace(total_memory_bytes=80 * 2**30),
    )

    config = Zonos3PipelineConfig(model_path="Zyphra/ZONOS3-Small")

    assert config.stage_named("tts_engine").tp_size == 1
    assert {stage.process for stage in config.stages} == {"pipeline"}


def test_cpu_engine_requires_amx(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(engine_builder, "current_platform", CPUOmniPlatform())
    monkeypatch.setattr(engine_builder, "cpu_has_amx_support", lambda: False)

    with pytest.raises(ValueError, match="requires an Intel Xeon with AMX"):
        Zonos3EngineBuilder.validate_before_infrastructure(
            SimpleNamespace(), SimpleNamespace(chunked_prefill_size=-1)
        )
