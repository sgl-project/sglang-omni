# SPDX-License-Identifier: Apache-2.0
"""The predictor kernels: the exact add-norm against the plain path; the fused layer
against the plain path, an fp32 reference and its own buffer and cache contracts; the
decode attention against fp32 over stale slots."""

from __future__ import annotations

from collections.abc import Iterator
from types import SimpleNamespace

import pytest
import torch
from sglang.srt.layers.activation import SiluAndMul
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.layers.rotary_embedding.base import RotaryEmbedding
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    CudaGraphConfig,
    PhaseConfig,
)
from sglang.srt.runtime_context import get_context
from torch import nn
from transformers.generation.logits_process import TopKLogitsWarper, TopPLogitsWarper

from sglang_omni.models.qwen3_omni.components import talker as talker_module
from sglang_omni.models.qwen3_omni.components.talker import (
    Qwen3OmniTalker,
    sample_codebook_tokens,
)
from sglang_omni.models.qwen3_tts.sampling_kernels import (
    sample_codes_and_gather_codec_embedding,
)
from sglang_omni.platforms import current_platform
from sglang_omni.platforms.cuda import CUDAOmniPlatform
from sglang_omni.platforms.rocm import ROCMOmniPlatform
from sglang_omni.utils import predictor_layers
from sglang_omni.utils.predictor_layers import (
    HIDDEN_SIZE,
    MAX_FUSED_ROWS,
    add_rmsnorm_rounded,
    codebook_step,
    decode_attention,
    is_plain_bf16_linear,
    resolve_fused_predictor_layers,
    resolve_predictor_layer_shape,
    split_count,
    supports_decode_attention,
    supports_exact_add_rmsnorm,
)
from tests.unit_test.fixtures.qwen_predictor import TupleLinear

HIDDEN = 1024
HEAD_DIM = 128
NUM_HEADS = 16
NUM_KV_HEADS = 8
INTERMEDIATE = 3072
NUM_LAYERS = 5
NUM_CODE_GROUPS = 16
PREDICTOR_LEN = NUM_CODE_GROUPS + 1
MAX_BS = 64
EPS = 1e-6
DTYPE = torch.bfloat16
accelerator = pytest.mark.skipif(
    not current_platform.is_cuda(), reason="the fused layer runs on CUDA only"
)


class PlainLinear(TupleLinear):
    """A tuple linear that looks unquantized and unpartitioned to the resolver."""

    quant_method = UnquantizedLinearMethod()
    bias = None
    tp_group = None


class SwiGLU(nn.Module):
    def __init__(self, device: torch.device) -> None:
        super().__init__()
        self.gate_up_proj = PlainLinear(HIDDEN, 2 * INTERMEDIATE).to(device, DTYPE)
        self.down_proj = PlainLinear(INTERMEDIATE, HIDDEN).to(device, DTYPE)
        self.act_fn = SiluAndMul()

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        gate_up, _ = self.gate_up_proj(hidden_states)
        hidden_states, _ = self.down_proj(self.act_fn(gate_up))
        return hidden_states


def norm_with_random_scale(device: torch.device, size: int) -> RMSNorm:
    norm = RMSNorm(size, eps=EPS).to(device, DTYPE)
    with torch.no_grad():
        norm.weight.normal_(1.0, 0.1)
    return norm


def build_layer(
    device: torch.device, num_kv_heads: int = NUM_KV_HEADS
) -> SimpleNamespace:
    attention = SimpleNamespace(
        hidden_size=HIDDEN,
        q_size=NUM_HEADS * HEAD_DIM,
        kv_size=num_kv_heads * HEAD_DIM,
        num_heads=NUM_HEADS,
        num_kv_heads=num_kv_heads,
        head_dim=HEAD_DIM,
        q_norm=norm_with_random_scale(device, HEAD_DIM),
        k_norm=norm_with_random_scale(device, HEAD_DIM),
        alt_stream=None,
        qkv_proj=PlainLinear(HIDDEN, (NUM_HEADS + 2 * num_kv_heads) * HEAD_DIM).to(
            device, DTYPE
        ),
        o_proj=PlainLinear(NUM_HEADS * HEAD_DIM, HIDDEN).to(device, DTYPE),
        rotary_emb=RotaryEmbedding(HEAD_DIM, HEAD_DIM, 64, 10000, True, DTYPE).to(
            device
        ),
    )
    return SimpleNamespace(
        self_attn=attention,
        mlp=SwiGLU(device),
        input_layernorm=norm_with_random_scale(device, HIDDEN),
        post_attention_layernorm=norm_with_random_scale(device, HIDDEN),
    )


def build_talker(
    device: torch.device, seed: int, max_bs: int = MAX_BS
) -> Qwen3OmniTalker:
    """A talker whose predictor layers are real-shape modules with seeded weights."""
    torch.manual_seed(seed)
    talker = object.__new__(Qwen3OmniTalker)
    talker.code_predictor = SimpleNamespace(
        model=SimpleNamespace(
            layers=[build_layer(device) for _ in range(NUM_LAYERS)],
            norm=norm_with_random_scale(device, HIDDEN),
        )
    )
    positions = torch.arange(PREDICTOR_LEN, device=device, dtype=torch.long)
    talker.predictor_positions = positions
    talker.predictor_position_rows = (
        positions[:, None].expand(PREDICTOR_LEN, max_bs).contiguous()
    )
    talker.predictor_pair_positions = positions[:2].repeat(max_bs)
    talker.predictor_k_cache = torch.zeros(
        NUM_LAYERS,
        max_bs,
        PREDICTOR_LEN,
        NUM_KV_HEADS,
        HEAD_DIM,
        device=device,
        dtype=DTYPE,
    )
    talker.predictor_v_cache = torch.zeros_like(talker.predictor_k_cache)
    talker.predictor_k_rows = [
        layer.view(max_bs * PREDICTOR_LEN, -1) for layer in talker.predictor_k_cache
    ]
    talker.predictor_v_rows = [
        layer.view(max_bs * PREDICTOR_LEN, -1) for layer in talker.predictor_v_cache
    ]
    talker.predictor_cache_slots = (
        torch.arange(max_bs, device=device, dtype=torch.long)[None, :] * PREDICTOR_LEN
        + positions[:, None]
    ).contiguous()
    talker.predictor_pair_cache_slots = (
        talker.predictor_cache_slots[:2, :].t().reshape(-1).contiguous()
    )
    talker.predictor_rope_stores_kv = False
    talker.predictor_exact_add_norm = True
    talker.predictor_triton_attention = supports_decode_attention(
        NUM_HEADS, NUM_KV_HEADS, DTYPE
    )
    talker.predictor_fused_layers = None
    return talker


def fuse(talker: Qwen3OmniTalker) -> Qwen3OmniTalker:
    """The fused path built as the model loader builds it, under a bf16 default dtype:
    the split scratch must come out fp32 and int32 regardless."""
    device = talker.predictor_k_cache.device
    default_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        fused = resolve_fused_predictor_layers(
            talker.code_predictor,
            PREDICTOR_LEN,
            talker.predictor_k_cache.shape[1],
            device,
            DTYPE,
        )
    finally:
        torch.set_default_dtype(default_dtype)
    assert fused is not None
    assert fused.partials.dtype == torch.float32
    assert fused.sum_sq_partials.dtype == torch.float32
    assert fused.counters.dtype == torch.int32
    talker.predictor_fused_layers = fused
    return talker


def reset_caches(talker: Qwen3OmniTalker) -> None:
    talker.predictor_k_cache.zero_()
    talker.predictor_v_cache.zero_()


@pytest.fixture
def published_server_args() -> Iterator[None]:
    with get_context().override_server_args(
        cuda_graph_config=CudaGraphConfig(
            prefill=PhaseConfig(backend=Backend.DISABLED)
        ),
    ):
        yield


def rmsnorm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * weight.float()


def rotate(x: torch.Tensor, cos_sin: torch.Tensor) -> torch.Tensor:
    half = HEAD_DIM // 2
    cos, sin = cos_sin[..., None, :half], cos_sin[..., None, half:]
    first, second = x[..., :half], x[..., half:]
    return torch.cat((first * cos - second * sin, first * sin + second * cos), -1)


class Reference:
    """The predictor layers in fp32 from the same bf16 weights, with fp32 caches."""

    def __init__(self, talker: Qwen3OmniTalker, batch_size: int) -> None:
        self.layers = talker.code_predictor.model.layers
        self.final_norm = talker.code_predictor.model.norm
        self.k_cache = torch.zeros(
            NUM_LAYERS,
            batch_size,
            NUM_KV_HEADS,
            PREDICTOR_LEN,
            HEAD_DIM,
            device=talker.predictor_k_cache.device,
        )
        self.v_cache = torch.zeros_like(self.k_cache)

    def forward(self, token_embeds: torch.Tensor, cache_len: int) -> torch.Tensor:
        batch_size, seq_len, _ = token_embeds.shape
        end = cache_len + seq_len
        x = token_embeds.float()
        positions = torch.arange(cache_len, end, device=x.device)
        for layer_idx, layer in enumerate(self.layers):
            attention = layer.self_attn
            cos_sin = attention.rotary_emb.cos_sin_cache[positions].float()
            normed = rmsnorm(x, layer.input_layernorm.weight)
            qkv = normed @ attention.qkv_proj.weight.float().t()
            q, k, v = qkv.split(
                [attention.q_size, attention.kv_size, attention.kv_size], -1
            )
            q = q.reshape(batch_size, seq_len, NUM_HEADS, HEAD_DIM)
            k = k.reshape(batch_size, seq_len, NUM_KV_HEADS, HEAD_DIM)
            v = v.reshape(batch_size, seq_len, NUM_KV_HEADS, HEAD_DIM)
            q = rotate(rmsnorm(q, attention.q_norm.weight), cos_sin)
            k = rotate(rmsnorm(k, attention.k_norm.weight), cos_sin)
            self.k_cache[layer_idx, :, :, cache_len:end] = k.transpose(1, 2)
            self.v_cache[layer_idx, :, :, cache_len:end] = v.transpose(1, 2)
            attended = torch.nn.functional.scaled_dot_product_attention(
                q.transpose(1, 2),
                self.k_cache[layer_idx, :, :, :end],
                self.v_cache[layer_idx, :, :, :end],
                is_causal=seq_len > 1,
                enable_gqa=True,
            )
            attended = attended.transpose(1, 2).reshape(batch_size, seq_len, -1)
            x = x + attended @ attention.o_proj.weight.float().t()
            normed = rmsnorm(x, layer.post_attention_layernorm.weight)
            gate, up = (normed @ layer.mlp.gate_up_proj.weight.float().t()).chunk(2, -1)
            x = (
                x
                + (torch.nn.functional.silu(gate) * up)
                @ layer.mlp.down_proj.weight.float().t()
            )
        return rmsnorm(x, self.final_norm.weight)


def predictor_inputs(
    device: torch.device, batch_size: int, seed: int
) -> list[torch.Tensor]:
    """The opening pair then one token per codebook, as the predictor feeds them."""
    generator = torch.Generator(device=device).manual_seed(seed)
    steps = [torch.randn(batch_size, 2, HIDDEN, device=device, generator=generator)]
    steps += [
        torch.randn(batch_size, 1, HIDDEN, device=device, generator=generator)
        for _ in range(NUM_CODE_GROUPS - 2)
    ]
    return [step.to(DTYPE) for step in steps]


def run_sequence(
    talker: Qwen3OmniTalker, steps: list[torch.Tensor]
) -> list[torch.Tensor]:
    reset_caches(talker)
    outputs = []
    cache_len = 0
    with torch.no_grad():
        for step in steps:
            # note (ratish): the plain path's residual chain writes the first sum
            # into the tokens it was given, as the predictor's scratch allows.
            outputs.append(
                talker.predictor_forward_tokens(
                    token_embeds=step.clone(),
                    batch_size=step.shape[0],
                    cache_len=cache_len,
                ).clone()
            )
            cache_len += step.shape[1]
    return outputs


def relative_error(actual: torch.Tensor, reference: torch.Tensor) -> float:
    return ((actual.float() - reference).norm() / reference.norm()).item()


@accelerator
@pytest.mark.accelerator
@pytest.mark.usefixtures("published_server_args")
@pytest.mark.parametrize("batch_size", [1, 3, 12, 32, 64])
def test_fused_layer_tracks_the_reference_like_the_plain_path(batch_size: int) -> None:
    """Over a whole predictor sequence the fused path's distance to fp32 stays within
    a quarter of the plain path's at every step, in the output and in the caches: the
    accumulation order and the moved norm scale may not cost precision."""
    device = torch.device("cuda")
    talker = build_talker(device, seed=3)
    steps = predictor_inputs(device, batch_size, seed=4)
    plain = run_sequence(talker, steps)
    plain_k = talker.predictor_k_cache[:, :batch_size].transpose(2, 3).clone()
    fused = run_sequence(fuse(talker), steps)
    fused_k = talker.predictor_k_cache[:, :batch_size].transpose(2, 3).clone()
    reference = Reference(talker, batch_size)
    cache_len = 0
    with torch.no_grad():
        for step, plain_out, fused_out in zip(steps, plain, fused):
            expected = reference.forward(step, cache_len)
            plain_error = relative_error(plain_out, expected)
            fused_error = relative_error(fused_out, expected)
            assert fused_error <= 1.25 * plain_error + 1e-4, (
                cache_len,
                plain_error,
                fused_error,
            )
            cache_len += step.shape[1]
    assert relative_error(fused_k, reference.k_cache) <= 1.25 * relative_error(
        plain_k, reference.k_cache
    )


@accelerator
@pytest.mark.accelerator
@pytest.mark.usefixtures("published_server_args")
@pytest.mark.parametrize("batch_size", [1, 16, 64])
def test_plain_path_on_the_triton_attention_tracks_the_reference_like_sdpa(
    batch_size: int,
) -> None:
    device = torch.device("cuda")
    talker = build_talker(device, seed=41)
    steps = predictor_inputs(device, batch_size, seed=42)
    talker.predictor_triton_attention = False
    sdpa = run_sequence(talker, steps)
    talker.predictor_triton_attention = True
    triton_attention = run_sequence(talker, steps)
    reference = Reference(talker, batch_size)
    cache_len = 0
    with torch.no_grad():
        for step, sdpa_out, triton_out in zip(steps, sdpa, triton_attention):
            expected = reference.forward(step, cache_len)
            sdpa_error = relative_error(sdpa_out, expected)
            triton_error = relative_error(triton_out, expected)
            assert triton_error <= 1.25 * sdpa_error + 1e-4, (
                cache_len,
                sdpa_error,
                triton_error,
            )
            cache_len += step.shape[1]


@accelerator
@pytest.mark.accelerator
@pytest.mark.usefixtures("published_server_args")
def test_fused_layer_is_deterministic_and_batch_invariant() -> None:
    device = torch.device("cuda")
    talker = fuse(build_talker(device, seed=5))
    steps = predictor_inputs(device, 12, seed=6)
    first = run_sequence(talker, steps)
    k_first = talker.predictor_k_cache.clone()
    second = run_sequence(talker, steps)
    assert all(torch.equal(a, b) for a, b in zip(first, second))
    assert torch.equal(k_first, talker.predictor_k_cache)
    alone = run_sequence(talker, [step[:1] for step in steps])
    assert all(torch.equal(a[:1], b) for a, b in zip(first, alone))
    assert torch.equal(k_first[:, :1], talker.predictor_k_cache[:, :1])


@accelerator
@pytest.mark.accelerator
@pytest.mark.usefixtures("published_server_args")
@pytest.mark.parametrize(
    ("step_index", "full_batch_size", "partial_batch_size"),
    [(0, 8, 6), (1, 16, 12)],
    ids=["opening_pair", "decode"],
)
def test_fused_layer_reuses_multirow_kernels_but_specializes_one_row(
    monkeypatch: pytest.MonkeyPatch,
    step_index: int,
    full_batch_size: int,
    partial_batch_size: int,
) -> None:
    """Both passes share code for 16 and 12 rows. A single request only needs single-row code during decode."""
    device = torch.device("cuda")
    talker = fuse(build_talker(device, seed=5))
    step = predictor_inputs(device, full_batch_size, seed=6)[step_index]
    device_index = torch.cuda.current_device()
    kernels = (
        predictor_layers.norm_qkv_rope_store_kernel,
        predictor_layers.gemv_add_kernel,
        predictor_layers.norm_gate_up_silu_kernel,
    )
    for kernel in kernels:
        monkeypatch.setattr(kernel, "device_caches", kernel.device_caches.copy())
        kernel.device_caches.pop(device_index, None)

    full = run_sequence(talker, [step])[0]
    caches = [kernel.device_caches[device_index][0] for kernel in kernels]
    full_counts = [len(cache) for cache in caches]
    assert all(full_counts)

    partial = run_sequence(talker, [step[:partial_batch_size]])[0]
    assert torch.equal(partial, full[:partial_batch_size])
    assert [len(cache) for cache in caches] == full_counts

    single = run_sequence(talker, [step[:1]])[0]
    assert torch.equal(single, full[:1])
    if step.shape[1] == 1:
        for cache, count in zip(caches, full_counts, strict=True):
            assert len(cache) > count
    else:
        assert [len(cache) for cache in caches] == full_counts


@accelerator
@pytest.mark.accelerator
@pytest.mark.usefixtures("published_server_args")
def test_a_pass_runs_fused_up_to_the_fused_rows_and_plain_above() -> None:
    """A pass above MAX_FUSED_ROWS rows, the opening pair or a single token, must equal
    the plain path bit for bit; a pass of exactly MAX_FUSED_ROWS rows runs fused."""
    device = torch.device("cuda")
    batch_size = MAX_FUSED_ROWS + 1
    plain_talker = build_talker(device, seed=21, max_bs=batch_size)
    fused_talker = fuse(build_talker(device, seed=21, max_bs=batch_size))
    steps = predictor_inputs(device, batch_size, seed=22)
    plain = run_sequence(plain_talker, steps)
    fused = run_sequence(fused_talker, steps)
    assert all(torch.equal(a, b) for a, b in zip(plain, fused))
    assert torch.equal(plain_talker.predictor_k_cache, fused_talker.predictor_k_cache)
    assert torch.equal(plain_talker.predictor_v_cache, fused_talker.predictor_v_cache)
    residual = fused_talker.predictor_fused_layers.residual
    residual.fill_(float("nan"))
    run_sequence(fused_talker, [steps[0][: MAX_FUSED_ROWS // 2]])
    assert not torch.any(torch.isnan(residual))


@accelerator
@pytest.mark.accelerator
@pytest.mark.usefixtures("published_server_args")
def test_fused_opening_pair_matches_two_single_token_passes() -> None:
    """The second token of a pair, fed as a strided view, must equal a single pass at
    cache length 1: the residual add once read the view with the wrong row stride."""
    device = torch.device("cuda")
    talker = fuse(build_talker(device, seed=7))
    tokens = predictor_inputs(device, 3, seed=8)[0]
    paired = run_sequence(talker, [tokens])[0]
    paired_k = talker.predictor_k_cache[:, :3, :2].clone()
    reset_caches(talker)
    parent = tokens.clone()
    first, second = parent[:, 0:1], parent[:, 1:2]
    assert second.stride(0) == 2 * HIDDEN
    with torch.no_grad():
        talker.predictor_forward_tokens(token_embeds=first, batch_size=3, cache_len=0)
        single = talker.predictor_forward_tokens(
            token_embeds=second, batch_size=3, cache_len=1
        )
    torch.testing.assert_close(paired[:, 1:2], single)
    assert torch.equal(paired_k, talker.predictor_k_cache[:, :3, :2])


@accelerator
@pytest.mark.accelerator
@pytest.mark.usefixtures("published_server_args")
def test_fused_layer_replays_from_a_cuda_graph() -> None:
    device = torch.device("cuda")
    talker = fuse(build_talker(device, seed=9))
    step = predictor_inputs(device, 4, seed=10)[1]
    eager = run_sequence(talker, [step])[0]
    reset_caches(talker)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), torch.no_grad():
        talker.predictor_forward_tokens(token_embeds=step, batch_size=4, cache_len=0)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    reset_caches(talker)
    with torch.cuda.graph(graph), torch.no_grad():
        replayed = talker.predictor_forward_tokens(
            token_embeds=step, batch_size=4, cache_len=0
        )
    reset_caches(talker)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(replayed, eager)
    fresh = predictor_inputs(device, 4, seed=11)[1]
    step.copy_(fresh)
    reset_caches(talker)
    graph.replay()
    torch.cuda.synchronize()
    replayed_fresh = replayed.clone()
    replayed_k = talker.predictor_k_cache[:, :4, :1].clone()
    eager_fresh = run_sequence(talker, [fresh])[0]
    assert torch.equal(replayed_fresh, eager_fresh)
    assert torch.equal(replayed_k, talker.predictor_k_cache[:, :4, :1])


@accelerator
@pytest.mark.accelerator
def test_resolver_keeps_the_plain_path_for_a_quantized_projection() -> None:
    device = torch.device("cuda")
    talker = build_talker(device, seed=12)
    talker.code_predictor.model.layers[2].mlp.down_proj.quant_method = SimpleNamespace()
    assert (
        resolve_predictor_layer_shape(talker.code_predictor, PREDICTOR_LEN, device)
        is None
    )


@accelerator
@pytest.mark.accelerator
@pytest.mark.usefixtures("published_server_args")
def test_launches_beyond_the_shared_memory_pipeline_fewer_stages_with_the_same_bits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """At 64 rows the qkv and gate_up launches need more shared memory over three stages
    than SM 8.6, 8.9 and 12.x GPUs give a block, and the predictor failed to load there;
    a launch beyond the GPU's shared memory must step down and give the same bits."""
    device = torch.device("cuda")
    steps = predictor_inputs(device, MAX_FUSED_ROWS // 2, seed=27)
    expected = run_sequence(fuse(build_talker(device, seed=26)), steps)
    monkeypatch.setattr(predictor_layers, "NUM_STAGES", 6)
    actual = run_sequence(fuse(build_talker(device, seed=26)), steps)
    for expected_output, actual_output in zip(expected, actual, strict=True):
        assert torch.equal(actual_output, expected_output)


@accelerator
@pytest.mark.accelerator
@pytest.mark.usefixtures("published_server_args")
def test_split_launches_leave_the_tile_counters_at_zero() -> None:
    """The last program of a tile resets its counter; a missed reset would make the
    next launch reduce with the wrong program and corrupt that launch, not this one."""
    device = torch.device("cuda")
    talker = fuse(build_talker(device, seed=13))
    steps = predictor_inputs(device, 12, seed=14)
    run_sequence(talker, steps)
    counters = talker.predictor_fused_layers.counters
    assert torch.equal(counters, torch.zeros_like(counters))


@accelerator
@pytest.mark.accelerator
@pytest.mark.usefixtures("published_server_args")
def test_rows_beyond_the_batch_are_not_written() -> None:
    """The launches pad the batch to a tile of 16 rows; the padded rows must not reach
    the q, attention output, residual or activation buffers, which later, larger
    batches read."""
    device = torch.device("cuda")
    talker = fuse(build_talker(device, seed=15))
    fused = talker.predictor_fused_layers
    buffers = (fused.q, fused.attention_output, fused.residual, fused.activated)
    for buffer in buffers:
        buffer.fill_(7.0)
    step = predictor_inputs(device, 3, seed=16)[1]
    run_sequence(talker, [step])
    for buffer in buffers:
        assert torch.all(buffer[3:] == 7.0)
        assert not torch.all(buffer[:3] == 7.0)


@accelerator
@pytest.mark.accelerator
@pytest.mark.usefixtures("published_server_args")
def test_forward_writes_only_the_positions_slot_of_every_layer() -> None:
    """A token at cache length 5 lands in slot 5 of its row in every layer's K and V
    cache and nowhere else: the slot is the position, the row group is the batch row."""
    device = torch.device("cuda")
    talker = fuse(build_talker(device, seed=17))
    talker.predictor_k_cache.fill_(7.0)
    talker.predictor_v_cache.fill_(7.0)
    step = predictor_inputs(device, 4, seed=18)[1]
    with torch.no_grad():
        talker.predictor_forward_tokens(token_embeds=step, batch_size=4, cache_len=5)
    for cache in (talker.predictor_k_cache, talker.predictor_v_cache):
        written = cache[:, :4, 5]
        assert not torch.any(written == 7.0)
        untouched = cache.clone()
        untouched[:, :4, 5] = 7.0
        assert torch.all(untouched == 7.0)


@accelerator
@pytest.mark.accelerator
def test_resolver_keeps_the_plain_path_for_a_partitioned_projection() -> None:
    """A projection sharded across ranks needs the all-reduce its linear layer does;
    the fused launches add the residual to the rank-local product, so they must not run.
    """
    device = torch.device("cuda")
    talker = build_talker(device, seed=19)
    talker.code_predictor.model.layers[1].mlp.down_proj.tp_group = SimpleNamespace(
        rank_in_group=0, world_size=2
    )
    assert (
        resolve_predictor_layer_shape(talker.code_predictor, PREDICTOR_LEN, device)
        is None
    )


@accelerator
@pytest.mark.accelerator
@pytest.mark.parametrize(("num_kv_heads", "is_fused"), [(2, True), (1, False)])
def test_resolver_fuses_only_where_the_opening_pair_fits_one_attention_tile(
    num_kv_heads: int, is_fused: bool
) -> None:
    """Fused only where the opening pair's two tokens by a kv head's q heads fit the
    16-row attention tile; more rows would leave the pair's second token unwritten."""
    device = torch.device("cuda")
    code_predictor = SimpleNamespace(
        model=SimpleNamespace(layers=[build_layer(device, num_kv_heads)])
    )
    shape = resolve_predictor_layer_shape(code_predictor, PREDICTOR_LEN, device)
    assert (shape is not None) is is_fused


def test_without_triton_the_predictor_keeps_the_plain_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(predictor_layers, "HAS_TRITON", False)
    cuda = torch.device("cuda")
    assert not supports_exact_add_rmsnorm(HIDDEN_SIZE, torch.bfloat16, cuda)
    assert (
        resolve_fused_predictor_layers(
            SimpleNamespace(), PREDICTOR_LEN, MAX_BS, cuda, DTYPE
        )
        is None
    )


@accelerator
@pytest.mark.accelerator
def test_deterministic_inference_keeps_the_plain_path() -> None:
    """Deterministic inference promises a request the same bits at every batch size; a
    pass above MAX_FUSED_ROWS runs plain, so the fused layers must stay off."""
    device = torch.device("cuda")
    talker = build_talker(device, seed=25)
    with get_context().override_server_args(enable_deterministic_inference=True):
        assert (
            resolve_fused_predictor_layers(
                talker.code_predictor, PREDICTOR_LEN, MAX_BS, device, DTYPE
            )
            is None
        )


def test_split_count_lands_the_program_count_nearest_the_sms() -> None:
    assert split_count(32, 16, 132) == 4
    assert split_count(32, 24, 132) == 4
    assert split_count(32, 24, 264) == 8
    assert split_count(32, 12, 132) == 4
    assert split_count(32, 6, 132) == 2
    assert split_count(128, 8, 132) == 1


@pytest.mark.accelerator
@pytest.mark.skipif(
    not current_platform.is_cuda(),
    reason="the kernel matches the CUDA RMSNorm",
)
@pytest.mark.parametrize("rows", [1, 3, 12, 32])
def test_add_rmsnorm_rounded_matches_add_then_rmsnorm_bit_for_bit(rows: int) -> None:
    """Same bits as torch's bf16 add followed by the plain RMSNorm, over many seeds."""
    from sgl_kernel import rmsnorm

    device = torch.device("cuda")
    for seed in range(50):
        torch.manual_seed(seed)
        x = (torch.randn(rows, HIDDEN_SIZE, device=device) * 3).to(torch.bfloat16)
        residual = (torch.randn(rows, HIDDEN_SIZE, device=device) * 3).to(
            torch.bfloat16
        )
        weight = (1 + 0.1 * torch.randn(HIDDEN_SIZE, device=device)).to(torch.bfloat16)
        expected_sum = residual + x
        expected = rmsnorm(expected_sum, weight, 1e-6)
        normed, summed = add_rmsnorm_rounded(x.clone(), residual.clone(), weight, 1e-6)
        assert torch.equal(summed, expected_sum)
        assert torch.equal(normed, expected)


def test_exact_add_rmsnorm_applies_to_the_predictor_shape_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cuda = torch.device("cuda")
    monkeypatch.setattr(predictor_layers, "HAS_TRITON", True)
    monkeypatch.setattr(predictor_layers, "current_platform", ROCMOmniPlatform())
    assert not supports_exact_add_rmsnorm(HIDDEN_SIZE, torch.bfloat16, cuda)
    monkeypatch.setattr(predictor_layers, "current_platform", CUDAOmniPlatform())
    assert supports_exact_add_rmsnorm(HIDDEN_SIZE, torch.bfloat16, cuda)
    assert not supports_exact_add_rmsnorm(2048, torch.bfloat16, cuda)
    assert not supports_exact_add_rmsnorm(HIDDEN_SIZE, torch.float16, cuda)
    assert not supports_exact_add_rmsnorm(
        HIDDEN_SIZE, torch.bfloat16, torch.device("cpu")
    )


def test_decode_attention_applies_to_bf16_caches_on_cuda_where_the_pair_fits_a_tile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(predictor_layers, "HAS_TRITON", True)
    monkeypatch.setattr(predictor_layers, "current_platform", ROCMOmniPlatform())
    assert not supports_decode_attention(NUM_HEADS, NUM_KV_HEADS, DTYPE)
    monkeypatch.setattr(predictor_layers, "current_platform", CUDAOmniPlatform())
    assert supports_decode_attention(NUM_HEADS, NUM_KV_HEADS, DTYPE)
    assert not supports_decode_attention(NUM_HEADS, NUM_KV_HEADS, torch.float16)
    assert not supports_decode_attention(NUM_HEADS, 1, DTYPE)


@accelerator
@pytest.mark.accelerator
def test_codebook_step_matches_argmax_gather_and_add() -> None:
    device = torch.device("cuda")
    vocab, rows, column = 2048, 4, 5
    generator = torch.Generator(device=device).manual_seed(7)
    logits = torch.randn(rows, vocab, device=device, generator=generator).to(DTYPE)
    logits[0, 9] = logits[0, 1700] = logits[0].max() + 1
    logits[1, 30] = logits[1, 4] = float("nan")
    logits[2] = float("-inf")
    logits[3, 11] = logits[3, 2047] = float("inf")
    weight = torch.randn(vocab, HIDDEN, device=device, generator=generator).to(DTYPE)
    summed = torch.randn(rows, HIDDEN, device=device, generator=generator).to(DTYPE)
    codes = torch.full((rows, NUM_CODE_GROUPS), -1, device=device, dtype=torch.long)
    expected_codes = torch.argmax(logits, dim=-1)
    expected_matrix = codes.clone()
    expected_matrix[:, column] = expected_codes
    expected_summed = summed.clone()
    expected_summed.add_(weight[expected_codes])
    codebook_input = codebook_step(logits, weight, codes[:, column], summed)
    assert expected_codes.tolist() == [9, 4, 0, 11]
    assert torch.equal(codes, expected_matrix)
    assert torch.equal(codebook_input[:, 0], weight[expected_codes])
    assert torch.equal(summed, expected_summed)


@accelerator
@pytest.mark.accelerator
def test_sample_codes_and_gather_matches_argmax_and_hf_warper_oracle() -> None:
    device = torch.device("cuda")
    vocab, rows, column = 2048, 8, 5
    generator = torch.Generator(device=device).manual_seed(7)
    logits = torch.randn(rows, vocab, device=device, generator=generator).to(DTYPE)
    logits[0, 9] = logits[0, 1700] = logits[0].max() + 1
    logits[1, 30] = logits[1, 4] = float("nan")
    logits[2] = float("-inf")
    logits[3, 11] = logits[3, 2047] = float("inf")
    weight = torch.randn(vocab, HIDDEN, device=device, generator=generator).to(DTYPE)
    summed = torch.randn(rows, HIDDEN, device=device, generator=generator).to(DTYPE)
    codes = torch.full((rows, NUM_CODE_GROUPS), -1, device=device, dtype=torch.long)
    gathered = torch.empty((rows, HIDDEN), device=device, dtype=DTYPE)

    temperatures = torch.ones(rows, device=device, dtype=torch.float32)
    top_ks = torch.tensor([1, 1, 1, 1, 50, 50, 50, 50], device=device, dtype=torch.long)
    top_ps = torch.tensor(
        [1.0, 1.0, 1.0, 1.0, 0.8, 0.8, 0.8, 0.8], device=device, dtype=torch.float32
    )
    seeds = torch.tensor(
        [0, 0, 0, 0, 101, 202, 303, 404], device=device, dtype=torch.long
    )
    positions = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7], device=device, dtype=torch.long)

    expected_codes = sample_codebook_tokens(
        logits,
        top_ks=top_ks,
        top_ps=top_ps,
        seeds=seeds,
        positions=positions,
        max_top_k=50,
    )
    expected_matrix = codes.clone()
    expected_matrix[:, column] = expected_codes
    expected_summed = summed.clone()
    expected_summed.add_(weight[expected_codes])
    assert sample_codes_and_gather_codec_embedding(
        logits,
        temperatures,
        top_ks,
        top_ps,
        seeds,
        positions,
        max_top_k=50,
        has_top_p=True,
        codes=codes[:, column],
        embedding_weight=weight,
        gathered=gathered,
        accumulated=summed,
    )
    assert expected_codes[:4].tolist() == [9, 4, 0, 11]
    assert torch.equal(codes, expected_matrix)
    assert torch.equal(gathered, weight[expected_codes])
    assert torch.equal(summed, expected_summed)

    # Validate the Triton sampler's empirical distribution directly against HF warpers.
    cpu_gen = torch.Generator(device="cpu").manual_seed(42)
    base_logits = torch.full((vocab,), -10.0, dtype=torch.float32)
    base_logits[:80] = torch.linspace(2.5, -4.0, 80, dtype=torch.float32)
    perm = torch.randperm(vocab, generator=cpu_gen)
    row_logits_bf16 = base_logits[perm].to(DTYPE)
    dummy_input_ids = torch.zeros((1, 1), dtype=torch.long)
    warped = TopPLogitsWarper(top_p=0.8)(
        dummy_input_ids,
        TopKLogitsWarper(top_k=50)(
            dummy_input_ids, row_logits_bf16.float().unsqueeze(0).clone()
        ),
    )[0]
    theo = torch.softmax(warped.to(torch.float64), dim=-1)
    allowed_mask = torch.isfinite(warped)

    n_samples = 16384
    logits_batch = (
        row_logits_bf16.to(device).unsqueeze(0).expand(n_samples, vocab).contiguous()
    )
    sample_codes = torch.empty(n_samples, device=device, dtype=torch.long)
    sample_gathered = torch.empty((n_samples, HIDDEN), device=device, dtype=DTYPE)
    sample_summed = torch.zeros((n_samples, HIDDEN), device=device, dtype=DTYPE)
    assert sample_codes_and_gather_codec_embedding(
        logits_batch,
        torch.ones(n_samples, device=device, dtype=torch.float32),
        torch.full((n_samples,), 50, device=device, dtype=torch.long),
        torch.full((n_samples,), 0.8, device=device, dtype=torch.float32),
        torch.arange(n_samples, device=device, dtype=torch.long) + 1000,
        (torch.arange(n_samples, device=device, dtype=torch.long) * 7) % 128,
        max_top_k=50,
        has_top_p=True,
        codes=sample_codes,
        embedding_weight=weight,
        gathered=sample_gathered,
        accumulated=sample_summed,
    )
    sampled_cpu = sample_codes.cpu()
    assert bool(
        allowed_mask[sampled_cpu].all()
    ), "Truncated tokens must never be sampled"
    counts = torch.bincount(sampled_cpu, minlength=vocab).to(torch.float64)
    empirical = counts / float(n_samples)
    tvd = 0.5 * float(torch.abs(empirical - theo).sum())
    assert tvd < 0.03, f"Total variation distance {tvd:.4f} exceeds 0.03"


@accelerator
@pytest.mark.accelerator
@pytest.mark.parametrize(
    ("tokens_per_row", "cache_len", "num_kv_heads"),
    [(2, 0, NUM_KV_HEADS), (1, 9, NUM_KV_HEADS), (2, 0, 2)],
)
def test_decode_attention_tracks_fp32_and_reads_no_slot_past_a_rows_position(
    tokens_per_row: int, cache_len: int, num_kv_heads: int
) -> None:
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(34)
    row_groups = 3
    end = cache_len + tokens_per_row
    qkv = torch.randn(
        row_groups * tokens_per_row,
        (NUM_HEADS + 2 * num_kv_heads) * HEAD_DIM,
        device=device,
        generator=generator,
    ).to(DTYPE)
    q = qkv[:, : NUM_HEADS * HEAD_DIM]
    cache_shape = (row_groups, PREDICTOR_LEN, num_kv_heads, HEAD_DIM)
    k_cache = torch.randn(cache_shape, device=device, generator=generator).to(DTYPE)
    v_cache = torch.randn(cache_shape, device=device, generator=generator).to(DTYPE)
    k_cache[:, end:] = float("nan")
    v_cache[:, end:] = float("nan")
    attention_output = torch.empty(q.shape, device=device, dtype=DTYPE)
    decode_attention(
        q=q,
        tokens_per_row=tokens_per_row,
        k_cache=k_cache,
        v_cache=v_cache,
        end=end,
        attention_output=attention_output,
    )
    queries = q.view(row_groups, tokens_per_row, NUM_HEADS, HEAD_DIM).transpose(1, 2)
    keys = k_cache[:, :end].transpose(1, 2)
    values = v_cache[:, :end].transpose(1, 2)
    expected = torch.nn.functional.scaled_dot_product_attention(
        queries.float(),
        keys.float(),
        values.float(),
        is_causal=tokens_per_row > 1,
        enable_gqa=True,
    )
    sdpa = torch.nn.functional.scaled_dot_product_attention(
        queries, keys, values, is_causal=tokens_per_row > 1, enable_gqa=True
    )
    actual = attention_output.view(
        row_groups, tokens_per_row, NUM_HEADS, HEAD_DIM
    ).transpose(1, 2)
    assert (
        relative_error(actual, expected) <= 1.25 * relative_error(sdpa, expected) + 1e-4
    )


@accelerator
@pytest.mark.accelerator
@pytest.mark.usefixtures("published_server_args")
@pytest.mark.parametrize("capture_with_sampled_rows", [True, False])
def test_captured_predictor_step_replays_fresh_inputs_as_the_torch_codebook_ops_do(
    monkeypatch: pytest.MonkeyPatch,
    capture_with_sampled_rows: bool,
) -> None:
    device = torch.device("cuda")
    vocab, rows = 2048, 3
    talker = fuse(build_talker(device, seed=31))
    talker.code_predictor.lm_head = [
        TupleLinear(HIDDEN, vocab).to(device, DTYPE) for _ in range(NUM_CODE_GROUPS - 1)
    ]
    talker.code_predictor.model.codec_embedding = [
        nn.Embedding(vocab, HIDDEN).to(device, DTYPE)
        for _ in range(NUM_CODE_GROUPS - 1)
    ]
    layer0_embedding = nn.Embedding(3072, HIDDEN).to(device, DTYPE)
    talker.get_input_embeddings = lambda: layer0_embedding
    talker.config = SimpleNamespace(num_code_groups=NUM_CODE_GROUPS)
    talker.predictor_input_buffer = torch.zeros(
        MAX_BS, 2, HIDDEN, device=device, dtype=DTYPE
    )
    talker.output_codes = torch.zeros(
        MAX_BS, NUM_CODE_GROUPS, device=device, dtype=torch.long
    )
    talker.output_embeds = torch.zeros(MAX_BS, HIDDEN, device=device, dtype=DTYPE)
    replay_top_ks = torch.tensor([1, 50, 50, 1], device=device, dtype=torch.long)
    replay_top_ps = torch.tensor(
        [1.0, 0.8, 0.8, 1.0], device=device, dtype=torch.float32
    )
    talker.predictor_temperatures = torch.ones(
        MAX_BS, device=device, dtype=torch.float32
    )
    talker.predictor_top_ks = replay_top_ks.clone()
    talker.predictor_top_ps = replay_top_ps.clone()
    talker.predictor_seeds = torch.tensor(
        [11, 22, 33, 44], device=device, dtype=torch.long
    )
    talker.predictor_step_positions = torch.zeros(
        MAX_BS, device=device, dtype=torch.long
    )
    talker.predictor_layer_offsets = torch.arange(
        NUM_CODE_GROUPS - 1, device=device, dtype=torch.long
    )
    talker.predictor_has_sampled_rows = True
    layer0_codes = torch.zeros(rows, 1, device=device, dtype=torch.long)
    talker_hidden = torch.zeros(rows, 1, HIDDEN, device=device, dtype=DTYPE)

    def step() -> tuple[torch.Tensor, torch.Tensor]:
        return talker.code_predictor_forward_incremental_eager(
            layer0_codes=layer0_codes, talker_hidden=talker_hidden
        )

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side), torch.no_grad():
        step()
    torch.cuda.current_stream().wait_stream(side)
    if not capture_with_sampled_rows:
        talker.predictor_top_ks.fill_(1)
        talker.predictor_top_ps.fill_(1.0)
        talker.predictor_has_sampled_rows = False
    else:
        pass
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph), torch.no_grad():
        captured_codes, captured_embeds = step()
    if not capture_with_sampled_rows:
        talker.predictor_top_ks.copy_(replay_top_ks)
        talker.predictor_top_ps.copy_(replay_top_ps)
        talker.predictor_has_sampled_rows = True
    else:
        pass

    generator = torch.Generator(device=device).manual_seed(33)
    for step_index in range(2):
        talker.predictor_step_positions[:rows].fill_(step_index)
        layer0_codes.copy_(
            torch.randint(0, 3072, (rows, 1), device=device, generator=generator)
        )
        talker_hidden.copy_(
            torch.randn(rows, 1, HIDDEN, device=device, generator=generator).to(DTYPE)
        )
        graph.replay()
        replayed = (captured_codes.clone(), captured_embeds.clone())
        with monkeypatch.context() as patch, torch.no_grad():
            patch.setattr(
                talker_module,
                "sample_codes_and_gather_codec_embedding",
                lambda *args, **kwargs: False,
            )
            expected_codes, expected_embeds = step()
        assert torch.equal(replayed[0], expected_codes)
        assert torch.equal(replayed[1], expected_embeds)


@accelerator
@pytest.mark.accelerator
@pytest.mark.usefixtures("published_server_args")
def test_fused_layers_match_without_programmatic_dependent_launch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    device = torch.device("cuda")
    steps = predictor_inputs(device, batch_size=8, seed=24)
    with_pdl = run_sequence(fuse(build_talker(device, seed=23)), steps)
    monkeypatch.setattr(predictor_layers, "is_arch_support_pdl", lambda: False)
    without_pdl = run_sequence(fuse(build_talker(device, seed=23)), steps)
    for expected, actual in zip(with_pdl, without_pdl, strict=True):
        assert torch.equal(actual, expected)


@pytest.mark.parametrize("padded_columns", [0, 8])
def test_a_padded_weight_view_is_not_a_plain_linear(padded_columns: int) -> None:
    linear = PlainLinear(16, 32).to(DTYPE)
    stored_weight = torch.zeros(32, 16 + padded_columns, dtype=DTYPE)
    linear.proj.weight = nn.Parameter(stored_weight[:, :16])
    assert is_plain_bf16_linear(linear) is (padded_columns == 0)
