# SPDX-License-Identifier: Apache-2.0
"""The GDN extend captured on static prefill-graph tables replays the eager
chain's bits for every batch layout a bucket serves: at the kernel level, and
through the engine for mixed batches and the decodes that follow them."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from sglang.kernels.ops.attention.fla.chunk import chunk_gated_delta_rule
from sglang.kernels.ops.attention.linear.fused_gdn_gating import fused_gdn_gating
from sglang.kernels.ops.attention.triton_gdn_fused_proj import (
    fused_qkv_split_gdn_prefill,
)
from sglang.kernels.ops.mamba.causal_conv1d_triton import causal_conv1d_fn
from sglang.srt.arg_groups.cuda_graph_hook import (
    generate_prefill_cuda_graph_batch_sizes,
)

from sglang_omni.models.fishaudio_drama3 import gdn_prefill_graph
from sglang_omni.models.fishaudio_drama3.engine_builder import (
    PREFILL_CUDA_GRAPH_MAX_TOKENS,
)
from sglang_omni.models.fishaudio_drama3.gdn_prefill_graph import (
    GDNPrefillGraphAttnBackend,
    GDNPrefillGraphMetadata,
    buckets_keep_chunk_o_block_size,
    gdn_extend_in_graph,
)
from sglang_omni.platforms.xpu import XPUOmniPlatform
from tests.unit_test.fishaudio_drama3.graph_checks import (
    EnginePair,
    bit_problems,
    finite_problems,
    prefill_path_problems,
)
from tests.unit_test.fishaudio_drama3.graph_fixtures import (
    GraphEngineSpec,
    GraphRequestSpec,
    GraphScenario,
    bits,
)
from tests.unit_test.fishaudio_drama3.mtp_fixtures import (
    PROMPTS,
    prompt_rows,
    write_synthetic_checkpoint,
)
from tests.unit_test.fishaudio_drama3.test_graph_engine import run_engine

accelerator = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the GDN chain runs on CUDA only"
)
KEY_HEADS = 2
VALUE_HEADS = 4
HEAD_DIM = 128
CONV_WIDTH = 4
SLOT_COUNT = 12
SENTINEL = 7.0
# note (Wenyao Gao): (bucket, sequence lengths, state slots): a two-prompt batch
# under the bucket, three prompts of which one ends mid-chunk, and a lone 32-token
# prompt whose eager chunk_fwd_o tiles at 32 rows while the 64-token bucket tiles
# at 64.
LAYOUTS = [
    (256, [97, 126], [3, 7]),
    (256, [60, 100, 63], [9, 1, 4]),
    (64, [32], [5]),
]


@dataclasses.dataclass
class Batch:
    mixed_qkv: torch.Tensor
    a: torch.Tensor
    b: torch.Tensor
    sequence_lengths: list[int]
    slots: list[int]


@dataclasses.dataclass(frozen=True)
class CapturedBucket:
    graph: torch.cuda.CUDAGraph
    inputs: Batch
    output: torch.Tensor
    metadata: GDNPrefillGraphMetadata
    conv_states: torch.Tensor
    ssm_states: torch.Tensor


def make_layer(device: torch.device) -> SimpleNamespace:
    generator = torch.Generator(device="cpu").manual_seed(3)
    qkv_dim = (2 * KEY_HEADS + VALUE_HEADS) * HEAD_DIM
    return SimpleNamespace(
        layer_id=0,
        num_q_heads=KEY_HEADS,
        num_k_heads=KEY_HEADS,
        num_v_heads=VALUE_HEADS,
        head_q_dim=HEAD_DIM,
        head_k_dim=HEAD_DIM,
        head_v_dim=HEAD_DIM,
        q_dim=KEY_HEADS * HEAD_DIM,
        k_dim=KEY_HEADS * HEAD_DIM,
        v_dim=VALUE_HEADS * HEAD_DIM,
        conv_weights=(0.2 * torch.randn(qkv_dim, CONV_WIDTH, generator=generator)).to(
            device=device, dtype=torch.bfloat16
        ),
        bias=None,
        activation="silu",
        A_log=torch.randn(VALUE_HEADS, generator=generator).to(device),
        dt_bias=torch.randn(VALUE_HEADS, generator=generator).to(device),
    )


def make_batch(
    seed: int, sequence_lengths: list[int], slots: list[int], device: torch.device
) -> Batch:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    token_count = sum(sequence_lengths)
    qkv_dim = (2 * KEY_HEADS + VALUE_HEADS) * HEAD_DIM
    return Batch(
        mixed_qkv=torch.randn(token_count, qkv_dim, generator=generator).to(
            device=device, dtype=torch.bfloat16
        ),
        a=torch.randn(token_count, VALUE_HEADS, generator=generator).to(
            device=device, dtype=torch.bfloat16
        ),
        b=torch.randn(token_count, VALUE_HEADS, generator=generator).to(
            device=device, dtype=torch.bfloat16
        ),
        sequence_lengths=sequence_lengths,
        slots=slots,
    )


def fresh_pools(
    state_dtype: torch.dtype, slots: list[int], device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sentinel everywhere but the batch's slots, which a fresh prompt reads as zero."""
    qkv_dim = (2 * KEY_HEADS + VALUE_HEADS) * HEAD_DIM
    conv_states = torch.full(
        (SLOT_COUNT, qkv_dim, CONV_WIDTH - 1),
        SENTINEL,
        dtype=torch.bfloat16,
        device=device,
    )
    ssm_states = torch.full(
        (SLOT_COUNT, VALUE_HEADS, HEAD_DIM, HEAD_DIM),
        SENTINEL,
        dtype=state_dtype,
        device=device,
    )
    conv_states[slots] = 0
    ssm_states[slots] = 0
    return conv_states, ssm_states


def eager_extend(
    layer: SimpleNamespace,
    batch: Batch,
    conv_states: torch.Tensor,
    ssm_states: torch.Tensor,
) -> torch.Tensor:
    """GDNAttnBackend.forward_extend's chain for a batch of fresh prompts."""
    device = batch.mixed_qkv.device
    cumulative_sequence_lengths = torch.tensor(
        [0, *torch.tensor(batch.sequence_lengths).cumsum(0).tolist()],
        dtype=torch.int32,
        device=device,
    )
    cache_indices = torch.tensor(batch.slots, dtype=torch.int32, device=device)
    convolved = causal_conv1d_fn(
        batch.mixed_qkv.transpose(0, 1),
        layer.conv_weights,
        layer.bias,
        activation=layer.activation,
        conv_states=conv_states,
        has_initial_state=torch.zeros(
            len(batch.sequence_lengths), dtype=torch.bool, device=device
        ),
        cache_indices=cache_indices,
        query_start_loc=cumulative_sequence_lengths,
        seq_lens_cpu=batch.sequence_lengths,
    ).transpose(0, 1)[: batch.mixed_qkv.shape[0]]
    query, key, value = fused_qkv_split_gdn_prefill(
        convolved,
        layer.num_q_heads,
        layer.num_k_heads,
        layer.num_v_heads,
        layer.head_q_dim,
        layer.head_k_dim,
        layer.head_v_dim,
    )
    g, beta = fused_gdn_gating(layer.A_log, batch.a, batch.b, layer.dt_bias)
    output, _, _ = chunk_gated_delta_rule(
        q=query,
        k=key,
        v=value,
        g=g,
        beta=beta,
        initial_state=ssm_states,
        cu_seqlens=cumulative_sequence_lengths,
        head_first=False,
        use_qk_l2norm_in_kernel=True,
        initial_state_indices=cache_indices,
        inplace_update=True,
    )
    return output


@pytest.mark.parametrize(
    ("bucket_token_counts", "keeps_block_size"),
    [
        (generate_prefill_cuda_graph_batch_sizes(PREFILL_CUDA_GRAPH_MAX_TOKENS), True),
        ([32, 64, 256], False),
        ([16, 64, 256], False),
    ],
    ids=["default buckets", "no 16-token bucket", "no 32-token bucket"],
)
def test_buckets_that_resize_a_short_batchs_chunk_fwd_o_block_are_refused(
    bucket_token_counts: list[int], keeps_block_size: bool
) -> None:
    """A batch of up to 16 tokens tiles chunk_fwd_o at 16 rows and one of 17 to 32
    at 32, so without a bucket at each size the graph replays it at another."""
    assert buckets_keep_chunk_o_block_size(bucket_token_counts) is keeps_block_size


def test_xpu_keeps_the_gdn_extend_out_of_the_prefill_graphs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Drama 3 lost the device on XPU while capturing the 512-token prefill graph with the GDN extend, so the server never started."""
    monkeypatch.setattr(gdn_prefill_graph, "current_platform", XPUOmniPlatform())
    backend = GDNPrefillGraphAttnBackend.__new__(GDNPrefillGraphAttnBackend)
    backend.prefill_graph_max_seqs = 16
    backend.kernel_dispatcher = SimpleNamespace(extend_kernel=None)
    backend.req_to_token_pool = SimpleNamespace(
        mamba_pool=SimpleNamespace(mamba_cache=None)
    )
    assert (
        backend.prefill_graph_unsupported_reason() == "xpu does not capture the extend"
    )
    assert backend.supports_prefill_graph_extend() is False


@accelerator
@pytest.mark.accelerator
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_each_layout_replayed_through_one_bucket_matches_the_eager_bits(
    state_dtype: torch.dtype,
) -> None:
    """One graph per bucket, replayed for every layout after a refill: the real
    rows and their state slots carry the eager bits, and no other slot changes."""
    device = torch.device("cuda")
    layer = make_layer(device)
    graphs: dict[int, CapturedBucket] = {}
    with torch.no_grad():
        for seed, (bucket, sequence_lengths, slots) in enumerate(LAYOUTS, start=100):
            batch = make_batch(seed, sequence_lengths, slots, device)
            eager_conv_states, eager_ssm_states = fresh_pools(
                state_dtype, slots, device
            )
            eager = eager_extend(layer, batch, eager_conv_states, eager_ssm_states)
            if bucket not in graphs:
                qkv_dim = batch.mixed_qkv.shape[1]
                graph_inputs = Batch(
                    mixed_qkv=torch.zeros(
                        bucket, qkv_dim, dtype=torch.bfloat16, device=device
                    ),
                    a=torch.zeros(
                        bucket, VALUE_HEADS, dtype=torch.bfloat16, device=device
                    ),
                    b=torch.zeros(
                        bucket, VALUE_HEADS, dtype=torch.bfloat16, device=device
                    ),
                    sequence_lengths=[],
                    slots=[],
                )
                metadata = GDNPrefillGraphMetadata.allocate(
                    num_tokens=bucket,
                    max_sequences_cap=8,
                    cache_index_dtype=torch.int32,
                    device=device,
                )
                conv_states, ssm_states = fresh_pools(state_dtype, [], device)
                # note (Wenyao Gao): the capture batch fills the bucket with one
                # prompt, as the runner's does.
                metadata.fill(
                    sequence_lengths=[bucket],
                    cache_indices=torch.tensor([0], dtype=torch.int32, device=device),
                    prefix_lengths=torch.zeros(1, dtype=torch.int64, device=device),
                )

                def run_extend() -> torch.Tensor:
                    return gdn_extend_in_graph(
                        layer=layer,
                        metadata=metadata,
                        conv_states=conv_states,
                        ssm_states=ssm_states,
                        mixed_qkv=graph_inputs.mixed_qkv,
                        a=graph_inputs.a,
                        b=graph_inputs.b,
                    )

                run_extend()
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    graph_output = run_extend()
                graphs[bucket] = CapturedBucket(
                    graph=graph,
                    inputs=graph_inputs,
                    output=graph_output,
                    metadata=metadata,
                    conv_states=conv_states,
                    ssm_states=ssm_states,
                )
            bucket_graph = graphs[bucket]
            graph_inputs = bucket_graph.inputs
            graph_output = bucket_graph.output
            conv_states = bucket_graph.conv_states
            ssm_states = bucket_graph.ssm_states
            token_count = batch.mixed_qkv.shape[0]
            graph_inputs.mixed_qkv.zero_()
            graph_inputs.mixed_qkv[:token_count].copy_(batch.mixed_qkv)
            graph_inputs.a[:token_count].copy_(batch.a)
            graph_inputs.b[:token_count].copy_(batch.b)
            conv_states.fill_(SENTINEL)
            ssm_states.fill_(SENTINEL)
            conv_states[slots] = 0
            ssm_states[slots] = 0
            bucket_graph.metadata.fill(
                sequence_lengths=sequence_lengths,
                cache_indices=torch.tensor(slots, dtype=torch.int32, device=device),
                prefix_lengths=torch.zeros(
                    len(sequence_lengths), dtype=torch.int64, device=device
                ),
            )
            bucket_graph.graph.replay()
            torch.cuda.synchronize()
            assert torch.equal(
                bits(graph_output[:, :token_count]), bits(eager[:, :token_count])
            ), f"bucket {bucket} layout {sequence_lengths}: output rows differ from eager"
            assert torch.all(graph_output[:, token_count:] == 0)
            assert torch.equal(bits(conv_states[slots]), bits(eager_conv_states[slots]))
            assert torch.equal(bits(ssm_states[slots]), bits(eager_ssm_states[slots]))
            untouched = torch.ones(SLOT_COUNT, dtype=torch.bool, device=device)
            untouched[slots] = False
            assert torch.all(conv_states[untouched] == SENTINEL)
            assert torch.all(ssm_states[untouched] == SENTINEL)


# note (Wenyao Gao): prompt lengths the stock set lacks: 64 fills a bucket on its
# own, 96 and 100 cross the 64-token chunk boundary, 28 completes the 128 bucket
# after 100.
EXACT_PROMPT_LENGTHS = {"q28": 28, "q64": 64, "q96": 96, "q100": 100}
# note (Wenyao Gao): waves of one to five prompts whose token totals fill the 64,
# 128 and 192 buckets exactly (64; 100 + 28; 2 + 23 + 31 + 40 + 96) or land
# mid-bucket (5 + 9 + 13 = 27 in the 32 bucket, 60 + 9 = 69 in the 128 bucket).
EXACT_WAVES = [
    ["q64"],
    ["q100", "q28"],
    ["p5", "p9", "p13"],
    ["p2", "p23", "p31", "p40", "q96"],
    ["p60", "p9"],
]
EXACT_BUCKETS = {32, 64, 128, 192}
DECODE_FRAMES_AFTER_PREFILL = 4


@accelerator
@pytest.mark.accelerator
@pytest.mark.benchmark
def test_mixed_batches_through_the_captured_extend_keep_the_eager_bits(
    tmp_path: Path,
) -> None:
    """Waves of one to five prompts prefilled on the captured GDN extend and
    then decoded: every linear-attention state digest, final conv and recurrent
    state, written KV cache, logit and frame equals that of the same engine
    prefilling eagerly."""
    checkpoint_dir = tmp_path / "checkpoint"
    write_synthetic_checkpoint(checkpoint_dir)
    prompts = {
        **PROMPTS,
        **{
            name: prompt_rows(length, seed=1000 + index)
            for index, (name, length) in enumerate(EXACT_PROMPT_LENGTHS.items())
        },
    }
    scenario = GraphScenario(
        name="exact_buckets",
        sampling_mode="greedy",
        waves=[
            [
                GraphRequestSpec(
                    prompt_name=name, max_new_tokens=DECODE_FRAMES_AFTER_PREFILL
                )
                for name in wave
            ]
            for wave in EXACT_WAVES
        ],
    )
    runs = {
        kind: run_engine(
            f"exact-{kind}",
            GraphEngineSpec(
                model_dir=str(checkpoint_dir),
                kind=kind,
                prompts=prompts,
                scenarios=[scenario],
            ),
            tmp_path,
            {},
        )
        for kind in ("graph", "prefill_graph")
    }
    prefill_graph = runs["prefill_graph"]
    assert prefill_graph.facts.gdn_prefill_graph_status.startswith(
        "on"
    ), prefill_graph.facts.gdn_prefill_graph_status
    problems = prefill_path_problems(prefill_graph)
    assert not problems, "\n".join(problems)
    replayed = {
        bucket
        for record in prefill_graph.forwards
        if record.is_extend
        for bucket in record.prefill_replay_buckets
    }
    assert replayed == EXACT_BUCKETS
    problems = finite_problems(prefill_graph)
    assert not problems, "\n".join(problems)
    problems = bit_problems(
        EnginePair(eager=runs["graph"], graph=prefill_graph, scenarios=[scenario])
    )
    assert not problems, "\n".join(problems)
