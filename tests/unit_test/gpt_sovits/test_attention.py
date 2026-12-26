# SPDX-License-Identifier: Apache-2.0
"""The cuDNN SDPA scope and text-to-semantic prefix attention."""

from __future__ import annotations

import threading
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.mem_cache.memory_pool import KVWriteLoc, MHATokenToKVPool

from sglang_omni.models.gpt_sovits.attention import CUDNN_ATTENTION_OFF
from sglang_omni.models.gpt_sovits.decode_kernels import (
    decode_attention,
    decode_projection,
    normalized_projection,
)
from sglang_omni.models.gpt_sovits.hf_config import GPTSoVITSConfig
from sglang_omni.models.gpt_sovits.model_runner import (
    PrefillGraph,
    prefill_npu,
    prefill_rows,
)
from sglang_omni.models.gpt_sovits.sglang_model import (
    GPTSoVITSTextToSemanticModel,
    prefix_language_model_mask,
)
from sglang_omni.platforms import current_platform

if current_platform.is_npu():
    from sglang.srt.hardware_backend.npu.memory_pool_npu import NPUMHATokenToKVPool
else:
    pass


def test_overlapping_threads_keep_cudnn_off_until_the_last_scope_exits() -> None:
    torch.backends.cuda.enable_cudnn_sdp(True)
    other_thread_inside = threading.Event()
    release_other_thread = threading.Event()

    def hold_scope() -> None:
        with CUDNN_ATTENTION_OFF:
            other_thread_inside.set()
            release_other_thread.wait()

    other_thread = threading.Thread(target=hold_scope)
    other_thread.start()
    other_thread_inside.wait()
    with CUDNN_ATTENTION_OFF:
        assert not torch.backends.cuda.cudnn_sdp_enabled()
    assert not torch.backends.cuda.cudnn_sdp_enabled()
    release_other_thread.set()
    other_thread.join()
    assert torch.backends.cuda.cudnn_sdp_enabled()


def test_a_decorated_function_restores_an_already_disabled_flag() -> None:
    torch.backends.cuda.enable_cudnn_sdp(False)

    @CUDNN_ATTENTION_OFF
    def read_flag() -> bool:
        return torch.backends.cuda.cudnn_sdp_enabled()

    try:
        assert not read_flag()
        assert not torch.backends.cuda.cudnn_sdp_enabled()
    finally:
        torch.backends.cuda.enable_cudnn_sdp(True)


def test_phones_attend_bidirectionally_and_semantic_ids_are_causal() -> None:
    mask = prefix_language_model_mask(2, 4, torch.device("cpu"))
    assert mask.tolist() == [
        [True, True, False, False],
        [True, True, False, False],
        [True, True, True, False],
        [True, True, True, True],
    ]


class RecordingPool:
    def __init__(self, config: GPTSoVITSConfig, embeddings: torch.Tensor) -> None:
        self.entries = embeddings.new_zeros(
            config.num_hidden_layers,
            2,
            embeddings.shape[0],
            config.num_attention_heads,
            config.head_dim,
        )

    def set_kv_buffer(
        self,
        attention: RadixAttention,
        locations: KVWriteLoc,
        keys: torch.Tensor,
        values: torch.Tensor,
    ) -> None:
        self.entries[attention.layer_id, 0].index_copy_(0, locations.loc, keys)
        self.entries[attention.layer_id, 1].index_copy_(0, locations.loc, values)


@pytest.mark.accelerator
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="NVIDIA CUDA required",
)
@pytest.mark.parametrize(
    "lengths, calls_per_layer",
    [
        ([37, 29, 41, 32], 1),
        ([16, 16, 16, 192], 4),
        ([800] * 4, 1),
        ([1536] * 4, 1),
        ([1537] * 4, 4),
    ],
)
def test_packed_prefill_matches_individual_logits_and_kv(
    lengths: list[int], calls_per_layer: int
) -> None:
    """Only bounded padding may combine the rows into one attention call per layer."""
    torch.manual_seed(11)
    config = GPTSoVITSConfig(
        hidden_size=64,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=32,
        intermediate_size=128,
        num_hidden_layers=2,
    )
    model = GPTSoVITSTextToSemanticModel(config).to("cuda", torch.float16).eval()
    embeddings = torch.randn(
        sum(lengths), config.hidden_size, device="cuda", dtype=torch.float16
    )
    locations = torch.randperm(sum(lengths), device="cuda")
    phones = [length - 10 for length in lengths]
    expected = RecordingPool(config, embeddings)
    expected_logits = torch.cat(
        [
            model.prefill(row, [count], [length], expected, slots)
            for row, count, length, slots in zip(
                embeddings.split(lengths), phones, lengths, locations.split(lengths)
            )
        ]
    )
    actual = RecordingPool(config, embeddings)
    with patch.object(
        F, "scaled_dot_product_attention", wraps=F.scaled_dot_product_attention
    ) as attention:
        logits = model.prefill(embeddings, phones, lengths, actual, locations)

    assert attention.call_count == calls_per_layer * config.num_hidden_layers
    for packed, individual in (
        (logits, expected_logits),
        (actual.entries, expected.entries),
    ):
        assert (
            F.cosine_similarity(packed.float(), individual.float(), dim=-1).amin()
            >= 0.999
        )


@pytest.mark.accelerator
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="NVIDIA CUDA required",
)
@torch.no_grad()
@pytest.mark.parametrize("capacity", [320, 384])
@pytest.mark.parametrize("captured", [False, True])
def test_prefix_attention_commits_only_valid_kv_slots_across_batches(
    capacity: int,
    captured: bool,
) -> None:
    torch.manual_seed(11)
    config = GPTSoVITSConfig(num_hidden_layers=2)
    model = GPTSoVITSTextToSemanticModel(config).to("cuda", torch.float16).eval()
    pool = MHATokenToKVPool(
        size=2048,
        page_size=1,
        dtype=torch.float16,
        head_num=config.num_attention_heads,
        head_dim=config.head_dim,
        layer_num=config.num_hidden_layers,
        device="cuda",
        enable_memory_saver=False,
        kv_cache_layout="nhd",
    )
    rows = 6 if capacity == 320 else 12
    if captured:
        graph = PrefillGraph(
            model,
            pool,
            rows,
            capacity,
            torch.cuda.Stream(),
            torch.cuda.graph_pool_handle(),
        )
    else:
        graph = None
    for lengths in (
        [160] * rows,
        [318, 291, capacity, 320],
        [251, 222, 263],
        [1, 63, 64, 65],
        [296],
    ):
        phones = [max(1, length - 140) for length in lengths]
        slots = 1 + torch.randperm(pool.size, device="cuda")[: sum(lengths)]
        inputs = torch.randn(
            sum(lengths), config.hidden_size, device="cuda", dtype=torch.float16
        )
        buffers = [*pool.k_buffer, *pool.v_buffer]
        for buffer in buffers:
            buffer.fill_(7)
        expected = model.prefill(inputs, phones, lengths, pool, slots)
        expected_kv = [buffer[slots] for buffer in buffers]
        for buffer in buffers:
            buffer.fill_(7)
        if graph is not None:
            actual = graph.replay(list(inputs.split(lengths)), phones, lengths, slots)
        else:
            counts = torch.tensor(lengths, device="cuda")
            actual = prefill_rows(
                model,
                pool,
                inputs,
                slots,
                counts.cumsum(0) - counts,
                counts,
                torch.tensor(phones, device="cuda"),
                max(lengths),
            )
        assert F.cosine_similarity(actual, expected).min() > 0.999
        unused = torch.ones(pool.size + 1, dtype=torch.bool, device="cuda")
        unused[slots] = False
        for buffer, reference in zip(buffers, expected_kv, strict=True):
            assert (buffer[unused] == 7).all()
            assert (
                F.cosine_similarity(
                    buffer[slots].float().flatten(1), reference.float().flatten(1)
                ).min()
                > 0.999
            )


@pytest.mark.accelerator
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="NVIDIA CUDA required",
)
@torch.no_grad()
@pytest.mark.parametrize("rows", [1, 2, 3, 4, 8])
def test_decode_projections_keep_bias(rows: int) -> None:
    torch.manual_seed(42)
    for width, outputs in ((512, 1536), (512, 512), (2048, 512)):
        layer = torch.nn.Linear(width, outputs, device="cuda", dtype=torch.float16)
        hidden = torch.randn(rows, width, device="cuda", dtype=torch.float16)
        actual = decode_projection(hidden, layer)
        torch.testing.assert_close(actual, layer(hidden), rtol=0.001, atol=0.0001)


@pytest.mark.accelerator
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="NVIDIA CUDA required",
)
@torch.no_grad()
@pytest.mark.parametrize("rows", [1, 3, 4, 5, 8, 16, 23, 32, 64])
def test_normalized_projection_keeps_rounded_skip_and_activation(rows: int) -> None:
    torch.manual_seed(28)
    residual = torch.randn(rows, 512, device="cuda", dtype=torch.float16)
    update = torch.randn_like(residual)
    norm = torch.nn.LayerNorm(512, device="cuda", dtype=torch.float16)
    norm.weight.uniform_(0.25, 1.5)
    norm.bias.uniform_(-0.5, 0.5)
    expected = norm(residual + update)
    for outputs, relu in ((1536, False), (2048, True)):
        layer = torch.nn.Linear(512, outputs, device="cuda", dtype=torch.float16)
        hidden, projected = normalized_projection(
            residual, update, norm, layer, relu=relu
        )
        target = layer(expected)
        if relu:
            target.relu_()
        else:
            pass
        torch.testing.assert_close(hidden, expected, rtol=0.002, atol=0.001)
        torch.testing.assert_close(projected, target, rtol=0.002, atol=0.001)


@pytest.mark.accelerator
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="NVIDIA CUDA required",
)
@torch.no_grad()
@pytest.mark.parametrize("rows", [8, 32, 64, 128])
def test_decode_attention_reads_shuffled_past_and_commits_only_live_tokens(
    rows: int,
) -> None:
    torch.manual_seed(29)
    lengths = [1, 127, 128, 129, 512, 513, 3072] + [191] * (rows - 8)
    total = sum(lengths)
    indices = torch.randperm(total, device="cuda", dtype=torch.int32) + 1
    slots = torch.zeros(rows, device="cuda", dtype=torch.int64)
    offsets = torch.tensor([0, *lengths, 0], device="cuda").cumsum(0, dtype=torch.int32)
    slots[:-1] = indices[offsets[1:-1] - 1]
    projected = torch.randn(rows, 1536, device="cuda", dtype=torch.float16)
    query, key, value = projected.view(rows, 3, 16, 32).unbind(1)
    keys = projected.new_empty(total + 1, 16, 32).normal_()
    values = torch.randn_like(keys)
    expected_keys, expected_values = keys.clone(), values.clone()
    expected_keys[slots[:-1]] = key[:-1]
    expected_values[slots[:-1]] = value[:-1]
    keys[slots[:-1]] = torch.nan
    values[slots[:-1]] = torch.nan
    actual = decode_attention(
        projected, keys, values, slots, offsets[:-1], offsets.diff(), indices
    )
    assert torch.equal(keys, expected_keys)
    assert torch.equal(values, expected_values)
    assert torch.count_nonzero(actual[-1]) == 0
    for row, positions in enumerate(indices.split(lengths)):
        scores = (query[row] * keys[positions]).float().sum(-1) * 32**-0.5
        expected = (scores.softmax(0)[..., None] * values[positions].float()).sum(0)
        torch.testing.assert_close(
            actual[row].float(), expected.flatten(), rtol=0.001, atol=0.0001
        )


@pytest.mark.accelerator
@pytest.mark.skipif(not current_platform.is_npu(), reason="Ascend NPU required")
@torch.no_grad()
def test_npu_prefill_replay_preserves_unused_kv_slots(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SGLANG_NPU_USE_TRITON_PREFIX_KV_CACHE_STORE", "1")
    config = GPTSoVITSConfig(num_hidden_layers=2)
    model = GPTSoVITSTextToSemanticModel(config).to("npu", torch.float16).eval()
    pool = NPUMHATokenToKVPool(
        size=1024,
        page_size=128,
        dtype=torch.float16,
        head_num=config.num_attention_heads,
        head_dim=config.head_dim,
        layer_num=config.num_hidden_layers,
        device="npu",
        enable_memory_saver=False,
    )
    graph = PrefillGraph(
        model, pool, 2, 320, torch.npu.Stream(), torch.npu.graph_pool_handle()
    )
    buffers = [
        tensor.view(-1, config.hidden_size)
        for tensor in (*pool.k_buffer, *pool.v_buffer)
    ]
    for lengths in ([187, 241], [129]):
        inputs = torch.randn(
            sum(lengths), config.hidden_size, device="npu", dtype=torch.float16
        )
        slots = 128 + torch.randperm(768, device="npu")[: sum(lengths)]
        phones = [length // 3 for length in lengths]
        expected = model.prefill(inputs, phones, lengths, pool, slots)
        reference = [buffer[slots].clone() for buffer in buffers]
        for buffer in buffers:
            buffer.fill_(7)
        result = graph.replay(list(inputs.split(lengths)), phones, lengths, slots)
        assert F.cosine_similarity(result.float(), expected.float()).min() > 0.999
        for buffer, kv in zip(buffers, reference, strict=True):
            assert F.cosine_similarity(buffer[slots].float(), kv.float()).min() > 0.999
            unused = torch.ones(len(buffer), dtype=torch.bool)
            unused[slots.cpu()] = False
            assert (buffer.cpu()[unused] == 7).all()

    # The short prompts must reuse their standalone graph even when an
    # intervening row exceeds the largest graph. Check KV placement as well.
    one = PrefillGraph(
        model, pool, 1, 320, torch.npu.Stream(), torch.npu.graph_pool_handle()
    )
    lengths = [129, 401, 129]
    phones = [43, 105, 43]
    short = torch.randn(129, config.hidden_size, device="npu", dtype=torch.float16)
    long = torch.randn(401, config.hidden_size, device="npu", dtype=torch.float16)
    slots = 128 + torch.randperm(768, device="npu")[: sum(lengths)]
    expected = one.replay([short], [43], [129], slots[:129])
    reference = [buffer[slots[:129]].clone() for buffer in buffers]
    for buffer in buffers:
        buffer.fill_(7)
    actual, captured = prefill_npu(
        model, pool, {(1, 320): one}, [short, long, short], phones, lengths, slots
    )
    assert not captured
    for i in (0, 2):
        torch.testing.assert_close(actual[i], expected[0], rtol=0, atol=0)
        for buffer, kv in zip(buffers, reference, strict=True):
            assert torch.equal(buffer[slots.split(lengths)[i]], kv)


@pytest.mark.accelerator
@pytest.mark.skipif(not current_platform.is_npu(), reason="Ascend NPU required")
@torch.no_grad()
def test_npu_repeated_prefill_rows_match_across_graph_sizes() -> None:
    """An identical prompt must not acquire a different FFN result in each batch slot."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        config = GPTSoVITSConfig(num_hidden_layers=1)
        model = GPTSoVITSTextToSemanticModel(config).to("npu", torch.float16).eval()
        hidden, attention = torch.randn(2, 320, config.hidden_size).to(
            "npu", torch.float16
        )
    layer = model.layers[0]
    expected = layer.close_block(hidden, attention)
    for rows in (2, 6, 12):
        actual = layer.close_block(hidden.repeat(rows, 1), attention.repeat(rows, 1))
        torch.testing.assert_close(actual, expected.repeat(rows, 1), rtol=0, atol=0)
