# SPDX-License-Identifier: Apache-2.0
"""Behavior tests for LLaDA2-Uni classifier-free guidance."""

from __future__ import annotations

import importlib.util
from array import array
from types import SimpleNamespace as NS
from typing import Protocol
from unittest.mock import create_autospec

import pytest
import torch
from sglang.srt.configs.model_config import AttentionArch
from sglang.srt.dllm.config import DllmConfig
from sglang.srt.dllm.mixin.req import DllmReqPhase
from sglang.srt.layers.attention.attention_registry import ATTENTION_BACKENDS
from sglang.srt.layers.radix_attention import AttentionType, RadixAttention
from sglang.srt.mem_cache.allocator import TokenToKVPoolAllocator
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.mem_cache.kv.alloc.runner_ids import RunnerIds
from sglang.srt.mem_cache.kv.router import PlainPoolRouter
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool, ReqToTokenPool
from sglang.srt.model_executor.cuda_graph_config import Backend as CudaGraphBackend
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode
from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
    DecodeCudaGraphRunner,
)
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from transformers import PretrainedConfig

import sglang_omni.models.llada2_uni.cfg_attention_backend_triton as cfg_attention_backend_triton
from sglang_omni.model_runner.sglang_model_runner import CFGCudaGraphRunner
from sglang_omni.models.llada2_uni.bootstrap import (
    register_llada2_uni_cfg,
    validate_cfg,
)
from sglang_omni.models.llada2_uni.cfg_attention_backend_cpu import (
    CFG_CPU_ATTENTION_BACKEND,
    LLaDA2CFGTorchNativeAttnBackend,
)
from sglang_omni.models.llada2_uni.low_confidence_cfg import LowConfidenceCFG
from sglang_omni.models.llada2_uni.request_builders import LLaDA2UniRequest
from sglang_omni.scheduling.dllm_scheduler import DllmForwardBatch, DllmScheduler

FLASHINFER_INSTALLED = importlib.util.find_spec("flashinfer") is not None
if FLASHINFER_INSTALLED:
    from flashinfer.prefill import (
        BatchPrefillWithPagedKVCacheWrapper,
        BatchPrefillWithRaggedKVCacheWrapper,
    )
    from sglang.srt.layers.attention.flashinfer_backend import (
        FlashInferIndicesUpdaterPrefill,
        PrefillMetadata,
    )

    import sglang_omni.models.llada2_uni.cfg_attention_backend as cfg_attention_backend
else:
    pass


class RaggedWrapperStub:
    is_cuda_graph_enabled = False

    def __init__(self) -> None:
        self._custom_mask_buf = None  # noqa: leading-underscore  # FlashInfer API
        self._mask_indptr_buf = None  # noqa: leading-underscore  # FlashInfer API
        self.plan = None

    def begin_forward(self, *args, **kwargs) -> None:
        self.plan = (args, kwargs)


@pytest.mark.skipif(not FLASHINFER_INSTALLED, reason="FlashInfer is not installed")
def test_cfg_registers_flashinfer_for_cuda() -> None:
    register_llada2_uni_cfg("cuda")
    assert cfg_attention_backend.CFG_ATTENTION_BACKEND in ATTENTION_BACKENDS
    assert CFG_CPU_ATTENTION_BACKEND in ATTENTION_BACKENDS


@pytest.mark.parametrize("paged_only", [False, True])
@pytest.mark.skipif(not FLASHINFER_INSTALLED, reason="FlashInfer is not installed")
@pytest.mark.parametrize(
    "decode_backend", [CudaGraphBackend.DISABLED, CudaGraphBackend.FULL]
)
def test_cfg_rejects_paged_only_with_resolved_decode_graphs(
    monkeypatch: pytest.MonkeyPatch, paged_only: bool, decode_backend: str
) -> None:
    monkeypatch.setenv("SGLANG_FLASHINFER_USE_PAGED", "1" if paged_only else "0")
    server_args = NS(
        dllm_algorithm="LowConfidenceCFG",
        device="cuda",
        attention_backend=cfg_attention_backend.CFG_ATTENTION_BACKEND,
        prefill_attention_backend=None,
        decode_attention_backend=None,
        dllm_fdfo=False,
        cuda_graph_config=NS(decode=NS(backend=CudaGraphBackend.DISABLED)),
        _resolved_overrides=[  # noqa: leading-underscore  # SGLang resolution record
            ("test", {"cuda_graph_config": NS(decode=NS(backend=decode_backend))})
        ],
    )
    if paged_only and decode_backend != CudaGraphBackend.DISABLED:
        with pytest.raises(ValueError, match="SGLANG_FLASHINFER_USE_PAGED=1"):
            validate_cfg(server_args)
    else:
        validate_cfg(server_args)


@pytest.mark.parametrize(
    "decode_backend", [CudaGraphBackend.DISABLED, CudaGraphBackend.FULL]
)
def test_triton_cfg_rejects_decode_graphs(decode_backend: str) -> None:
    server_args = NS(
        dllm_algorithm="LowConfidenceCFG",
        attention_backend=cfg_attention_backend_triton.TRITON_CFG_ATTENTION_BACKEND,
        prefill_attention_backend=None,
        decode_attention_backend=None,
        device="xpu",
        dllm_fdfo=False,
        cuda_graph_config=NS(decode=NS(backend=decode_backend)),
    )
    if decode_backend != CudaGraphBackend.DISABLED:
        with pytest.raises(ValueError, match="only in eager mode"):
            validate_cfg(server_args)
    else:
        validate_cfg(server_args)


@pytest.mark.parametrize(
    "decode_backend", [CudaGraphBackend.DISABLED, CudaGraphBackend.FULL]
)
def test_torch_native_cfg_rejects_decode_graphs(
    monkeypatch: pytest.MonkeyPatch, decode_backend: str
) -> None:
    """Reject configurations that fail during CUDA graph initialization."""
    monkeypatch.setattr(
        "sglang_omni.models.llada2_uni.bootstrap.register_llada2_uni_cfg",
        lambda device_type: None,
    )
    server_args = NS(
        dllm_algorithm="LowConfidenceCFG",
        attention_backend=CFG_CPU_ATTENTION_BACKEND,
        prefill_attention_backend=None,
        decode_attention_backend=None,
        device="cuda",
        dllm_fdfo=False,
        cuda_graph_config=NS(decode=NS(backend=decode_backend)),
    )
    if decode_backend != CudaGraphBackend.DISABLED:
        with pytest.raises(ValueError, match="does not support decode CUDA graphs"):
            validate_cfg(server_args)
    else:
        validate_cfg(server_args)


def make_config(*, fdfo: bool = False) -> DllmConfig:
    return DllmConfig(
        algorithm="LowConfidenceCFG",
        algorithm_config={"threshold": 1.0, "image_token_offset": 3},
        block_size=4,
        mask_id=9,
        max_running_requests=3,
        first_done_first_out_mode=fdfo,
    )


def make_cfg_group(size: int) -> list[LLaDA2UniRequest]:
    requests = []
    for index in range(size):
        request = LLaDA2UniRequest(
            rid=f"cond-u{index}" if index else "cond",
            origin_input_text="",
            origin_input_ids=array("q", [1, 2, 3, 4]),
            sampling_params=SamplingParams(max_new_tokens=4, temperature=0.0),
            dllm_config=make_config(),
        )
        request.dllm_phase = DllmReqPhase.INCOMING_DECODE
        request._is_uncond = index > 0  # noqa: leading-underscore  # DLLM protocol
        request._is_uncond_img = index == 2  # noqa: leading-underscore  # DLLM protocol
        requests.append(request)
    if size > 1:
        for request in requests:
            request._cfg_group_rid = "cond"  # noqa: leading-underscore  # DLLM protocol
    return requests


@pytest.mark.parametrize(
    "prefix,expected", [(0, False), (4, False), (6, True), (8, True)]
)
def test_cfg_graph_waits_for_padding_to_enter_cached_prefix(
    monkeypatch: pytest.MonkeyPatch, prefix: int, expected: bool
) -> None:
    monkeypatch.setattr(
        DecodeCudaGraphRunner,
        "can_run_graph",
        lambda self, batch: True,
    )
    runner = object.__new__(CFGCudaGraphRunner)
    batch = NS(
        reqs=make_cfg_group(3),
        dllm_left_pad_lens_cpu=[0, 6, 2],
        extend_prefix_lens_cpu=[prefix] * 3,
    )
    assert runner.can_run_graph(batch) is expected


@pytest.mark.parametrize(
    "prefix,phase",
    [(0, DllmReqPhase.INCOMING_PREFILL), (4, DllmReqPhase.STAGING_PREFILL)],
)
@pytest.mark.parametrize("prefill_rows", [(0,), (0, 1, 2), (2,)])
def test_cfg_graph_rejects_unpadded_prefill(
    monkeypatch: pytest.MonkeyPatch,
    prefix: int,
    phase: DllmReqPhase,
    prefill_rows: tuple[int, ...],
) -> None:
    """Zero-padding prefill must stay eager, including later prompt blocks."""
    admission = create_autospec(DecodeCudaGraphRunner.can_run_graph, return_value=True)
    monkeypatch.setattr(DecodeCudaGraphRunner, "can_run_graph", admission)
    requests = make_cfg_group(max(prefill_rows) + 1)
    for row in prefill_rows:
        requests[row].dllm_phase = phase
    batch = NS(
        reqs=requests,
        dllm_left_pad_lens_cpu=[0] * len(requests),
        extend_prefix_lens_cpu=[prefix] * len(requests),
    )
    runner = object.__new__(CFGCudaGraphRunner)
    assert not runner.can_run_graph(batch)
    admission.assert_not_called()

    for request in requests:
        request.dllm_phase = DllmReqPhase.INCOMING_DECODE
    assert runner.can_run_graph(batch)
    admission.assert_called_once_with(runner, batch)


@pytest.mark.parametrize("size", [1, 2, 3])
@pytest.mark.parametrize("rescale", [0.0, 0.7])
def test_guidance_updates_all_cfg_branches(size: int, rescale: float) -> None:
    algorithm = LowConfidenceCFG(make_config())
    algorithm.threshold = 0.94 if size == 3 else 0.8
    requests = make_cfg_group(size)
    requests[0]._task_kind = (
        "edit" if size == 3 else "t2i"
    )  # noqa: leading-underscore  # DLLM protocol
    requests[0]._dllm_steps = 3  # noqa: leading-underscore  # DLLM protocol
    requests[0]._cfg_scale = 2.0  # noqa: leading-underscore  # DLLM protocol
    requests[0]._cfg_image_scale = 1.5  # noqa: leading-underscore  # DLLM protocol
    requests[0]._cfg_rescale = rescale  # noqa: leading-underscore  # DLLM protocol

    input_ids = torch.tensor([1, 9, 9, 9] * size)
    if size > 1:
        input_ids[4] = 9
    else:
        pass
    initial_ids = input_ids.view(size, 4).clone()
    observed_inputs: list[torch.Tensor] = []

    def forward(batch: ForwardBatch, pp_proxy_tensors: None = None) -> NS:
        observed_inputs.append(batch.input_ids.view(size, 4).clone())
        conditional_logits = torch.zeros(4, 6)
        conditional_logits[:, 3] = torch.tensor([0.0, 1.5, 2.0, 3.0])
        if batch.input_ids[3] != 9:
            conditional_logits[1, 3] = 0.0
            conditional_logits[1, 4] = 1.5
        else:
            pass
        branch_scales = torch.tensor([1.0, 0.25, -0.25])[:size]
        return NS(
            logits_output=NS(
                full_logits=(
                    conditional_logits[None] * branch_scales[:, None, None]
                ).reshape(-1, 6)
            ),
            can_run_graph=False,
        )

    result = algorithm.run(
        NS(forward=forward),
        NS(input_ids=input_ids, batch_size=size, reqs=requests, dllm_prompt_mask=None),
    )

    assert result[2:] == (None, None, False)
    assert len(result[1]) == size
    if size == 1 or rescale:
        partial_ids = initial_ids.clone()
        partial_ids[:, 2:] = 3
        final_ids = initial_ids.clone()
        final_ids[:, 1:] = torch.tensor([4, 3, 3])
        expected_inputs = [initial_ids, partial_ids, final_ids]
    else:
        final_ids = initial_ids.clone()
        final_ids[:, 1:] = 3
        expected_inputs = [initial_ids, final_ids]
    assert len(observed_inputs) == len(expected_inputs)
    for actual, expected in zip(observed_inputs, expected_inputs, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for actual, expected in zip(result[1], final_ids[:, 1:], strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_cfg_prefill_only_builds_kv_state() -> None:
    algorithm = LowConfidenceCFG(make_config())
    requests = make_cfg_group(2)
    for request in requests:
        request.dllm_phase = DllmReqPhase.INCOMING_PREFILL
    input_ids = torch.tensor([1, 2, 3, 4, 9, 9, 3, 4])
    original = input_ids.clone()
    calls = 0

    def forward(batch: ForwardBatch, pp_proxy_tensors: None = None) -> NS:
        nonlocal calls
        calls += 1
        return NS(logits_output=None, can_run_graph=False)

    result = algorithm.run(
        NS(forward=forward),
        NS(reqs=requests, batch_size=2, input_ids=input_ids),
    )

    assert result == (None, [], None, None, False)
    assert calls == 1
    torch.testing.assert_close(input_ids, original)


def test_invalid_cfg_batch_is_rejected() -> None:
    with pytest.raises(ValueError, match="FDFO"):
        LowConfidenceCFG(make_config(fdfo=True))

    algorithm = LowConfidenceCFG(make_config())
    requests = make_cfg_group(2)
    requests[1]._cfg_group_rid = "other"  # noqa: leading-underscore  # DLLM protocol
    with pytest.raises(RuntimeError, match="Malformed CFG"):
        algorithm.run(None, NS(reqs=requests, batch_size=2))


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_non_finite_cfg_scale_is_rejected(value: float) -> None:
    algorithm = LowConfidenceCFG(make_config())
    requests = make_cfg_group(2)
    requests[0]._cfg_scale = value  # noqa: leading-underscore  # DLLM protocol
    with pytest.raises(ValueError, match="_cfg_scale must be finite"):
        algorithm.run(None, NS(reqs=requests, batch_size=2))


def test_scheduler_applies_left_padding_metadata() -> None:
    scheduler = object.__new__(DllmScheduler)
    requests = make_cfg_group(2)
    requests[1]._dllm_left_pad_len = 6  # noqa: leading-underscore  # DLLM protocol
    forward_batch = NS(
        positions=torch.arange(4, 8).repeat(2),
        extend_seq_lens_cpu=[4, 4],
        forward_mode=NS(is_extend=lambda: True),
    )

    scheduler.apply_cfg_padding_metadata(forward_batch, NS(reqs=requests))

    assert forward_batch.dllm_left_pad_lens_cpu == [0, 6]
    assert forward_batch.positions[4:].tolist() == [0, 0, 0, 1]


@pytest.mark.skipif(not FLASHINFER_INSTALLED, reason="FlashInfer is not installed")
def test_attention_masks_local_and_cached_padding() -> None:
    backend = object.__new__(cfg_attention_backend.LLaDA2CFGFlashInferAttnBackend)
    backend.cfg_prefill_wrapper_ragged = RaggedWrapperStub()
    backend.prefill_wrappers_paged = [object()]
    backend.prefill_split_tile_size = None
    begin_forward = create_autospec(
        FlashInferIndicesUpdaterPrefill, instance=True
    ).call_begin_forward
    backend.indices_updater_prefill = NS(
        call_begin_forward=begin_forward,
        kv_indptr=[None],
        qo_indptr=[None],
        num_qo_heads=1,
        num_kv_heads=1,
        head_dim=2,
        q_data_type=torch.float32,
        data_type=torch.float32,
        prefill_wrappers_ragged=[RaggedWrapperStub()],
    )
    batch = NS(
        dllm_left_pad_lens_cpu=[0, 6],
        extend_prefix_lens_cpu=[4, 4],
        extend_seq_lens_cpu=[4, 4],
        forward_mode=NS(is_dllm_extend=lambda: True),
        seq_lens=torch.tensor([8, 8]),
        extend_prefix_lens=torch.tensor([4, 4]),
        req_pool_indices=torch.tensor([0, 1]),
        iteration_ids=None,
    )

    backend.init_forward_metadata(batch)

    args = begin_forward.call_args.args
    assert args[3].tolist() == [4, 0]
    assert args[7].tolist() == [0, 4]
    mask = backend.cfg_prefill_wrapper_ragged.plan[1]["custom_mask"].reshape(2, 4, 4)
    assert mask[0].all()
    assert not mask[1, 2:, :2].any()
    assert mask[1, 0, 0] and mask[1, 1, 1]
    assert mask[1, :, 2:].all()

    batch.extend_prefix_lens_cpu = [8, 8]
    batch.seq_lens += 4
    batch.extend_prefix_lens += 4
    backend.init_forward_metadata(batch)
    assert not backend.cfg_local_left_pad_active
    assert begin_forward.call_args.args[3].tolist() == [8, 2]

    batch.batch_size = 2
    backend.cfg_replay_batch = batch
    backend.dllm_config = NS(block_size=4)
    backend.prefill_cuda_graph_metadata = {2: backend.prefill_wrappers_paged}
    backend.use_paged = False
    begin_forward.reset_mock()
    backend.init_forward_metadata_out_graph(batch)
    begin_forward.assert_called_once()
    assert begin_forward.call_args.args[3].tolist() == [8, 2]
    assert begin_forward.call_args.kwargs["plan"] is batch.iteration_ids


def make_attention_backend(
    batch_size: int,
) -> tuple[cfg_attention_backend.LLaDA2CFGFlashInferAttnBackend, ReqToTokenPool]:
    device, dtype = "cuda", torch.bfloat16
    heads, head_dim = 2, 64
    capacity = batch_size * 16
    pool = MHATokenToKVPool(capacity, 1, dtype, heads, head_dim, 1, device, False)
    req_pool = ReqToTokenPool(batch_size, 16, device, False)
    req_pool.req_to_token[:batch_size] = torch.arange(
        1, capacity + 1, device=device
    ).view(batch_size, 16)
    allocator = TokenToKVPoolAllocator(capacity, dtype, device, pool, False)
    workspace = torch.empty(32 * 1024 * 1024, dtype=torch.uint8, device=device)
    backend = object.__new__(cfg_attention_backend.LLaDA2CFGFlashInferAttnBackend)
    backend.token_to_kv_pool = pool
    backend.num_wrappers = 1
    backend.dispatch_reason = None
    backend.is_dllm_model = True
    backend.prefill_uses_dequant_workspace = False
    backend.kv_cache_quant_method = NS(needs_global_scale=lambda: False)
    backend.prefill_split_tile_size = None
    backend.cfg_prefill_wrapper_ragged = BatchPrefillWithRaggedKVCacheWrapper(
        workspace, "NHD", backend="fa2"
    )
    backend.prefill_wrappers_ragged = [
        BatchPrefillWithRaggedKVCacheWrapper(workspace, "NHD", backend="fa2")
    ]
    backend.prefill_wrappers_paged = [
        BatchPrefillWithPagedKVCacheWrapper(workspace, "NHD", backend="fa2")
    ]
    backend.runner_ids = RunnerIds(
        req_to_token=req_pool.req_to_token,
        token_to_kv_pool_allocator=allocator,
        token_to_kv_pool=pool,
        page_size=1,
        device=device,
    )
    updater = object.__new__(FlashInferIndicesUpdaterPrefill)
    updater.attn_backend = backend
    updater.num_qo_heads = updater.num_kv_heads = heads
    updater.head_dim = head_dim
    updater.q_data_type = updater.data_type = dtype
    updater.kv_indptr = [torch.zeros(batch_size + 1, dtype=torch.int32, device=device)]
    updater.qo_indptr = [torch.zeros(batch_size + 1, dtype=torch.int32, device=device)]
    updater.kv_last_page_len = torch.ones(batch_size, dtype=torch.int32, device=device)
    updater.prefill_wrappers_ragged = backend.prefill_wrappers_ragged
    backend.indices_updater_prefill = updater
    return backend, req_pool


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("initial_prefix", [0, 3])
def test_cpu_attention_matches_dense_across_padding_boundary(
    dtype: torch.dtype, initial_prefix: int
) -> None:
    class Cache:
        def __init__(self) -> None:
            self.keys = torch.zeros(32, 1, 8, dtype=dtype)
            self.values = torch.zeros_like(self.keys)
            self.layer_router = NS(routes_to=lambda _: False)

        def set_kv_buffer(self, layer, location, keys, values) -> None:
            self.keys[location.loc] = keys.view(-1, 1, 8)
            self.values[location.loc] = values.view(-1, 1, 8)

        def get_key_buffer(self, layer_id):
            return self.keys

        def get_value_buffer(self, layer_id):
            return self.values

    cache = Cache()
    request_slots = torch.arange(24).reshape(2, 12)
    runner = NS(
        device="cpu",
        token_to_kv_pool=cache,
        req_to_token_pool=NS(req_to_token=request_slots),
        runner_ids=NS(),
    )
    backend = LLaDA2CFGTorchNativeAttnBackend(runner)
    layer = RadixAttention(2, 8, 8**-0.5, 1, 0, attn_type=AttentionType.ENCODER_ONLY)
    generator = torch.Generator().manual_seed(42)
    keys = torch.randn(2, 12, 1, 8, generator=generator, dtype=dtype)
    values = torch.randn(2, 12, 1, 8, generator=generator, dtype=dtype)
    cache.keys[request_slots[:, :initial_prefix]] = keys[:, :initial_prefix]
    cache.values[request_slots[:, :initial_prefix]] = values[:, :initial_prefix]
    padding_lengths = (0, initial_prefix + 2)

    for prefix_length in (initial_prefix, initial_prefix + 4):
        batch = NS(
            dllm_left_pad_lens_cpu=padding_lengths,
            extend_prefix_lens_cpu=[prefix_length] * 2,
            extend_seq_lens_cpu=[4] * 2,
            forward_mode=ForwardMode.DLLM_EXTEND,
            req_pool_indices=torch.arange(2),
            out_cache_loc=request_slots[:, prefix_length : prefix_length + 4].flatten(),
            out_cache_loc_is_physical=False,
        )
        queries = torch.randn(2, 4, 2, 8, generator=generator, dtype=dtype)
        backend.init_forward_metadata(batch)
        actual = backend.forward_extend(
            queries.flatten(0, 1),
            keys[:, prefix_length : prefix_length + 4].reshape(-1, 1, 8),
            values[:, prefix_length : prefix_length + 4].reshape(-1, 1, 8),
            layer,
            batch,
        ).view_as(queries)
        for row, padding in enumerate(padding_lengths):
            mask = torch.arange(prefix_length + 4).expand(4, -1) >= padding
            mask = mask.clone()
            for query_index in range(max(padding - prefix_length, 0)):
                mask[query_index, prefix_length + query_index] = True
            scores = (
                torch.einsum(
                    "qhd,khd->hqk",
                    queries[row].float(),
                    keys[row, : prefix_length + 4].float().expand(-1, 2, -1),
                )
                * layer.scaling
            )
            expected = torch.einsum(
                "hqk,khd->qhd",
                scores.masked_fill(~mask, -torch.inf).softmax(-1),
                values[row, : prefix_length + 4].float().expand(-1, 2, -1),
            ).to(dtype)
            torch.testing.assert_close(actual[row], expected, atol=0.016, rtol=0.016)


def test_cpu_attention_preserves_causal_non_dllm_extend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = object.__new__(LLaDA2CFGTorchNativeAttnBackend)
    expected = torch.ones(1)
    parent_forward = create_autospec(
        LLaDA2CFGTorchNativeAttnBackend.__mro__[1].forward_extend,
        return_value=expected,
    )
    monkeypatch.setattr(
        LLaDA2CFGTorchNativeAttnBackend.__mro__[1], "forward_extend", parent_forward
    )
    batch = NS(forward_mode=ForwardMode.EXTEND)
    layer = NS()
    result = backend.forward_extend(expected, expected, expected, layer, batch, False)
    assert result is expected
    parent_forward.assert_called_once_with(
        backend, expected, expected, expected, layer, batch, save_kv_cache=False
    )


def make_triton_attention_backend(
    batch_size: int,
) -> tuple[cfg_attention_backend_triton.LLaDA2CFGTritonAttnBackend, ReqToTokenPool]:
    device = "cuda" if torch.cuda.is_available() else "xpu"
    dtype = torch.bfloat16
    heads, head_dim = 2, 64
    capacity = batch_size * 16
    pool = MHATokenToKVPool(capacity, 1, dtype, heads, head_dim, 1, device, False)
    req_pool = ReqToTokenPool(batch_size, 16, device, False)
    req_pool.req_to_token[:batch_size] = torch.arange(
        1, capacity + 1, device=device
    ).view(batch_size, 16)
    allocator = TokenToKVPoolAllocator(capacity, dtype, device, pool, False)
    model_config = NS(
        attention_arch=AttentionArch.MHA,
        head_dim=head_dim,
        v_head_dim=head_dim,
        swa_v_head_dim=head_dim,
        is_encoder_decoder=False,
        linear_attn_registry_result=None,
        hf_config=PretrainedConfig(),
        get_num_kv_heads=lambda tensor_parallel_size, dcp_size=1: heads,
        get_max_num_attention_heads=lambda: heads,
    )
    runner = NS(
        device=device,
        gpu_id=0,
        kv_cache_dtype=dtype,
        is_draft_worker=False,
        sliding_window_size=None,
        model_config=model_config,
        token_to_kv_pool=pool,
        token_to_kv_pool_allocator=allocator,
        req_to_token_pool=req_pool,
        spec_algorithm=SpeculativeAlgorithm.NONE,
        decode_num_tokens_per_req=lambda: 1,
        runner_ids=RunnerIds(
            req_to_token=req_pool.req_to_token,
            token_to_kv_pool_allocator=allocator,
            token_to_kv_pool=pool,
            page_size=1,
            device=device,
        ),
    )
    with (
        get_parallel().override(attn_tp_size=1, attn_dcp_rank=0),
        get_context().override_server_args(
            attention_backend=cfg_attention_backend_triton.TRITON_CFG_ATTENTION_BACKEND
        ),
    ):
        backend = cfg_attention_backend_triton.LLaDA2CFGTritonAttnBackend(runner)
    return backend, req_pool


class AttentionBackendFactory(Protocol):
    def __call__(self, batch_size: int) -> tuple[
        cfg_attention_backend.LLaDA2CFGFlashInferAttnBackend
        | cfg_attention_backend_triton.LLaDA2CFGTritonAttnBackend,
        ReqToTokenPool,
    ]: ...


@pytest.mark.accelerator
@pytest.mark.parametrize(
    "make_backend",
    [
        pytest.param(
            make_attention_backend,
            marks=pytest.mark.skipif(
                not FLASHINFER_INSTALLED or not torch.cuda.is_available(),
                reason="FlashInfer requires CUDA and the FlashInfer package",
            ),
            id="flashinfer",
        ),
        pytest.param(
            make_triton_attention_backend,
            marks=pytest.mark.skipif(
                not (torch.cuda.is_available() or torch.xpu.is_available()),
                reason="Triton requires CUDA or XPU",
            ),
            id="triton",
        ),
    ],
)
@pytest.mark.parametrize("initial_prefix", [0, 4])
def test_attention_matches_dense_across_padding_boundary(
    make_backend: AttentionBackendFactory, initial_prefix: int
) -> None:
    dtype = torch.bfloat16
    heads, head_dim, block_size = 2, 64, 4
    backend, req_pool = make_backend(2)
    device = req_pool.req_to_token.device
    pool = backend.token_to_kv_pool
    layer = RadixAttention(
        heads, head_dim, head_dim**-0.5, heads, 0, attn_type=AttentionType.ENCODER_ONLY
    )
    generator = torch.Generator(device=device).manual_seed(42)
    keys, values = torch.randn(
        2, 2, 16, heads, head_dim, dtype=dtype, device=device, generator=generator
    )
    cached_keys, cached_values = pool.get_kv_buffer(0)
    slots = req_pool.req_to_token[:2].long()
    cached_keys[slots[:, :initial_prefix]] = keys[:, :initial_prefix]
    cached_values[slots[:, :initial_prefix]] = values[:, :initial_prefix]
    left_padding = (0, initial_prefix + 2)

    for prefix in (initial_prefix, initial_prefix + block_size):
        batch = NS(
            batch_size=2,
            spec_info=None,
            mha_one_shot=False,
            dllm_left_pad_lens_cpu=left_padding,
            extend_prefix_lens_cpu=[prefix, prefix],
            extend_seq_lens_cpu=[block_size, block_size],
            forward_mode=ForwardMode.DLLM_EXTEND,
            seq_lens=torch.full(
                (2,), prefix + block_size, dtype=torch.int32, device=device
            ),
            extend_prefix_lens=torch.full(
                (2,), prefix, dtype=torch.int32, device=device
            ),
            extend_seq_lens=torch.full(
                (2,), block_size, dtype=torch.int32, device=device
            ),
            req_pool_indices=torch.arange(2, dtype=torch.int32, device=device),
            out_cache_loc=slots[:, prefix : prefix + block_size].flatten(),
        )
        runner_ids = backend.runner_ids
        runner_ids.own_plan(batch).bind(batch, runner_ids)
        queries = torch.randn(
            2,
            block_size,
            heads,
            head_dim,
            dtype=dtype,
            device=device,
            generator=generator,
        )
        current_keys = keys[:, prefix : prefix + block_size].contiguous()
        current_values = values[:, prefix : prefix + block_size].contiguous()
        backend.init_forward_metadata(batch)
        actual = backend.forward_extend(
            queries.flatten(0, 1),
            current_keys.flatten(0, 1),
            current_values.flatten(0, 1),
            layer,
            batch,
        ).view_as(queries)
        for row, pad in enumerate(left_padding):
            mask = torch.arange(prefix + block_size, device=device)[None, :] >= pad
            mask = mask.expand(block_size, -1).clone()
            for query in range(max(pad - prefix, 0)):
                mask[query, prefix + query] = True
            scores = (
                torch.einsum(
                    "qhd,khd->hqk",
                    queries[row].float(),
                    keys[row, : prefix + block_size].float(),
                )
                * layer.scaling
            )
            probabilities = scores.masked_fill(~mask, -torch.inf).softmax(-1)
            expected = torch.einsum(
                "hqk,khd->qhd",
                probabilities,
                values[row, : prefix + block_size].float(),
            ).to(dtype)
            torch.testing.assert_close(actual[row], expected, atol=0.016, rtol=0.016)


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="FlashInfer requires CUDA")
@pytest.mark.skipif(not FLASHINFER_INSTALLED, reason="FlashInfer is not installed")
def test_cfg_graph_replay_matches_eager_across_requests() -> None:
    """Replay must refresh cached padding and KV indices for three CFG rows padded to four."""
    device, dtype = "cuda", torch.bfloat16
    heads, head_dim, block_size = 2, 64, 4
    backend, request_pool = make_attention_backend(4)
    eager_backend, eager_pool = make_attention_backend(3)
    updater = backend.indices_updater_prefill
    graph_wrapper = BatchPrefillWithPagedKVCacheWrapper(
        torch.empty(32 * 1024 * 1024, dtype=torch.uint8, device=device),
        "NHD",
        backend="fa2",
        use_cuda_graph=True,
        qo_indptr_buf=updater.qo_indptr[0],
        paged_kv_indptr_buf=updater.kv_indptr[0],
        paged_kv_indices_buf=torch.zeros(512, dtype=torch.int32, device=device),
        paged_kv_last_page_len_buf=updater.kv_last_page_len,
    )
    backend.prefill_cuda_graph_metadata = {4: [graph_wrapper]}
    backend.forward_metadata = PrefillMetadata([graph_wrapper], True, False)
    backend.dllm_config = make_config()
    backend.use_paged = False
    graph_batch = DllmForwardBatch(
        forward_mode=ForwardMode.DLLM_EXTEND,
        batch_size=4,
        input_ids=torch.zeros(16, dtype=torch.int64, device=device),
        req_pool_indices=torch.arange(4, dtype=torch.int32, device=device),
        seq_lens=torch.full((4,), block_size, dtype=torch.int32, device=device),
        out_cache_loc=torch.zeros(16, dtype=torch.int64, device=device),
        seq_lens_sum=16,
    )
    generator = torch.Generator(device=device).manual_seed(42)
    queries = torch.empty(16, heads, head_dim, device=device, dtype=dtype)
    current_keys, current_values = torch.empty_like(queries), torch.empty_like(queries)
    layer = RadixAttention(
        heads, head_dim, head_dim**-0.5, heads, 0, attn_type=AttentionType.ENCODER_ONLY
    )
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for iteration, (prefix, padding) in enumerate(
            [(4, [0, 4, 2]), (8, [0, 2, 6]), (4, [0, 1, 4])]
        ):
            keys, values = torch.randn(
                2,
                4,
                16,
                heads,
                head_dim,
                device=device,
                dtype=dtype,
                generator=generator,
            )
            for attention_backend, pool, rows in (
                (backend, request_pool, 4),
                (eager_backend, eager_pool, 3),
            ):
                cached_keys, cached_values = (
                    attention_backend.token_to_kv_pool.get_kv_buffer(0)
                )
                slots = pool.req_to_token[:rows].long()
                cached_keys[slots], cached_values[slots] = keys[:rows], values[:rows]
            queries.normal_(generator=generator)
            current_keys.copy_(
                keys[:, prefix : prefix + block_size].reshape_as(queries)
            )
            current_values.copy_(
                values[:, prefix : prefix + block_size].reshape_as(queries)
            )
            eager_batch = DllmForwardBatch(
                forward_mode=ForwardMode.DLLM_EXTEND,
                batch_size=3,
                input_ids=graph_batch.input_ids[:12],
                req_pool_indices=graph_batch.req_pool_indices[:3],
                seq_lens=torch.full(
                    (3,), prefix + block_size, dtype=torch.int32, device=device
                ),
                out_cache_loc=eager_pool.req_to_token[:3, prefix : prefix + block_size]
                .flatten()
                .long(),
                seq_lens_sum=3 * (prefix + block_size),
                extend_prefix_lens=torch.full(
                    (3,), prefix, dtype=torch.int32, device=device
                ),
                extend_prefix_lens_cpu=[prefix] * 3,
                extend_seq_lens_cpu=[block_size] * 3,
                dllm_left_pad_lens_cpu=padding,
            )
            runner_ids = eager_backend.runner_ids
            runner_ids.own_plan(eager_batch).bind(eager_batch, runner_ids)
            eager_backend.init_forward_metadata(eager_batch)
            expected = eager_backend.forward_extend(
                queries[:12], current_keys[:12], current_values[:12], layer, eager_batch
            ).clone()
            graph_batch.seq_lens[:3].fill_(prefix + block_size)
            graph_batch.out_cache_loc.copy_(
                request_pool.req_to_token[:4, prefix : prefix + block_size].flatten()
            )
            runner_ids = backend.runner_ids
            runner_ids.own_plan(graph_batch).bind(graph_batch, runner_ids)
            backend.cfg_replay_batch = eager_batch
            backend.init_forward_metadata_out_graph(graph_batch)
            backend.cfg_replay_batch = None
            if iteration == 0:
                backend.forward_extend(
                    queries, current_keys, current_values, layer, graph_batch
                )
                with torch.cuda.graph(graph, stream=stream):
                    actual = backend.forward_extend(
                        queries, current_keys, current_values, layer, graph_batch
                    )
            else:
                pass
            graph.replay()
            torch.testing.assert_close(actual[:12], expected, atol=0.016, rtol=0.016)
    torch.cuda.current_stream().wait_stream(stream)


@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.skipif(not FLASHINFER_INSTALLED, reason="FlashInfer is not installed")
def test_attention_writes_kv_for_masked_extend(
    monkeypatch: pytest.MonkeyPatch, cached: bool
) -> None:
    backend = object.__new__(cfg_attention_backend.LLaDA2CFGFlashInferAttnBackend)
    backend.cfg_local_left_pad_active = True
    backend.cfg_has_cached_prefix = cached
    backend.forward_metadata = NS(swa_out_cache_loc=None)
    current = torch.ones(4, 1, 2)
    prefix = torch.full_like(current, 2)
    backend.cfg_prefill_wrapper_ragged = NS(
        forward=lambda *_args, **_kwargs: current,
        forward_return_lse=lambda *_args, **_kwargs: (current, torch.zeros(4, 1)),
    )
    backend.prefill_wrappers_paged = [
        NS(
            forward_return_lse=lambda *_args, **_kwargs: (
                prefix,
                torch.zeros(4, 1),
            )
        )
    ]
    monkeypatch.setattr(
        cfg_attention_backend,
        "merge_state",
        lambda output, output_lse, cached_output, _cached_lse: (
            (output + cached_output) / 2,
            output_lse,
        ),
    )
    writes = []
    backend.token_to_kv_pool = NS(
        start_layer=0,
        layer_transfer_counter=None,
        get_kv_buffer=lambda _layer_id: object(),
        set_kv_buffer=lambda *args: writes.append(args),
    )
    backend.token_to_kv_pool.layer_router = PlainPoolRouter(
        backend.token_to_kv_pool, IdSpaceKind.FULL
    )
    backend._kv_write_scales = lambda _layer: (
        None,
        None,
    )  # noqa: leading-underscore  # SGLang API
    layer = NS(
        tp_q_head_num=1,
        tp_k_head_num=1,
        tp_v_head_num=1,
        head_dim=2,
        scaling=1.0,
        logit_cap=0.0,
        layer_id=0,
        k_scale_float=None,
        v_scale_float=None,
        is_cross_attention=False,
    )
    batch = NS(out_cache_loc=torch.arange(4), out_cache_loc_is_physical=False)

    result = backend.forward_extend(current, current, current, layer, batch)

    expected = current if not cached else (current + prefix) / 2
    torch.testing.assert_close(result, expected.view(4, 2))
    assert len(writes) == 1
    assert torch.equal(writes[0][1].loc, batch.out_cache_loc)
