# SPDX-License-Identifier: Apache-2.0
"""Contracts for the vendor Hopper FA3 and layer-boundary torch.compile patches."""

from __future__ import annotations

import pytest
import torch
from sglang.srt.layers import aux_hidden_states as sglang_aux_hidden_states
from sglang.srt.layers import logits_processor as sglang_logits_processor
from sglang.srt.layers.layer_boundary import exit as layer_boundary_exit
from sglang.srt.layers.layer_boundary.residual import stream as layer_boundary_stream
from sglang.srt.models import qwen3 as sglang_qwen3

from sglang_omni.platforms import current_platform
from sglang_omni.vendor.sglang import compile_compat


class RecordingFallbackFlashAttn:
    """Records direct calls that bypass the no-alias Dynamo custom op."""

    def __init__(self) -> None:
        self.call_count = 0
        self.last_return_lse = False
        self.last_had_out = False

    def __call__(
        self,
        q: torch.Tensor | None,
        k_cache: torch.Tensor | None,
        v_cache: torch.Tensor | None,
        k: torch.Tensor | None = None,
        v: torch.Tensor | None = None,
        qv: torch.Tensor | None = None,
        rotary_cos: torch.Tensor | None = None,
        rotary_sin: torch.Tensor | None = None,
        cache_seqlens: int | torch.Tensor | None = None,
        cache_batch_idx: torch.Tensor | None = None,
        cache_leftpad: torch.Tensor | None = None,
        page_table: torch.Tensor | None = None,
        cu_seqlens_q: torch.Tensor | None = None,
        cu_seqlens_k_new: torch.Tensor | None = None,
        max_seqlen_q: int | None = None,
        rotary_seqlens: torch.Tensor | None = None,
        q_descale: torch.Tensor | None = None,
        k_descale: torch.Tensor | None = None,
        v_descale: torch.Tensor | None = None,
        softmax_scale: float | None = None,
        causal: bool = False,
        window_size: tuple[int, int] = (-1, -1),
        attention_chunk: int | None = None,
        softcap: float = 0.0,
        rotary_interleaved: bool = True,
        scheduler_metadata: torch.Tensor | None = None,
        num_splits: int = 0,
        pack_gqa: bool | None = None,
        only_qv: bool = False,
        sm_margin: int = 0,
        return_softmax_lse: bool = False,
        sinks: torch.Tensor | None = None,
        score_mod: compile_compat.ScoreModifier | None = None,
        aux_tensors: list[torch.Tensor] | None = None,
        ver: int = 3,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        self.call_count += 1
        self.last_return_lse = return_softmax_lse
        self.last_had_out = out is not None
        assert q is not None and v_cache is not None
        result = q.new_zeros((*q.shape[:-1], v_cache.shape[-1]))
        if return_softmax_lse:
            lse = q.new_zeros((q.shape[0], q.shape[2], q.shape[1]), dtype=torch.float32)
            return (result, lse)
        else:
            return result


class RecordingNoAliasOp:
    """Records calls routed through the no-alias Dynamo custom op."""

    def __init__(self) -> None:
        self.call_count = 0
        self.last_softmax_scale: float | None = None

    def __call__(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        qv: torch.Tensor | None,
        cu_seqlens_q: torch.Tensor | None,
        cu_seqlens_k_new: torch.Tensor | None,
        cache_seqlens: torch.Tensor | None,
        max_seqlen_q: int | None,
        page_table: torch.Tensor | None,
        cache_batch_idx: torch.Tensor | None,
        cache_leftpad: torch.Tensor | None,
        rotary_cos: torch.Tensor | None,
        rotary_sin: torch.Tensor | None,
        rotary_seqlens: torch.Tensor | None,
        q_descale: torch.Tensor | None,
        k_descale: torch.Tensor | None,
        v_descale: torch.Tensor | None,
        softmax_scale: float | None,
        causal: bool,
        window_size_left: int,
        window_size_right: int,
        attention_chunk: int,
        softcap: float,
        rotary_interleaved: bool,
        scheduler_metadata: torch.Tensor | None,
        num_splits: int,
        pack_gqa: bool | None,
        sm_margin: int,
        sinks: torch.Tensor | None,
        only_qv: bool,
    ) -> torch.Tensor:
        self.call_count += 1
        self.last_softmax_scale = softmax_scale
        return q.new_ones((*q.shape[:-1], v_cache.shape[-1]))


def make_contiguous_identity(tensor: torch.Tensor | None) -> torch.Tensor | None:
    if tensor is not None and tensor.stride(-1) != 1:
        return tensor.contiguous()
    else:
        return tensor


def complete_exit_identity(
    hidden_states: torch.Tensor, residual: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    return hidden_states + residual, residual


def test_patched_layer_boundary_carriers_compile_with_fullgraph(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Slotted layer-boundary carriers avoid the msgspec.Struct Dynamo graph break."""
    monkeypatch.setattr(
        layer_boundary_stream, "Contribution", layer_boundary_stream.Contribution
    )
    monkeypatch.setattr(
        layer_boundary_stream, "OwedOutput", layer_boundary_stream.OwedOutput
    )
    monkeypatch.setattr(
        layer_boundary_exit, "ExitDecision", layer_boundary_exit.ExitDecision
    )
    monkeypatch.setattr(compile_compat.patch_state, "layer_boundary_patched", False)
    compile_compat.patch_layer_boundary_carriers()

    def trace_carriers(
        hidden_states: torch.Tensor, residual: torch.Tensor
    ) -> torch.Tensor:
        contribution = layer_boundary_stream.Contribution(hidden_states, None)
        owed_output = layer_boundary_stream.OwedOutput(contribution)
        decision = layer_boundary_exit.ExitDecision(
            False, False, complete_exit_identity
        )
        boundary_value = owed_output.contribution.for_boundary()
        assert isinstance(boundary_value, torch.Tensor)
        output, _ = decision.complete(boundary_value, residual)
        owed_output.contribution.release()
        return output

    torch.manual_seed(0)
    hidden_states = torch.randn(2, 8)
    residual = torch.randn(2, 8)
    compiled = torch.compile(trace_carriers, fullgraph=True, backend="eager")

    result = compiled(hidden_states, residual)

    assert torch.equal(
        result, hidden_states + residual
    ), "compiled layer-boundary output must match eager residual add"


@pytest.mark.parametrize(
    ("is_compiling", "pass_out", "pass_kv", "return_lse", "expect_fast_path"),
    [
        (True, False, False, False, True),
        (False, False, False, False, False),
        (True, True, False, False, False),
        (True, False, True, False, False),
        (True, False, False, True, False),
    ],
)
def test_fa3_wrapper_routes_only_pure_dynamo_decode_to_noalias_op(
    monkeypatch: pytest.MonkeyPatch,
    is_compiling: bool,
    pass_out: bool,
    pass_kv: bool,
    return_lse: bool,
    expect_fast_path: bool,
) -> None:
    """Only non-mutating, non-LSE Dynamo calls route to the no-alias custom op."""
    fallback = RecordingFallbackFlashAttn()
    noalias_op = RecordingNoAliasOp()
    wrapper = compile_compat.build_traceable_fa3_kvcache_wrapper(
        fallback, make_contiguous_identity, noalias_op
    )
    monkeypatch.setattr(torch.compiler, "is_dynamo_compiling", lambda: is_compiling)
    torch.manual_seed(0)
    query = torch.randn(2, 1, 4, 16)
    key_cache = torch.randn(2, 8, 2, 16)
    value_cache = torch.randn(2, 8, 2, 16)
    extra_key = torch.randn(2, 1, 2, 16) if pass_kv else None
    extra_value = torch.randn(2, 1, 2, 16) if pass_kv else None
    preallocated_out = torch.empty_like(query) if pass_out else None

    result = wrapper(
        query,
        key_cache,
        value_cache,
        k=extra_key,
        v=extra_value,
        return_softmax_lse=return_lse,
        out=preallocated_out,
    )

    if expect_fast_path:
        assert noalias_op.call_count == 1
        assert fallback.call_count == 0
        assert isinstance(result, torch.Tensor)
        assert noalias_op.last_softmax_scale == pytest.approx(16 ** (-0.5))
    else:
        assert noalias_op.call_count == 0
        assert fallback.call_count == 1
        assert fallback.last_return_lse is return_lse
        assert fallback.last_had_out is pass_out


def test_patched_auxiliary_hidden_states_packer_compiles_with_fullgraph(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Patched pack_aux_hidden_states traces AuxHiddenStateList without graph breaks."""
    monkeypatch.setattr(
        sglang_aux_hidden_states,
        "pack_aux_hidden_states",
        sglang_aux_hidden_states.pack_aux_hidden_states,
    )
    monkeypatch.setattr(
        sglang_logits_processor,
        "pack_aux_hidden_states",
        sglang_logits_processor.pack_aux_hidden_states,
    )
    monkeypatch.setattr(compile_compat.patch_state, "auxiliary_packer_patched", False)
    compile_compat.patch_auxiliary_hidden_states_packer()

    def trace_auxiliary_pack(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
        captured = sglang_aux_hidden_states.AuxHiddenStateList()
        captured.capture(first)
        captured.capture(second)
        return sglang_logits_processor.pack_aux_hidden_states(captured)

    torch.manual_seed(0)
    first_hidden = torch.randn(4, 8)
    second_hidden = torch.randn(4, 8)
    compiled = torch.compile(trace_auxiliary_pack, fullgraph=True, backend="eager")

    result = compiled(first_hidden, second_hidden)

    expected = torch.cat([first_hidden, second_hidden], dim=-1)
    assert torch.equal(
        result, expected
    ), "packed aux hidden states must match eager cat"


def test_qwen3_nested_compile_region_patch_is_idempotent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Calling patch_qwen3_nested_compile_region twice wraps Qwen3DecoderLayer.forward once."""
    original_qwen3_forward = sglang_qwen3.Qwen3DecoderLayer.forward
    monkeypatch.setattr(
        sglang_qwen3.Qwen3DecoderLayer, "forward", original_qwen3_forward
    )
    monkeypatch.setattr(
        compile_compat.patch_state, "qwen3_nested_region_patched", False
    )

    first_applied = compile_compat.patch_qwen3_nested_compile_region()
    qwen3_wrapped_once = sglang_qwen3.Qwen3DecoderLayer.forward
    second_applied = compile_compat.patch_qwen3_nested_compile_region()

    assert first_applied is True
    assert second_applied is True
    assert qwen3_wrapped_once is not original_qwen3_forward
    assert sglang_qwen3.Qwen3DecoderLayer.forward is qwen3_wrapped_once


@pytest.mark.accelerator
def test_fa3_kvcache_compiles_with_fullgraph_and_matches_eager_on_hopper(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Patched sgl_fa3.flash_attn_with_kvcache compiles fullgraph and matches eager FA3."""
    if (
        not current_platform.is_cuda()
        or compile_compat.sgl_fa3 is None
        or compile_compat.sgl_fa3_flash_attn is None
    ):
        pytest.skip("CUDA and sgl_fa3 are required")
    else:
        pass
    major_capability, _ = torch.cuda.get_device_capability(0)
    if major_capability not in (8, 9):
        pytest.skip("sgl_fa3 requires SM8x or SM90")
    else:
        pass

    monkeypatch.setattr(
        compile_compat.sgl_fa3,
        "flash_attn_with_kvcache",
        compile_compat.sgl_fa3.flash_attn_with_kvcache,
    )
    monkeypatch.setattr(
        compile_compat.sgl_fa3_flash_attn,
        "flash_attn_with_kvcache",
        compile_compat.sgl_fa3_flash_attn.flash_attn_with_kvcache,
    )
    monkeypatch.setattr(
        layer_boundary_stream, "Contribution", layer_boundary_stream.Contribution
    )
    monkeypatch.setattr(
        layer_boundary_stream, "OwedOutput", layer_boundary_stream.OwedOutput
    )
    monkeypatch.setattr(
        layer_boundary_exit, "ExitDecision", layer_boundary_exit.ExitDecision
    )
    monkeypatch.setattr(
        sglang_aux_hidden_states,
        "pack_aux_hidden_states",
        sglang_aux_hidden_states.pack_aux_hidden_states,
    )
    monkeypatch.setattr(
        sglang_logits_processor,
        "pack_aux_hidden_states",
        sglang_logits_processor.pack_aux_hidden_states,
    )
    monkeypatch.setattr(
        sglang_qwen3.Qwen3DecoderLayer,
        "forward",
        sglang_qwen3.Qwen3DecoderLayer.forward,
    )
    monkeypatch.setattr(compile_compat.patch_state, "fa3_original_kvcache", None)
    monkeypatch.setattr(compile_compat.patch_state, "fa3_wrapped_kvcache", None)
    monkeypatch.setattr(compile_compat.patch_state, "layer_boundary_patched", False)
    monkeypatch.setattr(compile_compat.patch_state, "auxiliary_packer_patched", False)
    monkeypatch.setattr(
        compile_compat.patch_state, "qwen3_nested_region_patched", False
    )

    compile_compat.make_sglang_decode_traceable()
    assert compile_compat.patch_state.fa3_original_kvcache is not None
    assert (
        compile_compat.sgl_fa3_flash_attn.flash_attn_with_kvcache
        is compile_compat.patch_state.fa3_wrapped_kvcache
    ), "no-alias FA3 wrapper must be installed before compiling"
    torch.manual_seed(0)
    batch_size = 2
    query_heads = 4
    kv_heads = 2
    head_dimension = 128
    page_size = 1
    num_pages = 64
    query = torch.randn(
        batch_size, 1, query_heads, head_dimension, device="cuda", dtype=torch.bfloat16
    )
    key_cache = torch.randn(
        num_pages,
        page_size,
        kv_heads,
        head_dimension,
        device="cuda",
        dtype=torch.bfloat16,
    )
    value_cache = torch.randn(
        num_pages,
        page_size,
        kv_heads,
        head_dimension,
        device="cuda",
        dtype=torch.bfloat16,
    )
    cache_seqlens = torch.tensor([12, 20], device="cuda", dtype=torch.int32)
    page_table = torch.arange(40, device="cuda", dtype=torch.int32).reshape(2, 20)

    def decode_step(
        q_tensor: torch.Tensor,
        k_pool: torch.Tensor,
        v_pool: torch.Tensor,
        seqlens: torch.Tensor,
        pages: torch.Tensor,
    ) -> torch.Tensor:
        assert compile_compat.sgl_fa3_flash_attn is not None
        return compile_compat.sgl_fa3_flash_attn.flash_attn_with_kvcache(
            q_tensor,
            k_pool,
            v_pool,
            cache_seqlens=seqlens,
            page_table=pages,
            causal=True,
        )

    compiled_decode = torch.compile(decode_step, fullgraph=True, backend="inductor")
    compiled_output = compiled_decode(
        query, key_cache, value_cache, cache_seqlens, page_table
    )
    eager_output = compile_compat.patch_state.fa3_original_kvcache(
        query,
        key_cache,
        value_cache,
        cache_seqlens=cache_seqlens,
        page_table=page_table,
        causal=True,
    )

    assert isinstance(eager_output, torch.Tensor)
    assert torch.equal(
        compiled_output, eager_output
    ), "compiled FA3 decode output must be bit-exact with eager FA3"
