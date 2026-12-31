# SPDX-License-Identifier: Apache-2.0
"""Vendor compatibility wrapper for Hopper SM90 torch.compile decode graphs.

Patches applied by make_sglang_decode_traceable:
  - Wraps sgl_fa3.flash_attn.flash_attn_with_kvcache with a no-alias custom op
    during TorchDynamo tracing when out, k, and v are None and LSE is not
    requested, avoiding graph breaks from sgl_fa3::fwd's aliased output schema.
  - Replaces msgspec.Struct runtime carriers in sglang's layer_boundary module
    (Contribution, OwedOutput, ExitDecision) with slotted dataclasses so
    TorchDynamo traces residual-stream boundaries without graph breaks.
  - Materializes AuxHiddenStateList into a plain list before torch.cat in
    pack_aux_hidden_states so Eagle3 and DFlash auxiliary captures trace
    without graph breaks.
  - Marks Qwen3DecoderLayer.forward as a nested compile region so repeated
    decoder layers share one compiled subgraph instead of unrolling every
    layer.
"""

from __future__ import annotations

import logging
import sys
import threading
from dataclasses import dataclass
from typing import Protocol

import msgspec
import torch
from sglang.srt.layers import aux_hidden_states as sglang_aux_hidden_states
from sglang.srt.layers import logits_processor as sglang_logits_processor
from sglang.srt.layers.layer_boundary import exit as layer_boundary_exit
from sglang.srt.layers.layer_boundary.output import DeferredFinalize, UnreducedOutput
from sglang.srt.layers.layer_boundary.residual import ResidualUpdate
from sglang.srt.layers.layer_boundary.residual import stream as layer_boundary_stream
from sglang.srt.models import qwen3 as sglang_qwen3

try:
    import sgl_fa3
    import sgl_fa3.flash_attn as sgl_fa3_flash_attn
except (ImportError, OSError) as import_failure:
    if isinstance(import_failure, ModuleNotFoundError) and import_failure.name not in (
        "sgl_fa3",
        "sgl_fa3.flash_attn",
    ):
        raise
    else:
        sgl_fa3 = None
        sgl_fa3_flash_attn = None

logger = logging.getLogger(__name__)

PATCH_LOCK = threading.Lock()
FA3_NOALIAS_OP_NAME = "sglang_omni::fa3_fwd_noalias"
FA3_NOALIAS_SCHEMA = (
    "(Tensor q, Tensor k_cache, Tensor v_cache, Tensor? qv, "
    "Tensor? cu_seqlens_q, Tensor? cu_seqlens_k_new, Tensor? cache_seqlens, "
    "int? max_seqlen_q, Tensor? page_table, Tensor? cache_batch_idx, "
    "Tensor? cache_leftpad, Tensor? rotary_cos, Tensor? rotary_sin, "
    "Tensor? rotary_seqlens, Tensor? q_descale, Tensor? k_descale, "
    "Tensor? v_descale, float? softmax_scale, bool causal, "
    "int window_size_left, int window_size_right, int attention_chunk, "
    "float softcap, bool rotary_interleaved, Tensor? scheduler_metadata, "
    "int num_splits, bool? pack_gqa, int sm_margin, Tensor? sinks, "
    "bool only_qv) -> Tensor"
)
KNOWN_FA3_FORWARD_ARGUMENTS = (
    "q",
    "k",
    "v",
    "k_new",
    "v_new",
    "q_v",
    "out",
    "cu_seqlens_q",
    "cu_seqlens_k",
    "cu_seqlens_k_new",
    "seqused_q",
    "seqused_k",
    "max_seqlen_q",
    "max_seqlen_k",
    "page_table",
    "kv_batch_idx",
    "leftpad_k",
    "rotary_cos",
    "rotary_sin",
    "seqlens_rotary",
    "q_descale",
    "k_descale",
    "v_descale",
    "softmax_scale",
    "is_causal",
    "window_size_left",
    "window_size_right",
    "attention_chunk",
    "softcap",
    "is_rotary_interleaved",
    "scheduler_metadata",
    "num_splits",
    "pack_gqa",
    "sm_margin",
    "sinks",
    "sparse_mask_fine",
    "only_qv",
)
KNOWN_CONTRIBUTION_FIELDS = ("value", "update", "owed")
KNOWN_OWED_OUTPUT_FIELDS = ("contribution",)
KNOWN_EXIT_DECISION_FIELDS = (
    "defer_moe_finalize",
    "sum_in_reduce_scatter",
    "complete",
)
AUX_PACKER_CONSUMER_MODULES = (
    "sglang.srt.layers.logits_processor",
    "sglang.srt.models.muse_spark",
    "sglang.srt.speculative.dspark_components.dspark_deferred_draft_kv",
)


class ExitCompletion(Protocol):
    """Completion callback carried by a layer-boundary ExitDecision."""

    def __call__(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor,
    ) -> tuple[torch.Tensor | UnreducedOutput | DeferredFinalize, torch.Tensor]: ...


class ScoreModifier(Protocol):
    """Optional FlexAttention-style score modification callback."""

    def __call__(
        self,
        score: torch.Tensor,
        batch_index: torch.Tensor,
        head_index: torch.Tensor,
        query_index: torch.Tensor,
        key_value_index: torch.Tensor,
    ) -> torch.Tensor: ...


class FlashAttnWithKVCacheCallable(Protocol):
    """External contract of sgl_fa3.flash_attn.flash_attn_with_kvcache."""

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
        score_mod: ScoreModifier | None = None,
        aux_tensors: list[torch.Tensor] | None = None,
        ver: int = 3,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, ...]: ...


class ContiguousHelper(Protocol):
    """Contiguous-last-dimension helper from sgl_fa3.flash_attn."""

    def __call__(self, tensor: torch.Tensor | None) -> torch.Tensor | None: ...


class CustomOpHandle(Protocol):
    """Registered PyTorch custom op handle for no-alias FA3 forward."""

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
    ) -> torch.Tensor: ...


@dataclass(slots=True)
class TraceableContribution:
    """Dynamo-traceable replacement for layer_boundary Contribution."""

    value: torch.Tensor | None
    update: ResidualUpdate | None
    owed: (
        UnreducedOutput | layer_boundary_stream.DeclaredSum | DeferredFinalize | None
    ) = None

    def for_boundary(self) -> torch.Tensor | UnreducedOutput | DeferredFinalize | None:
        if isinstance(self.owed, (UnreducedOutput, DeferredFinalize)):
            return self.owed
        else:
            return self.value

    def complete(self) -> torch.Tensor | None:
        if isinstance(self.owed, layer_boundary_stream.DeclaredSum):
            completed_value = self.owed.complete(self.value)
        elif self.owed is not None:
            completed_value = self.owed.complete()
        else:
            return self.value
        self.value = completed_value
        self.owed = None
        return completed_value

    def release(self) -> None:
        self.value = None
        self.owed = None
        self.update = None


@dataclass(slots=True, frozen=True)
class TraceableOwedOutput:
    """Dynamo-traceable replacement for layer_boundary OwedOutput."""

    contribution: TraceableContribution


@dataclass(slots=True, frozen=True)
class TraceableExitDecision:
    """Dynamo-traceable replacement for layer_boundary ExitDecision."""

    defer_moe_finalize: bool
    sum_in_reduce_scatter: bool
    complete: ExitCompletion


@dataclass(slots=True)
class PatchRegistryState:
    """Tracks installed patches so installation is idempotent across runners."""

    fa3_custom_op: CustomOpHandle | None = None
    fa3_original_kvcache: FlashAttnWithKVCacheCallable | None = None
    fa3_wrapped_kvcache: FlashAttnWithKVCacheCallable | None = None
    layer_boundary_patched: bool = False
    auxiliary_packer_patched: bool = False
    qwen3_nested_region_patched: bool = False


patch_state = PatchRegistryState()


def register_fa3_noalias_custom_op() -> CustomOpHandle:
    """Register the no-alias FA3 decode custom op once per process."""
    if patch_state.fa3_custom_op is not None:
        return patch_state.fa3_custom_op
    else:
        pass

    # note (0xtoward): sgl_fa3::fwd annotates out as Tensor(a!)? -> Tensor(a!), which AOTAutograd rejects during functionalization.
    @torch.library.custom_op(
        FA3_NOALIAS_OP_NAME,
        mutates_args=(),
        schema=FA3_NOALIAS_SCHEMA,
    )
    def fa3_forward_noalias(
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
        output_tensor, *_ = torch.ops.sgl_fa3.fwd.default(
            q,
            k_cache,
            v_cache,
            None,
            None,
            qv,
            None,
            cu_seqlens_q,
            None,
            cu_seqlens_k_new,
            None,
            cache_seqlens,
            max_seqlen_q,
            None,
            page_table,
            cache_batch_idx,
            cache_leftpad,
            rotary_cos,
            rotary_sin,
            rotary_seqlens,
            q_descale,
            k_descale,
            v_descale,
            softmax_scale,
            causal,
            window_size_left,
            window_size_right,
            attention_chunk,
            softcap,
            rotary_interleaved,
            scheduler_metadata,
            num_splits,
            pack_gqa,
            sm_margin,
            sinks,
            None,
            only_qv,
        )
        return output_tensor

    @fa3_forward_noalias.register_fake
    def fa3_forward_noalias_fake(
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
        value_head_dimension = v_cache.shape[-1]
        output_dtype = torch.bfloat16 if q.dtype == torch.float8_e4m3fn else q.dtype
        return q.new_empty((*q.shape[:-1], value_head_dimension), dtype=output_dtype)

    patch_state.fa3_custom_op = fa3_forward_noalias
    return fa3_forward_noalias


def build_traceable_fa3_kvcache_wrapper(
    original_flash_attn: FlashAttnWithKVCacheCallable,
    make_contiguous: ContiguousHelper,
    noalias_op: CustomOpHandle,
) -> FlashAttnWithKVCacheCallable:
    """Wrap flash_attn_with_kvcache to use the no-alias custom op under Dynamo."""

    def traceable_flash_attn_with_kvcache(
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
        score_mod: ScoreModifier | None = None,
        aux_tensors: list[torch.Tensor] | None = None,
        ver: int = 3,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        # note (0xtoward): fall back when mutating out/kv caches, returning LSE, or running eager.
        if (
            out is not None
            or k is not None
            or v is not None
            or q is None
            or k_cache is None
            or v_cache is None
            or return_softmax_lse
            or score_mod is not None
            or isinstance(cache_seqlens, int)
            or not torch.compiler.is_dynamo_compiling()
        ):
            return original_flash_attn(
                q,
                k_cache,
                v_cache,
                k=k,
                v=v,
                qv=qv,
                rotary_cos=rotary_cos,
                rotary_sin=rotary_sin,
                cache_seqlens=cache_seqlens,
                cache_batch_idx=cache_batch_idx,
                cache_leftpad=cache_leftpad,
                page_table=page_table,
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_k_new=cu_seqlens_k_new,
                max_seqlen_q=max_seqlen_q,
                rotary_seqlens=rotary_seqlens,
                q_descale=q_descale,
                k_descale=k_descale,
                v_descale=v_descale,
                softmax_scale=softmax_scale,
                causal=causal,
                window_size=window_size,
                attention_chunk=attention_chunk,
                softcap=softcap,
                rotary_interleaved=rotary_interleaved,
                scheduler_metadata=scheduler_metadata,
                num_splits=num_splits,
                pack_gqa=pack_gqa,
                only_qv=only_qv,
                sm_margin=sm_margin,
                return_softmax_lse=return_softmax_lse,
                sinks=sinks,
                score_mod=score_mod,
                aux_tensors=aux_tensors,
                ver=ver,
                out=out,
            )
        else:
            pass

        resolved_softmax_scale = softmax_scale
        if resolved_softmax_scale is None:
            if only_qv:
                if qv is None:
                    raise ValueError("only_qv=True requires qv to be provided")
                else:
                    resolved_softmax_scale = (qv.shape[-1]) ** (-0.5)
            else:
                query_dimension = q.shape[-1] + (qv.shape[-1] if qv is not None else 0)
                resolved_softmax_scale = query_dimension ** (-0.5)
        else:
            pass

        contiguous_q = make_contiguous(q)
        contiguous_k_cache = make_contiguous(k_cache)
        assert contiguous_q is not None and contiguous_k_cache is not None
        if v_cache.stride(-1) != 1 and v_cache.stride(-3) != 1:
            contiguous_v_cache = v_cache.contiguous()
        else:
            contiguous_v_cache = v_cache
        resolved_attention_chunk = (
            0 if attention_chunk is None else int(attention_chunk)
        )
        return noalias_op(
            contiguous_q,
            contiguous_k_cache,
            contiguous_v_cache,
            qv,
            make_contiguous(cu_seqlens_q),
            make_contiguous(cu_seqlens_k_new),
            cache_seqlens,
            max_seqlen_q,
            make_contiguous(page_table),
            make_contiguous(cache_batch_idx),
            make_contiguous(cache_leftpad),
            make_contiguous(rotary_cos),
            make_contiguous(rotary_sin),
            make_contiguous(rotary_seqlens),
            q_descale,
            k_descale,
            v_descale,
            resolved_softmax_scale,
            causal,
            int(window_size[0]),
            int(window_size[1]),
            resolved_attention_chunk,
            float(softcap),
            bool(rotary_interleaved),
            scheduler_metadata,
            int(num_splits),
            pack_gqa,
            int(sm_margin),
            sinks,
            bool(only_qv),
        )

    return traceable_flash_attn_with_kvcache


def patch_fa3_dynamo_wrapper() -> bool:
    """Install the no-alias FA3 Dynamo wrapper when sgl_fa3 has the aliased schema."""
    if sgl_fa3 is None or sgl_fa3_flash_attn is None:
        return False
    else:
        pass
    if patch_state.fa3_wrapped_kvcache is not None:
        return True
    else:
        pass
    fa3_namespace = getattr(torch.ops, "sgl_fa3", None)
    fa3_forward_packet = getattr(fa3_namespace, "fwd", None)
    fa3_forward_overload = getattr(fa3_forward_packet, "default", None)
    if fa3_forward_overload is None:
        return False
    else:
        pass
    forward_schema = (
        fa3_forward_overload._schema
    )  # noqa: leading-underscore  # PyTorch op schema attribute
    argument_names = tuple(argument.name for argument in forward_schema.arguments)
    if argument_names != KNOWN_FA3_FORWARD_ARGUMENTS:
        logger.warning(
            f"Skipping sgl_fa3 Dynamo wrapper because sgl_fa3::fwd arguments changed: {argument_names}"
        )
        return False
    else:
        pass
    if not forward_schema.returns or forward_schema.returns[0].alias_info is None:
        return False
    else:
        pass

    noalias_op = register_fa3_noalias_custom_op()
    original_flash_attn = sgl_fa3_flash_attn.flash_attn_with_kvcache
    wrapped_flash_attn = build_traceable_fa3_kvcache_wrapper(
        original_flash_attn,
        sgl_fa3_flash_attn.maybe_contiguous,
        noalias_op,
    )
    sgl_fa3_flash_attn.flash_attn_with_kvcache = wrapped_flash_attn
    sgl_fa3.flash_attn_with_kvcache = wrapped_flash_attn
    patch_state.fa3_original_kvcache = original_flash_attn
    patch_state.fa3_wrapped_kvcache = wrapped_flash_attn
    logger.info("Installed no-alias Dynamo wrapper for sgl_fa3.flash_attn_with_kvcache")
    return True


def patch_layer_boundary_carriers() -> bool:
    """Replace msgspec.Struct layer-boundary runtime carriers with slotted dataclasses."""
    if patch_state.layer_boundary_patched:
        return True
    else:
        pass

    patched_any = False
    contribution_cls = layer_boundary_stream.Contribution
    if isinstance(contribution_cls, type) and issubclass(
        contribution_cls, msgspec.Struct
    ):
        if contribution_cls.__struct_fields__ != KNOWN_CONTRIBUTION_FIELDS:
            raise RuntimeError(
                "layer_boundary Contribution fields changed: "
                f"{contribution_cls.__struct_fields__}"
            )
        else:
            layer_boundary_stream.Contribution = TraceableContribution
            patched_any = True
    else:
        pass

    owed_output_cls = layer_boundary_stream.OwedOutput
    if isinstance(owed_output_cls, type) and issubclass(
        owed_output_cls, msgspec.Struct
    ):
        if owed_output_cls.__struct_fields__ != KNOWN_OWED_OUTPUT_FIELDS:
            raise RuntimeError(
                "layer_boundary OwedOutput fields changed: "
                f"{owed_output_cls.__struct_fields__}"
            )
        else:
            layer_boundary_stream.OwedOutput = TraceableOwedOutput
            patched_any = True
    else:
        pass

    exit_decision_cls = layer_boundary_exit.ExitDecision
    if isinstance(exit_decision_cls, type) and issubclass(
        exit_decision_cls, msgspec.Struct
    ):
        if exit_decision_cls.__struct_fields__ != KNOWN_EXIT_DECISION_FIELDS:
            raise RuntimeError(
                "layer_boundary ExitDecision fields changed: "
                f"{exit_decision_cls.__struct_fields__}"
            )
        else:
            layer_boundary_exit.ExitDecision = TraceableExitDecision
            patched_any = True
    else:
        pass

    patch_state.layer_boundary_patched = patched_any
    if patched_any:
        logger.info(
            "Replaced layer_boundary msgspec carriers with Dynamo-traceable dataclasses"
        )
    else:
        pass
    return patched_any


def traceable_pack_auxiliary_hidden_states(
    auxiliary_hidden_states: torch.Tensor | list[torch.Tensor],
) -> torch.Tensor:
    """Pack auxiliary hidden states without passing a list subclass to torch.cat."""
    if isinstance(auxiliary_hidden_states, torch.Tensor):
        return auxiliary_hidden_states
    elif len(auxiliary_hidden_states) == 1:
        return auxiliary_hidden_states[0]
    else:
        # note (0xtoward): Dynamo cannot convert AuxHiddenStateList subclasses to a proxy inside torch.cat.
        return torch.cat(list(auxiliary_hidden_states), dim=-1)


def patch_auxiliary_hidden_states_packer() -> bool:
    """Replace pack_aux_hidden_states so AuxHiddenStateList traces without breaks."""
    if patch_state.auxiliary_packer_patched:
        return True
    else:
        pass
    original_packer = sglang_aux_hidden_states.pack_aux_hidden_states
    sglang_aux_hidden_states.pack_aux_hidden_states = (
        traceable_pack_auxiliary_hidden_states
    )
    if sglang_logits_processor.pack_aux_hidden_states is original_packer:
        sglang_logits_processor.pack_aux_hidden_states = (
            traceable_pack_auxiliary_hidden_states
        )
    else:
        pass
    for module_name in AUX_PACKER_CONSUMER_MODULES:
        loaded_module = sys.modules.get(module_name)
        if (
            loaded_module is not None
            and getattr(loaded_module, "pack_aux_hidden_states", None)
            is original_packer
        ):
            loaded_module.pack_aux_hidden_states = (
                traceable_pack_auxiliary_hidden_states
            )
        else:
            pass
    patch_state.auxiliary_packer_patched = True
    logger.info("Replaced pack_aux_hidden_states with Dynamo-traceable list conversion")
    return True


def patch_qwen3_nested_compile_region() -> bool:
    """Mark Qwen3DecoderLayer.forward as a reusable nested compile region."""
    if patch_state.qwen3_nested_region_patched:
        return True
    else:
        pass
    nested_decorator = getattr(torch.compiler, "nested_compile_region", None)
    if nested_decorator is None:
        return False
    else:
        pass
    sglang_qwen3.Qwen3DecoderLayer.forward = nested_decorator(
        sglang_qwen3.Qwen3DecoderLayer.forward
    )
    patch_state.qwen3_nested_region_patched = True
    logger.info("Marked Qwen3DecoderLayer.forward with nested_compile_region")
    return True


def make_sglang_decode_traceable() -> None:
    """Eliminate Hopper FA3, layer-boundary, and aux-state Dynamo breaks once."""
    with PATCH_LOCK:
        patch_fa3_dynamo_wrapper()
        patch_layer_boundary_carriers()
        patch_auxiliary_hidden_states_packer()
        patch_qwen3_nested_compile_region()


__all__ = [
    "TraceableContribution",
    "TraceableExitDecision",
    "TraceableOwedOutput",
    "build_traceable_fa3_kvcache_wrapper",
    "make_sglang_decode_traceable",
    "patch_auxiliary_hidden_states_packer",
    "patch_fa3_dynamo_wrapper",
    "patch_layer_boundary_carriers",
    "patch_qwen3_nested_compile_region",
    "patch_state",
    "traceable_pack_auxiliary_hidden_states",
]
