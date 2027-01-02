# SPDX-License-Identifier: Apache-2.0
"""Audio encoder component for Qwen3-Omni."""

from __future__ import annotations

import logging
from types import MethodType

import torch
import torch.nn as nn
from sglang.srt.layers.attention.vision import (
    VisionAttentionMetadata,
    prepare_vision_attention_metadata,
)
from transformers.models.qwen3_omni_moe import modeling_qwen3_omni_moe as hf_modeling
from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import (
    Qwen3OmniMoeThinkerConfig,
)

from sglang_omni.models.qwen3_omni.components.audio_layer_graph import (
    AudioLayerGraphRunner,
    packed_attention_forward,
    stack_qkv_projection,
)
from sglang_omni.models.qwen3_omni.components.common import load_thinker_config
from sglang_omni.models.qwen3_omni.components.packed_attention import (
    PackedAttention,
    PackedAttentionBackend,
    resolve_packed_attention,
)
from sglang_omni.models.weight_loader import load_module, resolve_dtype
from sglang_omni.utils import instantiate_module

logger = logging.getLogger(__name__)

AUDIO_TOWER_PREFIX = ("thinker.audio_tower.", "audio_tower.")
AUDIO_TOWER_CLASS = hf_modeling.Qwen3OmniMoeAudioEncoder


def build_audio_tower(
    model_path: str,
    *,
    thinker_cfg: Qwen3OmniMoeThinkerConfig,
    torch_dtype: torch.dtype | None,
    device: str,
) -> nn.Module:
    audio_cfg = thinker_cfg.audio_config
    audio_tower = instantiate_module(AUDIO_TOWER_CLASS, audio_cfg)
    return load_module(
        audio_tower,
        model_path,
        prefix=AUDIO_TOWER_PREFIX,
        dtype=torch_dtype,
        device=device,
        strict=True,
    )


def pack_padded_audio_features(
    input_features: torch.Tensor,
    feature_attention_mask: torch.Tensor,
    audio_feature_lengths: torch.Tensor,
) -> torch.Tensor:
    """Concatenate each row's valid frames along time, giving [mel, sum(len)].

    Note (wenyao): both mask sources here are prefix masks, which is what makes
    the slice path valid; an interior hole would need the gather instead.
    """
    mask = feature_attention_mask.bool()
    lengths = audio_feature_lengths.to(torch.long).view(-1)
    steps = torch.arange(mask.shape[-1], device=mask.device)
    if not torch.equal(mask, steps.unsqueeze(0) < lengths.unsqueeze(1)):
        return (
            input_features.permute(0, 2, 1)[mask.to(input_features.device)]
            .permute(1, 0)
            .contiguous()
        )
    else:
        pass

    return torch.cat(
        [row[:, :length] for row, length in zip(input_features, lengths.tolist())],
        dim=-1,
    ).contiguous()


class SegmentSplits:
    """Per-request attention segment sizes and packed attention metadata, shared by every encoder layer."""

    __slots__ = ("value", "attention_metadata")

    def __init__(self) -> None:
        self.value: list[int] | None = None
        self.attention_metadata: VisionAttentionMetadata | None = None


def forward_with_shared_segments(
    self, hidden_states, cu_seqlens, max_seqlen: int | None = None, **kwargs
):
    splits = (
        self._omni_segment_splits.value
    )  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
    if splits is None or sum(splits) != hidden_states.shape[0]:
        # Note (wenyao): a stale or mismatched split would silently corrupt
        # attention rather than fail, so fall back instead of trusting it.
        return self._omni_unshared_forward(
            hidden_states, cu_seqlens, max_seqlen=max_seqlen, **kwargs
        )  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
    else:
        pass
    if self.packed_attention is not None:
        return packed_attention_forward(
            self,
            self.packed_attention,
            hidden_states,
            self._omni_segment_splits.attention_metadata,  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
        )
    else:
        pass

    seq_length, _ = hidden_states.size()
    query_states = self.q_proj(hidden_states).reshape(seq_length, self.num_heads, -1)
    key_states = self.k_proj(hidden_states).reshape(seq_length, self.num_heads, -1)
    value_states = self.v_proj(hidden_states).reshape(seq_length, self.num_heads, -1)
    query_states = query_states.transpose(0, 1).unsqueeze(0)
    key_states = key_states.transpose(0, 1).unsqueeze(0)
    value_states = value_states.transpose(0, 1).unsqueeze(0)

    attention_interface = hf_modeling.ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation,
        hf_modeling.eager_attention_forward,  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
    )
    qkv_splits = [
        torch.split(tensor, splits, dim=2)
        for tensor in (query_states, key_states, value_states)
    ]
    attn_outputs = [
        attention_interface(
            self,
            q,
            k,
            v,
            attention_mask=None,
            scaling=self.scaling,
            dropout=0.0 if not self.training else self.attention_dropout,
            is_causal=False,
            **kwargs,
        )[0]
        for q, k, v in zip(*qkv_splits)
    ]
    attn_output = torch.cat(attn_outputs, dim=1).reshape(seq_length, -1).contiguous()
    return self.out_proj(attn_output)


def share_segment_splits(
    tower: nn.Module, splits: SegmentSplits, packed_attention: PackedAttention | None
) -> None:
    # Note (wenyao): the stock attention derives its split sizes with a
    # device-to-host copy, so every one of the 32 layers stalls on the same
    # value; that sync is also what makes the stack uncapturable.
    for layer in tower.layers:
        attention = layer.self_attn
        attention._omni_segment_splits = splits  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
        attention.packed_attention = packed_attention
        attention._omni_unshared_forward = (
            attention.forward
        )  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
        attention.forward = MethodType(forward_with_shared_segments, attention)


class GraphedLayerStack(nn.Module):
    """Stands in for the whole layer list so the tower's loop runs once."""

    def __init__(self, layers: nn.ModuleList, runner, splits: SegmentSplits) -> None:
        super().__init__()
        self.layers = layers
        self.runner = runner
        self.splits = splits

    def __iter__(self):
        yield self

    def __len__(self) -> int:
        return 1

    def forward(self, hidden_states, cu_seqlens, **kwargs):
        segments = self.splits.value
        if segments is not None:
            replayed = self.runner.maybe_replay(hidden_states, cu_seqlens, segments)
            if replayed is not None:
                return (replayed,)
            else:
                pass
        else:
            pass
        for layer in self.layers:
            hidden_states = layer(hidden_states, cu_seqlens, **kwargs)[0]
        return (hidden_states,)


class PackedAudioEncoder(nn.Module):
    """Run a packed audio tower. Callers keeping graph padding must trim the projected rows."""

    def __init__(
        self,
        audio_tower: nn.Module,
        *,
        device: str,
        torch_dtype: torch.dtype | None,
        enable_layer_cuda_graph: bool,
        keep_output_padding: bool = False,
        mm_attention_backend: PackedAttentionBackend | None = None,
    ) -> None:
        super().__init__()
        self.device = torch.device(device)
        self.audio_tower = audio_tower
        self.downsample_lengths = (
            hf_modeling._get_feat_extract_output_lengths
        )  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
        self.segment_splits = SegmentSplits()
        # note (ratish): one attention kernel for a clip whether or not its batch fits a layer graph.
        self.packed_attention: PackedAttention | None = resolve_packed_attention(
            self.device, torch_dtype, mm_attention_backend=mm_attention_backend
        )
        if self.packed_attention is not None:
            for layer in self.audio_tower.layers:
                stack_qkv_projection(layer.self_attn)
        else:
            pass
        share_segment_splits(
            self.audio_tower, self.segment_splits, self.packed_attention
        )
        self.keep_output_padding = keep_output_padding
        self.layer_graph_runner = None
        if enable_layer_cuda_graph and self.packed_attention is not None:
            self.enable_layer_cuda_graph()
        elif enable_layer_cuda_graph and self.device.type == "cuda":
            logger.warning(
                "audio layer CUDA graphs need an fp16 or bf16 encoder; staying eager"
            )
        else:
            pass

    def enable_layer_cuda_graph(self) -> None:
        tower = self.audio_tower
        chunk_tokens = int(
            self.downsample_lengths(
                torch.tensor([tower.n_window * 2]), tower.n_window
            ).item()
        )
        window = chunk_tokens * (tower.n_window_infer // (tower.n_window * 2))
        runner = AudioLayerGraphRunner(
            tower,
            device=self.device,
            window=window,
            packed_attention=self.packed_attention,
            keep_output_padding=self.keep_output_padding,
        )
        runner.capture_all()
        if not runner.has_graphs:
            logger.warning("audio layer CUDA graphs unavailable; staying eager")
            return
        else:
            pass
        self.layer_graph_runner = runner
        tower.layers = GraphedLayerStack(tower.layers, runner, self.segment_splits)

    def forward(
        self,
        *,
        input_features: torch.Tensor,
        feature_attention_mask: torch.Tensor | None = None,
        audio_feature_lengths: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if feature_attention_mask is not None:
            audio_feature_lengths = torch.sum(feature_attention_mask, dim=1)
            input_features = pack_padded_audio_features(
                input_features.to(device=self.device, dtype=self.audio_tower.dtype),
                feature_attention_mask,
                audio_feature_lengths,
            )
        else:
            pass
        if audio_feature_lengths is None:
            raise ValueError(
                "audio_feature_lengths or feature_attention_mask is required"
            )
        else:
            pass

        lengths_cpu = audio_feature_lengths.to("cpu", dtype=torch.long)
        audio_feature_lengths = lengths_cpu.to(self.device, non_blocking=True)
        input_features = input_features.to(
            device=self.device, dtype=self.audio_tower.dtype
        )
        tower = self.audio_tower
        padded_feature, chunk_lengths = hf_modeling.chunk_and_pad_features(
            input_features, lengths_cpu, tower.n_window
        )
        valid_indices = hf_modeling.get_valid_indices(chunk_lengths, tower.n_window)
        cu_seqlens = hf_modeling.get_audio_cu_seqlens(
            chunk_lengths,
            lengths_cpu,
            tower.n_window_infer,
            tower.n_window,
        )
        audio_embeds = self.encode_chunks(
            padded_feature=padded_feature,
            chunk_lengths=chunk_lengths,
            valid_indices=valid_indices,
            cu_seqlens=cu_seqlens,
        )
        audio_output_lengths = self.downsample_lengths(
            audio_feature_lengths, tower.n_window
        )
        return {
            "audio_embeds": audio_embeds,
            # note (ratish): the thinker's request build reads these on the scheduler thread, where a device tensor waits for the card.
            "audio_feature_lengths": lengths_cpu,
            "audio_output_lengths": audio_output_lengths,
        }

    def encode_chunks(
        self,
        *,
        padded_feature: torch.Tensor,
        chunk_lengths: torch.Tensor,
        valid_indices: torch.Tensor,
        cu_seqlens: torch.Tensor,
    ) -> torch.Tensor:
        """Run prepared CNN chunks with CPU attention boundaries."""
        self.segment_splits.value = (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()
        max_sequence_length = max(self.segment_splits.value)
        valid_indices = valid_indices.to(self.device, non_blocking=True)
        cu_seqlens = cu_seqlens.to(self.device, non_blocking=True)
        self.segment_splits.attention_metadata = (
            prepare_vision_attention_metadata(
                cu_seqlens, cu_seqlens.device, max_seqlen=max_sequence_length
            )
            if self.packed_attention is not None
            else None
        )
        try:
            outputs = self.audio_tower(
                padded_feature=padded_feature,
                chunk_lengths=chunk_lengths,
                valid_indices=valid_indices,
                cu_seqlens=cu_seqlens,
                max_seqlen=max_sequence_length,
            )
        finally:
            self.segment_splits.value = None
            self.segment_splits.attention_metadata = None
        return outputs.last_hidden_state


class Qwen3OmniAudioEncoder(PackedAudioEncoder):
    """Audio tower extracted from the HF thinker."""

    def __init__(
        self,
        model_path: str,
        *,
        device: str = "cuda",
        dtype: str | torch.dtype | None = None,
        enable_layer_cuda_graph: bool = False,
        mm_attention_backend: PackedAttentionBackend | None = None,
    ) -> None:
        torch_dtype = resolve_dtype(dtype)
        thinker_cfg = load_thinker_config(model_path)
        audio_tower = build_audio_tower(
            model_path,
            thinker_cfg=thinker_cfg,
            torch_dtype=torch_dtype,
            device=device,
        )
        super().__init__(
            audio_tower,
            device=device,
            torch_dtype=torch_dtype,
            enable_layer_cuda_graph=enable_layer_cuda_graph,
            mm_attention_backend=mm_attention_backend,
        )
