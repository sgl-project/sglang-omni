# SPDX-License-Identifier: Apache-2.0
"""Duo Realization on the MiniMax H3 backbone with Duo's causal contract.

Ported from the Duo release (inclusionAI/Duo). The protocol package supplies sequence
metadata; projections, transformer blocks and modulation kernels are SGLang's.
"""

from dataclasses import dataclass

import torch
from sgl_kernel.flash_attn import flash_attn_with_kvcache
from sglang.multimodal_gen.runtime.distributed import (
    get_tp_world_size,
    tensor_model_parallel_all_gather,
)
from sglang.multimodal_gen.runtime.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
)
from sglang.multimodal_gen.runtime.models.dits.minimax_h3 import (
    MiniMaxH3Attention,
    MiniMaxH3DiTModel,
    _apply_qk_norm,
    _apply_rope_qk,
    _modulate_gate,
    _modulate_rmsnorm_scale_shift,
    _rope_cos_sin_cache,
)
from torch import nn
from torch.nn import functional as F

from sglang_omni.models.duo.native_execution import (
    AttentionKVWorkspace,
    ChunkedLayerKV,
    NativeDCPOptions,
)
from sglang_omni.models.duo.protocol.adaln_timestep import build_adaln_timestep_indices
from sglang_omni.models.duo.protocol.kv_cache import KVCache, LayerKV, commit_rows
from sglang_omni.models.duo.protocol.masks import visible
from sglang_omni.models.duo.protocol.sequence import RealizationSequence


@dataclass(frozen=True)
class AttentionRegion:
    start: int
    end: int
    keys: tuple[tuple[int, int], ...]


def shard_column(value: torch.Tensor, layer: ColumnParallelLinear) -> torch.Tensor:
    """Shard each logical projection in an already converted native tensor."""
    if isinstance(layer, MergedColumnParallelLinear) and value.ndim == 2:
        pieces = value.split(layer.output_sizes, dim=0)
        return torch.cat(
            [piece.chunk(layer.tp_size, dim=0)[layer.tp_rank] for piece in pieces]
        )
    else:
        return value.chunk(layer.tp_size, dim=-2)[layer.tp_rank].contiguous()


def attention_regions(
    query_groups: tuple[dict[str, str | int], ...],
    key_groups: tuple[dict[str, str | int], ...],
    *,
    refiner: bool = False,
) -> tuple[AttentionRegion, ...]:
    regions: list[AttentionRegion] = []
    for query in query_groups:
        keys: list[tuple[int, int]] = []
        for key in key_groups:
            if visible(query, key, refiner=refiner):
                if keys and keys[-1][1] == key["start"]:
                    keys[-1] = (keys[-1][0], key["end"])
                else:
                    keys.append((key["start"], key["end"]))
            else:
                pass
        assert keys
        if (
            regions
            and regions[-1].end == query["start"]
            and regions[-1].keys == tuple(keys)
        ):
            regions[-1] = AttentionRegion(regions[-1].start, query["end"], tuple(keys))
        else:
            regions.append(AttentionRegion(query["start"], query["end"], tuple(keys)))
    return tuple(regions)


@dataclass(kw_only=True)
class TimestepProjections:
    blocks: tuple[tuple[torch.Tensor, ...], ...]
    final: tuple[torch.Tensor, torch.Tensor]


class NativeDCPRealization(nn.Module):
    def __init__(
        self,
        backbone: MiniMaxH3DiTModel,
        roles: nn.Embedding,
        *,
        role_embedding: bool,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.role_embeddings = roles
        self.role_embedding_enabled = role_embedding
        self.options = NativeDCPOptions()
        self.kv_workspaces = [AttentionKVWorkspace() for _ in backbone.blocks]

    def configure_execution(self, options: NativeDCPOptions) -> None:
        self.options = options
        self.clear_execution_cache()

    def clear_execution_cache(self) -> None:
        self.kv_workspaces = [
            AttentionKVWorkspace(self.options.kv_workspace_capacity_tokens)
            for _ in self.backbone.blocks
        ]

    def timestep_projections(self, times: torch.Tensor) -> TimestepProjections:
        embedding = F.silu(self.backbone.time_embedder(times)).to(torch.bfloat16)
        if get_tp_world_size() > 1:
            local = torch.stack(
                [
                    block.adaln_proj.project_local(embedding)
                    for block in self.backbone.blocks
                ]
            )
            gathered = tensor_model_parallel_all_gather(local)
            blocks = tuple(
                block.adaln_proj.split_output(value)
                for block, value in zip(self.backbone.blocks, gathered)
            )
        else:
            blocks = tuple(
                block.adaln_proj(embedding) for block in self.backbone.blocks
            )
        return TimestepProjections(
            blocks=blocks,
            final=self.backbone.final_layer.adaln_proj(embedding),
        )

    def attention(
        self,
        module: MiniMaxH3Attention,
        hidden: torch.Tensor,
        regions: tuple[AttentionRegion, ...],
        *,
        rope: tuple[torch.Tensor, torch.Tensor] | None = None,
        past: LayerKV | None = None,
        retain: torch.Tensor | None = None,
        workspace: AttentionKVWorkspace | None = None,
        plan_regions: tuple[AttentionRegion, ...] = (),
        plan_cache: dict[AttentionRegion, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        length = hidden.shape[0]
        projected, _ = module.qkv_proj(hidden)
        q, k, v = (
            item.reshape(length, module.num_heads, module.head_dim)
            for item in projected.split(module.local_inner_dim, dim=-1)
        )
        q, k = _apply_qk_norm(q, k, module.q_norm, module.k_norm, module.head_dim)
        if rope is not None:
            q, k = _apply_rope_qk(q, k, *rope)
        else:
            pass
        k, v = k.unsqueeze(0), v.unsqueeze(0)
        retained = (
            None
            if retain is None
            else (k.index_select(1, retain), v.index_select(1, retain))
        )
        if past is not None:
            k, v = (
                past.concatenate((k, v))
                if workspace is None
                else workspace.concatenate(past, (k, v))
            )
        else:
            pass
        result = torch.empty_like(q)
        for region in regions:
            if plan_cache is not None and region in plan_cache:
                result[region.start : region.end] = plan_cache[region][0]
                continue
            else:
                pass
            selected_k, selected_v = (
                (
                    torch.cat(
                        [tensor[:, start:end] for start, end in region.keys], dim=1
                    )
                    if len(region.keys) > 1
                    else tensor[:, region.keys[0][0] : region.keys[0][1]]
                )
                for tensor in (k, v)
            )
            output = flash_attn_with_kvcache(
                q[region.start : region.end].unsqueeze(0),
                selected_k,
                selected_v,
                softmax_scale=module.softmax_scale,
                causal=False,
                num_splits=1,
                out=result[region.start : region.end].unsqueeze(0),
            )
            if plan_cache is not None and region in plan_regions:
                plan_cache[region] = output
            else:
                pass
        output, _ = module.out_proj(result.reshape(length, module.local_inner_dim))
        return output, retained

    def run_blocks(
        self,
        hidden: torch.Tensor,
        indices: torch.Tensor,
        rope_values: torch.Tensor,
        rope_positions: torch.Tensor,
        retained: torch.Tensor | None,
        *,
        regions: tuple[AttentionRegion, ...],
        plan_regions: tuple[AttentionRegion, ...],
        plan_attention_cache: list[dict[AttentionRegion, torch.Tensor]] | None,
        cache: KVCache | None,
        block_adaln: tuple[tuple[torch.Tensor, ...], ...] | None,
        adaln_input: torch.Tensor | None,
        commit: bool,
    ) -> tuple[torch.Tensor, tuple[tuple[torch.Tensor, torch.Tensor], ...]]:
        retained_values = []
        for layer_index, block in enumerate(self.backbone.blocks):
            shift, scale, gate, shift_ff, scale_ff, gate_ff = (
                block.adaln_proj(adaln_input)
                if block_adaln is None
                else block_adaln[layer_index]
            )
            normalized = _modulate_rmsnorm_scale_shift(
                hidden, block.norm1, shift, scale, indices, dtype=torch.bfloat16
            )
            past = None if cache is None else cache.layers[layer_index]
            attended, values = self.attention(
                block.attn,
                normalized,
                regions,
                rope=(rope_values, rope_positions),
                past=past,
                retain=retained,
                plan_regions=plan_regions,
                plan_cache=(
                    plan_attention_cache[layer_index]
                    if plan_attention_cache is not None
                    else None
                ),
                workspace=self.kv_workspaces[layer_index],
            )
            hidden = _modulate_gate(
                hidden,
                gate,
                attended,
                indices,
                dtype=torch.bfloat16,
                allow_inplace=False,
            )
            normalized = _modulate_rmsnorm_scale_shift(
                hidden, block.norm2, shift_ff, scale_ff, indices, dtype=torch.bfloat16
            )
            hidden = _modulate_gate(
                hidden,
                gate_ff,
                block.mlp(normalized),
                indices,
                dtype=torch.bfloat16,
                allow_inplace=False,
            )
            if commit:
                retained_values.append(values)
            else:
                pass
        return hidden, tuple(retained_values)

    def forward(
        self,
        sequence: RealizationSequence,
        times: torch.Tensor,
        *,
        mode: str = "causal",
        cache: KVCache | None = None,
        commit: bool = False,
        adaln_timestep: str = "old",
        output: str = "prediction",
        timestep_projections: TimestepProjections | None = None,
        plan_attention_cache: list[dict[AttentionRegion, torch.Tensor]] | None = None,
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], KVCache | None]:
        assert mode == "causal" and output == "prediction"
        assert not commit or not torch.is_grad_enabled()
        backbone = self.backbone
        past_length = 0 if cache is None else cache.length
        key_groups = (() if cache is None else cache.groups) + tuple(
            dict(
                group,
                start=group["start"] + past_length,
                end=group["end"] + past_length,
            )
            for group in sequence.groups
        )
        regions = attention_regions(sequence.groups, key_groups)
        plan_regions = (
            tuple(
                region
                for region in regions
                if any(
                    group["kind"] == "text"
                    and group["start"] <= region.start
                    and region.end <= group["end"]
                    for group in sequence.groups
                )
                and all(
                    group["end"] <= past_length or group["kind"] == "text"
                    for group in key_groups
                    if any(
                        group["start"] < end and start < group["end"]
                        for start, end in region.keys
                    )
                )
            )
            if plan_attention_cache is not None
            else ()
        )
        text, _ = backbone.condition_proj(sequence.refiner_text[0].to(torch.bfloat16))
        if text.shape[0]:
            refiner_regions = attention_regions(
                sequence.refiner_groups, sequence.refiner_groups, refiner=True
            )
            for block in backbone.token_refiner.blocks:
                attended, _ = self.attention(
                    block.attn, block.norm1(text), refiner_regions
                )
                text = text + attended
                text = text + block.mlp(block.norm2(text))
            text = backbone.token_refiner.final_norm(text)
        else:
            pass
        hidden = text.new_zeros((sequence.length, backbone.hidden_size))
        video, _ = backbone.video_patch_proj(sequence.video[0].float())
        audio, _ = backbone.audio_patch_proj(sequence.audio[0].float())
        hidden.index_copy_(0, sequence.text_indices, text[sequence.text_selection])
        hidden.index_copy_(0, sequence.video_indices, video.to(hidden.dtype))
        hidden.index_copy_(0, sequence.audio_indices, audio.to(hidden.dtype))
        if self.role_embedding_enabled:
            hidden = (
                hidden
                + self.role_embeddings(sequence.roles.clamp_min(0)).to(hidden.dtype)
                * (sequence.roles >= 0)[:, None]
            )
        else:
            pass
        adaln_input = (
            F.silu(backbone.time_embedder(times)).to(torch.bfloat16)
            if timestep_projections is None
            else None
        )
        time_ids = build_adaln_timestep_indices(
            sequence, times, mode=mode, adaln_timestep=adaln_timestep
        )
        indices = time_ids * 3 + sequence.tags
        frequencies = backbone.rope(sequence.positions.unsqueeze(0))
        rope_values = _rope_cos_sin_cache(frequencies, dtype=torch.bfloat16)
        rope_positions = torch.arange(sequence.length, device=hidden.device)
        retained, new_groups = (
            commit_rows(sequence.groups, sequence.device, past_length)
            if commit
            else (None, ())
        )
        if timestep_projections is not None:
            block_adaln = timestep_projections.blocks
        elif get_tp_world_size() > 1:
            # Match native Realization: combine the tiny per-layer AdaLN gathers.
            local_adaln = torch.stack(
                [
                    block.adaln_proj.project_local(adaln_input)
                    for block in backbone.blocks
                ]
            )
            gathered_adaln = tensor_model_parallel_all_gather(local_adaln)
            block_adaln = tuple(
                block.adaln_proj.split_output(value)
                for block, value in zip(backbone.blocks, gathered_adaln)
            )
        else:
            block_adaln = None
        hidden, retained_values = self.run_blocks(
            hidden,
            indices,
            rope_values,
            rope_positions,
            retained,
            regions=regions,
            plan_regions=plan_regions,
            plan_attention_cache=plan_attention_cache,
            cache=cache,
            block_adaln=block_adaln,
            adaln_input=adaln_input,
            commit=commit,
        )
        layers = [
            (ChunkedLayerKV() if cache is None else cache.layers[index]).append(values)
            for index, values in enumerate(retained_values)
        ]
        shift, scale = (
            backbone.final_layer.adaln_proj(adaln_input)
            if timestep_projections is None
            else timestep_projections.final
        )
        hidden = _modulate_rmsnorm_scale_shift(
            hidden,
            backbone.final_layer.norm,
            shift,
            scale,
            time_ids,
            dtype=torch.bfloat16,
        )
        video, _ = backbone.final_layer.video_out(
            hidden[sequence.video_indices].float()
        )
        audio, _ = backbone.final_layer.audio_out(
            hidden[sequence.audio_indices].float()
        )
        if get_tp_world_size() > 1:
            video = tensor_model_parallel_all_gather(video)
            audio = tensor_model_parallel_all_gather(audio)
        else:
            pass
        if commit:
            groups = (() if cache is None else cache.groups) + new_groups
            new_cache = KVCache(tuple(layers), groups)
        else:
            new_cache = cache
        return (video.unsqueeze(0), audio.unsqueeze(0)), new_cache


class CachedTimestepModel(nn.Module):
    """Cache immutable inference weights' projections for one session's sampler."""

    def __init__(self, model: NativeDCPRealization, schedule: torch.Tensor) -> None:
        super().__init__()
        self.model = model
        self.schedule = schedule
        self.denoise_step = 0
        self.projections: list[TimestepProjections] = []
        self.clean_projection: TimestepProjections | None = None
        self.plan_attention_cache: list[dict[AttentionRegion, torch.Tensor]] | None = (
            None
        )

    def forward(
        self,
        sequence: RealizationSequence,
        times: torch.Tensor,
        *,
        cache: KVCache | None = None,
        commit: bool = False,
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], KVCache | None]:
        if not self.projections:
            assert commit and cache is None
            self.clean_projection = self.model.timestep_projections(times)
            for timestep in self.schedule:
                scheduled_times = times.clone()
                scheduled_times[1:] = timestep
                self.projections.append(
                    self.model.timestep_projections(scheduled_times)
                )
        else:
            pass
        if commit:
            projection = self.clean_projection
            self.denoise_step = 0
            self.plan_attention_cache = None
        else:
            if self.denoise_step == 0:
                self.plan_attention_cache = [{} for _ in self.model.backbone.blocks]
            else:
                pass
            projection = self.projections[self.denoise_step]
            self.denoise_step += 1
        return self.model(
            sequence,
            times,
            cache=cache,
            commit=commit,
            timestep_projections=projection,
            plan_attention_cache=self.plan_attention_cache,
        )
