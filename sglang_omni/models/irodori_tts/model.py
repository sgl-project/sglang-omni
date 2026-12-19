# SPDX-License-Identifier: Apache-2.0
"""The Irodori-TTS v5 diffusion transformer and its condition encoders.

Latents are (B, frames, latent_dim) at 25 frames per second; flow time runs from 1 (noise) to 0 (audio).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from sglang_omni.models.irodori_tts.attention import (
    PagedContext,
    flash_kernels,
    paged_attention,
    varlen_layout,
)
from sglang_omni.models.irodori_tts.checkpoint import IrodoriConfig, TextEncoderConfig
from sglang_omni.models.irodori_tts.duration import DurationPredictor, scope_token_pairs
from sglang_omni.models.irodori_tts.encoders import (
    ConditionProjector,
    EncoderGraphMemory,
    LatentEncoder,
    TextBackbone,
)
from sglang_omni.models.irodori_tts.kernels import (
    Fp8Rows,
    Fp8Weight,
    GatedResidual,
    project,
    query_key_norm_rotary,
    sigmoid_gate_,
    sigmoid_gate_fp8,
)
from sglang_omni.models.irodori_tts.layers import (
    LowRankAdaLN,
    RMSNorm,
    SwiGLU,
    masked_mean,
    patch_frames,
    rotary_angles,
    rotary_tables,
    rotate_half_heads,
    timestep_embedding,
)

# note (XXXXRT666): the attention order of the condition contexts, which also names their key/value projections
CONTEXT_NAMES = ("text", "speaker", "voice", "style", "latent")
# note (XXXXRT666): longer than ModernBERT's 128-token local window, so the windowed kernel compiles at warmup too
ATTENTION_WARMUP_TOKENS = 192
# note (XXXXRT666): cover short Japanese prompts and the small admissions common on H200 without capturing every graph bucket at startup.
DURATION_WARMUP_ROWS = (1, 2, 4)
DURATION_WARMUP_TOKENS = (32, 64)


@dataclass(kw_only=True)
class Conditions:
    """Encoded conditions of B rows. A condition is absent for a row when its mask row is all False; contexts absent from every row are None."""

    text: torch.Tensor
    text_mask: torch.Tensor
    speaker: torch.Tensor | None
    speaker_mask: torch.Tensor | None
    voice: torch.Tensor | None
    voice_mask: torch.Tensor | None
    style: torch.Tensor | None
    style_mask: torch.Tensor | None
    prefix: torch.Tensor | None
    prefix_mask: torch.Tensor | None
    prefix_positions: torch.Tensor | None


@dataclass(frozen=True, kw_only=True)
class ProjectedContext:
    """One condition's keys and values for every block, (layers, B, S, H, D), and its mask (B, S)."""

    keys: torch.Tensor
    values: torch.Tensor
    mask: torch.Tensor


class JointAttention(nn.Module):
    """Queries from the target frames; keys and values from the target frames and every condition context."""

    def __init__(self, config: IrodoriConfig) -> None:
        super().__init__()
        dim = config.model_dim
        self.heads = config.num_heads
        self.head_dim = dim // config.num_heads
        self.wq = nn.Linear(dim, dim, bias=False)
        self.wk = nn.Linear(dim, dim, bias=False)
        self.wv = nn.Linear(dim, dim, bias=False)
        self.gate = nn.Linear(dim, dim, bias=False)
        self.wo = nn.Linear(dim, dim, bias=False)
        self.q_norm = RMSNorm((self.heads, self.head_dim), eps=config.norm_eps)
        self.k_norm = RMSNorm((self.heads, self.head_dim), eps=config.norm_eps)
        self.fused_weight: torch.Tensor | None = None
        self.fp8_weights: tuple[Fp8Weight, Fp8Weight] | None = None
        context_dims = {
            "text": config.text_dim,
            "speaker": config.speaker_dim,
            "voice": config.caption_dim,
            "style": config.caption_dim,
            "latent": config.prefix_dim,
        }
        for name, context_dim in context_dims.items():
            self.add_module(f"wk_{name}", nn.Linear(context_dim, dim, bias=False))
            self.add_module(f"wv_{name}", nn.Linear(context_dim, dim, bias=False))

    def fuse(self) -> None:
        """Run the query, key, value and gate projections as one GEMM; their weights become views of the fused weight."""
        dim = self.wq.weight.shape[0]
        self.fused_weight = torch.cat(
            (self.wq.weight, self.wk.weight, self.wv.weight, self.gate.weight)
        )
        for index, projection in enumerate((self.wq, self.wk, self.wv, self.gate)):
            projection.weight = nn.Parameter(
                self.fused_weight[index * dim : (index + 1) * dim], requires_grad=False
            )

    def use_fp8(self) -> None:
        """Keep FP8 copies of the fused and output weights, which FP8 inputs multiply; call after fuse."""
        assert self.fused_weight is not None
        self.fp8_weights = (
            Fp8Weight.quantize(self.fused_weight),
            Fp8Weight.quantize(self.wo.weight),
        )

    def forward(
        self,
        hidden_states: torch.Tensor | Fp8Rows,
        rotary: tuple[torch.Tensor, torch.Tensor],
        context: PagedContext,
        layer: int,
    ) -> torch.Tensor:
        """Attention output (N, dim) in the weights' dtype for packed normed states; FP8 rows run the projections in FP8."""
        assert self.fused_weight is not None
        quantized = isinstance(hidden_states, Fp8Rows)
        token_count, dim = (
            hidden_states.values.shape if quantized else hidden_states.shape
        )
        head_shape = (token_count, self.heads, self.head_dim)
        frame_pages = slice(context.frames_start, context.frames_start + token_count)
        fused, output = (None, None) if self.fp8_weights is None else self.fp8_weights
        projection = project(hidden_states, self.fused_weight, fused)
        cos, sin = rotary
        queries, _ = query_key_norm_rotary(
            projection,
            self.q_norm.weight,
            self.k_norm.weight,
            cos,
            sin,
            self.q_norm.eps,
            context.token_positions,
            key_out=context.key_pool[frame_pages].view(head_shape),
            value_out=context.value_pool[frame_pages].view(head_shape),
        )
        attended = paged_attention(queries, context, layer)
        if quantized:
            return project(
                sigmoid_gate_fp8(attended, projection, 3 * dim), self.wo.weight, output
            )
        else:
            sigmoid_gate_(attended, projection, 3 * dim)
            return self.wo(attended)


class DiffusionBlock(nn.Module):
    def __init__(self, config: IrodoriConfig) -> None:
        super().__init__()
        self.attention = JointAttention(config)
        self.mlp = SwiGLU(config.model_dim, int(config.model_dim * config.mlp_ratio))
        rank = max(1, min(config.adaln_rank, config.model_dim))
        self.attention_adaln = LowRankAdaLN(config.model_dim, rank, config.norm_eps)
        self.mlp_adaln = LowRankAdaLN(config.model_dim, rank, config.norm_eps)
        # note (XXXXRT666): steps with at least this many packed frames run the projections in FP8; 0 never does
        self.fp8_min_rows = 0

    def use_fp8(self, min_rows: int) -> None:
        self.attention.use_fp8()
        self.mlp.use_fp8()
        self.fp8_min_rows = min_rows

    def modulation(self, timestep_condition: torch.Tensor) -> torch.Tensor:
        """(T, 6, model_dim) attention and MLP shift, 1 + scale and tanh gate for (T, 3 * model_dim) timestep conditions."""
        parts = []
        for adaln in (self.attention_adaln, self.mlp_adaln):
            shift, scale, gate = adaln.modulation(timestep_condition)
            parts.extend((shift, scale + 1.0, gate))
        return torch.stack(parts, dim=1)

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: GatedResidual | None,
        modulation: torch.Tensor,
        rotary: tuple[torch.Tensor, torch.Tensor],
        context: PagedContext,
        layer: int,
    ) -> GatedResidual:
        """Updates hidden_states in place and returns the MLP residual, which the next norm adds.

        residual is the previous block's MLP residual; modulation is this block's (B, 6, model_dim) slice of a modulation table.
        """
        # note (XXXXRT666): the norms, the attention gate and the MLP activation write FP8 rows with their scales themselves, so no separate quantization pass reads the activations again
        quantize = 0 < self.fp8_min_rows <= hidden_states.shape[0]
        # note (XXXXRT666): each gated residual add is fused into the norm after it; on its own it ran as a broadcast elementwise kernel 2.6x slower than the norm
        normed = self.attention_adaln.normalize(
            hidden_states, modulation, 0, 1, context.token_rows, residual, quantize
        )
        attended = self.attention(normed, rotary, context, layer)
        normed = self.mlp_adaln.normalize(
            hidden_states,
            modulation,
            3,
            4,
            context.token_rows,
            GatedResidual(attended, modulation, 2),
            quantize,
        )
        return GatedResidual(self.mlp(normed), modulation, 5)


def timestep_module(config: IrodoriConfig) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(config.timestep_embed_dim, config.model_dim, bias=False),
        nn.SiLU(),
        nn.Linear(config.model_dim, config.model_dim, bias=False),
        nn.SiLU(),
        nn.Linear(config.model_dim, config.model_dim * 3, bias=False),
    )


class IrodoriModel(nn.Module):
    """Module names follow the checkpoint's state dict."""

    def __init__(
        self, config: IrodoriConfig, text_encoder_config: TextEncoderConfig
    ) -> None:
        super().__init__()
        self.config = config
        eps = config.norm_eps
        self.pretrained_text_backbone = TextBackbone(text_encoder_config)
        self.pretrained_caption_backbone = copy.deepcopy(self.pretrained_text_backbone)
        backbone_dim = self.pretrained_text_backbone.hidden_size
        ratio = config.pretrained_projector_hidden_ratio
        self.text_encoder = ConditionProjector(
            backbone_dim, config.text_dim, ratio, eps
        )
        self.caption_encoder = ConditionProjector(
            backbone_dim, config.caption_dim, ratio, eps
        )
        self.style_encoder = ConditionProjector(
            backbone_dim, config.caption_dim, ratio, eps
        )
        self.text_norm = RMSNorm(config.text_dim, eps=eps)
        self.caption_norm = RMSNorm(config.caption_dim, eps=eps)
        self.style_norm = RMSNorm(config.caption_dim, eps=eps)
        self.speaker_encoder = LatentEncoder(
            input_dim=config.latent_dim * config.speaker_patch_size,
            dim=config.speaker_dim,
            layers=config.speaker_layers,
            heads=config.speaker_heads,
            mlp_ratio=config.speaker_mlp_ratio,
            eps=eps,
        )
        self.speaker_norm = RMSNorm(config.speaker_dim, eps=eps)
        self.prefix_encoder = LatentEncoder(
            input_dim=config.latent_dim * config.prefix_patch_size,
            dim=config.prefix_dim,
            layers=config.prefix_layers,
            heads=config.prefix_heads,
            mlp_ratio=config.prefix_mlp_ratio,
            eps=eps,
        )
        self.prefix_norm = RMSNorm(config.prefix_dim, eps=eps)
        graph_memory = EncoderGraphMemory()
        for encoder in (
            self.pretrained_text_backbone,
            self.pretrained_caption_backbone,
            self.speaker_encoder,
            self.prefix_encoder,
        ):
            encoder.graphs.memory = graph_memory
        self.duration_predictor = (
            DurationPredictor(
                text_dim=config.text_dim,
                hidden_dim=config.duration_hidden_dim,
                layers=config.duration_layers,
                speaker_dim=config.speaker_dim,
                caption_dim=config.caption_dim,
                vocab_size=config.text_vocab_size + len(config.text_special_tokens),
                scope_pairs=scope_token_pairs(
                    config.text_special_tokens, config.text_vocab_size
                ),
                eps=eps,
            )
            if config.use_duration_predictor
            else None
        )
        if self.duration_predictor is not None:
            self.duration_predictor.graph_memory = graph_memory
        else:
            pass
        self.cond_module = timestep_module(config)
        self.delta_cond_module = timestep_module(config) if config.is_meanflow else None
        self.in_proj = nn.Linear(config.latent_dim, config.model_dim)
        self.blocks = nn.ModuleList(
            DiffusionBlock(config) for _ in range(config.num_layers)
        )
        self.out_norm = RMSNorm(config.model_dim, eps=eps)
        self.out_proj = nn.Linear(config.model_dim, config.latent_dim)
        self.rotary_cache: tuple[torch.Tensor, torch.Tensor] | None = None
        self.context_weights: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        self.context_key_norm: torch.Tensor | None = None

    def encode_text(
        self, token_ids: torch.Tensor, token_mask: torch.Tensor, lengths: list[int]
    ) -> torch.Tensor:
        """Text states (B, L, text_dim) of right-padded token rows; lengths are the rows' valid tokens, read on the host."""
        layout = varlen_layout(lengths, token_ids.shape[1], token_ids.device)
        hidden_states = self.pretrained_text_backbone(token_ids, layout)
        return self.text_norm(self.text_encoder(hidden_states, token_mask))

    def encode_captions(
        self,
        token_ids: torch.Tensor,
        token_mask: torch.Tensor,
        lengths: list[int],
        voice_count: int,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Encode voice rows (first voice_count) and style rows (remainder) in one caption-backbone pass."""
        layout = varlen_layout(lengths, token_ids.shape[1], token_ids.device)
        hidden_states = self.pretrained_caption_backbone(token_ids, layout)
        if voice_count > 0:
            voice_width = max(lengths[:voice_count])
            voice_states = self.caption_norm(
                self.caption_encoder(
                    hidden_states[:voice_count, :voice_width],
                    token_mask[:voice_count, :voice_width],
                )
            )
        else:
            voice_states = None
        if voice_count < len(lengths):
            style_width = max(lengths[voice_count:])
            style_states = self.style_norm(
                self.style_encoder(
                    hidden_states[voice_count:, :style_width],
                    token_mask[voice_count:, :style_width],
                )
            )
        else:
            style_states = None
        return voice_states, style_states

    def encode_speaker(
        self,
        reference_latents: torch.Tensor,
        frame_mask: torch.Tensor,
        frame_counts: list[int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Reference patch states behind one summary token (their masked mean), and the mask; frame_counts are the rows' valid frames."""
        patch_size = self.config.speaker_patch_size
        patches, patch_mask = patch_frames(reference_latents, frame_mask, patch_size)
        layout = varlen_layout(
            [-(-count // patch_size) for count in frame_counts],
            patches.shape[1],
            patches.device,
        )
        states = self.speaker_norm(self.speaker_encoder(patches, layout))
        summary = masked_mean(states, patch_mask)[:, None]
        return (
            torch.cat((summary, states), dim=1),
            torch.cat((patch_mask.any(dim=1, keepdim=True), patch_mask), dim=1),
        )

    def encode_prefix(
        self,
        prefix_latents: torch.Tensor,
        frame_mask: torch.Tensor,
        frame_counts: list[int],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Patch states of the preceding audio, their mask and the frame position of each patch's first frame."""
        patch_size = self.config.prefix_patch_size
        patches, patch_mask = patch_frames(prefix_latents, frame_mask, patch_size)
        layout = varlen_layout(
            [-(-count // patch_size) for count in frame_counts],
            patches.shape[1],
            patches.device,
        )
        states = self.prefix_norm(self.prefix_encoder(patches, layout))
        positions = torch.arange(patches.shape[1], device=patches.device) * patch_size
        return states, patch_mask, positions[None].expand(patches.shape[0], -1)

    def predict_frames(
        self, conditions: Conditions, host_ids: torch.Tensor, host_mask: torch.Tensor
    ) -> torch.Tensor:
        """Duration Predictor frames (B,) for the text in conditions (the new text of a continuation), whose padded token ids and mask are on the host."""
        assert self.duration_predictor is not None
        batch_size = host_ids.shape[0]
        if conditions.speaker is not None and conditions.speaker_mask is not None:
            speaker_vector = conditions.speaker[:, 0]
            has_speaker = conditions.speaker_mask.any(dim=1)
        else:
            speaker_vector = self.duration_predictor.null_speaker[None].expand(
                batch_size, -1
            )
            has_speaker = torch.zeros(
                batch_size, dtype=torch.bool, device=conditions.text.device
            )
        caption_vectors = []
        for states, mask in (
            (conditions.voice, conditions.voice_mask),
            (conditions.style, conditions.style_mask),
        ):
            if states is None or mask is None:
                caption_vectors.append(
                    conditions.text.new_zeros(batch_size, self.config.caption_dim)
                )
            else:
                caption_vectors.append(masked_mean(states, mask))
        return self.duration_predictor(
            conditions.text,
            host_ids,
            host_mask,
            speaker_vector.to(conditions.text.dtype),
            has_speaker,
            caption_vectors[0],
            caption_vectors[1],
        )

    def project_context(
        self, conditions: Conditions, names: tuple[str, ...] = CONTEXT_NAMES
    ) -> dict[str, ProjectedContext]:
        """Condition keys and values of the present contexts among names; they do not depend on the noisy latents, so a sampler computes them once."""
        assert self.context_key_norm is not None
        states = {
            "text": (conditions.text, conditions.text_mask),
            "speaker": (conditions.speaker, conditions.speaker_mask),
            "voice": (conditions.voice, conditions.voice_mask),
            "style": (conditions.style, conditions.style_mask),
            "latent": (conditions.prefix, conditions.prefix_mask),
        }
        attention = self.blocks[0].attention
        projected = {}
        for name in names:
            context, mask = states[name]
            if context is None or mask is None:
                continue
            else:
                shape = (
                    *context.shape[:2],
                    len(self.blocks),
                    attention.heads,
                    attention.head_dim,
                )
            key_weight, value_weight = self.context_weights[name]
            keys = F.rms_norm(
                F.linear(context, key_weight).view(shape),
                (attention.head_dim,),
                None,
                attention.k_norm.eps,
            ) * self.context_key_norm.to(context.dtype)
            if name == "latent":
                assert conditions.prefix_positions is not None
                angles = rotary_angles(conditions.prefix_positions, attention.head_dim)
                keys = torch.stack(
                    [
                        rotate_half_heads(keys[:, :, layer], angles)
                        for layer in range(len(self.blocks))
                    ],
                    dim=2,
                )
            else:
                pass
            values = F.linear(context, value_weight).view(shape)
            projected[name] = ProjectedContext(
                keys=keys.permute(2, 0, 1, 3, 4),
                values=values.permute(2, 0, 1, 3, 4),
                mask=mask,
            )
        return projected

    @torch.inference_mode()
    def warm_up_attention(self) -> None:
        """Warm up attention kernels and capture common text and duration graphs before serving requests."""
        device = self.in_proj.weight.device
        dtype = self.in_proj.weight.dtype
        size = ATTENTION_WARMUP_TOKENS
        token_ids = torch.zeros(1, size, dtype=torch.long, device=device)
        token_mask = torch.ones(1, size, dtype=torch.bool, device=device)
        self.encode_text(token_ids, token_mask, [size])
        if (
            self.duration_predictor is not None
            and device.type == "cuda"
            and torch.version.cuda is not None
        ):
            # note (XXXXRT666): duration uses padded rows, while the text backbone packs the valid tokens across rows
            self.duration_predictor.host_bracket_codes = (
                self.duration_predictor.bracket_codes.cpu()
            )
            for rows in DURATION_WARMUP_ROWS:
                speaker = torch.zeros(
                    rows, self.config.speaker_dim, device=device, dtype=dtype
                )
                has_speaker = torch.zeros(rows, dtype=torch.bool, device=device)
                caption = torch.zeros(
                    rows, self.config.caption_dim, device=device, dtype=dtype
                )
                for tokens in DURATION_WARMUP_TOKENS:
                    text = self.encode_text(
                        token_ids[:, :tokens].expand(rows, -1),
                        token_mask[:, :tokens].expand(rows, -1),
                        [tokens] * rows,
                    )
                    self.duration_predictor.graphed_token_frames(
                        text, speaker, has_speaker, caption, caption
                    )
                if rows > 1:
                    width = DURATION_WARMUP_TOKENS[0] // rows
                    self.encode_text(
                        token_ids[:, :width].expand(rows, -1),
                        token_mask[:, :width].expand(rows, -1),
                        [width] * rows,
                    )
                else:
                    pass
        else:
            pass
        self.encode_speaker(
            torch.zeros(1, size, self.config.latent_dim, device=device, dtype=dtype),
            token_mask,
            [size],
        )
        self.encode_prefix(
            torch.zeros(1, size, self.config.latent_dim, device=device, dtype=dtype),
            token_mask,
            [size],
        )
        heads = self.config.num_heads
        head_dim = self.config.model_dim // heads
        pool = torch.zeros(size, 1, heads, head_dim, device=device, dtype=dtype)
        context = PagedContext(
            key_pool=pool,
            value_pool=pool,
            page_tables=torch.zeros(1, 1, size, dtype=torch.int32, device=device),
            page_counts=torch.full((1,), size, dtype=torch.int32, device=device),
            query_starts=torch.tensor([0, size], dtype=torch.int32, device=device),
            token_rows=torch.zeros(size, dtype=torch.int32, device=device),
            token_frames=torch.arange(size, dtype=torch.int32, device=device),
            token_positions=torch.arange(size, dtype=torch.int32, device=device),
            max_query_length=size,
            frames_start=0,
            kernels=flash_kernels(device, dtype),
        )
        paged_attention(pool.view(size, heads, head_dim), context, 0)

    def use_fp8(self, min_rows: int) -> None:
        """Run the diffusion transformer's projections in FP8 for steps of at least min_rows packed frames; call after fuse."""
        for block in self.blocks:
            block.use_fp8(min_rows)

    def fuse(self) -> None:
        """Fuse projections that share an input; call after the weights are loaded."""
        for module in self.modules():
            if isinstance(module, SwiGLU | JointAttention):
                module.fuse()
            else:
                pass
        # note (XXXXRT666): each condition is projected for all blocks by one GEMM for keys and one for values; per block they were 12 times as many small launches
        attentions = [block.attention for block in self.blocks]
        for name in CONTEXT_NAMES:
            weights = []
            for prefix in ("wk", "wv"):
                projections = [
                    attention.get_submodule(f"{prefix}_{name}")
                    for attention in attentions
                ]
                fused = torch.cat([projection.weight for projection in projections])
                rows = projections[0].weight.shape[0]
                for index, projection in enumerate(projections):
                    projection.weight = nn.Parameter(
                        fused[index * rows : (index + 1) * rows], requires_grad=False
                    )
                weights.append(fused)
            self.context_weights[name] = (weights[0], weights[1])
        self.context_key_norm = torch.stack(
            [attention.k_norm.weight.detach() for attention in attentions]
        ).to(self.in_proj.weight.dtype)

    def step_modulations(
        self, flow_times: torch.Tensor, interval_lengths: torch.Tensor | None
    ) -> torch.Tensor:
        """Modulation table (layers, T, 6, model_dim) for T steps; it depends only on the schedule, so a sampler builds it once per step count."""
        dtype = self.in_proj.weight.dtype
        embedding = timestep_embedding(flow_times, self.config.timestep_embed_dim)
        condition = self.cond_module(embedding.to(dtype))
        if self.delta_cond_module is not None:
            assert interval_lengths is not None
            interval = timestep_embedding(
                interval_lengths, self.config.timestep_embed_dim
            )
            condition = condition + self.delta_cond_module(interval.to(dtype))
        else:
            pass
        return torch.stack([block.modulation(condition) for block in self.blocks])

    def rotary(self, frame_count: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Rotary tables (frames, heads, head_dim) of frame positions from 0; a continuation's target frames start after its preceding audio."""
        if self.rotary_cache is None or self.rotary_cache[0].shape[0] < frame_count:
            self.rotary_cache = rotary_tables(
                max(frame_count, self.config.max_clip_frames),
                self.config.num_heads,
                self.config.model_dim // self.config.num_heads,
                self.in_proj.weight.dtype,
                self.in_proj.weight.device,
            )
        else:
            pass
        cos, sin = self.rotary_cache
        return cos[:frame_count], sin[:frame_count]

    def velocity(
        self,
        noisy_latents: torch.Tensor,
        modulation: torch.Tensor,
        context: PagedContext,
    ) -> torch.Tensor:
        """Velocity (N, latent_dim) in float32 for packed target frames; modulation is (layers, R, 6, model_dim)."""
        rotary = self.rotary(self.config.max_clip_frames)
        hidden_states = self.in_proj(noisy_latents.to(self.in_proj.weight.dtype))
        residual = None
        for index, block in enumerate(self.blocks):
            residual = block(
                hidden_states, residual, modulation[index], rotary, context, index
            )
        if residual is not None:
            residual.apply(hidden_states, context.token_rows)
        else:
            pass
        return self.out_proj(self.out_norm(hidden_states)).float()
