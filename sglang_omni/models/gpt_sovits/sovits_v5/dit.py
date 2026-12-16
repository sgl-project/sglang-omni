# SPDX-License-Identifier: Apache-2.0
"""Diffusion transformer that predicts the flow-matching velocity of SoVITS V5 mel frames."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.attention.varlen import varlen_attn

from sglang_omni.models.gpt_sovits.attention import CUDNN_ATTENTION_OFF
from sglang_omni.models.gpt_sovits.sovits_v5.block_cache import BlockCache
from sglang_omni.models.gpt_sovits.sovits_v5.dit_embeddings import (
    InputEmbedding,
    TextEmbedding,
    TimestepEmbedding,
)
from sglang_omni.models.gpt_sovits.sovits_v5.mel import MEL_CHANNELS
from sglang_omni.platforms import current_platform

if current_platform.is_cuda():
    import triton
    import triton.language as tl
    from sglang.kernels.ops.attention.flash_attention import flash_attn_varlen_func
else:
    pass

TEXT_CHANNELS = 512
HIDDEN_CHANNELS = 1024
BLOCK_COUNT = 22
HEAD_COUNT = 16
HEAD_CHANNELS = 64
FEED_FORWARD_MULTIPLIER = 2
TEXT_CONVOLUTION_LAYERS = 4
TEXT_CONVOLUTION_MULTIPLIER = 2
ROTARY_BASE = 10000.0
ROTARY_TILE_FRAMES = 8
FP16_EDGE_BLOCKS = 2
FP8_DTYPE = torch.float8_e4m3fn
FP8_MAX = torch.finfo(FP8_DTYPE).max
LAYER_NORM_EPSILON = 1e-6
BLOCK_MODULATION_COUNT = 6
FINAL_MODULATION_COUNT = 2

# note (XXXXRT666): eager SDPA takes a boolean [rows, frames, 1] mask, captured attention takes offsets and used key lengths
AttentionLayout = torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None


def compute_rotary_phases(frame_count: int, device: torch.device) -> torch.Tensor:
    """Unit complex rotations [frames, head channels / 2] of frames 0 to frame_count - 1 for one head."""
    inverse_frequencies = 1.0 / (
        ROTARY_BASE ** (torch.arange(0, HEAD_CHANNELS, 2).float() / HEAD_CHANNELS)
    )
    # note (XXXXRT666): the checkpoint stores these frequencies in fp16 and inference has always used the rounded values
    inverse_frequencies = inverse_frequencies.half().float().to(device)
    positions = torch.arange(frame_count, device=device).float()
    angles = positions[:, None] * inverse_frequencies[None, :]
    return torch.polar(torch.ones_like(angles), angles)


def apply_rotary(projected: torch.Tensor, rotary_phases: torch.Tensor) -> None:
    """Rotate in place adjacent channel pairs of the leading head channels of the query and key in a fused [batch, frames, 3 * inner] projection."""
    rotary_channels = 2 * rotary_phases.shape[-1]
    leading_channels = projected.unflatten(-1, (3, -1))[:, :, :2, :rotary_channels]
    pairs = torch.view_as_complex(leading_channels.float().unflatten(-1, (-1, 2)))
    leading_channels.copy_(
        torch.view_as_real(pairs * rotary_phases[:, None]).flatten(-2)
    )


@dataclass(frozen=True, kw_only=True)
class StepModulations:
    """Adaptive layer norm vectors of every Euler step: blocks [steps, blocks, 6, hidden] and final [steps, 2, hidden], with 1 already added to each scale."""

    blocks: torch.Tensor
    final: torch.Tensor


class AdaptiveModulation(nn.Module):
    """Timestep embedding to the shift, scale and gate vectors of an adaptive layer norm."""

    def __init__(self, hidden_channels: int, modulation_count: int) -> None:
        super().__init__()
        self.linear = nn.Linear(hidden_channels, hidden_channels * modulation_count)

    def forward(self, timestep_embedding: torch.Tensor) -> torch.Tensor:
        return self.linear(F.silu(timestep_embedding))


def modulated_layer_norm(
    hidden_states: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor
) -> torch.Tensor:
    """Layer norm of [batch, frames, channels] scaled by scale (1 already added) and shifted by shift, both [channels]."""
    return F.layer_norm(
        hidden_states,
        hidden_states.shape[-1:],
        weight=scale,
        bias=shift,
        eps=LAYER_NORM_EPSILON,
    )


if current_platform.is_cuda():

    @triton.jit
    def rotary_kernel(
        projected: tl.tensor,
        phases: tl.tensor,
        FRAMES: tl.constexpr,
        WIDTH: tl.constexpr,
        HEAD: tl.constexpr,
        TILE: tl.constexpr,
    ) -> None:
        batch = tl.program_id(1)
        elements = tl.arange(0, TILE * HEAD * 2)
        frames = tl.program_id(0) * TILE + elements // (HEAD * 2)
        channel = elements % HEAD
        # note (XXXXRT666): the checkpoint rotates just the first Q and K heads, so leave V and the rest of each projection in place.
        offsets = (
            (batch * FRAMES + frames) * (WIDTH * 3)
            + (elements // HEAD % 2) * WIDTH
            + channel
        )
        valid = frames < FRAMES
        values = tl.load(projected + offsets, mask=valid, other=0.0).to(tl.float32)
        angles = tl.load(phases + frames * HEAD + channel, mask=valid, other=0.0)
        real, imag = tl.split(tl.reshape(values, (TILE * HEAD, 2)))
        cosine, sine = tl.split(tl.reshape(angles, (TILE * HEAD, 2)))
        rotated = tl.join(real * cosine - imag * sine, real * sine + imag * cosine)
        tl.store(
            projected + offsets, tl.reshape(rotated, (TILE * HEAD * 2,)), mask=valid
        )

    @triton.jit
    def gated_layer_norm_kernel(
        residual: tl.tensor,
        update: tl.tensor,
        gate: tl.tensor,
        scale: tl.tensor,
        shift: tl.tensor,
        output: tl.tensor,
        normalized: tl.tensor,
        WIDTH: tl.constexpr,
        EPSILON: tl.constexpr,
    ) -> None:
        columns = tl.arange(0, WIDTH)
        offsets = tl.program_id(0) * WIDTH + columns
        skip = tl.load(residual + offsets).to(tl.float32)
        delta = tl.load(update + offsets).to(tl.float32)
        gain = tl.load(gate + columns).to(tl.float32)
        # note (XXXXRT666): the next normalization sees the same rounded residual that the skip path retains.
        values = (skip + gain * delta).to(tl.float16)
        tl.store(output + offsets, values)
        rounded = values.to(tl.float32)
        centered = rounded - tl.sum(rounded, axis=0) / WIDTH
        inverse_std = tl.rsqrt(tl.sum(centered * centered, axis=0) / WIDTH + EPSILON)
        weight = tl.load(scale + columns).to(tl.float32)
        bias = tl.load(shift + columns).to(tl.float32)
        tl.store(normalized + offsets, centered * inverse_std * weight + bias)

else:
    pass


def gated_layer_norm(
    residual: torch.Tensor,
    update: torch.Tensor,
    gate: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    *,
    fp8: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Update each contiguous FP16 graph row and normalize it for the next projection."""
    output = torch.empty_like(residual)
    normalized = torch.empty_like(residual, dtype=FP8_DTYPE if fp8 else residual.dtype)
    gated_layer_norm_kernel[(residual.numel() // HIDDEN_CHANNELS,)](
        residual,
        update,
        gate,
        scale,
        shift,
        output,
        normalized,
        HIDDEN_CHANNELS,
        LAYER_NORM_EPSILON,
        num_warps=4,
    )
    return output, normalized


class SelfAttention(nn.Module):
    """Bidirectional multi-head attention with rotary positions."""

    def __init__(self, hidden_channels: int) -> None:
        super().__init__()
        inner_channels = HEAD_COUNT * HEAD_CHANNELS
        self.to_q = nn.Linear(hidden_channels, inner_channels)
        self.to_k = nn.Linear(hidden_channels, inner_channels)
        self.to_v = nn.Linear(hidden_channels, inner_channels)
        self.to_out = nn.ModuleList([nn.Linear(inner_channels, hidden_channels)])
        self.fused_projection: tuple[torch.Tensor, torch.Tensor] | None = None
        self.fp8_projection: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = (
            None
        )

    @torch.no_grad()
    def fuse_projections(self, *, fp8: bool = False) -> None:
        """Back to_q, to_k and to_v by one weight and bias, so one GEMM projects all three."""
        weight = torch.cat((self.to_q.weight, self.to_k.weight, self.to_v.weight))
        bias = torch.cat((self.to_q.bias, self.to_k.bias, self.to_v.bias))
        for linear, linear_weight, linear_bias in zip(
            (self.to_q, self.to_k, self.to_v),
            weight.chunk(3),
            bias.chunk(3),
            strict=True,
        ):
            linear.weight.data = linear_weight
            linear.bias.data = linear_bias
        self.fused_projection = (weight, bias)
        self.fp8_projection = None
        if fp8:
            # note (XXXXRT666): the modulated attention input stays within the E4M3 range on V5turbo and V5dev (max bound <= 118 across 1-128 steps). Round it in the preceding norm and scale only the weights.
            scale = (weight.abs().amax().float().view(1) / FP8_MAX).clamp_min(
                torch.finfo(torch.float32).tiny
            )
            quantized = (weight.float() / scale).clamp_(-FP8_MAX, FP8_MAX).to(FP8_DTYPE)
            self.fp8_projection = (quantized.t(), torch.ones_like(scale), scale)
        else:
            pass

    def forward(
        self,
        hidden_states: torch.Tensor,
        rotary_phases: torch.Tensor,
        attention_layout: AttentionLayout = None,
    ) -> torch.Tensor:
        # note (XXXXRT666): a dtype or device change replaces to_q's weight, which leaves the fused copy stale
        if (
            self.fused_projection is None
            or self.fused_projection[0].data_ptr() != self.to_q.weight.data_ptr()
        ):
            self.fuse_projections()
        else:
            pass
        assert self.fused_projection is not None
        batch, frames, _ = hidden_states.shape
        if hidden_states.dtype == FP8_DTYPE:
            assert self.fp8_projection is not None
            weight, input_scale, weight_scale = self.fp8_projection
            projected = (
                torch._scaled_mm(  # noqa: SLF001  # leading-underscore: PyTorch API
                    hidden_states.flatten(0, 1),
                    weight,
                    scale_a=input_scale,
                    scale_b=weight_scale,
                    bias=self.fused_projection[1],
                    out_dtype=torch.float16,
                    use_fast_accum=True,
                ).view(batch, frames, -1)
            )
        else:
            projected = F.linear(hidden_states, *self.fused_projection)
        if not isinstance(attention_layout, tuple):
            apply_rotary(projected, rotary_phases)
            query, key, value = (
                projected.view(batch, frames, 3, HEAD_COUNT, HEAD_CHANNELS)
                .permute(2, 0, 3, 1, 4)
                .unbind()
            )
            key_mask = (
                attention_layout.transpose(1, 2).unsqueeze(1)
                if attention_layout is not None
                else None
            )
            attended = F.scaled_dot_product_attention(
                query, key, value, attn_mask=key_mask
            )
            attended = attended.transpose(1, 2).reshape(batch, frames, -1)
        else:
            offsets, valid_frames = attention_layout
            grid = (triton.cdiv(frames, ROTARY_TILE_FRAMES), batch)
            rotary_kernel[grid](
                projected,
                torch.view_as_real(rotary_phases),
                frames,
                projected.shape[-1] // 3,
                HEAD_CHANNELS,
                ROTARY_TILE_FRAMES,
            )
            query, key, value = projected.view(-1, 3, HEAD_COUNT, HEAD_CHANNELS).unbind(
                1
            )
            # note (XXXXRT666): a different voice can change the number of cache misses. Keep the attention backend fixed when the replay shrinks.
            attention = (
                flash_attn_varlen_func
                if current_platform.supports_paged_fa3(query.device)
                else varlen_attn
            )
            attended = attention(
                query,
                key,
                value,
                offsets,
                offsets,
                frames,
                frames,
                seqused_k=valid_frames,
                num_splits=1,
            ).view(batch, frames, -1)
        return self.to_out[0](attended)


class FeedForward(nn.Module):
    """Two-layer tanh-GELU MLP over the channel axis."""

    def __init__(self, hidden_channels: int, inner_channels: int) -> None:
        super().__init__()
        # note (XXXXRT666): the identity holds index 1 (training dropout) so the keys stay ff.0.0 and ff.2
        self.ff = nn.Sequential(
            nn.Sequential(
                nn.Linear(hidden_channels, inner_channels),
                nn.GELU(approximate="tanh"),
            ),
            nn.Identity(),
            nn.Linear(inner_channels, hidden_channels),
        )

    def forward(
        self, hidden_states: torch.Tensor, *, fuse_gelu: bool = False
    ) -> torch.Tensor:
        if fuse_gelu:
            (up, _activation), _dropout, down = self.ff
            # note (XXXXRT666): the cuBLASLt epilogue combines bias and tanh GELU without writing the pre-activation.
            activated = torch._addmm_activation(  # noqa: SLF001  # leading-underscore: PyTorch API
                up.bias, hidden_states.flatten(0, 1), up.weight.t(), use_gelu=True
            )
            return down(activated).view_as(hidden_states)
        else:
            return self.ff(hidden_states)


class DiffusionTransformerBlock(nn.Module):
    """Pre-norm attention and MLP, each shifted, scaled and gated by the timestep embedding."""

    def __init__(self, hidden_channels: int) -> None:
        super().__init__()
        self.attn_norm = AdaptiveModulation(hidden_channels, BLOCK_MODULATION_COUNT)
        self.attn = SelfAttention(hidden_channels)
        self.ff = FeedForward(
            hidden_channels, hidden_channels * FEED_FORWARD_MULTIPLIER
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        modulation: torch.Tensor,
        rotary_phases: torch.Tensor,
        attention_layout: AttentionLayout = None,
    ) -> torch.Tensor:
        """hidden_states [batch, frames, hidden] through the block at one step's modulation [6, hidden] from StepModulations."""
        (
            attention_shift,
            attention_scale,
            attention_gate,
            feed_forward_shift,
            feed_forward_scale,
            feed_forward_gate,
        ) = modulation.unbind()
        attended = self.attn(
            modulated_layer_norm(hidden_states, attention_scale, attention_shift),
            rotary_phases,
            attention_layout,
        )
        hidden_states = torch.addcmul(hidden_states, attention_gate, attended)
        transformed = self.ff(
            modulated_layer_norm(hidden_states, feed_forward_scale, feed_forward_shift),
            fuse_gelu=isinstance(attention_layout, tuple),
        )
        return torch.addcmul(hidden_states, feed_forward_gate, transformed)


class DiffusionTransformer(nn.Module):
    """Velocity of noisy mel frames given the flow time and a per-sample projected condition."""

    def __init__(self) -> None:
        super().__init__()
        self.time_embed = TimestepEmbedding(HIDDEN_CHANNELS)
        self.text_embed = TextEmbedding(
            TEXT_CHANNELS, TEXT_CONVOLUTION_LAYERS, TEXT_CONVOLUTION_MULTIPLIER
        )
        self.input_embed = InputEmbedding(MEL_CHANNELS, TEXT_CHANNELS, HIDDEN_CHANNELS)
        self.transformer_blocks = nn.ModuleList(
            [DiffusionTransformerBlock(HIDDEN_CHANNELS) for _ in range(BLOCK_COUNT)]
        )
        self.norm_out = AdaptiveModulation(HIDDEN_CHANNELS, FINAL_MODULATION_COUNT)
        self.proj_out = nn.Linear(HIDDEN_CHANNELS, MEL_CHANNELS)

    @torch.no_grad()
    def fuse_projections(self, *, fp8: bool = False) -> None:
        """Fuse each block's query, key and value projections at load, so no request pays for it."""
        for index, block in enumerate(self.transformer_blocks):
            middle = (
                FP16_EDGE_BLOCKS
                <= index
                < len(self.transformer_blocks) - FP16_EDGE_BLOCKS
            )
            block.attn.fuse_projections(fp8=fp8 and middle)

    @torch.no_grad()
    def step_modulations(
        self, flow_steps: int, device: torch.device
    ) -> StepModulations:
        """The modulations of the flow_steps Euler steps at flow times step / flow_steps, computed once per sampling run."""
        step_size = 1 / flow_steps
        timesteps = torch.tensor(
            [step * step_size for step in range(flow_steps)],
            dtype=torch.float32,
            device=device,
        )
        timestep_embedding = self.time_embed(timesteps)
        blocks = torch.stack(
            [block.attn_norm(timestep_embedding) for block in self.transformer_blocks],
            dim=1,
        ).unflatten(-1, (BLOCK_MODULATION_COUNT, -1))
        # note (XXXXRT666): rows 1 and 4 are the attention and feed-forward scales, row 0 of the final pair is its scale
        blocks[:, :, 1::3] += 1
        final = self.norm_out(timestep_embedding).unflatten(
            -1, (FINAL_MODULATION_COUNT, -1)
        )
        final[:, 0] += 1
        return StepModulations(blocks=blocks, final=final)

    def project_condition(
        self,
        padded_prompt_mel: torch.Tensor,
        conditioning: torch.Tensor,
        *,
        with_unconditional: bool,
        valid_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        """Per-sample projection [batch, frames, hidden] of the prompt mel and the content conditioning.

        padded_prompt_mel is [batch, frames, mel], zero past the prompt; conditioning is [batch, frames, text]. with_unconditional appends a second batch whose prompt mel is zeroed, for classifier-free guidance.
        """
        text_embedding = self.text_embed(conditioning, valid_mask)
        projected_condition = self.input_embed.project_condition(
            padded_prompt_mel, text_embedding
        )
        if with_unconditional:
            unconditional_projection = self.input_embed.project_condition(
                torch.zeros_like(padded_prompt_mel), text_embedding
            )
            projected_condition = torch.cat(
                (projected_condition, unconditional_projection)
            )
        else:
            pass
        return projected_condition

    def run_blocks(
        self,
        hidden_states: torch.Tensor,
        block_modulations: torch.Tensor,
        rotary_phases: torch.Tensor,
        attention_layout: AttentionLayout = None,
    ) -> torch.Tensor:
        for block, modulation in zip(
            self.transformer_blocks, block_modulations, strict=True
        ):
            hidden_states = block(
                hidden_states, modulation, rotary_phases, attention_layout
            )
        return hidden_states

    @CUDNN_ATTENTION_OFF
    def forward(
        self,
        noisy_mel: torch.Tensor,
        block_modulations: torch.Tensor,
        final_modulation: torch.Tensor,
        projected_condition: torch.Tensor,
        rotary_phases: torch.Tensor,
        block_cache: BlockCache | None = None,
        block_graph: DiTBlockGraph | None = None,
        valid_mask: torch.Tensor | None = None,
        valid_frames: torch.Tensor | None = None,
        *,
        condition_prepared: bool = False,
    ) -> torch.Tensor:
        """Noisy mel [batch, frames, mel] to velocity [rows, frames, mel] at one step's modulations from StepModulations; block_cache may skip middle blocks.

        projected_condition [rows, frames, hidden] holds rows / batch condition copies (conditional, then unconditional) that share noisy_mel.
        """
        if block_cache is None and block_graph is not None and block_graph.is_full_step:
            return block_graph.replay_step(
                noisy_mel,
                block_modulations,
                final_modulation,
                None if condition_prepared else projected_condition,
                valid_frames,
                valid_mask,
                active_rows=projected_condition.shape[0],
            )
        else:
            pass
        hidden_states = self.input_embed(noisy_mel, projected_condition, valid_mask)
        if block_cache is not None:
            hidden_states = block_cache.run_blocks(
                self.transformer_blocks,
                hidden_states,
                block_modulations,
                rotary_phases,
                valid_mask,
                valid_frames,
            )
        elif block_graph is not None:
            hidden_states = block_graph.replay(
                hidden_states, block_modulations, valid_frames
            )
        else:
            hidden_states = self.run_blocks(
                hidden_states, block_modulations, rotary_phases, valid_mask
            )
        scale, shift = final_modulation.unbind()
        return self.proj_out(modulated_layer_norm(hidden_states, scale, shift))


def run_full_step_graph(
    model: DiffusionTransformer,
    noisy_mel: torch.Tensor,
    projected_condition: torch.Tensor,
    valid_mask: torch.Tensor,
    block_modulations: torch.Tensor,
    final_modulation: torch.Tensor,
    rotary_phases: torch.Tensor,
    attention_layout: tuple[torch.Tensor, torch.Tensor],
    velocity_output: torch.Tensor,
) -> None:
    """Run InputEmbedding, all transformer blocks, final modulated norm and proj_out inside one CUDA graph."""
    hidden_states = model.input_embed(noisy_mel, projected_condition, valid_mask)
    blocks = model.transformer_blocks
    normalized = modulated_layer_norm(
        hidden_states, block_modulations[0, 1], block_modulations[0, 0]
    )
    for index, block in enumerate(blocks):
        _, _, gate, shift, scale, feed_forward_gate = block_modulations[index].unbind()
        attended = block.attn(normalized, rotary_phases, attention_layout)
        hidden_states, normalized = gated_layer_norm(
            hidden_states, attended, gate, scale, shift
        )
        transformed = block.ff(normalized, fuse_gelu=True)
        if index + 1 == len(blocks):
            final_scale, final_shift = final_modulation.unbind()
            _, normalized = gated_layer_norm(
                hidden_states,
                transformed,
                feed_forward_gate,
                final_scale,
                final_shift,
            )
            velocity_output.copy_(model.proj_out(normalized))
        else:
            hidden_states, normalized = gated_layer_norm(
                hidden_states,
                transformed,
                feed_forward_gate,
                block_modulations[index + 1, 1],
                block_modulations[index + 1, 0],
                fp8=blocks[index + 1].attn.fp8_projection is not None,
            )


def run_graph_blocks(
    blocks: nn.ModuleList,
    workspace: torch.Tensor,
    block_modulations: torch.Tensor,
    rotary_phases: torch.Tensor,
    attention_layout: tuple[torch.Tensor, torch.Tensor],
) -> None:
    """Run a nonempty block range, writing the last residual back to the input buffer."""
    hidden_states = workspace
    # note (XXXXRT666): during graph capture the MLP residual can share a launch with the next block's attention normalization.
    normalized = modulated_layer_norm(
        hidden_states, block_modulations[0, 1], block_modulations[0, 0]
    )
    for index, block in enumerate(blocks):
        _, _, gate, shift, scale, feed_forward_gate = block_modulations[index].unbind()
        attended = block.attn(normalized, rotary_phases, attention_layout)
        hidden_states, normalized = gated_layer_norm(
            hidden_states, attended, gate, scale, shift
        )
        transformed = block.ff(normalized, fuse_gelu=True)
        if index + 1 == len(blocks):
            torch.addcmul(hidden_states, feed_forward_gate, transformed, out=workspace)
        else:
            hidden_states, normalized = gated_layer_norm(
                hidden_states,
                transformed,
                feed_forward_gate,
                block_modulations[index + 1, 1],
                block_modulations[index + 1, 0],
                fp8=blocks[index + 1].attn.fp8_projection is not None,
            )


class DiTBlockGraph:
    """Fixed-capacity full-step or block-range CUDA graph for a batch of guided or unguided sentences."""

    @torch.inference_mode()
    def __init__(
        self,
        model: DiffusionTransformer,
        workspace: torch.Tensor,
        *,
        stream: torch.cuda.Stream,
        pool: tuple[int, int],
        block_range: slice = slice(None),
        mel_workspace: torch.Tensor | None = None,
        velocity_workspace: torch.Tensor | None = None,
        mask_workspace: torch.Tensor | None = None,
    ) -> None:
        blocks = model.transformer_blocks[block_range]
        weight = model.proj_out.weight
        self.hidden_states = workspace
        rows, frames, _ = workspace.shape
        self.is_full_step = block_range == slice(None)
        self.modulations = weight.new_zeros(
            len(blocks), BLOCK_MODULATION_COUNT, HIDDEN_CHANNELS
        )
        self.offsets = (
            torch.arange(rows + 1, device=weight.device, dtype=torch.int32) * frames
        )
        self.valid_frames = torch.full(
            (rows,), frames, device=weight.device, dtype=torch.int32
        )
        self.rotary_phases = compute_rotary_phases(frames, weight.device)
        if self.is_full_step:
            self.noisy_mel: torch.Tensor | None = (
                weight.new_zeros(rows, frames, MEL_CHANNELS)
                if mel_workspace is None
                else mel_workspace[: rows * frames].view(rows, frames, MEL_CHANNELS)
            )
            self.velocity: torch.Tensor | None = (
                weight.new_zeros(rows, frames, MEL_CHANNELS)
                if velocity_workspace is None
                else velocity_workspace[: rows * frames].view(
                    rows, frames, MEL_CHANNELS
                )
            )
            self.valid_mask: torch.Tensor | None = (
                weight.new_ones(rows, frames, 1)
                if mask_workspace is None
                else mask_workspace[: rows * frames].view(rows, frames, 1)
            )
            self.final_modulation: torch.Tensor | None = weight.new_zeros(
                FINAL_MODULATION_COUNT, HIDDEN_CHANNELS
            )
            assert (
                self.noisy_mel is not None
                and self.velocity is not None
                and self.valid_mask is not None
                and self.final_modulation is not None
            )

            def run() -> None:
                assert (
                    self.noisy_mel is not None
                    and self.valid_mask is not None
                    and self.final_modulation is not None
                    and self.velocity is not None
                )
                run_full_step_graph(
                    model,
                    self.noisy_mel,
                    self.hidden_states,
                    self.valid_mask,
                    self.modulations,
                    self.final_modulation,
                    self.rotary_phases,
                    (self.offsets, self.valid_frames),
                    self.velocity,
                )

        else:
            self.noisy_mel = None
            self.velocity = None
            self.valid_mask = None
            self.final_modulation = None

            def run() -> None:
                run_graph_blocks(
                    blocks,
                    self.hidden_states,
                    self.modulations,
                    self.rotary_phases,
                    (self.offsets, self.valid_frames),
                )

        stream.wait_stream(torch.cuda.current_stream(weight.device))
        with torch.cuda.stream(stream):
            run()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(
            self.graph, stream=stream, pool=pool, capture_error_mode="thread_local"
        ):
            run()

    def prepare_step(
        self,
        projected_condition: torch.Tensor,
        valid_frames: torch.Tensor | None,
        valid_mask: torch.Tensor | None,
    ) -> None:
        """Stage condition and padding masks once before the Euler step loop."""
        assert self.valid_mask is not None
        active_rows, active_frames, _ = projected_condition.shape
        capacity_rows, capacity_frames, _ = self.hidden_states.shape
        self.hidden_states[:active_rows, :active_frames].copy_(projected_condition)
        if valid_frames is None:
            self.valid_frames[:active_rows].fill_(active_frames)
        else:
            self.valid_frames[:active_rows].copy_(valid_frames)
        if active_rows < capacity_rows:
            self.valid_frames[active_rows:].fill_(capacity_frames)
        else:
            pass
        if (
            valid_mask is None
            and active_rows == capacity_rows
            and active_frames == capacity_frames
        ):
            self.valid_mask.fill_(1.0)
        else:
            self.valid_mask.zero_()
            if valid_mask is None:
                self.valid_mask[:active_rows, :active_frames].fill_(1.0)
            else:
                self.valid_mask[:active_rows, :active_frames].copy_(valid_mask)

    def replay_step(
        self,
        noisy_mel: torch.Tensor,
        block_modulations: torch.Tensor,
        final_modulation: torch.Tensor,
        projected_condition: torch.Tensor | None,
        valid_frames: torch.Tensor | None,
        valid_mask: torch.Tensor | None,
        *,
        active_rows: int,
    ) -> torch.Tensor:
        """Replay InputEmbedding, all blocks, final norm and proj_out in one graph launch."""
        assert (
            self.noisy_mel is not None
            and self.final_modulation is not None
            and self.velocity is not None
        )
        if projected_condition is not None:
            self.prepare_step(projected_condition, valid_frames, valid_mask)
        else:
            pass
        batch, frames, _ = noisy_mel.shape
        if batch == active_rows:
            self.noisy_mel[:active_rows, :frames].copy_(noisy_mel)
        else:
            self.noisy_mel[:active_rows, :frames].view(
                2, batch, frames, MEL_CHANNELS
            ).copy_(noisy_mel.unsqueeze(0))
        self.modulations.copy_(block_modulations)
        self.final_modulation.copy_(final_modulation)
        self.graph.replay()
        return self.velocity[:active_rows, :frames]

    def replay(
        self,
        hidden_states: torch.Tensor,
        modulations: torch.Tensor,
        valid_frames: torch.Tensor | None,
    ) -> torch.Tensor:
        # note (XXXXRT666): pad after the position convolutions, then exclude the padded keys at every layer so they cannot affect valid frames
        rows, frames, _ = hidden_states.shape
        self.hidden_states[:rows, :frames].copy_(hidden_states)
        self.hidden_states[:rows, frames:].zero_()
        self.hidden_states[rows:].zero_()
        if valid_frames is None:
            self.valid_frames[:rows].fill_(frames)
        else:
            self.valid_frames[:rows].copy_(valid_frames)
        self.modulations.copy_(modulations)
        self.graph.replay()
        return self.hidden_states[:rows, :frames]
