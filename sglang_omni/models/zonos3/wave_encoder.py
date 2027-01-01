# SPDX-License-Identifier: Apache-2.0
"""Encode a whole Zonos3 context clip into frame-major waveform latents."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from pydantic import BaseModel, Field, NonNegativeInt, PositiveInt
from safetensors import safe_open
from torch import nn
from torchaudio.transforms import Resample

from sglang_omni.models.zonos3.reference_compression import rotate_pairs

QUERY_BLOCK_TOKENS = 256
BLOCKS_PER_PASS = 64
ROTATION_PERIOD = 10000.0
LEADING_SILENT_FRAMES = 1
TRAILING_SILENT_FRAMES = 2


class ResampleLayout(BaseModel):
    lowpass_filter_width: PositiveInt
    rolloff: float


class WaveStageLayout(BaseModel):
    prefix: str
    heads: PositiveInt
    context: PositiveInt
    merge_after: PositiveInt


class WaveLayout(BaseModel):
    sample_rate: PositiveInt
    internal_sample_rate: PositiveInt
    frame_samples: PositiveInt
    internal_frame_samples: PositiveInt
    patch_samples: PositiveInt
    lookahead: NonNegativeInt
    resample: ResampleLayout
    stages: list[WaveStageLayout] = Field(min_length=1)


class WaveLayer(nn.Module):
    """Local self-attention with a fixed number of lookahead tokens."""

    def __init__(
        self, width: int, feedforward_width: int, stage: WaveStageLayout, lookahead: int
    ) -> None:
        super().__init__()
        self.heads = stage.heads
        self.head_width = width // stage.heads
        self.context = stage.context
        self.lookahead = lookahead
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.attention_out = nn.Linear(width, width, bias=False)
        self.ffn = nn.Sequential(
            nn.Linear(width, feedforward_width, bias=False),
            nn.GELU(),
            nn.Identity(),  # note (gabrielclark3330): The checkpoint reserves index 2 for dropout.
            nn.Linear(feedforward_width, width, bias=False),
        )
        self.attention_scale = nn.Parameter(torch.empty(width))
        self.ffn_scale = nn.Parameter(torch.empty(width))

        self.left_tokens = self.context - 1
        self.window_tokens = QUERY_BLOCK_TOKENS + self.left_tokens + self.lookahead
        positions = torch.arange(self.window_tokens, dtype=torch.float64)
        frequencies = torch.exp(
            torch.arange(self.head_width // 2, dtype=torch.float64)
            * (-math.log(ROTATION_PERIOD) * 2 / self.head_width)
        )
        phases = torch.outer(positions, frequencies).unsqueeze(1)
        self.register_buffer("cosines", phases.cos().float(), persistent=False)
        self.register_buffer("sines", phases.sin().float(), persistent=False)
        distances = (
            torch.arange(QUERY_BLOCK_TOKENS)[:, None] + self.left_tokens - positions
        )
        self.register_buffer(
            "in_band",
            (distances >= -self.lookahead) & (distances < self.context),
            persistent=False,
        )
        self.register_buffer("diagonal", distances == 0, persistent=False)

    def attend(self, tokens: torch.Tensor, start: int, stop: int) -> torch.Tensor:
        """Share a padded key/value window across each block of queries."""
        query_count = stop - start
        block_count = math.ceil(query_count / QUERY_BLOCK_TOKENS)
        padded_queries = block_count * QUERY_BLOCK_TOKENS
        window_start = max(0, start - self.left_tokens)
        window_stop = min(len(tokens), stop + self.lookahead)
        window = tokens[window_start:window_stop]
        query, key, value = (
            self.qkv(self.norm1(window))
            .view(len(window), 3, self.heads, self.head_width)
            .unbind(1)
        )
        query_offset = start - window_start
        left_padding = self.left_tokens - query_offset
        padded_count = padded_queries + self.left_tokens + self.lookahead
        right_padding = padded_count - len(window) - left_padding

        def blocks(states: torch.Tensor) -> torch.Tensor:
            return (
                F.pad(states, (0, 0, 0, 0, left_padding, right_padding))
                .unfold(0, self.window_tokens, QUERY_BLOCK_TOKENS)
                .permute(0, 3, 1, 2)
            )

        queries = F.pad(
            query[query_offset : query_offset + query_count],
            (0, 0, 0, 0, 0, padded_queries - query_count),
        ).view(block_count, QUERY_BLOCK_TOKENS, self.heads, self.head_width)
        query_positions = slice(self.left_tokens, self.left_tokens + QUERY_BLOCK_TOKENS)
        queries = rotate_pairs(
            queries, self.cosines[query_positions], self.sines[query_positions]
        )
        keys = rotate_pairs(blocks(key), self.cosines, self.sines)
        valid = torch.zeros(padded_count, dtype=torch.bool, device=tokens.device)
        valid[left_padding : left_padding + len(window)] = True
        valid_keys = valid.unfold(0, self.window_tokens, QUERY_BLOCK_TOKENS)
        # note (gabrielclark3330): Keep one key for padded queries so no softmax row is empty.
        mask = (self.in_band & valid_keys[:, None]) | self.diagonal
        attended = F.scaled_dot_product_attention(
            queries.transpose(1, 2),
            keys.transpose(1, 2),
            blocks(value).transpose(1, 2),
            attn_mask=mask[:, None],
        )
        return self.attention_out(
            attended.transpose(1, 2).reshape(-1, tokens.shape[1])[:query_count]
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        tokens_per_pass = BLOCKS_PER_PASS * QUERY_BLOCK_TOKENS
        outputs: list[torch.Tensor] = []
        for start in range(0, len(tokens), tokens_per_pass):
            stop = min(len(tokens), start + tokens_per_pass)
            residual = tokens[start:stop] + self.attention_scale * self.attend(
                tokens, start, stop
            )
            outputs.append(residual + self.ffn_scale * self.ffn(self.norm2(residual)))
        return torch.cat(outputs)


class WaveStage(nn.Module):
    """Apply transformer layers at one token rate, then merge adjacent tokens per channel."""

    def __init__(
        self, stage: WaveStageLayout, lookahead: int, weights: dict[str, torch.Tensor]
    ) -> None:
        super().__init__()
        feedforward_width, width = weights["layers.0.ffn.0.weight"].shape
        input_weight = weights.get("input_proj.weight")
        self.input_proj = (
            nn.Identity()
            if input_weight is None
            else nn.Linear(input_weight.shape[1], width, bias=False)
        )
        self.layers = nn.ModuleList(
            WaveLayer(width, feedforward_width, stage, lookahead)
            for name in weights
            if name.endswith(".qkv.weight")
        )
        self.output_proj = nn.Linear(
            width, weights["output_proj.weight"].shape[0], bias=False
        )
        self.merge_after = stage.merge_after
        self.load_state_dict(weights)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        tokens = self.input_proj(tokens)
        for layer in self.layers:
            tokens = layer(tokens)
        return (
            self.output_proj(tokens)
            .unflatten(0, (-1, self.merge_after))
            .transpose(1, 2)
            .flatten(1)
        )


class WaveEncoder(nn.Module):
    """Resample once per clip so internal block boundaries preserve the encoder's lookahead."""

    def __init__(self, layout: WaveLayout, weights: dict[str, torch.Tensor]) -> None:
        super().__init__()
        self.frame_samples = layout.frame_samples
        self.internal_frame_samples = layout.internal_frame_samples
        self.patch_samples = layout.patch_samples
        self.to_internal = Resample(
            layout.sample_rate,
            layout.internal_sample_rate,
            lowpass_filter_width=layout.resample.lowpass_filter_width,
            rolloff=layout.resample.rolloff,
        )
        self.stages = nn.ModuleList()
        remaining = weights.copy()
        for stage in layout.stages:
            prefix = f"{stage.prefix}."
            stage_weights = {
                name.removeprefix(prefix): remaining.pop(name)
                for name in weights
                if name.startswith(prefix)
            }
            self.stages.append(WaveStage(stage, layout.lookahead, stage_weights))
        if remaining:
            raise ValueError(f"Unexpected wave encoder tensors: {sorted(remaining)}")
        else:
            pass

    @torch.no_grad()
    def encode(self, waveform: torch.Tensor) -> torch.Tensor:
        """Return CPU float32 latents, padding the last partial frame with silence."""
        device = self.to_internal.kernel.device
        samples = waveform.to(device=device, dtype=torch.float32).flatten()
        frame_count = math.ceil(samples.numel() / self.frame_samples)
        # note (gabrielclark3330): Training surrounds each clip with silence before resampling.
        padded = F.pad(
            samples,
            (
                LEADING_SILENT_FRAMES * self.frame_samples,
                (frame_count + TRAILING_SILENT_FRAMES) * self.frame_samples
                - samples.numel(),
            ),
        )
        with torch.autocast(device.type, enabled=False):
            internal = self.to_internal(padded)
        start = LEADING_SILENT_FRAMES * self.internal_frame_samples
        tokens = internal[
            start : start + frame_count * self.internal_frame_samples
        ].view(-1, self.patch_samples)
        with torch.autocast(
            device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
        ):
            for stage in self.stages:
                tokens = stage(tokens)
        return tokens.float().cpu()


def load_wave_encoder(path: str, device: torch.device | str) -> WaveEncoder:
    """Load stage geometry and weights from the same safetensors file."""
    with safe_open(path, framework="pt") as checkpoint:
        layout = WaveLayout.model_validate_json(checkpoint.metadata()["layout"])
        weights = {name: checkpoint.get_tensor(name) for name in checkpoint.keys()}
    return WaveEncoder(layout, weights).requires_grad_(False).eval().to(device)
