# SPDX-License-Identifier: Apache-2.0
"""The trained wave encoder of a Zonos3 checkpoint: 44.1 kHz audio to the 1024-wide latents, 15 a second, that the reference compressor reads.

A checkpoint trained with it (lm/<name>/wave_encoder.safetensors, named by wave_encoder in params.json) reads every clip of read audio (voice references, transcription and chat input) through this encoder, in the place of codec codes passed through the frozen dequantizer. The audio is resampled to 44.16 kHz, cut into chunks of 92 samples (480 a second), and passed through six groups of two transformer layers, each group followed by a merge of neighbouring tokens down to 15 a second. Only attention mixes tokens, over a band of context tokens back and lookahead tokens ahead.

A clip is always encoded whole and alone, at its exact length: the encoder is not causal, so cutting a clip or letting silence follow it changes its latents, and training encodes every clip that way. The arithmetic follows training: float32 weights under bf16 autocast on a GPU, rotations from float64 phases, one silent frame before the clip and two after it in the resampler's input.
"""

from __future__ import annotations

import json
import logging
import math
import threading

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file
from torch import nn
from torchaudio.transforms import Resample

logger = logging.getLogger(__name__)

WAVE_ENCODER_FILE_NAME = "wave_encoder.safetensors"
# Queries of one attention block; its keys are the block, the band before it and the lookahead after it.
QUERY_BLOCK_TOKENS = 256
# Blocks of one attention call: bounds its memory (64 blocks of 12 heads at the widest band hold 0.3 GiB of weights in bf16).
BLOCKS_PER_PASS = 64
LAYER_NORM_EPSILON = 1e-5
ROTATION_PERIOD = 10000.0


class WaveLayer(nn.Module):
    """One transformer layer over a clip's tokens [tokens, width]; the parameter names are the checkpoint's."""

    def __init__(
        self, width: int, heads: int, feedforward: int, context: int, lookahead: int
    ) -> None:
        super().__init__()
        self.heads = heads
        self.head_width = width // heads
        self.context = context
        self.lookahead = lookahead
        self.norm1 = nn.LayerNorm(width, eps=LAYER_NORM_EPSILON)
        self.norm2 = nn.LayerNorm(width, eps=LAYER_NORM_EPSILON)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.attention_out = nn.Linear(width, width, bias=False)
        # Index 2 is the training layer's dropout, which is off there too.
        self.ffn = nn.Sequential(
            nn.Linear(width, feedforward, bias=False),
            nn.GELU(),
            nn.Identity(),
            nn.Linear(feedforward, width, bias=False),
        )
        self.attention_scale = nn.Parameter(torch.empty(width))
        self.ffn_scale = nn.Parameter(torch.empty(width))
        self.rotations: dict[
            tuple[int, torch.device], tuple[torch.Tensor, torch.Tensor]
        ] = {}

    def rotation(
        self, positions: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Float32 cosines and sines [positions, 1, head_width / 2] of the rotary positions, from float64 phases."""
        key = (positions, device)
        if key not in self.rotations:
            frequencies = torch.exp(
                torch.arange(self.head_width // 2, device=device, dtype=torch.float64)
                * (-math.log(ROTATION_PERIOD) * 2 / self.head_width)
            )
            phases = (
                torch.arange(positions, device=device, dtype=torch.float64)[:, None]
                * frequencies[None]
            )
            self.rotations[key] = (
                phases.cos()[:, None].float(),
                phases.sin()[:, None].float(),
            )
        else:
            pass
        return self.rotations[key]

    def rotate(
        self, values: torch.Tensor, cosines: torch.Tensor, sines: torch.Tensor
    ) -> torch.Tensor:
        """Rotary positions on [blocks, positions, heads, head_width], computed in float32 as in training."""
        blocks, positions = values.shape[:2]
        real, imaginary = (
            values.float()
            .view(blocks, positions, self.heads, self.head_width // 2, 2)
            .unbind(-1)
        )
        return (
            torch.stack(
                (
                    real * cosines - imaginary * sines,
                    real * sines + imaginary * cosines,
                ),
                -1,
            )
            .flatten(-2)
            .to(values.dtype)
        )

    def attend(self, tokens: torch.Tensor, first: int, last: int) -> torch.Tensor:
        """Attention output [last - first, width] of the queries first to last of a clip's tokens [tokens, width]."""
        token_count, width = tokens.shape
        reach_back = self.context - 1
        window = QUERY_BLOCK_TOKENS + reach_back + self.lookahead
        block_count = -(-(last - first) // QUERY_BLOCK_TOKENS)
        padded = block_count * QUERY_BLOCK_TOKENS + reach_back + self.lookahead
        wide_first = max(0, first - reach_back)
        wide_last = min(token_count, first + padded - reach_back)
        query, key, value = (
            self.qkv(self.norm1(tokens[wide_first:wide_last]))
            .view(wide_last - wide_first, 3, self.heads, self.head_width)
            .unbind(1)
        )
        # Position p of the padded run is the clip's token first - reach_back + p; positions outside the clip stay zero and are masked.
        before = wide_first - (first - reach_back)
        after = padded - before - (wide_last - wide_first)
        key_blocks = (
            F.pad(key, (0, 0, 0, 0, before, after))
            .unfold(0, window, QUERY_BLOCK_TOKENS)
            .permute(0, 3, 1, 2)
        )
        value_blocks = (
            F.pad(value, (0, 0, 0, 0, before, after))
            .unfold(0, window, QUERY_BLOCK_TOKENS)
            .permute(0, 3, 1, 2)
        )
        query_first = first - wide_first
        query_blocks = F.pad(
            query[query_first : query_first + last - first],
            (0, 0, 0, 0, 0, block_count * QUERY_BLOCK_TOKENS - (last - first)),
        ).view(block_count, QUERY_BLOCK_TOKENS, self.heads, self.head_width)
        cosines, sines = self.rotation(window, tokens.device)
        query_blocks = self.rotate(
            query_blocks,
            cosines[reach_back : reach_back + QUERY_BLOCK_TOKENS],
            sines[reach_back : reach_back + QUERY_BLOCK_TOKENS],
        )
        key_blocks = self.rotate(key_blocks, cosines, sines)
        in_clip = torch.zeros(padded, dtype=torch.bool, device=tokens.device)
        in_clip[before : before + wide_last - wide_first] = True
        distance = (
            torch.arange(QUERY_BLOCK_TOKENS, device=tokens.device)[:, None]
            + reach_back
            - torch.arange(window, device=tokens.device)[None]
        )
        in_band = (distance >= -self.lookahead) & (distance < self.context)
        # A query past the clip's end keeps its own position, so that no row of the mask is empty.
        mask = (
            in_band[None] & in_clip.unfold(0, window, QUERY_BLOCK_TOKENS)[:, None]
        ) | (distance == 0)[None]
        attended = F.scaled_dot_product_attention(
            query_blocks.transpose(1, 2),
            key_blocks.transpose(1, 2),
            value_blocks.transpose(1, 2),
            attn_mask=mask[:, None],
        )
        return self.attention_out(
            attended.transpose(1, 2).reshape(-1, width)[: last - first]
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        pass_tokens = BLOCKS_PER_PASS * QUERY_BLOCK_TOKENS
        parts: list[torch.Tensor] = []
        for first in range(0, tokens.shape[0], pass_tokens):
            last = min(tokens.shape[0], first + pass_tokens)
            part = tokens[first:last] + self.attention_scale * self.attend(
                tokens, first, last
            )
            parts.append(part + self.ffn_scale * self.ffn(self.norm2(part)))
        return torch.cat(parts)


class WaveStage(nn.Module):
    """A group of layers at one token rate, between an input and an output projection, followed by a merge of neighbouring tokens."""

    def __init__(
        self,
        input_width: int | None,
        width: int,
        output_width: int,
        layers: int,
        heads: int,
        feedforward: int,
        context: int,
        lookahead: int,
        merge_after: int,
    ) -> None:
        super().__init__()
        self.input_proj: nn.Module = (
            nn.Identity()
            if input_width is None
            else nn.Linear(input_width, width, bias=False)
        )
        self.layers = nn.ModuleList(
            WaveLayer(width, heads, feedforward, context, lookahead)
            for layer_index in range(layers)
        )
        self.output_proj = nn.Linear(width, output_width, bias=False)
        self.merge_after = merge_after

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        tokens = self.input_proj(tokens)
        for layer in self.layers:
            tokens = layer(tokens)
        tokens = self.output_proj(tokens)
        # Token t of the merged run holds tokens merge * t to merge * t + merge - 1, channel by channel.
        return (
            tokens.view(-1, self.merge_after, tokens.shape[1])
            .transpose(1, 2)
            .reshape(-1, self.merge_after * tokens.shape[1])
        )


class WaveEncoder(nn.Module):
    """float32 audio [samples] at 44.1 kHz to float32 latents [frames, latent width]; the stages keep the checkpoint's parameter names."""

    def __init__(self, layout: dict, shapes: dict[str, tuple[int, ...]]) -> None:
        super().__init__()
        self.frame_samples = int(layout["frame_samples"])
        self.internal_frame_samples = int(layout["internal_frame_samples"])
        self.patch_samples = int(layout["patch_samples"])
        self.to_internal = Resample(
            int(layout["sample_rate"]),
            int(layout["internal_sample_rate"]),
            lowpass_filter_width=int(layout["resample"]["lowpass_filter_width"]),
            rolloff=float(layout["resample"]["rolloff"]),
        )
        self.encoder = nn.ModuleDict()
        self.stage_names: list[str] = []
        for stage in layout["stages"]:
            prefix = str(stage["prefix"])
            layer_count = len(
                {
                    name[len(prefix) :].split(".")[2]
                    for name in shapes
                    if name.startswith(f"{prefix}.layers.")
                }
            )
            feedforward, width = shapes[f"{prefix}.layers.0.ffn.0.weight"]
            input_shape = shapes.get(f"{prefix}.input_proj.weight")
            # A dot is not allowed in a child module's name; the checkpoint's names are restored when the weights load.
            name = prefix.replace(".", "/")
            self.stage_names.append(name)
            self.encoder[name] = WaveStage(
                input_width=None if input_shape is None else input_shape[1],
                width=width,
                output_width=shapes[f"{prefix}.output_proj.weight"][0],
                layers=layer_count,
                heads=int(stage["heads"]),
                feedforward=feedforward,
                context=int(stage["context"]),
                lookahead=int(layout["lookahead"]),
                merge_after=int(stage["merge_after"]),
            )
        self.lock = threading.Lock()

    def checkpoint_state(
        self, weights: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        """The checkpoint's tensors under this module's parameter names."""
        prefixes = {name.replace("/", "."): name for name in self.stage_names}
        state: dict[str, torch.Tensor] = {}
        for checkpoint_name, tensor in weights.items():
            prefix = max(
                (
                    candidate
                    for candidate in prefixes
                    if checkpoint_name.startswith(f"{candidate}.")
                ),
                key=len,
            )
            state[f"encoder.{prefixes[prefix]}{checkpoint_name[len(prefix):]}"] = tensor
        return state

    @torch.no_grad()
    def encode(self, waveform: torch.Tensor) -> torch.Tensor:
        """The clip's latents [frames, latent width] in float32 on the host; a last partial frame is filled with silence, as in training."""
        samples = waveform.reshape(-1)
        frame_count = -(-samples.shape[0] // self.frame_samples)
        device = self.encoder[self.stage_names[0]].output_proj.weight.device
        with self.lock:
            # One silent frame before the clip and two after it, as the training run lays a clip out for the resampler.
            padded = torch.zeros(
                (frame_count + 3) * self.frame_samples,
                dtype=torch.float32,
                device=device,
            )
            padded[self.frame_samples : self.frame_samples + samples.shape[0]] = (
                samples.to(device=device, dtype=torch.float32)
            )
            with torch.autocast(device.type, enabled=False):
                internal = self.to_internal(padded[None])[0]
            tokens = internal[
                self.internal_frame_samples : (frame_count + 1)
                * self.internal_frame_samples
            ].view(-1, self.patch_samples)
            with torch.autocast(
                device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
            ):
                for name in self.stage_names:
                    tokens = self.encoder[name](tokens)
            return tokens.float().cpu()


def load_wave_encoder(path: str, device: torch.device | str) -> WaveEncoder:
    """The encoder of a wave_encoder.safetensors file (weights in float32, layout in the file's metadata), on device."""
    with safe_open(path, framework="pt") as weights_file:
        metadata = weights_file.metadata()
    weights = load_file(path)
    encoder = WaveEncoder(
        json.loads(metadata["layout"]),
        {name: tuple(tensor.shape) for name, tensor in weights.items()},
    )
    state = encoder.checkpoint_state(weights)
    missing, unexpected = encoder.load_state_dict(state, strict=False)
    # The resampler's kernel is computed here, not stored.
    assert not unexpected and all(
        name.startswith("to_internal.") for name in missing
    ), f"wave encoder weights do not match: missing {missing}, unexpected {unexpected}"
    encoder.requires_grad_(False)
    encoder.eval()
    encoder.to(device)
    logger.info(
        f"Loaded the trained wave encoder of step {metadata.get('step')} ({metadata.get('parameters')} parameters) from {path} on {device}"
    )
    return encoder
