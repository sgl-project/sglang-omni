# SPDX-License-Identifier: Apache-2.0
# Motion generator adapted from the DyStream release (Chen and Liu, arXiv 2512.24408), which has no license. See NOTICE.
"""The DyStream motion generator: a causal transformer over the past motion and both parties' audio, and the flow-matching head that draws the next frame's motion latent."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.models.embeddings import TimestepEmbedding, Timesteps
from transformers import AutoModel, Wav2Vec2Config

AUDIO_DIM = 768
MOTION_DIM = 512
HIDDEN_SIZE = 768
NUM_HEADS = 12
NUM_LAYERS = 12
HEAD_LAYERS = 6
MLP_RATIO = 4
# Note (Junnan Li): The release generates a frame from the 94 motion latents before it.
HISTORY_FRAMES = 94
# Note (Junnan Li): Each attention of the release sits in a module of its own; here the block holds the attention itself.
MOTION_KEYS = (
    ("self_attn_rope.self_attn.", "self_attn_rope."),
    ("self_attn_pos.self_attn.", "self_attn_pos."),
    ("cross_attn_anchor.cross_attn.", "cross_attn_anchor."),
)
# Note (Junnan Li): Layers the release trains with or declares, and never runs at inference.
UNUSED_LAYERS = (
    ".cross_attn_rope.",
    ".norm2.",
    "diffusion_head.past_proj.",
    "diffusion_head.anchor_proj.",
)
POSITION_BUFFERS = (".cos_angles", ".sin_angles", ".pe.pe")


def rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """The release's rotary embedding, over the whole hidden vector before the heads split, pairing neighbouring channels."""
    cos, sin = cos[: x.size(1)], sin[: x.size(1)]
    even, odd = x[:, :, 0::2], x[:, :, 1::2]
    return torch.stack(
        [even * cos - odd * sin, even * sin + odd * cos], dim=-1
    ).flatten(2)


def rotary_angles(length: int) -> torch.Tensor:
    theta = 10000 ** (
        -2 * torch.arange(0, HIDDEN_SIZE // 2, dtype=torch.float) / HIDDEN_SIZE
    )
    return torch.arange(0, length, dtype=torch.float).unsqueeze(1) * theta


def sinusoidal_positions(length: int) -> torch.Tensor:
    position = torch.arange(0, length, dtype=torch.float).unsqueeze(1)
    frequencies = torch.exp(
        torch.arange(0, HIDDEN_SIZE, 2).float() * (-math.log(10000.0) / HIDDEN_SIZE)
    )
    angles = position * frequencies
    return torch.stack([angles.sin(), angles.cos()], dim=-1).flatten(1)


class Mlp(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE * MLP_RATIO)
        self.fc2 = nn.Linear(HIDDEN_SIZE * MLP_RATIO, HIDDEN_SIZE)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class MotionBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(HIDDEN_SIZE)
        self.norm3 = nn.LayerNorm(HIDDEN_SIZE)
        self.norm4 = nn.LayerNorm(HIDDEN_SIZE)
        self.norm_anchor = nn.LayerNorm(HIDDEN_SIZE)
        self.self_attn_rope = nn.MultiheadAttention(
            HIDDEN_SIZE, NUM_HEADS, batch_first=True
        )
        self.self_attn_pos = nn.MultiheadAttention(
            HIDDEN_SIZE, NUM_HEADS, batch_first=True
        )
        self.cross_attn_anchor = nn.MultiheadAttention(
            HIDDEN_SIZE, NUM_HEADS, batch_first=True
        )
        self.cross_linear_audio = nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE)
        self.mlp = Mlp()

    def forward(
        self,
        x: torch.Tensor,
        audio: torch.Tensor,
        anchor: torch.Tensor,
        mask: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        normed = self.norm1(x)
        rotated = rotate(normed, cos, sin)
        # Note (Junnan Li): nn.MultiheadAttention projects a query, key and value that are one tensor in one product and separate ones in three; the release passes separate ones, and view_as keeps them separate here.
        x = (
            x
            + self.self_attn_rope(
                rotated,
                rotated.view_as(rotated),
                normed,
                attn_mask=mask,
                need_weights=False,
            )[0]
        )
        x = x + self.cross_linear_audio(audio)
        x = (
            x
            + self.cross_attn_anchor(
                rotate(self.norm_anchor(x), cos, sin),
                rotate(anchor, cos, sin),
                anchor,
                need_weights=False,
            )[0]
        )
        positioned = self.norm3(x) + positions
        x = (
            x
            + self.self_attn_pos(
                positioned,
                positioned.view_as(positioned),
                positioned.view_as(positioned),
                attn_mask=mask,
                need_weights=False,
            )[0]
        )
        return x + self.mlp(self.norm4(x))


class DiffusionBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(HIDDEN_SIZE, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(HIDDEN_SIZE, elementwise_affine=False)
        self.mlp1 = Mlp()
        self.mlp2 = Mlp()
        self.adaLN_modulation1 = nn.Sequential(
            nn.SiLU(), nn.Linear(HIDDEN_SIZE, 3 * HIDDEN_SIZE)
        )
        self.adaLN_modulation2 = nn.Sequential(
            nn.SiLU(), nn.Linear(HIDDEN_SIZE, 3 * HIDDEN_SIZE)
        )

    def forward(
        self,
        x: torch.Tensor,
        motion_hidden: torch.Tensor,
        timestep_embedding: torch.Tensor,
    ) -> torch.Tensor:
        shift, scale, gate = self.adaLN_modulation1(timestep_embedding).chunk(3, dim=-1)
        x = x + self.mlp1(self.norm1(x) * (1 + scale) + shift) * gate
        shift, scale, gate = self.adaLN_modulation2(motion_hidden).chunk(3, dim=-1)
        return x + self.mlp2(self.norm2(x) * (1 + scale) + shift) * gate


class DiffusionHead(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.noisy_proj = nn.Linear(MOTION_DIM, HIDDEN_SIZE)
        self.gpt_proj = nn.Linear(MOTION_DIM, HIDDEN_SIZE)
        self.blocks = nn.ModuleList([DiffusionBlock() for _ in range(HEAD_LAYERS)])
        self.output_norm = nn.LayerNorm(HIDDEN_SIZE)
        self.output_proj = nn.Linear(HIDDEN_SIZE, MOTION_DIM)

    def forward(
        self,
        noisy_latent: torch.Tensor,
        transformer_output: torch.Tensor,
        timestep_embedding: torch.Tensor,
    ) -> torch.Tensor:
        x = self.noisy_proj(noisy_latent)
        motion_hidden = self.gpt_proj(transformer_output)
        for block in self.blocks:
            x = block(x, motion_hidden, timestep_embedding)
        return self.output_proj(self.output_norm(x))


class TimeEmbedding(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.timesteps_proj = Timesteps(
            num_channels=HIDDEN_SIZE, flip_sin_to_cos=True, downscale_freq_shift=0
        )
        self.time_embedder = TimestepEmbedding(
            in_channels=HIDDEN_SIZE, time_embed_dim=HIDDEN_SIZE
        )

    def forward(self, timestep: torch.Tensor) -> torch.Tensor:
        return self.time_embedder(self.timesteps_proj(timestep))


class AudioEncoder(nn.Module):
    """The layers of wav2vec 2.0 the release keeps, attending both ways."""

    def __init__(self, config: Wav2Vec2Config) -> None:
        super().__init__()
        wav2vec = AutoModel.from_config(config, attn_implementation="sdpa")
        self.feature_extractor = wav2vec.feature_extractor
        self.feature_projection = wav2vec.feature_projection
        self.encoder = wav2vec.encoder

    def forward(self, samples: torch.Tensor) -> torch.Tensor:
        hidden, _ = self.feature_projection(
            self.feature_extractor(samples).transpose(1, 2)
        )
        return self.encoder(hidden).last_hidden_state


class MotionGenerator(nn.Module):
    def __init__(self, wav2vec_config: Wav2Vec2Config) -> None:
        super().__init__()
        self.audio_encoder_face = AudioEncoder(wav2vec_config)
        self.audio_encoder_face_other = AudioEncoder(wav2vec_config)
        self.audio_proj = nn.Linear(AUDIO_DIM, HIDDEN_SIZE)
        self.audio_other_proj = nn.Linear(AUDIO_DIM, HIDDEN_SIZE)
        self.audio_audioother_fusion = nn.Linear(2 * HIDDEN_SIZE, HIDDEN_SIZE)
        self.face_embed = nn.Linear(MOTION_DIM, HIDDEN_SIZE)
        self.anchor_embed = nn.Linear(MOTION_DIM, HIDDEN_SIZE)
        self.time_embed = TimeEmbedding()
        self.blocks = nn.ModuleList([MotionBlock() for _ in range(NUM_LAYERS)])
        self.output_norm = nn.LayerNorm(HIDDEN_SIZE)
        self.output_proj = nn.Linear(HIDDEN_SIZE, MOTION_DIM)
        self.diffusion_head = DiffusionHead()
        angles = rotary_angles(HISTORY_FRAMES)
        self.register_buffer("rotary_cos", angles.cos(), persistent=False)
        self.register_buffer("rotary_sin", angles.sin(), persistent=False)
        self.register_buffer(
            "positions", sinusoidal_positions(HISTORY_FRAMES)[None], persistent=False
        )
        self.register_buffer(
            "mask",
            torch.full((HISTORY_FRAMES, HISTORY_FRAMES), float("-inf")).triu(1),
            persistent=False,
        )

    def forward(
        self, motion: torch.Tensor, audio: torch.Tensor, anchor: torch.Tensor
    ) -> torch.Tensor:
        """The last token's output, (rows, 1, MOTION_DIM), from the embedded history, the fused audio and the embedded anchor of each guidance row."""
        x = motion
        for block in self.blocks:
            x = block(
                x,
                audio,
                anchor,
                self.mask,
                self.rotary_cos,
                self.rotary_sin,
                self.positions,
            )
        return self.output_proj(self.output_norm(x[:, -1:]))


def motion_weights(
    state_dict: dict[str, torch.Tensor], shadow_params: list[torch.Tensor]
) -> dict[str, torch.Tensor]:
    """The checkpoint's EMA weights under this module's names; the release runs these, not the last step's."""
    # Note (Junnan Li): The EMA is a nameless list in the order of the training module's parameters, which is the order of the state dict with its buffers left out.
    names = [name for name in state_dict if not name.endswith(POSITION_BUFFERS)]
    if [state_dict[name].shape for name in names] != [
        weight.shape for weight in shadow_params
    ]:
        raise ValueError(
            "the DyStream checkpoint's EMA weights do not line up with its state dict"
        )
    else:
        pass
    weights = {}
    for name, weight in zip(names, shadow_params):
        if any(layer in name for layer in UNUSED_LAYERS):
            continue
        else:
            name = name.removeprefix("model.")
        for released, native in MOTION_KEYS:
            name = name.replace(released, native)
        weights[name] = weight
    return weights


__all__ = [
    "AUDIO_DIM",
    "HIDDEN_SIZE",
    "HISTORY_FRAMES",
    "MOTION_DIM",
    "MotionGenerator",
    "motion_weights",
    "rotate",
]
