# SPDX-License-Identifier: Apache-2.0 AND LicenseRef-SentiPulse-NC-1.0
# Inference recipe adapted from SentiAvatar/SentiAvatar (SentiPulse Non-Commercial Source License v1.0, see LICENSE).
"""The audio-aware mask transformer that fills the three frames between two keyframes."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn

# Note (Junnan Li): A window is a keyframe, three masked frames and the next keyframe, at 10 fps.
WINDOW_FRAMES = 5
MASKED_FRAMES = WINDOW_FRAMES - 2


class AudioMotionRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)


class AudioEncoder(nn.Module):
    def __init__(self, audio_feat_dim: int, hidden_size: int) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(audio_feat_dim, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
            nn.Identity(),
            nn.Linear(hidden_size, hidden_size),
            nn.LayerNorm(hidden_size),
        )

    def forward(self, audio_features: torch.Tensor) -> torch.Tensor:
        return self.proj(audio_features)


class PositionEmbedding(nn.Module):
    def __init__(self, max_position_embeddings: int, hidden_size: int) -> None:
        super().__init__()
        self.position_embeddings = nn.Embedding(max_position_embeddings, hidden_size)


class AudioMotionTransformer(nn.Module):
    def __init__(self, config: dict[str, int | float | str]) -> None:
        super().__init__()
        hidden_size = int(config["hidden_size"])
        self.vocab_size = int(config["vocab_size"])
        self.codebook_size = int(config["codebook_size"])
        self.tokens_per_frame = int(config["num_tokens_per_frame"])
        self.mask_token_id = self.vocab_size - 1
        self.embed_tokens = nn.Embedding(self.vocab_size, hidden_size)
        self.audio_encoder = AudioEncoder(int(config["audio_feat_dim"]), hidden_size)
        self.position_emb = PositionEmbedding(
            int(config["max_position_embeddings"]), hidden_size
        )
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=hidden_size,
                nhead=int(config["num_heads"]),
                dim_feedforward=int(config["intermediate_size"]),
                dropout=0.0,
                activation=str(config["hidden_act"]),
                batch_first=True,
            ),
            num_layers=int(config["num_layers"]),
            enable_nested_tensor=False,
        )
        self.out_head = nn.Linear(hidden_size, self.vocab_size, bias=False)
        self.norm = AudioMotionRMSNorm(hidden_size, float(config["rms_norm_eps"]))

    def forward(
        self, input_ids: torch.Tensor, audio_features: torch.Tensor
    ) -> torch.Tensor:
        hidden_states = self.embed_tokens(input_ids)
        hidden_states = hidden_states + self.position_emb.position_embeddings.weight[
            : input_ids.shape[1]
        ].unsqueeze(0)
        audio = self.audio_encoder(audio_features)
        hidden_states = hidden_states + audio.repeat_interleave(
            self.tokens_per_frame, dim=1
        )
        return self.out_head(self.encoder(self.norm(hidden_states)))

    @torch.inference_mode()
    def infill(
        self, keyframes: torch.Tensor, audio_features: torch.Tensor, steps: int
    ) -> torch.Tensor:
        """Dense codes [4 * (keyframes - 1) + 1, 4] from keyframe codes [keyframes, 4] and 10 fps features [frames, 768]."""
        windows = keyframes.shape[0] - 1
        # Note (Junnan Li): A planned code past its codebook would index outside the token table.
        keyframes = keyframes.clamp(0, self.codebook_size - 1)
        offsets = (
            torch.arange(self.tokens_per_frame, device=keyframes.device)
            * self.codebook_size
        )
        masked = torch.full(
            (windows, MASKED_FRAMES * self.tokens_per_frame),
            self.mask_token_id,
            dtype=torch.long,
            device=keyframes.device,
        )
        input_ids = torch.cat(
            [keyframes[:-1] + offsets, masked, keyframes[1:] + offsets], dim=1
        )
        # Note (Junnan Li): A window past the audio repeats its last frame, as the release pads it.
        frame_indices = (
            torch.arange(windows, device=keyframes.device)[:, None]
            * (MASKED_FRAMES + 1)
            + torch.arange(WINDOW_FRAMES, device=keyframes.device)
        ).clamp(max=audio_features.shape[0] - 1)
        window_audio = audio_features[frame_indices]
        is_masked = input_ids == self.mask_token_id
        per_step = max(1, masked.shape[1] // steps)
        for step in range(steps):
            scores, predictions = self(input_ids, window_audio).max(dim=-1)
            if step == steps - 1:
                chosen = is_masked
            else:
                # Note (Junnan Li): The release fills the masked positions of highest logit first.
                top = scores.masked_fill(~is_masked, float("-inf")).topk(
                    per_step, dim=1
                )
                chosen = torch.zeros_like(is_masked).scatter_(1, top.indices, True)
                chosen &= is_masked
            input_ids = torch.where(chosen, predictions, input_ids)
            is_masked &= ~chosen
        frames = input_ids.view(windows, WINDOW_FRAMES, self.tokens_per_frame) - offsets
        return torch.cat(
            [frames[0, :1], frames[:, 1:].reshape(-1, self.tokens_per_frame)]
        )


def load_infill_model(checkpoint: Path, device: torch.device) -> AudioMotionTransformer:
    directory = checkpoint / "mask_transformer"
    model = AudioMotionTransformer(json.loads((directory / "config.json").read_text()))
    model.load_state_dict(load_file(directory / "model.safetensors"))
    return model.to(device).eval()


__all__ = ["AudioMotionTransformer", "load_infill_model"]
