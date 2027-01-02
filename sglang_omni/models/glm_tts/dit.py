# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 Zhipu AI Inc (authors: CogAudio Group Members)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""GLM-TTS diffusion transformer adapted for non-causal, unpadded inference."""

import math
from collections import OrderedDict

import torch
import torch.nn.functional as F
from torch import nn

# note (Haoyang Ping): Architecture of the released 25 Hz speech token / 50 Hz mel checkpoint.
HIDDEN_SIZE = 768
SPEAKER_SIZE = 192
TOKEN_SIZE = 512
MEL_BINS = 80
HEAD_SIZE = 64
POSITION_COUNT = 4096
TIME_FREQUENCIES = 128
NORMALIZATION_EPSILON = 1e-6


class GlobalResponseNorm(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.gamma: nn.Parameter = nn.Parameter(torch.zeros(1, 1, 2 * TOKEN_SIZE))
        self.beta: nn.Parameter = nn.Parameter(torch.zeros(1, 1, 2 * TOKEN_SIZE))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        response = torch.linalg.vector_norm(x, dim=1, keepdim=True)
        normalized = response / (
            response.mean(dim=-1, keepdim=True) + NORMALIZATION_EPSILON
        )
        return self.gamma * (x * normalized) + self.beta + x


class ConvNeXtBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.dwconv: nn.Conv1d = nn.Conv1d(
            TOKEN_SIZE, TOKEN_SIZE, 7, padding=3, groups=TOKEN_SIZE
        )
        self.norm: nn.LayerNorm = nn.LayerNorm(TOKEN_SIZE, eps=NORMALIZATION_EPSILON)
        self.pwconv1: nn.Linear = nn.Linear(TOKEN_SIZE, 2 * TOKEN_SIZE)
        self.grn: GlobalResponseNorm = GlobalResponseNorm()
        self.pwconv2: nn.Linear = nn.Linear(2 * TOKEN_SIZE, TOKEN_SIZE)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.dwconv(x.transpose(1, 2)).transpose(1, 2)
        features = F.gelu(self.pwconv1(self.norm(features)))
        return x + self.pwconv2(self.grn(features))


class SpeechEmbedding(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        # note (Haoyang Ping): The flow table includes unused vocabulary rows and the filler token.
        self.text_embed: nn.Embedding = nn.Embedding(100001, TOKEN_SIZE)
        self.text_blocks: nn.Sequential = nn.Sequential(
            *(ConvNeXtBlock() for _ in range(4))
        )
        # note (Haoyang Ping): Positions are absent from the checkpoint and must stay real when parameters start on meta.
        frequencies = 1.0 / (
            10000.0
            ** (torch.arange(0, TOKEN_SIZE, 2, device="cpu").float() / TOKEN_SIZE)
        )
        angles = torch.outer(torch.arange(POSITION_COUNT, device="cpu"), frequencies)
        self.register_buffer(
            "positions",
            torch.cat((angles.cos(), angles.sin()), dim=-1),
            persistent=False,
        )

    def forward(self, tokens: torch.Tensor, frame_count: int) -> torch.Tensor:
        frame_tokens = (
            F.interpolate(tokens[:, None].float(), size=frame_count, mode="nearest")
            .squeeze(1)
            .long()
        )
        positions = torch.arange(frame_tokens.size(1), device=tokens.device)
        features = (
            self.text_embed(frame_tokens)
            + self.positions[positions.clamp_max(POSITION_COUNT - 1)]
        )
        return self.text_blocks(features)


class RotaryEmbedding(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer(
            "inv_freq",
            1.0 / (10000.0 ** (torch.arange(0, HEAD_SIZE, 2).float() / HEAD_SIZE)),
        )

    def forward(self, frame_count: int) -> tuple[torch.Tensor, torch.Tensor]:
        positions = torch.arange(frame_count, device=self.inv_freq.device)
        angles = torch.outer(positions, self.inv_freq).repeat_interleave(2, dim=-1)
        return angles.cos(), angles.sin()


def rotate_projection(
    projection: torch.Tensor, cosine: torch.Tensor, sine: torch.Tensor
) -> torch.Tensor:
    # note (Haoyang Ping): GLM-TTS rotates only the leading 64 channels before splitting heads.
    leading = projection[..., :HEAD_SIZE]
    rotated = torch.stack((-leading[..., 1::2], leading[..., ::2]), dim=-1).flatten(-2)
    return torch.cat(
        (leading * cosine + rotated * sine, projection[..., HEAD_SIZE:]), dim=-1
    )


class Attention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.to_q: nn.Linear = nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE)
        self.to_k: nn.Linear = nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE)
        self.to_v: nn.Linear = nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE)
        self.to_out: nn.Sequential = nn.Sequential(nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE))

    def forward(
        self,
        x: torch.Tensor,
        cosine: torch.Tensor,
        sine: torch.Tensor,
        valid: torch.Tensor | None,
    ) -> torch.Tensor:
        q = rotate_projection(self.to_q(x), cosine, sine)
        k = rotate_projection(self.to_k(x), cosine, sine)
        q, k, v = (
            projection.unflatten(-1, (-1, HEAD_SIZE)).transpose(1, 2)
            for projection in (q, k, self.to_v(x))
        )
        mask = valid[:, None, None, :] if valid is not None else None
        attended = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.to_out(attended.transpose(1, 2).flatten(2))


def modulate(x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
    normalized = F.layer_norm(x, (HIDDEN_SIZE,), eps=NORMALIZATION_EPSILON)
    return normalized * (1 + scale) + shift


class DiffusionBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.attn_norm: nn.Sequential = nn.Sequential(
            OrderedDict(linear=nn.Linear(HIDDEN_SIZE + SPEAKER_SIZE, 6 * HIDDEN_SIZE))
        )
        self.attn: Attention = Attention()
        self.ff: nn.Sequential = nn.Sequential(
            OrderedDict(
                ff=nn.Sequential(
                    nn.Sequential(
                        nn.Linear(HIDDEN_SIZE, 2 * HIDDEN_SIZE),
                        nn.GELU(approximate="tanh"),
                    ),
                    nn.Identity(),
                    nn.Linear(2 * HIDDEN_SIZE, HIDDEN_SIZE),
                )
            )
        )

    def forward(
        self,
        x: torch.Tensor,
        timestep_embedding: torch.Tensor,
        cosine: torch.Tensor,
        sine: torch.Tensor,
        valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        shift, scale, gate, linear_shift, linear_scale, linear_gate = (
            self.attn_norm(timestep_embedding).unsqueeze(1).chunk(6, dim=-1)
        )
        x = x + gate * self.attn(modulate(x, scale, shift), cosine, sine, valid)
        return x + linear_gate * self.ff(modulate(x, linear_scale, linear_shift))


class InputEmbedding(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj: nn.Linear = nn.Linear(2 * MEL_BINS + TOKEN_SIZE, HIDDEN_SIZE)
        self.conv_pos_embed: nn.Sequential = nn.Sequential(
            OrderedDict(
                conv1d=nn.Sequential(
                    nn.Conv1d(HIDDEN_SIZE, HIDDEN_SIZE, 31, padding=15, groups=16),
                    nn.Mish(),
                    nn.Conv1d(HIDDEN_SIZE, HIDDEN_SIZE, 31, padding=15, groups=16),
                    nn.Mish(),
                )
            )
        )

    def forward(self, x: torch.Tensor, valid: torch.Tensor | None) -> torch.Tensor:
        projected = self.proj(x)
        features = projected.transpose(1, 2)
        if valid is None:
            features = self.conv_pos_embed(features)
        else:
            # note (Haoyang Ping): A biased convolution can leak padded frames back into the last valid frames of the next convolution.
            padding = ~valid[:, None, :]
            for layer in self.conv_pos_embed.conv1d:
                if isinstance(layer, nn.Conv1d):
                    features = features.masked_fill(padding, 0)
                else:
                    pass
                features = layer(features)
        return projected + features.transpose(1, 2)


class DiffusionTransformer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.time_embed: nn.Sequential = nn.Sequential(
            OrderedDict(
                time_mlp=nn.Sequential(
                    nn.Linear(2 * TIME_FREQUENCIES, HIDDEN_SIZE),
                    nn.SiLU(),
                    nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE),
                )
            )
        )
        self.text_emb_layer: SpeechEmbedding = SpeechEmbedding()
        self.emb_concator: InputEmbedding = InputEmbedding()
        self.rotary_embed: RotaryEmbedding = RotaryEmbedding()
        self.transformer_blocks: nn.ModuleList = nn.ModuleList(
            DiffusionBlock() for _ in range(18)
        )
        self.norm_out: nn.Sequential = nn.Sequential(
            OrderedDict(linear=nn.Linear(HIDDEN_SIZE + SPEAKER_SIZE, 2 * HIDDEN_SIZE))
        )
        self.proj_out: nn.Linear = nn.Linear(HIDDEN_SIZE, MEL_BINS)

    def forward(
        self,
        mel_and_tokens: torch.Tensor,
        timestep: torch.Tensor,
        speaker_embedding: torch.Tensor,
        cosine: torch.Tensor,
        sine: torch.Tensor,
        valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        frequencies = torch.arange(TIME_FREQUENCIES, device=timestep.device).float()
        frequencies = torch.exp(
            frequencies * (-math.log(10000) / (TIME_FREQUENCIES - 1))
        )
        angles = 1000 * timestep[:, None] * frequencies
        timestep_embedding = self.time_embed(
            torch.cat((angles.sin(), angles.cos()), dim=-1)
        )
        timestep_embedding = F.silu(
            torch.cat((timestep_embedding, speaker_embedding), dim=-1)
        )
        hidden_states = self.emb_concator(mel_and_tokens, valid)
        for block in self.transformer_blocks:
            hidden_states = block(
                hidden_states, timestep_embedding, cosine, sine, valid
            )
        scale, shift = self.norm_out(timestep_embedding).unsqueeze(1).chunk(2, dim=-1)
        return self.proj_out(modulate(hidden_states, scale, shift))
