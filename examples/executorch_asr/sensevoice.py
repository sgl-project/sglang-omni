"""SenseVoice Small: one pass from samples to the most likely class of every row."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from conformer import convolve_channels
from features import KaldiFeatures

# note (XXXXRT): rows of language, emotion, event and text normalization before those of the speech.
QUERIES = 4


class MemoryAttentionLayer(nn.Module):
    """Attention with a memory: a convolution over the values that is added to its output."""

    def __init__(
        self, input_size: int, size: int, heads: int, kernel_size: int
    ) -> None:
        super().__init__()
        self.heads, self.is_residual = heads, input_size == size
        self.norm1 = nn.LayerNorm(input_size)
        self.qkv = nn.Linear(input_size, 3 * size)
        self.memory = nn.Parameter(torch.empty(size, kernel_size))
        self.out = nn.Linear(size, size)
        self.norm2 = nn.LayerNorm(size)
        self.linear1 = nn.Linear(size, 4 * size)
        self.linear2 = nn.Linear(4 * size, size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        projected = self.qkv(self.norm1(x)).chunk(3, -1)
        rows, size = projected[2].shape[1:]
        queries, keys, values = (
            part.view(1, rows, self.heads, -1).transpose(1, 2) for part in projected
        )
        attended = F.scaled_dot_product_attention(queries, keys, values)
        attended = self.out(attended.transpose(1, 2).reshape(1, rows, size))
        padding = self.memory.shape[1] // 2
        remembered = convolve_channels(projected[2], self.memory, padding, padding)
        hidden = attended + remembered + projected[2]
        if self.is_residual:
            hidden = hidden + x
        return hidden + self.linear2(F.relu(self.linear1(self.norm2(hidden))))


class SenseVoice(nn.Module):
    """Samples [960 * rows + 240], how many frames of 10 ms of them hold [1] and the queries [4] to classes [4 + rows]."""

    def __init__(
        self,
        *,
        features: KaldiFeatures,
        input_size: int,
        size: int,
        heads: int,
        kernel_size: int,
        blocks: int,
        last_blocks: int,
        vocabulary: int,
        max_rows: int,
    ) -> None:
        super().__init__()
        self.features = features
        self.scale = math.sqrt(size)
        self.embed = nn.Embedding(16, input_size)
        self.first_layers = nn.ModuleList(
            MemoryAttentionLayer(
                input_size if i == 0 else size, size, heads, kernel_size
            )
            for i in range(blocks)
        )
        self.middle_norm = nn.LayerNorm(size)
        self.last_layers = nn.ModuleList(
            MemoryAttentionLayer(size, size, heads, kernel_size)
            for _ in range(last_blocks)
        )
        self.last_norm = nn.LayerNorm(size)
        self.head = nn.Linear(size, vocabulary)
        half = input_size // 2
        step = -math.log(10000.0) / (half - 1)
        times = torch.arange(1, max_rows + QUERIES + 1).float()
        angles = torch.outer(times, torch.exp(step * torch.arange(half)))
        self.register_buffer("positions", torch.cat((angles.sin(), angles.cos()), 1))

    def forward(
        self, samples: torch.Tensor, valid_frames: torch.Tensor, queries: torch.Tensor
    ) -> torch.Tensor:
        rows = (samples.shape[0] - 240) // 960
        mel = self.features(samples, rows, valid_frames).to(torch.bfloat16)
        x = torch.cat((self.embed(queries), mel)) * self.scale
        x = (x + self.positions[: rows + QUERIES].to(x.dtype))[None]
        for layer in self.first_layers:
            x = layer(x)
        x = self.middle_norm(x)
        for layer in self.last_layers:
            x = layer(x)
        return self.head(self.last_norm(x))[0].argmax(-1)


def sensevoice_weights(source: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    names = {
        "encoder.encoders0.0.": "first_layers.0.",
        "encoder.after_norm.": "middle_norm.",
        "encoder.tp_encoders.": "last_layers.",
        "encoder.tp_norm.": "last_norm.",
        "ctc.ctc_lo.": "head.",
    }
    parts = {
        "self_attn.linear_q_k_v.": "qkv.",
        "self_attn.linear_out.": "out.",
        "self_attn.fsmn_block.weight": "memory",
        "feed_forward.w_1.": "linear1.",
        "feed_forward.w_2.": "linear2.",
    }
    result = {}
    for name, weight in source.items():
        for old, new in (names | parts).items():
            name = name.replace(old, new)
        if name.startswith("encoder.encoders."):
            index, rest = name.removeprefix("encoder.encoders.").split(".", 1)
            name = f"first_layers.{int(index) + 1}.{rest}"
        result[name] = weight[:, 0] if name.endswith(".memory") else weight
    return result
