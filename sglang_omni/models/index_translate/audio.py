# SPDX-License-Identifier: Apache-2.0
"""Shared audio feature extraction, connector modules and token length math."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from transformers import WhisperFeatureExtractor

from sglang_omni.models.index_translate.checkpoint import read_safetensors_header

SAMPLE_RATE = 16000
HOP_LENGTH = 160
N_FFT = 400
MAX_AUDIO_SECONDS = 120.0
AUDIO_PAD = "<|audio_pad|>"
AUDIO_START = "<|audio_start|>"
AUDIO_END = "<|audio_end|>"
IM_END = "<|im_end|>"


def build_feature_extractor() -> WhisperFeatureExtractor:
    """Match the released 128-bin, 16 kHz Whisper front end for long clips."""
    extractor = WhisperFeatureExtractor(
        feature_size=128,
        hop_length=HOP_LENGTH,
        n_fft=N_FFT,
        sampling_rate=SAMPLE_RATE,
        padding_value=0.0,
        return_attention_mask=True,
    )
    extractor.n_samples = 4_800_000
    extractor.nb_max_frames = 30_000
    return extractor


def num_audio_tokens(mel_frames: int) -> int:
    """Encoder output length for a mel clip (same math as the Qwen3-Omni tower).

    100-frame windows emit 13 tokens after the three stride-2 convs; the tail
    goes through the same convs without window rounding.
    """
    leave = mel_frames % 100
    feat_lengths = (leave - 1) // 2 + 1
    return ((feat_lengths - 1) // 2 + 1 - 1) // 2 + 1 + (mel_frames // 100) * 13


class GatedAudioConnector(nn.Module):
    """2B family connector: exp(log_alpha) * (h + beta * W2(gelu(W1 h)))."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.log_alpha = nn.Parameter(torch.zeros(()))
        self.w1 = nn.Linear(dim, dim, bias=False)
        self.w2 = nn.Linear(dim, dim, bias=False)
        self.beta = nn.Parameter(torch.zeros(()))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return torch.exp(self.log_alpha) * (
            hidden_states + self.beta * self.w2(F.gelu(self.w1(hidden_states)))
        )


class LinearAudioConnector(nn.Module):
    """9B family connector: a single bias-free 2048 -> hidden projection."""

    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(in_dim, out_dim, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.proj(hidden_states)


def build_connector(path: str | Path, prefix: str = "") -> nn.Module:
    header = read_safetensors_header(Path(path))
    keys = {key.removeprefix(prefix) for key in header if key.startswith(prefix)}
    if keys == {"proj.weight"}:
        shape = header[f"{prefix}proj.weight"]["shape"]
        return LinearAudioConnector(
            shape_dimension(shape, 1), shape_dimension(shape, 0)
        )
    else:
        pass
    if {"w1.weight", "w2.weight", "beta", "log_alpha"} <= keys:
        shape = header[f"{prefix}w1.weight"]["shape"]
        return GatedAudioConnector(shape_dimension(shape, 0))
    else:
        pass
    raise ValueError(f"unrecognized connector layout in {path}: {sorted(keys)}")


def shape_dimension(shape: object, index: int) -> int:
    if not isinstance(shape, list) or not all(
        isinstance(value, int) for value in shape
    ):
        raise ValueError(f"invalid tensor shape: {shape!r}")
    else:
        pass
    return int(shape[index])


def build_connector_from_state_dict(
    state_dict: Mapping[str, torch.Tensor],
) -> nn.Module:
    """Build and load a connector from its prefix-stripped state dict."""
    keys = set(state_dict)
    if keys == {"proj.weight"}:
        shape = state_dict["proj.weight"].shape
        connector: nn.Module = LinearAudioConnector(int(shape[1]), int(shape[0]))
    elif {"w1.weight", "w2.weight", "beta", "log_alpha"} <= keys:
        shape = state_dict["w1.weight"].shape
        connector = GatedAudioConnector(int(shape[0]))
    else:
        raise ValueError(f"unrecognized connector state dict keys: {sorted(keys)}")
    connector.load_state_dict(dict(state_dict), strict=True)
    connector.eval()
    return connector


__all__ = [
    "AUDIO_END",
    "AUDIO_PAD",
    "AUDIO_START",
    "GatedAudioConnector",
    "HOP_LENGTH",
    "IM_END",
    "LinearAudioConnector",
    "MAX_AUDIO_SECONDS",
    "N_FFT",
    "SAMPLE_RATE",
    "build_connector",
    "build_connector_from_state_dict",
    "build_feature_extractor",
    "num_audio_tokens",
]
