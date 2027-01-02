# SPDX-License-Identifier: Apache-2.0
"""Step-Audio-2-mini acoustic encoder and text projection."""

from dataclasses import dataclass

import librosa
import torch
import torch.nn.functional as F
from torch import Tensor, nn

SAMPLE_RATE = 16000
CHUNK_SAMPLES = 25 * SAMPLE_RATE


@dataclass(frozen=True, kw_only=True)
class AudioConfig:
    n_mels: int
    n_audio_ctx: int
    n_audio_state: int
    n_audio_head: int
    n_audio_layer: int
    n_codebook_size: int
    llm_dim: int
    kernel_size: int
    adapter_stride: int


class Attention(nn.Module):
    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.query = nn.Linear(width, width)
        self.key = nn.Linear(width, width, bias=False)
        self.value = nn.Linear(width, width)
        self.out = nn.Linear(width, width)

    def forward(self, hidden_states: Tensor, valid_keys: Tensor) -> Tensor:
        query, key, value = (
            projection(hidden_states).unflatten(-1, (self.heads, -1)).transpose(1, 2)
            for projection in (self.query, self.key, self.value)
        )
        attended = F.scaled_dot_product_attention(
            query, key, value, attn_mask=valid_keys
        )
        return self.out(attended.transpose(1, 2).flatten(2))


class EncoderBlock(nn.Module):
    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        self.attn_ln = nn.LayerNorm(width)
        self.attn = Attention(width, heads)
        self.mlp_ln = nn.LayerNorm(width)
        self.mlp = nn.Sequential(
            nn.Linear(width, width * 4), nn.GELU(), nn.Linear(width * 4, width)
        )

    def forward(self, hidden_states: Tensor, valid_keys: Tensor) -> Tensor:
        hidden_states = hidden_states + self.attn(
            self.attn_ln(hidden_states), valid_keys
        )
        return hidden_states + self.mlp(self.mlp_ln(hidden_states))


class AudioEncoder(nn.Module):
    def __init__(self, config: AudioConfig) -> None:
        super().__init__()
        width = config.n_audio_state
        self.conv1 = nn.Conv1d(config.n_mels, width, 3, padding=1)
        self.conv2 = nn.Conv1d(width, width, 3, stride=2, padding=1)
        self.positional_embedding = nn.Embedding(config.n_audio_ctx, width)
        self.blocks = nn.ModuleList(
            EncoderBlock(width, config.n_audio_head)
            for _ in range(config.n_audio_layer)
        )
        self.after_norm = nn.LayerNorm(width)

    def forward(self, features: Tensor) -> Tensor:
        encoded = F.gelu(self.conv2(F.gelu(self.conv1(features))))
        encoded = encoded.transpose(1, 2)
        positions = torch.arange(encoded.shape[1], device=encoded.device)
        encoded = encoded + self.positional_embedding(positions)
        # The two extra mel frames provide convolution context, not attention keys.
        valid_keys = positions.unsqueeze(0) < encoded.shape[1] - 1
        for block in self.blocks:
            encoded = block(encoded, valid_keys)
        pooled = F.avg_pool1d(encoded.transpose(1, 2), 2).transpose(1, 2)
        return self.after_norm(pooled)


class Adapter(nn.Module):
    def __init__(self, config: AudioConfig) -> None:
        super().__init__()
        width = config.n_audio_state
        self.conv = nn.Conv1d(
            width, width, config.kernel_size, stride=config.adapter_stride, padding=1
        )
        self.linear1 = nn.Linear(width, 2048)
        self.linear2 = nn.Linear(2048, config.llm_dim)

    def forward(self, encoded: Tensor) -> Tensor:
        reduced = F.gelu(self.conv(encoded.transpose(1, 2))).transpose(1, 2)
        return self.linear2(F.relu(self.linear1(reduced)))


class AudioTower(nn.Module):
    def __init__(self, config: AudioConfig) -> None:
        super().__init__()
        self.encoder = AudioEncoder(config)
        self.adapter = Adapter(config)

    def forward(self, features: Tensor) -> Tensor:
        projected = self.adapter(self.encoder(features))
        pooled_frames = (features.shape[-1] - 1) // 4
        token_count = (pooled_frames + 1) // 2
        return projected[:, :token_count]


class MelFrontend:
    def __init__(self, mel_bins: int) -> None:
        self.window = torch.hann_window(400)
        self.filters = torch.from_numpy(
            librosa.filters.mel(sr=SAMPLE_RATE, n_fft=400, n_mels=mel_bins)
        )

    def __call__(self, waveform: Tensor, padding: int = 479) -> Tensor:
        spectrum = torch.stft(
            F.pad(waveform, (0, padding)),
            400,
            160,
            window=self.window,
            return_complex=True,
        )
        power = spectrum[..., :-1].abs().square()
        log_mel = (self.filters @ power).clamp_min(1e-10).log10()
        return ((log_mel.clamp_min(log_mel.max() - 8) + 4) / 4).unsqueeze(0)
