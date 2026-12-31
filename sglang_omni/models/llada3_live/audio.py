# SPDX-License-Identifier: Apache-2.0
"""400 ms waveform to five projected rows with eight chunks of left context."""

import math
from collections import deque
from pathlib import Path

import torch
import torch.nn.functional as F
from pydantic import BaseModel
from safetensors import safe_open
from torch import nn
from transformers import WhisperFeatureExtractor

from sglang_omni.models.llada3_live.config import SAMPLE_RATE_HZ, SAMPLES_PER_BLOCK


class AudioConfig(BaseModel):
    d_model: int
    num_mel_bins: int
    encoder_layers: int
    encoder_attention_heads: int
    encoder_ffn_dim: int
    adapter_hidden_dim: int
    adapter_output_dim: int
    downsample_hidden_size: int


class LLaDA3LiveAudioAttention(nn.Module):
    def __init__(self, config: AudioConfig) -> None:
        super().__init__()
        self.heads = config.encoder_attention_heads
        for name in ("q_proj", "k_proj", "v_proj", "out_proj"):
            setattr(self, name, nn.Linear(config.d_model, config.d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        projections = [
            layer(x).view(len(x), self.heads, -1).transpose(0, 1).unsqueeze(0)
            for layer in (self.q_proj, self.k_proj, self.v_proj)
        ]
        out = F.scaled_dot_product_attention(*projections).squeeze(0).transpose(0, 1)
        return self.out_proj(out.reshape_as(x))


class LLaDA3LiveAudioEncoderLayer(nn.Module):
    def __init__(self, config: AudioConfig) -> None:
        super().__init__()
        self.self_attn_layer_norm = nn.LayerNorm(config.d_model)
        self.self_attn = LLaDA3LiveAudioAttention(config)
        self.final_layer_norm = nn.LayerNorm(config.d_model)
        self.fc1 = nn.Linear(config.d_model, config.encoder_ffn_dim)
        self.fc2 = nn.Linear(config.encoder_ffn_dim, config.d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.self_attn_layer_norm(x))
        return x + self.fc2(F.gelu(self.fc1(self.final_layer_norm(x))))


class LLaDA3LiveAudioEncoder(nn.Module):
    def __init__(self, config: AudioConfig) -> None:
        super().__init__()
        self.config = config
        channels = config.downsample_hidden_size
        self.conv1 = nn.Conv2d(1, channels, 3, 2, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, 3, 2, padding=1)
        self.conv3 = nn.Conv2d(channels, channels, 3, 2, padding=1)
        self.conv_out = nn.Linear(
            channels * ((config.num_mel_bins + 7) // 8), config.d_model, bias=False
        )
        self.layers = nn.ModuleList(
            LLaDA3LiveAudioEncoderLayer(config) for _ in range(config.encoder_layers)
        )
        self.layer_norm = nn.LayerNorm(config.d_model)

    def cnn(self, mel: torch.Tensor) -> torch.Tensor:
        """Encode padded mel chunks, restarting sinusoidal positions in each chunk."""
        x = mel.unsqueeze(1)
        x = F.gelu(self.conv3(F.gelu(self.conv2(F.gelu(self.conv1(x))))))
        # note (SolarisAdams): Keep the projection input contiguous to match the trained encoder's BF16 reduction order.
        x = self.conv_out(x.permute(0, 3, 1, 2).contiguous().flatten(2))
        steps, half = x.size(1), self.config.d_model // 2
        freq = torch.exp(
            torch.arange(half, dtype=torch.float32, device=x.device)
            * (-math.log(10000) / (half - 1))
        )
        pos = torch.arange(steps, device=x.device)[:, None] * freq
        return x + torch.cat([pos.sin(), pos.cos()], -1).to(x.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return self.layer_norm(x)


class LLaDA3LiveMultiModalProjector(nn.Module):
    def __init__(self, config: AudioConfig) -> None:
        super().__init__()
        self.projector = nn.Sequential(
            nn.Linear(config.d_model, config.adapter_hidden_dim),
            nn.GELU(),
            nn.Linear(config.adapter_hidden_dim, config.adapter_output_dim),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.projector(features)


class StreamingAudio(nn.Module):
    """Share the encoder and fixed-shape graphs, keeping each caller's CNN history separate."""

    def __init__(
        self, root: Path, config: AudioConfig, device: str, capture: bool
    ) -> None:
        super().__init__()
        self.audio_encoder = LLaDA3LiveAudioEncoder(config)
        self.multi_modal_projector = LLaDA3LiveMultiModalProjector(config)
        self.extractor = WhisperFeatureExtractor(feature_size=config.num_mel_bins)
        with safe_open(
            root / "model.safetensors", framework="pt", device="cpu"
        ) as checkpoint:
            self.load_state_dict(
                {
                    name.removeprefix("thinker."): checkpoint.get_tensor(name)
                    for name in checkpoint.keys()
                    if name.startswith(
                        ("thinker.audio_encoder.", "thinker.multi_modal_projector.")
                    )
                },
                strict=True,
            )
        self.to(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)
        self.graphs: dict[
            int, tuple[torch.cuda.CUDAGraph, torch.Tensor, torch.Tensor]
        ] = {}
        if capture:
            stream = torch.cuda.Stream(device=device)
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream), torch.inference_mode():
                for count in range(1, 10):
                    window = torch.zeros(
                        count * 5, config.d_model, device=device, dtype=torch.bfloat16
                    )
                    self.forward(window)
                    self.forward(window)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=stream):
                        result = self.forward(window)
                    self.graphs[count] = (graph, window, result)
            torch.cuda.current_stream().wait_stream(stream)
        else:
            pass

    def forward(self, window: torch.Tensor) -> torch.Tensor:
        return self.multi_modal_projector(self.audio_encoder(window)[-5:])

    @torch.inference_mode()
    def encode(self, pcm: bytes, history: deque[torch.Tensor]) -> torch.Tensor:
        if len(pcm) != 2 * SAMPLES_PER_BLOCK:
            raise ValueError("Expected one 400 ms mono PCM16 unit at 16 kHz")
        else:
            pass
        waveform = (
            torch.frombuffer(bytearray(pcm), dtype=torch.int16)
            .float()
            .div_(32768)
            .numpy()
        )
        features = self.extractor(
            waveform,
            sampling_rate=SAMPLE_RATE_HZ,
            padding=False,
            truncation=False,
            return_tensors="pt",
        ).input_features
        mel = F.pad(features, (0, 60)).to(self.audio_encoder.conv1.weight)
        current = self.audio_encoder.cnn(mel)[0, :5].contiguous()
        blocks = [*history, current]
        if self.graphs:
            graph, window, result = self.graphs[len(blocks)]
            torch.cat(blocks, out=window)
            graph.replay()
            projected = result.clone()
        else:
            projected = self.forward(torch.cat(blocks))
        if not torch.isfinite(projected).all():
            raise ValueError("Non-finite LLaDA3.0-Live audio embeddings")
        else:
            history.append(current)
            return projected
