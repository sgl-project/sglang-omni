# SPDX-License-Identifier: Apache-2.0 AND MIT
# Inference recipe adapted from TMElyralab/MuseTalk, Copyright (c) 2024 Tencent Music Entertainment Group.
# See LICENSE for the upstream MIT permission notice.
"""MuseTalk 1.5's networks: Whisper-tiny audio features, the one-step UNet and the SD VAE decoder."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
from diffusers import AutoencoderKL, UNet2DConditionModel
from huggingface_hub import hf_hub_download
from transformers import WhisperFeatureExtractor, WhisperModel

from sglang_omni.models.musetalk.node import FPS, LOOKAHEAD_FRAMES

MUSETALK_REPO = "TMElyralab/MuseTalk"
VAE_REPO = "stabilityai/sd-vae-ft-mse"
WHISPER_REPO = "openai/whisper-tiny"
SAMPLE_RATE_HZ = 16000
FEATURES_PER_FRAME = 50 // FPS
AUDIO_DIM = 384


def positional_encoding(length: int, dim: int = AUDIO_DIM) -> torch.Tensor:
    position = torch.arange(0, length, dtype=torch.float).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, dim, 2).float() * (-math.log(10000.0) / dim))
    encoding = torch.zeros(length, dim)
    encoding[:, 0::2] = torch.sin(position * div_term)
    encoding[:, 1::2] = torch.cos(position * div_term)
    return encoding


def frame_audio_features(
    hidden_states: tuple[torch.Tensor, ...], first_feature: int, frames: int
) -> torch.Tensor:
    """The audio prompt of each of `frames` frames from Whisper feature `first_feature` on: every encoder layer's features of the frame and `LOOKAHEAD_FRAMES` frames to each side."""
    features = torch.stack(hidden_states, dim=2)[0]
    reach = LOOKAHEAD_FRAMES * FEATURES_PER_FRAME
    windows = torch.stack(
        [
            features[center - reach : center + reach + FEATURES_PER_FRAME]
            for center in range(
                first_feature,
                first_feature + frames * FEATURES_PER_FRAME,
                FEATURES_PER_FRAME,
            )
        ]
    )
    return windows.reshape(frames, -1, windows.shape[-1])


class MuseTalkModel:
    def __init__(
        self, device: torch.device, dtype: torch.dtype = torch.float16
    ) -> None:
        self.device = device
        self.dtype = dtype
        self.feature_extractor = WhisperFeatureExtractor.from_pretrained(WHISPER_REPO)
        self.whisper = (
            WhisperModel.from_pretrained(WHISPER_REPO)
            .encoder.to(device=device, dtype=dtype)
            .eval()
        )
        config = json.loads(
            Path(
                hf_hub_download(MUSETALK_REPO, "musetalkV15/musetalk.json")
            ).read_text()
        )
        with torch.device(device):
            self.unet = UNet2DConditionModel(**config)
        self.unet.load_state_dict(
            torch.load(
                hf_hub_download(MUSETALK_REPO, "musetalkV15/unet.pth"),
                map_location=device,
                weights_only=True,
            )
        )
        self.unet.to(dtype=dtype).eval()
        self.vae = (
            AutoencoderKL.from_pretrained(VAE_REPO)
            .to(device=device, dtype=dtype)
            .eval()
        )
        self.timesteps = torch.tensor([0], device=device)
        self.unet_forward = self.unet
        self.vae_decode = self.vae.decode
        self.encoding: torch.Tensor | None = None

    def compile(self) -> None:
        self.unet_forward = torch.compile(self.unet)
        self.vae_decode = torch.compile(self.vae.decode)

    @torch.inference_mode()
    def audio_prompts(
        self, speech: np.ndarray, first_feature: int, frames: int
    ) -> torch.Tensor:
        mel = self.feature_extractor(
            speech, sampling_rate=SAMPLE_RATE_HZ, return_tensors="pt"
        ).input_features.to(self.device, dtype=self.dtype)
        hidden_states = self.whisper(mel, output_hidden_states=True).hidden_states
        return frame_audio_features(hidden_states, first_feature, frames)

    @torch.inference_mode()
    def predict_latents(
        self, latents: torch.Tensor, audio_prompts: torch.Tensor
    ) -> torch.Tensor:
        if self.encoding is None:
            self.encoding = positional_encoding(audio_prompts.shape[1]).to(
                self.device, dtype=self.dtype
            )
        else:
            pass
        return self.unet_forward(
            latents.to(self.device, dtype=self.dtype),
            self.timesteps,
            encoder_hidden_states=audio_prompts + self.encoding,
        ).sample

    @torch.inference_mode()
    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """RGB uint8 faces, (N, 3, 256, 256), from predicted latents."""
        image = self.vae_decode(latents / self.vae.config.scaling_factor).sample
        image = (image / 2 + 0.5).clamp(0, 1)
        return (image.float() * 255).round().to(torch.uint8)


__all__ = [
    "MUSETALK_REPO",
    "MuseTalkModel",
    "SAMPLE_RATE_HZ",
    "VAE_REPO",
    "WHISPER_REPO",
    "frame_audio_features",
    "positional_encoding",
]
