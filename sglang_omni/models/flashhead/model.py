# SPDX-License-Identifier: Apache-2.0
# Model and inference recipe adapted from Soul-AILab/SoulX-FlashHead (Apache-2.0),
# Copyright 2024-2025 The Alibaba Wan Team Authors and Soul AI Lab.

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import AutoencoderKLLTXVideo
from huggingface_hub import hf_hub_download
from PIL import Image, ImageOps
from safetensors.torch import load_file
from torchvision.transforms.functional import center_crop
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC

from sglang_omni.models.flashhead.node import (
    FPS,
    GENERATED_FRAMES,
    MOTION_FRAMES,
    VIDEO_SIZE,
)

FLASHHEAD_REPO = "Soul-AILab/SoulX-FlashHead-1_3B"
FLASHHEAD_REVISION = "74d81686a7bd750b276ec1ade295bc4077c5868a"
WAV2VEC_REPO = "facebook/wav2vec2-base-960h"
WAV2VEC_REVISION = "22aad52d435eb6dbaf354bdad9b0da84ce7d6156"
SAMPLE_RATE_HZ = 16000
DIM = 1536
FFN_DIM = 8960
FREQ_DIM = 256
NUM_HEADS = 12
NUM_LAYERS = 30
LATENT_CHANNELS = 128
TEMPORAL_STRIDE = 8
SPATIAL_STRIDE = 32
AUDIO_WINDOW = 5
AUDIO_LAYERS = 12
AUDIO_DIM = 768
AUDIO_TOKENS = 32
AUDIO_HIDDEN_DIM = 512
# Note (Junnan Li): The Lite release's four distilled steps, which the official pipeline shifts as shifted_timestep does.
TIMESTEPS = [1000.0, 750.0, 500.0, 250.0, 0.0]
SAMPLE_SHIFT = 5.0
NUM_TRAIN_TIMESTEPS = 1000
SEED = 42


def shifted_timestep(t: torch.Tensor) -> torch.Tensor:
    t = t / NUM_TRAIN_TIMESTEPS
    return SAMPLE_SHIFT * t / (1 + (SAMPLE_SHIFT - 1) * t) * NUM_TRAIN_TIMESTEPS


def sinusoidal_embedding(position: torch.Tensor) -> torch.Tensor:
    sinusoid = torch.outer(
        position.type(torch.float64),
        torch.pow(
            10000,
            -torch.arange(
                FREQ_DIM // 2, dtype=torch.float64, device=position.device
            ).div(FREQ_DIM // 2),
        ),
    )
    return torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1).to(
        position.dtype
    )


def rope_frequencies(dim: int, end: int = 1024) -> torch.Tensor:
    freqs = 1.0 / (10000.0 ** (torch.arange(0, dim, 2)[: dim // 2].double() / dim))
    freqs = torch.outer(torch.arange(end, device=freqs.device), freqs)
    return torch.polar(torch.ones_like(freqs), freqs)


def grid_rope(
    head_dim: int, frames: int, height: int, width: int
) -> tuple[torch.Tensor, torch.Tensor]:
    half = head_dim // 2
    split = [half - 2 * (half // 3), half // 3, half // 3]
    f, h, w = (rope_frequencies(2 * n) for n in split)
    rope = torch.cat(
        [
            f[:frames].view(frames, 1, 1, -1).expand(frames, height, width, -1),
            h[:height].view(1, height, 1, -1).expand(frames, height, width, -1),
            w[:width].view(1, 1, width, -1).expand(frames, height, width, -1),
        ],
        dim=-1,
    ).reshape(frames * height * width, 1, -1)
    return rope.real.contiguous(), rope.imag.contiguous()


def apply_rope(
    x: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor]
) -> torch.Tensor:
    # Note (Junnan Li): The complex multiply written as real float64 arithmetic, so torch.compile
    # can fuse it (Inductor cannot generate code for complex ops); the result is bit-identical.
    _, s, n, _ = x.shape
    cos, sin = rope
    a, b = x[0].to(torch.float64).reshape(s, n, -1, 2).unbind(-1)
    rotated = torch.stack([a * cos - b * sin, a * sin + b * cos], dim=-1)
    return rotated.flatten(2).unsqueeze(0).to(x.dtype)


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    b, s, _ = q.shape
    q, k, v = (
        t.view(t.shape[0], t.shape[1], NUM_HEADS, -1).transpose(1, 2) for t in (q, k, v)
    )
    return F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, s, -1)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x.float()
        y = y * torch.rsqrt(y.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return y.to(x.dtype) * self.weight


class Attention(nn.Module):
    def __init__(self, eps: float = 1e-6) -> None:
        super().__init__()
        self.q = nn.Linear(DIM, DIM)
        self.k = nn.Linear(DIM, DIM)
        self.v = nn.Linear(DIM, DIM)
        self.o = nn.Linear(DIM, DIM)
        self.norm_q = RMSNorm(DIM, eps)
        self.norm_k = RMSNorm(DIM, eps)


class SelfAttention(Attention):
    def forward(
        self, x: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor]
    ) -> torch.Tensor:
        b, s, _ = x.shape
        q = self.norm_q(self.q(x)).view(b, s, NUM_HEADS, -1)
        k = self.norm_k(self.k(x)).view(b, s, NUM_HEADS, -1)
        return self.o(
            attention(
                apply_rope(q, rope).flatten(2),
                apply_rope(k, rope).flatten(2),
                self.v(x),
            )
        )


class CrossAttention(Attention):
    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        return self.o(
            attention(
                self.norm_q(self.q(x)), self.norm_k(self.k(context)), self.v(context)
            )
        )


class Block(nn.Module):
    def __init__(self, eps: float = 1e-6) -> None:
        super().__init__()
        self.self_attn = SelfAttention(eps)
        self.cross_attn = CrossAttention(eps)
        self.norm1 = nn.LayerNorm(DIM, eps=eps, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(DIM, eps=eps, elementwise_affine=False)
        self.norm3 = nn.LayerNorm(DIM, eps=eps)
        self.ffn = nn.Sequential(
            nn.Linear(DIM, FFN_DIM),
            nn.GELU(approximate="tanh"),
            nn.Linear(FFN_DIM, DIM),
        )
        self.modulation = nn.Parameter(torch.randn(1, 6, DIM) / DIM**0.5)

    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor,
        t_mod: torch.Tensor,
        rope: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        e = (self.modulation.to(dtype=t_mod.dtype) + t_mod).chunk(6, dim=1)
        x = x + self.self_attn(self.norm1(x) * (1 + e[1]) + e[0], rope) * e[2]
        # Note (Junnan Li): Each latent frame's tokens attend only to that frame's audio tokens.
        frames = context.shape[1]
        x = x + self.cross_attn(
            self.norm3(x).reshape(frames, -1, DIM), context[0]
        ).flatten(0, 1).unsqueeze(0)
        return x + self.ffn(self.norm2(x) * (1 + e[4]) + e[3]) * e[5]


class Head(nn.Module):
    def __init__(self, eps: float = 1e-6) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(DIM, eps=eps, elementwise_affine=False)
        self.head = nn.Linear(DIM, LATENT_CHANNELS)
        self.modulation = nn.Parameter(torch.randn(1, 2, DIM) / DIM**0.5)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        shift, scale = (self.modulation.to(dtype=t.dtype) + t[:, None]).chunk(2, dim=1)
        return self.head(self.norm(x) * (1 + scale) + shift)


class AudioProjection(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        first = AUDIO_WINDOW * AUDIO_LAYERS * AUDIO_DIM
        latter = (AUDIO_WINDOW + TEMPORAL_STRIDE - 1) * AUDIO_LAYERS * AUDIO_DIM
        self.proj1 = nn.Linear(first, AUDIO_HIDDEN_DIM)
        self.proj1_vf = nn.Linear(latter, AUDIO_HIDDEN_DIM)
        self.proj2 = nn.Linear(AUDIO_HIDDEN_DIM, AUDIO_HIDDEN_DIM)
        self.proj3 = nn.Linear(AUDIO_HIDDEN_DIM, AUDIO_TOKENS * DIM)
        self.norm = nn.LayerNorm(DIM)

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        """Context tokens, (1, latent frames, AUDIO_TOKENS, DIM), from the audio windows of a chunk's frames, (1, frames, AUDIO_WINDOW, AUDIO_LAYERS, AUDIO_DIM)."""
        mid = AUDIO_WINDOW // 2
        groups = audio[0, 1:].unflatten(0, (-1, TEMPORAL_STRIDE))
        # Note (Junnan Li): A latent frame stands for TEMPORAL_STRIDE video frames: its first frame's window reaches back, its last frame's forward, and the frames between give their own audio.
        latter = torch.cat(
            [
                groups[:, :1, : mid + 1].flatten(1, 2),
                groups[:, 1:-1, mid : mid + 1].flatten(1, 2),
                groups[:, -1:, mid:].flatten(1, 2),
            ],
            dim=1,
        )
        tokens = torch.cat(
            [
                torch.relu(self.proj1(audio[0, :1].flatten(1))),
                torch.relu(self.proj1_vf(latter.flatten(1))),
            ]
        )
        tokens = self.proj3(torch.relu(self.proj2(tokens)))
        return self.norm(tokens.view(-1, AUDIO_TOKENS, DIM))[None]


class FlashHeadTransformer(nn.Module):
    def __init__(self, eps: float = 1e-6) -> None:
        super().__init__()
        self.patch_embedding = nn.Conv3d(2 * LATENT_CHANNELS, DIM, kernel_size=1)
        self.time_embedding = nn.Sequential(
            nn.Linear(FREQ_DIM, DIM), nn.SiLU(), nn.Linear(DIM, DIM)
        )
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(DIM, 6 * DIM))
        self.blocks = nn.ModuleList([Block(eps) for _ in range(NUM_LAYERS)])
        self.head = Head(eps)
        self.audio_proj = AudioProjection()

    def forward(
        self,
        x: torch.Tensor,
        timestep: torch.Tensor,
        audio: torch.Tensor,
        reference: torch.Tensor,
        rope: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        x = self.patch_embedding(torch.cat([x, reference], dim=1))
        grid = x.shape[2:]
        x = x.flatten(2).transpose(1, 2)
        t = self.time_embedding(sinusoidal_embedding(timestep.to(dtype=x.dtype)))
        t_mod = self.time_projection(t).unflatten(1, (6, DIM))
        context = self.audio_proj(audio.to(dtype=x.dtype))
        for block in self.blocks:
            x = block(x, context, t_mod, rope)
        x = self.head(x, t)
        return x.transpose(1, 2).unflatten(2, grid)


def rgb_to_lab(rgb: torch.Tensor) -> torch.Tensor:
    linear = torch.where(rgb > 0.04045, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)
    xyz_from_rgb = torch.tensor(
        [
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041],
        ],
        dtype=rgb.dtype,
        device=rgb.device,
    )
    xyz = (linear.reshape(-1, 3) @ xyz_from_rgb.T).reshape(linear.shape)
    white = torch.tensor([0.95047, 1.0, 1.08883], dtype=rgb.dtype, device=rgb.device)
    xyz = torch.clamp(xyz / white, 1e-8, 1.0)
    f = torch.where(xyz > 0.008856, xyz ** (1 / 3), (903.3 * xyz + 16) / 116)
    return torch.stack(
        [
            116 * f[..., 1] - 16,
            500 * (f[..., 0] - f[..., 1]),
            200 * (f[..., 1] - f[..., 2]),
        ],
        dim=-1,
    )


def lab_to_rgb(lab: torch.Tensor) -> torch.Tensor:
    lightness, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    f_y = (lightness + 16) / 116
    f_x = a / 500 + f_y
    f_z = f_y - b / 200
    x = torch.where(f_x**3 > 0.008856, f_x**3, (116 * f_x - 16) / 903.3)
    y = torch.where(
        lightness > 903.3 * 0.008856, ((lightness + 16) / 116) ** 3, lightness / 903.3
    )
    z = torch.where(f_z**3 > 0.008856, f_z**3, (116 * f_z - 16) / 903.3)
    white = torch.tensor([0.95047, 1.0, 1.08883], dtype=lab.dtype, device=lab.device)
    xyz = torch.stack([x, y, z], dim=-1) * white
    rgb_from_xyz = torch.tensor(
        [
            [3.2404542, -1.5371385, -0.4985314],
            [-0.9692660, 1.8760108, 0.0415560],
            [0.0556434, -0.2040259, 1.0572252],
        ],
        dtype=lab.dtype,
        device=lab.device,
    )
    linear = (xyz.reshape(-1, 3) @ rgb_from_xyz.T).reshape(xyz.shape)
    rgb = torch.where(
        linear > 0.0031308, 1.055 * linear ** (1 / 2.4) - 0.055, 12.92 * linear
    )
    return torch.clamp(rgb, 0.0, 1.0)


def lab_statistics(picture: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The Lab mean and spread of each frame of a picture in [-1, 1], (1, 3, frames, H, W), as (1, frames, 1, 1, 3) each."""
    lab = rgb_to_lab(((picture + 1.0) / 2.0).permute(0, 2, 3, 4, 1))
    return lab.mean(dim=[2, 3], keepdim=True), lab.std(
        dim=[2, 3], keepdim=True, unbiased=False
    )


def match_colors(
    video: torch.Tensor, reference_mean: torch.Tensor, reference_std: torch.Tensor
) -> torch.Tensor:
    """Moves each frame's Lab mean and spread, of a video in [-1, 1] as (1, 3, frames, H, W), onto the reference picture's."""
    source_lab = rgb_to_lab(((video + 1.0) / 2.0).permute(0, 2, 3, 4, 1))
    source_std = source_lab.std(dim=[2, 3], keepdim=True, unbiased=False)
    corrected = (source_lab - source_lab.mean(dim=[2, 3], keepdim=True)) * (
        reference_std
        / torch.where(source_std < 1e-8, torch.ones_like(source_std), source_std)
    ) + reference_mean
    return (lab_to_rgb(corrected).permute(0, 4, 1, 2, 3) * 2.0 - 1.0).contiguous()


def portrait_tensor(picture: Image.Image) -> torch.Tensor:
    """The portrait scaled to cover VIDEO_SIZE square and center-cropped, as uint8 (1, 3, 1, H, W)."""
    # note (ratish): A camera stores a picture as its sensor read it and writes which way is up in a tag.
    upright = ImageOps.exif_transpose(picture)
    scale = max(VIDEO_SIZE / upright.height, VIDEO_SIZE / upright.width)
    resized = upright.convert("RGB").resize(
        (math.ceil(scale * upright.width), math.ceil(scale * upright.height)),
        resample=Image.BILINEAR,
    )
    pixels = torch.from_numpy(np.array(resized))[None].permute(0, 3, 1, 2)
    return center_crop(pixels.contiguous(), [VIDEO_SIZE, VIDEO_SIZE])[:, :, None]


def audio_windows(features: torch.Tensor, first: int, end: int) -> torch.Tensor:
    """Each frame's AUDIO_WINDOW of per-frame features, (1, end - first, AUDIO_WINDOW, ...), clamped at the window's end."""
    offsets = torch.arange(AUDIO_WINDOW) - AUDIO_WINDOW // 2
    indices = torch.arange(first, end)[:, None] + offsets[None]
    return features[indices.clamp(0, end - 1)][None].contiguous()


class FlashHeadModel:
    def __init__(
        self, device: torch.device, dtype: torch.dtype = torch.bfloat16
    ) -> None:
        self.device = device
        self.dtype = dtype
        self.latent_shape = (
            LATENT_CHANNELS,
            (GENERATED_FRAMES - 1) // TEMPORAL_STRIDE + 1,
            VIDEO_SIZE // SPATIAL_STRIDE,
            VIDEO_SIZE // SPATIAL_STRIDE,
        )
        self.rope = tuple(
            table.to(device)
            for table in grid_rope(DIM // NUM_HEADS, *self.latent_shape[1:])
        )
        with torch.device("meta"):
            self.transformer = FlashHeadTransformer()
        weights = load_file(
            hf_hub_download(
                FLASHHEAD_REPO,
                "Model_Lite/diffusion_pytorch_model.safetensors",
                revision=FLASHHEAD_REVISION,
            ),
            device=str(device),
        )
        # Note (Junnan Li): The release keeps a text embedding and an audio MLP its forward never reads.
        self.transformer.load_state_dict(
            {
                name: value.to(dtype)
                for name, value in weights.items()
                if not name.startswith(("text_embedding.", "audio_emb."))
            },
            assign=True,
        )
        self.transformer.eval().requires_grad_(False)
        self.vae = (
            AutoencoderKLLTXVideo.from_pretrained(
                FLASHHEAD_REPO, subfolder="VAE_LTX", revision=FLASHHEAD_REVISION
            )
            .to(device=device, dtype=dtype)
            .eval()
            .requires_grad_(False)
        )
        self.latents_mean = self.vae.latents_mean.to(dtype).view(1, -1, 1, 1, 1)
        self.latents_std = self.vae.latents_std.to(dtype).view(1, -1, 1, 1, 1)
        self.feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(
            WAV2VEC_REPO, revision=WAV2VEC_REVISION
        )
        # note (ratish): The checkpoint is a speech recognizer's; loaded as one with its training-time masking off, every weight has a place and no load report is printed.
        self.wav2vec = (
            Wav2Vec2ForCTC.from_pretrained(
                WAV2VEC_REPO, revision=WAV2VEC_REVISION, mask_time_prob=0.0
            )
            .wav2vec2.to(device)
            .eval()
            .requires_grad_(False)
        )
        self.timesteps = [
            shifted_timestep(torch.tensor([t], device=device)) for t in TIMESTEPS
        ]
        self.transformer_forward = torch.compile(
            self.transformer, mode="reduce-overhead"
        )
        self.vae_encode = torch.compile(self.vae.encode, mode="reduce-overhead")
        self.vae_decode = torch.compile(self.vae.decode, mode="reduce-overhead")

    @torch.inference_mode()
    def encode(self, video: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
        latents = self.vae_encode(video).latent_dist.sample(generator=generator)
        return ((latents - self.latents_mean) / self.latents_std)[0]

    @torch.inference_mode()
    def reference(
        self, picture: Image.Image, posterior_generator: torch.Generator
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The portrait in [-1, 1], (1, 3, 1, H, W), and the latents of it held for a chunk's frames."""
        portrait = (
            portrait_tensor(picture).to(self.device, dtype=self.dtype) / 255 - 0.5
        ) * 2
        return portrait, self.encode(
            portrait.repeat(1, 1, GENERATED_FRAMES, 1, 1), posterior_generator
        )

    @torch.inference_mode()
    def audio_features(self, speech: np.ndarray) -> torch.Tensor:
        """wav2vec 2.0's 12 layer outputs at FPS, (frames, AUDIO_LAYERS, AUDIO_DIM), from 16 kHz speech."""
        values = np.squeeze(
            self.feature_extractor(speech, sampling_rate=SAMPLE_RATE_HZ).input_values
        )
        values = torch.from_numpy(values).float().to(self.device)[None]
        frames = int(len(speech) * FPS / SAMPLE_RATE_HZ)
        # Note (Junnan Li): FlashHead resamples wav2vec's 50 Hz convolution features to the video rate before its transformer.
        features = F.interpolate(
            self.wav2vec.feature_extractor(values),
            size=frames,
            mode="linear",
            align_corners=True,
        ).transpose(1, 2)
        hidden, _ = self.wav2vec.feature_projection(features)
        encoder = self.wav2vec.encoder
        hidden = encoder.layer_norm(hidden + encoder.pos_conv_embed(hidden))
        layers = []
        for layer in encoder.layers:
            hidden = layer(hidden)
            layers.append(hidden[0])
        return torch.stack(layers, dim=1)

    @torch.inference_mode()
    def generate(
        self,
        audio: torch.Tensor,
        motion_latents: torch.Tensor,
        reference_latents: torch.Tensor,
        portrait_colors: tuple[torch.Tensor, torch.Tensor],
        noise_generator: torch.Generator,
        posterior_generator: torch.Generator,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """A chunk's frames in [-1, 1], (1, 3, frames, H, W), and the latents of its last MOTION_FRAMES."""
        latents = torch.randn(
            self.latent_shape,
            dtype=self.dtype,
            device=self.device,
            generator=noise_generator,
        )
        held = motion_latents.shape[1]
        for timestep, next_timestep in zip(self.timesteps[:-1], self.timesteps[1:]):
            latents[:, :held] = motion_latents
            flow = self.transformer_forward(
                latents[None], timestep, audio, reference_latents[None], self.rope
            )[0]
            sigma, next_sigma = (
                (t[:, None, None, None] / NUM_TRAIN_TIMESTEPS).to(self.dtype)
                for t in (timestep, next_timestep)
            )
            latents = (1 - next_sigma) * (
                latents - flow * sigma
            ) + next_sigma * torch.randn(
                latents.shape,
                dtype=self.dtype,
                device=self.device,
                generator=noise_generator,
            )
        latents[:, :held] = motion_latents
        video = self.vae_decode(
            (latents[None] * self.latents_std + self.latents_mean)
        ).sample
        video = match_colors(video, *portrait_colors)
        # note (ratish): The official pipeline draws only the diffusion noise from its seeded generator, so this sample has a generator of its own and the noise keeps that order.
        return video, self.encode(video[:, :, -MOTION_FRAMES:], posterior_generator)


__all__ = [
    "FLASHHEAD_REPO",
    "FLASHHEAD_REVISION",
    "FlashHeadModel",
    "FlashHeadTransformer",
    "SAMPLE_RATE_HZ",
    "SEED",
    "WAV2VEC_REPO",
    "WAV2VEC_REVISION",
    "audio_windows",
    "lab_statistics",
    "match_colors",
    "portrait_tensor",
]
