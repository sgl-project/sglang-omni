# SPDX-License-Identifier: Apache-2.0
# Inference recipe adapted from Alibaba-Quark/LiveAvatar and Wan-Video/Wan2.2, Copyright 2024-2025 The Alibaba Wan Team Authors, Apache-2.0.

from __future__ import annotations

import html
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.models.normalization import AdaLayerNorm
from huggingface_hub import snapshot_download
from safetensors.torch import load_file
from torch.distributed import ProcessGroup
from torch.distributed import _functional_collectives as funcol
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import (
    AutoTokenizer,
    UMT5Config,
    UMT5EncoderModel,
    Wav2Vec2FeatureExtractor,
    Wav2Vec2ForCTC,
)

from sglang_omni.models.liveavatar.node import HEADS

WAN_REPO = "Wan-AI/Wan2.2-S2V-14B"
WAN_REVISION = "dab4e9c55bbe4c8c4d03db1c2c98c7f0ac9c454b"
LORA_REPO = "Quark-Vision/Live-Avatar"
LORA_REVISION = "92cdccd12a91e8a63767a7c821b7c75e51d5a172"
VAE_REPO = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
VAE_REVISION = "0fad780a534b6463e45facd96134c9f345acfa5b"
T5_CHECKPOINT = "models_t5_umt5-xxl-enc-bf16.pth"
T5_TOKENIZER = "google/umt5-xxl"
WAV2VEC = "wav2vec2-large-xlsr-53-english"

DTYPE = torch.bfloat16
DIM = 5120
FFN_DIM = 13824
HEAD_DIM = DIM // HEADS
LAYERS = 40
FREQ_DIM = 256
TEXT_DIM = 4096
TEXT_LEN = 512
AUDIO_DIM = 1024
AUDIO_LAYERS = 25
AUDIO_TOKENS = 4
AUDIO_INJECT_LAYERS = (0, 4, 8, 12, 16, 20, 24, 27, 30, 33, 36, 39)
LATENT_CHANNELS = 16
EPS = 1e-6
MOTION_FRAMES = 73
BLOCK_FRAMES = 3
LATENT_MOTION_FRAMES = (MOTION_FRAMES + 3) // 4
FRAME_PACK_BUCKETS = (1, 2, 16)
# Note (Junnan Li): Live Avatar's model places the reference frame's RoPE position 30 frames out, and at each step a random 4 to 30 frames ahead of the block.
REF_FRAME = 30
REF_DISTANCE = (4, 30)
ROPE_POSITIONS = 45000
LORA_SCALE = 64.0 / 128.0
FP8 = torch.float8_e4m3fn
FP8_MAX = torch.finfo(FP8).max
# Note (Junnan Li): the layers Live Avatar keeps in bf16 when its s2v_streaming_interact.py runs the DiT in FP8.
FP8_KEEP = (
    "text_embedding",
    "time_embedding",
    "time_projection",
    "head.head",
    "casual_audio_encoder.encoder.final_linear",
)
VAE_MEAN = (
    -0.7571,
    -0.7089,
    -0.9113,
    0.1075,
    -0.1745,
    0.9653,
    -0.1517,
    1.5508,
    0.4134,
    -0.0715,
    0.5517,
    -0.3632,
    -0.1922,
    -0.9497,
    0.2503,
    -0.2921,
)
VAE_STD = (
    2.8184,
    1.4541,
    2.3275,
    2.6558,
    1.2196,
    1.7708,
    2.6052,
    2.0743,
    3.2687,
    2.1526,
    2.8652,
    1.5579,
    1.6382,
    1.1253,
    2.8251,
    1.9160,
)
AUDIO_SAMPLE_RATE_HZ = 16000
WAV2VEC_FEATURE_HZ = 50
# Note (Junnan Li): Live Avatar reads the wav2vec2 features resampled from 50 Hz to 30 Hz.
AUDIO_FEATURE_HZ = 30


def wan_dir() -> Path:
    return Path(
        snapshot_download(
            WAN_REPO,
            revision=WAN_REVISION,
            allow_patterns=[
                "diffusion_pytorch_model*",
                T5_CHECKPOINT,
                f"{T5_TOKENIZER}/*",
                *(
                    f"{WAV2VEC}/{name}"
                    for name in (
                        "config.json",
                        "preprocessor_config.json",
                        "model.safetensors",
                    )
                ),
            ],
        )
    )


def fp32_autocast(device: torch.device):
    return torch.autocast(device.type, dtype=torch.float32)


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    dtype = q.dtype
    with sdpa_kernel(
        [
            SDPBackend.CUDNN_ATTENTION,
            SDPBackend.FLASH_ATTENTION,
            SDPBackend.EFFICIENT_ATTENTION,
            SDPBackend.MATH,
        ],
        set_priority=True,
    ):
        out = F.scaled_dot_product_attention(
            q.to(DTYPE).transpose(1, 2),
            k.to(DTYPE).transpose(1, 2),
            v.to(DTYPE).transpose(1, 2),
        )
    return out.transpose(1, 2).to(dtype)


def quantize_fp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    scale = (FP8_MAX / x.abs().max().float().clamp(min=1e-12)).clamp(max=FP8_MAX)
    return (x.float() * scale).clamp(-FP8_MAX, FP8_MAX).to(FP8), scale.reciprocal()


class FP8Linear(nn.Module):
    def __init__(self, linear: nn.Linear) -> None:
        super().__init__()
        self.out_features = linear.out_features
        weight, scale = quantize_fp8(linear.weight.detach())
        self.register_buffer("weight", weight)
        self.register_buffer("weight_scale", scale)
        self.bias = linear.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        flat, scale = quantize_fp8(x.reshape(-1, x.shape[-1]))
        out = torch._scaled_mm(  # noqa: leading-underscore  # torch API
            flat,
            self.weight.t(),
            scale_a=scale,
            scale_b=self.weight_scale,
            bias=self.bias,
            out_dtype=torch.bfloat16,
            use_fast_accum=True,
        )
        return out.view(*x.shape[:-1], self.out_features).to(x.dtype)


def quantize_linears(model: nn.Module) -> None:
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            full_name = f"{name}.{child_name}" if name else child_name
            if isinstance(child, nn.Linear) and not any(
                keep in full_name for keep in FP8_KEEP
            ):
                module.register_module(child_name, FP8Linear(child))
            else:
                pass


class RMSNorm(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x.float()
        return (y * torch.rsqrt(y.pow(2).mean(dim=-1, keepdim=True) + EPS)).type_as(
            x
        ) * self.weight


class LayerNorm(nn.LayerNorm):
    def __init__(self, dim: int, elementwise_affine: bool = False) -> None:
        super().__init__(dim, eps=EPS, elementwise_affine=elementwise_affine)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(x).type_as(x)


def rope_params(positions: int, dim: int) -> torch.Tensor:
    angles = torch.outer(
        torch.arange(positions),
        1.0 / torch.pow(10000, torch.arange(0, dim, 2).to(torch.float64).div(dim)),
    )
    return torch.polar(torch.ones_like(angles), angles)


class RopeTable:
    def __init__(self, device: torch.device) -> None:
        third = HEAD_DIM // 6
        # Note (Junnan Li): Live Avatar keeps its RoPE table in complex half precision, so the rotation is rounded the same way.
        self.parts = [
            (part.real.to(device), part.imag.to(device))
            for part in (
                rope_params(ROPE_POSITIONS, dim).to(torch.complex32).to(torch.complex64)
                for dim in (HEAD_DIM - 4 * third, 2 * third, 2 * third)
            )
        ]
        self.device = device
        self.indices: dict[tuple[int, int, int], torch.Tensor] = {}

    def axis(
        self, part: int, start: int, length: int, size: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cos, sin = self.parts[part]
        if start >= 0 and length == size:
            # Note (Junnan Li): Live Avatar wraps a position past the table's end to its start, so a Session runs on past the table.
            first = start % ROPE_POSITIONS
            wrapped = first + length - ROPE_POSITIONS
            if wrapped <= 0:
                return cos[first : first + length], sin[first : first + length]
            else:
                return (
                    torch.cat([cos[first:], cos[:wrapped]]),
                    torch.cat([sin[first:], sin[:wrapped]]),
                )
        else:
            key = (start, length, size)
        if key not in self.indices:
            first, last = (
                (start, size + start - 1) if start >= 0 else (-start, -size - start + 1)
            )
            self.indices[key] = torch.tensor(
                np.linspace(first, last, length).astype(int), device=self.device
            )
        else:
            pass
        index = self.indices[key]
        return cos[index], sin[index] if start >= 0 else -sin[index]

    def group(
        self,
        start: tuple[int, int, int],
        end: tuple[int, int, int],
        size: tuple[int, int, int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        lengths = [stop - first for first, stop in zip(start, end)]
        axes = [
            self.axis(part, first, length, extent)
            for part, (first, length, extent) in enumerate(zip(start, lengths, size))
        ]
        shapes = [(-1, 1, 1), (1, -1, 1), (1, 1, -1)]
        return tuple(
            torch.cat(
                [
                    table[k].view(*shape, table[k].shape[-1]).expand(*lengths, -1)
                    for table, shape in zip(axes, shapes)
                ],
                dim=-1,
            ).reshape(-1, sum(table[k].shape[-1] for table in axes))
            for k in (0, 1)
        )

    def rotation(
        self, groups: list[tuple[torch.Tensor, torch.Tensor]]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.cat([cos for cos, _ in groups]),
            torch.cat([sin for _, sin in groups]),
        )


def rope_apply(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    pairs = x.float().unflatten(-1, (-1, 2))
    real, imag = pairs[..., 0], pairs[..., 1]
    cos, sin = cos[None, :, None], sin[None, :, None]
    return torch.stack([real * cos - imag * sin, real * sin + imag * cos], -1).flatten(
        -2
    )


@dataclass
class LayerCache:
    k: torch.Tensor
    v: torch.Tensor
    cond_k: torch.Tensor | None = None
    cond_v: torch.Tensor | None = None


class StepCache:
    def __init__(
        self, tokens: int, device: torch.device, heads: slice = slice(0, HEADS)
    ) -> None:
        width = heads.stop - heads.start
        self.heads = heads
        self.layers = [
            LayerCache(
                k=torch.zeros(1, tokens, width, HEAD_DIM, dtype=DTYPE, device=device),
                v=torch.zeros(1, tokens, width, HEAD_DIM, dtype=DTYPE, device=device),
            )
            for _ in range(LAYERS)
        ]

    @property
    def tokens(self) -> int:
        return self.layers[0].k.shape[1]


@dataclass(frozen=True)
class Shard:
    group: ProcessGroup | None = None
    size: int = 1
    rank: int = 0

    @property
    def heads(self) -> slice:
        width = HEADS // self.size
        return slice(self.rank * width, (self.rank + 1) * width)

    def split(self, x: torch.Tensor, dim: int) -> torch.Tensor:
        if self.size == 1:
            return x
        else:
            pad = -x.shape[dim] % self.size
        shape = list(x.shape)
        shape[dim] = pad
        return torch.cat([x, x.new_zeros(shape)], dim=dim).chunk(self.size, dim=dim)[
            self.rank
        ]

    def exchange(self, x: torch.Tensor) -> torch.Tensor:
        return funcol.all_to_all_single(x.contiguous(), None, None, self.group)

    def to_heads(self, x: torch.Tensor) -> torch.Tensor:
        if self.size == 1:
            return x
        else:
            b, s, n, d = x.shape
        parts = self.exchange(
            x.view(b, s, self.size, n // self.size, d).permute(2, 0, 1, 3, 4)
        )
        return parts.permute(1, 0, 2, 3, 4).reshape(b, self.size * s, n // self.size, d)

    def to_tokens(self, x: torch.Tensor) -> torch.Tensor:
        if self.size == 1:
            return x
        else:
            b, s, h, d = x.shape
        parts = self.exchange(
            x.view(b, self.size, s // self.size, h, d).permute(1, 0, 2, 3, 4)
        )
        return parts.permute(1, 2, 0, 3, 4).reshape(b, s // self.size, self.size * h, d)

    def gather(self, x: torch.Tensor, length: int) -> torch.Tensor:
        if self.size == 1:
            return x
        else:
            return funcol.all_gather_tensor(x.contiguous(), 1, self.group)[:, :length]


class SelfAttention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.q = nn.Linear(DIM, DIM)
        self.k = nn.Linear(DIM, DIM)
        self.v = nn.Linear(DIM, DIM)
        self.o = nn.Linear(DIM, DIM)
        self.norm_q = RMSNorm(DIM)
        self.norm_k = RMSNorm(DIM)

    def qkv(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, s = x.shape[:2]
        return (
            self.norm_q(self.q(x)).view(b, s, HEADS, HEAD_DIM),
            self.norm_k(self.k(x)).view(b, s, HEADS, HEAD_DIM),
            self.v(x).view(b, s, HEADS, HEAD_DIM),
        )


class CrossAttention(SelfAttention):
    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        q = self.norm_q(self.q(x)).view(b, -1, HEADS, HEAD_DIM)
        k = self.norm_k(self.k(context)).view(b, -1, HEADS, HEAD_DIM)
        v = self.v(context).view(b, -1, HEADS, HEAD_DIM)
        return self.o(attention(q, k, v).flatten(2))


class Block(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.norm1 = LayerNorm(DIM)
        self.self_attn = SelfAttention()
        self.norm3 = LayerNorm(DIM, elementwise_affine=True)
        self.cross_attn = CrossAttention()
        self.norm2 = LayerNorm(DIM)
        self.ffn = nn.Sequential(
            nn.Linear(DIM, FFN_DIM),
            nn.GELU(approximate="tanh"),
            nn.Linear(FFN_DIM, DIM),
        )
        self.modulation = nn.Parameter(torch.zeros(1, 6, DIM))

    def forward(self, x, e, context, attend) -> torch.Tensor:
        with fp32_autocast(x.device):
            e = (self.modulation + e).chunk(6, dim=1)
        dtype = x.dtype
        y = attend(
            self.self_attn,
            (self.norm1(x).float() * (1 + e[1]) + e[0]).to(dtype),
        )
        x = x + y * e[2]
        x = x + self.cross_attn(self.norm3(x.to(DTYPE)).to(dtype), context)
        y = self.ffn((self.norm2(x).float() * (1 + e[4]) + e[3]).to(dtype))
        return (x + y * e[5]).to(dtype)


class CausalConv1d(nn.Module):
    def __init__(self, chan_in: int, chan_out: int, stride: int) -> None:
        super().__init__()
        self.conv = nn.Conv1d(chan_in, chan_out, 3, stride=stride)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.pad(x, (2, 0), mode="replicate"))


class MotionEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1_local = CausalConv1d(AUDIO_DIM, DIM // 4 * AUDIO_TOKENS, 1)
        self.conv1_global = CausalConv1d(AUDIO_DIM, DIM // 4, 1)
        self.conv2 = CausalConv1d(DIM // 4, DIM // 2, 2)
        self.conv3 = CausalConv1d(DIM // 2, DIM, 2)
        self.final_linear = nn.Linear(DIM, DIM)
        self.norm1 = nn.LayerNorm(DIM // 4, eps=EPS, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(DIM // 2, eps=EPS, elementwise_affine=False)
        self.norm3 = nn.LayerNorm(DIM, eps=EPS, elementwise_affine=False)
        self.padding_tokens = nn.Parameter(torch.zeros(1, 1, 1, DIM))

    def tail(self, x: torch.Tensor) -> torch.Tensor:
        x = F.silu(self.norm1(x)).transpose(1, 2)
        x = F.silu(self.norm2(self.conv2(x).transpose(1, 2))).transpose(1, 2)
        return F.silu(self.norm3(self.conv3(x).transpose(1, 2)))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b = x.shape[0]
        local = self.conv1_local(x)
        local = local.unflatten(1, (AUDIO_TOKENS, -1)).flatten(0, 1).transpose(1, 2)
        local = self.tail(local).unflatten(0, (b, AUDIO_TOKENS)).transpose(1, 2)
        local = torch.cat(
            [local, self.padding_tokens.repeat(b, local.shape[1], 1, 1)], dim=-2
        )
        glob = self.tail(self.conv1_global(x).transpose(1, 2))
        return self.final_linear(glob).unsqueeze(2), local


class CausalAudioEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = MotionEncoder()
        self.weights = nn.Parameter(torch.full((1, AUDIO_LAYERS, 1, 1), 0.01))

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        with fp32_autocast(features.device):
            weights = F.silu(self.weights)
            mixed = ((features * weights) / weights.sum(dim=1, keepdim=True)).sum(1)
            return self.encoder(mixed)


class AudioInjector(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.injector = nn.ModuleList(CrossAttention() for _ in AUDIO_INJECT_LAYERS)
        self.injector_adain_layers = nn.ModuleList(
            AdaLayerNorm(output_dim=DIM * 2, embedding_dim=DIM, chunk_dim=1)
            for _ in AUDIO_INJECT_LAYERS
        )


class FramePacker(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Conv3d(LATENT_CHANNELS, DIM, (1, 2, 2), stride=(1, 2, 2))
        self.proj_2x = nn.Conv3d(LATENT_CHANNELS, DIM, (2, 4, 4), stride=(2, 4, 4))
        self.proj_4x = nn.Conv3d(LATENT_CHANNELS, DIM, (4, 8, 8), stride=(4, 8, 8))

    def forward(self, motion: torch.Tensor) -> torch.Tensor:
        far, middle, near = motion[None, :, -sum(FRAME_PACK_BUCKETS) :].split(
            FRAME_PACK_BUCKETS[::-1], dim=2
        )
        return torch.cat(
            [
                self.proj(near).flatten(2).transpose(1, 2),
                self.proj_2x(middle).flatten(2).transpose(1, 2),
                self.proj_4x(far).flatten(2).transpose(1, 2),
            ],
            dim=1,
        )

    @staticmethod
    def groups(rows: int, cols: int) -> list[tuple]:
        near, middle, far = FRAME_PACK_BUCKETS
        return [
            ((-near, 0, 0), (0, rows, cols), (near, rows, cols)),
            (
                (-near - middle, 0, 0),
                (-near - middle + middle // 2, rows // 2, cols // 2),
                (middle, rows, cols),
            ),
            (
                (-near - middle - far, 0, 0),
                (-near - middle - far + far // 4, rows // 4, cols // 4),
                (far, rows, cols),
            ),
        ]


class Head(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.norm = LayerNorm(DIM)
        self.head = nn.Linear(DIM, LATENT_CHANNELS * 4)
        self.modulation = nn.Parameter(torch.zeros(1, 2, DIM))

    def forward(self, x: torch.Tensor, e: torch.Tensor, frames: int) -> torch.Tensor:
        dtype = x.dtype
        with fp32_autocast(x.device):
            shift, scale = (self.modulation + e.unsqueeze(1)).chunk(2, dim=1)
            x = self.head(
                (
                    self.norm(x).unflatten(1, (frames, -1)) * (1 + scale[None])
                    + shift[None]
                ).flatten(1, 2)
            )
        return x.to(dtype)


def sinusoidal_embedding(position: torch.Tensor) -> torch.Tensor:
    half = FREQ_DIM // 2
    position = position.to(torch.float64)
    angles = torch.outer(
        position, torch.pow(10000, -torch.arange(half).to(position).div(half))
    )
    return torch.cat([torch.cos(angles), torch.sin(angles)], dim=1)


@dataclass(frozen=True)
class Grid:
    rows: int
    cols: int

    @property
    def frame_tokens(self) -> int:
        return self.rows * self.cols


class LiveAvatarDiT(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.patch_embedding = nn.Conv3d(
            LATENT_CHANNELS, DIM, kernel_size=(1, 2, 2), stride=(1, 2, 2)
        )
        self.text_embedding = nn.Sequential(
            nn.Linear(TEXT_DIM, DIM), nn.GELU(approximate="tanh"), nn.Linear(DIM, DIM)
        )
        self.time_embedding = nn.Sequential(
            nn.Linear(FREQ_DIM, DIM), nn.SiLU(), nn.Linear(DIM, DIM)
        )
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(DIM, DIM * 6))
        self.blocks = nn.ModuleList(Block() for _ in range(LAYERS))
        self.head = Head()
        self.cond_encoder = nn.Conv3d(
            LATENT_CHANNELS, DIM, kernel_size=(1, 2, 2), stride=(1, 2, 2)
        )
        self.casual_audio_encoder = CausalAudioEncoder()
        self.audio_injector = AudioInjector()
        self.trainable_cond_mask = nn.Embedding(3, DIM)
        self.frame_packer = FramePacker()

    def embed_text(self, context: torch.Tensor) -> torch.Tensor:
        padded = torch.cat(
            [context, context.new_zeros(TEXT_LEN - len(context), TEXT_DIM)]
        )
        return self.text_embedding(padded[None])

    def time_modulation(
        self, t: torch.Tensor, frames: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        times = torch.cat([t.expand(1, frames), torch.zeros_like(t).expand(1, frames)])
        with fp32_autocast(t.device):
            e = self.time_embedding(sinusoidal_embedding(times.flatten()).float())
            e0 = self.time_projection(e).unflatten(1, (6, DIM))
        return e[:frames], e0[0:1], e0[frames : frames + 1]

    def inject_audio(
        self,
        index: int,
        x: torch.Tensor,
        local: torch.Tensor,
        glob: torch.Tensor,
        offset: int,
        frame_tokens: int,
    ) -> torch.Tensor:
        pieces = []
        end = min(offset + x.shape[1], local.shape[1] * frame_tokens)
        for frame in range(offset // frame_tokens, -(-end // frame_tokens)):
            low = max(offset, frame * frame_tokens) - offset
            high = min(end, (frame + 1) * frame_tokens) - offset
            hidden = self.audio_injector.injector_adain_layers[index](
                x[:, low:high], temb=glob[0, frame : frame + 1, 0]
            )
            pieces.append(
                self.audio_injector.injector[index](hidden, local[0, frame : frame + 1])
            )
        out = torch.cat(pieces, dim=1)
        return torch.cat(
            [(x[:, : out.shape[1]] + out).to(x.dtype), x[:, out.shape[1] :]], dim=1
        )

    def cond_rotation(
        self, rope: RopeTable, grid: Grid, ref_frame: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return rope.rotation(
            [
                rope.group(
                    (ref_frame, 0, 0),
                    (ref_frame + 1, grid.rows, grid.cols),
                    (1, grid.rows, grid.cols),
                ),
                *(
                    rope.group(*group)
                    for group in FramePacker.groups(grid.rows, grid.cols)
                ),
            ]
        )

    def prefill(
        self,
        ref: torch.Tensor,
        motion: torch.Tensor,
        context: torch.Tensor,
        cache: StepCache,
        rope: RopeTable,
        grid: Grid,
    ) -> None:
        ref_tokens = self.patch_embedding(ref[None]).flatten(2).transpose(1, 2)
        motion_tokens = self.frame_packer(motion)
        x = torch.cat([ref_tokens, motion_tokens], dim=1)
        mask = torch.cat(
            [
                self.trainable_cond_mask.weight[1].expand(ref_tokens.shape[1], DIM),
                self.trainable_cond_mask.weight[2].expand(motion_tokens.shape[1], DIM),
            ]
        )
        x = x + mask[None].to(x.dtype)
        _, _, zero = self.time_modulation(
            torch.zeros((), device=x.device), BLOCK_FRAMES
        )
        cos, sin = self.cond_rotation(rope, grid, REF_FRAME)
        heads = cache.heads
        for block, layer in zip(self.blocks, cache.layers):

            def attend(attn: SelfAttention, y: torch.Tensor) -> torch.Tensor:
                q, k, v = attn.qkv(y)
                layer.cond_k = k[:, :, heads].clone()
                layer.cond_v = v[:, :, heads].clone()
                out = attention(
                    rope_apply(q, cos, sin).type_as(v),
                    rope_apply(k, cos, sin).type_as(v),
                    v,
                )
                return attn.o(out.flatten(2))

            x = block(x, zero, context, attend)

    def forward(
        self,
        latents: torch.Tensor,
        t: torch.Tensor,
        audio: torch.Tensor,
        context: torch.Tensor,
        layers: list[LayerCache],
        slot: int,
        active: int,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cond_cos: torch.Tensor,
        cond_sin: torch.Tensor,
        shard: Shard,
    ) -> torch.Tensor:
        frames = latents.shape[1]
        audio = torch.cat(
            [audio[..., :1].repeat(1, 1, 1, MOTION_FRAMES), audio], dim=-1
        )
        glob, local = self.casual_audio_encoder(audio)
        glob = glob.to(DTYPE)[:, LATENT_MOTION_FRAMES:]
        local = local.to(DTYPE)[:, LATENT_MOTION_FRAMES:]
        x = self.patch_embedding(latents[None]) + self.cond_encoder.bias.view(
            1, -1, 1, 1, 1
        )
        rows, cols = x.shape[3], x.shape[4]
        x = x.flatten(2).transpose(1, 2)
        x = x + self.trainable_cond_mask.weight[0].to(x.dtype)
        e, noisy, _ = self.time_modulation(t, frames)
        tokens = x.shape[1]
        x = shard.split(x, 1)
        offset = shard.rank * x.shape[1]
        cos, sin = shard.split(cos, 0), shard.split(sin, 0)
        injected = dict(zip(AUDIO_INJECT_LAYERS, range(len(AUDIO_INJECT_LAYERS))))
        for index, (block, layer) in enumerate(zip(self.blocks, layers)):

            def attend(attn: SelfAttention, y: torch.Tensor) -> torch.Tensor:
                q, k, v = attn.qkv(y)
                q = shard.to_heads(rope_apply(q, cos, sin).type_as(v))
                k = shard.to_heads(rope_apply(k, cos, sin).type_as(v))
                v = shard.to_heads(v)
                layer.k[:, slot : slot + tokens] = k[:, :tokens]
                layer.v[:, slot : slot + tokens] = v[:, :tokens]
                keys = torch.cat(
                    [
                        layer.k[:, :active],
                        rope_apply(layer.cond_k, cond_cos, cond_sin).type_as(v),
                    ],
                    dim=1,
                )
                values = torch.cat([layer.v[:, :active], layer.cond_v], dim=1)
                out = shard.to_tokens(attention(q, keys, values))
                return attn.o(out.flatten(2))

            x = block(x, noisy, context, attend)
            if index in injected:
                x = self.inject_audio(
                    injected[index], x, local, glob, offset, rows * cols
                )
            else:
                pass
        x = self.head(shard.gather(x, tokens), e, frames)
        return (
            x[0]
            .view(frames, rows, cols, 1, 2, 2, LATENT_CHANNELS)
            .permute(6, 0, 3, 1, 4, 2, 5)
            .reshape(LATENT_CHANNELS, frames, rows * 2, cols * 2)
        )


def load_dit(device: torch.device) -> LiveAvatarDiT:
    root = wan_dir()
    with torch.device("meta"):
        model = LiveAvatarDiT()
    state = {}
    for shard in sorted(root.glob("diffusion_pytorch_model-*.safetensors")):
        state.update(
            {
                name: tensor.to(DTYPE)
                for name, tensor in load_file(shard, device=str(device)).items()
            }
        )
    model.load_state_dict(state, strict=True, assign=True)
    del state
    lora = load_file(
        Path(
            snapshot_download(
                LORA_REPO,
                revision=LORA_REVISION,
                allow_patterns=["liveavatar.safetensors"],
            )
        )
        / "liveavatar.safetensors",
        device=str(device),
    )
    modules = dict(model.named_modules())
    for name in [key for key in lora if ".lora_A." in key]:
        target = modules[name.split(".lora_A.")[0]]
        down = lora[name]
        up = lora[name.replace(".lora_A.", ".lora_B.")]
        target.weight.data += (up @ down) * LORA_SCALE
    del lora
    return model.eval().requires_grad_(False)


class PromptEncoder:
    """umt5-xxl's encoder, on the device only while it encodes a prompt."""

    def __init__(self, device: torch.device) -> None:
        root = wan_dir()
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(root / T5_TOKENIZER)
        config = UMT5Config(
            vocab_size=256384,
            d_model=4096,
            d_kv=64,
            d_ff=10240,
            num_layers=24,
            num_heads=64,
            relative_attention_num_buckets=32,
            relative_attention_max_distance=128,
            feed_forward_proj="gated-gelu",
            dropout_rate=0.0,
        )
        with torch.device("meta"):
            encoder = UMT5EncoderModel(config)
        names = {
            "token_embedding.weight": "shared.weight",
            "norm.weight": "encoder.final_layer_norm.weight",
        }
        wan_layers = {
            "norm1.weight": "layer.0.layer_norm.weight",
            "attn.q.weight": "layer.0.SelfAttention.q.weight",
            "attn.k.weight": "layer.0.SelfAttention.k.weight",
            "attn.v.weight": "layer.0.SelfAttention.v.weight",
            "attn.o.weight": "layer.0.SelfAttention.o.weight",
            "pos_embedding.embedding.weight": "layer.0.SelfAttention.relative_attention_bias.weight",
            "norm2.weight": "layer.1.layer_norm.weight",
            "ffn.gate.0.weight": "layer.1.DenseReluDense.wi_0.weight",
            "ffn.fc1.weight": "layer.1.DenseReluDense.wi_1.weight",
            "ffn.fc2.weight": "layer.1.DenseReluDense.wo.weight",
        }
        state = {}
        for name, tensor in torch.load(
            root / T5_CHECKPOINT, map_location="cpu", weights_only=True
        ).items():
            if name in names:
                state[names[name]] = tensor
            else:
                _, layer, rest = name.split(".", 2)
                state[f"encoder.block.{layer}.{wan_layers[rest]}"] = tensor
        state["encoder.embed_tokens.weight"] = state["shared.weight"]
        encoder.load_state_dict(state, strict=True, assign=True)
        self.encoder = encoder.to(dtype=DTYPE).eval()

    @torch.no_grad()
    def encode(self, prompt: str) -> torch.Tensor:
        text = re.sub(r"\s+", " ", html.unescape(html.unescape(prompt)).strip()).strip()
        tokens = self.tokenizer(
            [text],
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=TEXT_LEN,
            add_special_tokens=True,
        )
        weights = {name: p.data for name, p in self.encoder.named_parameters()}
        self.encoder.to(self.device)
        hidden = self.encoder(
            input_ids=tokens.input_ids.to(self.device),
            attention_mask=tokens.attention_mask.to(self.device),
        ).last_hidden_state
        # Note (Junnan Li): The CPU still holds the weights, so taking them back copies nothing from the GPU.
        for name, parameter in self.encoder.named_parameters():
            parameter.data = weights[name]
        torch.cuda.empty_cache()
        return hidden[0, : int(tokens.attention_mask.sum())].clone()


class AudioFeatures:
    def __init__(self, device: torch.device) -> None:
        root = wan_dir() / WAV2VEC
        self.device = device
        self.extractor = Wav2Vec2FeatureExtractor.from_pretrained(root)
        # Note (Junnan Li): The checkpoint is a speech recognizer's with its masking vector, so loaded as one with its own config, as Live Avatar loads it, every weight has a place; the masking applies only in training.
        self.model = (
            Wav2Vec2ForCTC.from_pretrained(root)
            .wav2vec2.to(device=device, dtype=DTYPE)
            .eval()
        )

    @torch.no_grad()
    def __call__(self, speech: np.ndarray) -> torch.Tensor:
        values = self.extractor(
            speech, sampling_rate=AUDIO_SAMPLE_RATE_HZ, return_tensors="pt"
        ).input_values
        out = self.model(values.to(self.device, dtype=DTYPE), output_hidden_states=True)
        # Note (Junnan Li): Live Avatar reads the encoder's final layer norm as its last layer, where transformers 5 records the last layer before it.
        hidden = torch.cat([*out.hidden_states[:-1], out.last_hidden_state])
        return F.interpolate(
            hidden.transpose(1, 2),
            size=int(hidden.shape[1] / WAV2VEC_FEATURE_HZ * AUDIO_FEATURE_HZ),
            mode="linear",
            align_corners=True,
        ).transpose(1, 2)


__all__ = [
    "AudioFeatures",
    "Grid",
    "LiveAvatarDiT",
    "PromptEncoder",
    "RopeTable",
    "Shard",
    "StepCache",
    "load_dit",
]
