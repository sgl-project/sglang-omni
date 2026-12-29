# SPDX-License-Identifier: Apache-2.0
# The prompt and portrait encoders of Wan2.1 I2V (Copyright 2024-2025 The Alibaba Wan Team Authors, Apache-2.0), on the weights LiveAct ships.
from __future__ import annotations

import html
import re
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, UMT5Config, UMT5EncoderModel

from sglang_omni.models.liveact.attention import LayerNorm

T5_FILE = "models_t5_umt5-xxl-enc-bf16.pth"
T5_TOKENIZER = "google/umt5-xxl"
CLIP_FILE = "models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth"
TEXT_LEN = 512
CLIP_SIZE = 224
CLIP_HEADS = 16
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
T5_NAMES = {
    "norm1": "layer.0.layer_norm",
    "attn.q": "layer.0.SelfAttention.q",
    "attn.k": "layer.0.SelfAttention.k",
    "attn.v": "layer.0.SelfAttention.v",
    "attn.o": "layer.0.SelfAttention.o",
    "pos_embedding.embedding": "layer.0.SelfAttention.relative_attention_bias",
    "norm2": "layer.1.layer_norm",
    "ffn.gate.0": "layer.1.DenseReluDense.wi_0",
    "ffn.fc1": "layer.1.DenseReluDense.wi_1",
    "ffn.fc2": "layer.1.DenseReluDense.wo",
}


class PromptEncoder:
    """umt5-xxl's encoder, on the CPU as the authors' streaming demo runs it, or on a GPU."""

    def __init__(self, snapshot: Path, device: torch.device) -> None:
        weights = torch.load(snapshot / T5_FILE, map_location="cpu", weights_only=True)
        embedding = weights.pop("token_embedding.weight")
        state = {
            "shared.weight": embedding,
            "encoder.embed_tokens.weight": embedding,
            "encoder.final_layer_norm.weight": weights.pop("norm.weight"),
        }
        for key, value in weights.items():
            _, layer, rest = key.split(".", 2)
            state[
                f"encoder.block.{layer}.{T5_NAMES[rest.removesuffix('.weight')]}.weight"
            ] = value
        config = UMT5Config(
            vocab_size=embedding.shape[0],
            d_model=embedding.shape[1],
            d_kv=64,
            d_ff=state["encoder.block.0.layer.1.DenseReluDense.wo.weight"].shape[1],
            num_layers=1 + max(int(key.split(".")[1]) for key in weights),
            num_heads=64,
            relative_attention_num_buckets=32,
            feed_forward_proj="gated-gelu",
            layer_norm_epsilon=1e-6,
        )
        with torch.device("meta"):
            encoder = UMT5EncoderModel(config)
        encoder.load_state_dict(state, assign=True)
        self.device = device
        self.encoder = encoder.to(device).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(snapshot / T5_TOKENIZER)

    @torch.no_grad()
    def encode(self, prompt: str) -> torch.Tensor:
        # note (ratish): Wan also runs the prompt through ftfy, which repairs mis-decoded text and folds full-width and curly characters; the stage does not, so such a prompt tokenizes differently.
        prompt = re.sub(
            r"\s+", " ", html.unescape(html.unescape(prompt)).strip()
        ).strip()
        tokens = self.tokenizer(
            [prompt],
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=TEXT_LEN,
        )
        hidden = self.encoder(
            input_ids=tokens.input_ids.to(self.device),
            attention_mask=tokens.attention_mask.to(self.device),
        ).last_hidden_state
        return hidden[0, : int(tokens.attention_mask.sum())].cpu()


class VisionBlock(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm1 = LayerNorm(dim, eps=1e-5, elementwise_affine=True)
        self.attn = nn.Module()
        self.attn.to_qkv = nn.Linear(dim, dim * 3)
        self.attn.proj = nn.Linear(dim, dim)
        self.norm2 = LayerNorm(dim, eps=1e-5, elementwise_affine=True)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4), nn.GELU(), nn.Linear(dim * 4, dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, s, c = x.shape
        q, k, v = (
            self.attn.to_qkv(self.norm1(x))
            .view(b, s, 3, CLIP_HEADS, c // CLIP_HEADS)
            .permute(2, 0, 3, 1, 4)
        )
        attn = F.scaled_dot_product_attention(q, k, v).transpose(1, 2)
        x = x + self.attn.proj(attn.reshape(b, s, c))
        return x + self.mlp(self.norm2(x))


class VisionTransformer(nn.Module):
    def __init__(self, dim: int, patch: int, layers: int) -> None:
        super().__init__()
        self.patch_embedding = nn.Conv2d(3, dim, patch, stride=patch, bias=False)
        self.cls_embedding = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embedding = nn.Parameter(
            torch.zeros(1, (CLIP_SIZE // patch) ** 2 + 1, dim)
        )
        self.pre_norm = LayerNorm(dim, eps=1e-5, elementwise_affine=True)
        self.transformer = nn.Sequential(*[VisionBlock(dim) for _ in range(layers)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embedding(x).flatten(2).permute(0, 2, 1)
        x = torch.cat([self.cls_embedding.expand(x.size(0), -1, -1), x], dim=1)
        return self.transformer(self.pre_norm(x + self.pos_embedding))


class PortraitEncoder:
    """The CLIP image encoder; with offload it waits on the CPU and moves to the GPU only to encode, as the authors' generate.py does."""

    def __init__(self, snapshot: Path, device: torch.device, offload: bool) -> None:
        weights = torch.load(
            snapshot / CLIP_FILE, map_location="cpu", weights_only=True
        )
        # Note (Junnan Li): Wan reads the features before the last of the 32 blocks.
        layers = max(
            int(key.split(".")[2])
            for key in weights
            if key.startswith("visual.transformer.")
        )
        state = {
            key.removeprefix("visual."): value
            for key, value in weights.items()
            if key.startswith("visual.")
            and not key.startswith(("visual.post_norm", "visual.head"))
            and not key.startswith(f"visual.transformer.{layers}.")
        }
        patch = state["patch_embedding.weight"]
        with torch.device("meta"):
            model = VisionTransformer(patch.shape[0], patch.shape[-1], layers)
        model.load_state_dict(state, assign=True)
        self.device = device
        self.offload = offload
        self.model = model.to(device, dtype=torch.bfloat16).eval()

    @torch.no_grad()
    def encode(self, image: torch.Tensor) -> torch.Tensor:
        pixels = F.interpolate(
            image[0].transpose(0, 1),
            size=(CLIP_SIZE, CLIP_SIZE),
            mode="bicubic",
            align_corners=False,
        )
        pixels = pixels.mul_(0.5).add_(0.5)
        mean = torch.tensor(CLIP_MEAN, dtype=pixels.dtype, device=pixels.device)
        std = torch.tensor(CLIP_STD, dtype=pixels.dtype, device=pixels.device)
        pixels = pixels.sub_(mean[:, None, None]).div_(std[:, None, None])
        self.model.to(self.device)
        with torch.autocast(self.device.type, dtype=torch.bfloat16):
            features = self.model(pixels)
        if self.offload:
            self.model.to("cpu")
        else:
            pass
        return features


__all__ = ["PortraitEncoder", "PromptEncoder"]
