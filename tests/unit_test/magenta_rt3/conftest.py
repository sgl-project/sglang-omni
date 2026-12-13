# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from sglang_omni.models.magenta_rt3.architecture import MagentaRT3Config
from sglang_omni.models.magenta_rt3.components.depthformer import (
    MagentaRT3LanguageModel,
)
from sglang_omni.models.magenta_rt3.components.spectrostream import SpectroStreamCodec
from sglang_omni.models.magenta_rt3.engine import MagentaRT3StreamEngine

TINY_CONFIG = MagentaRT3Config(
    model_dimension=64,
    num_heads=2,
    head_dimension=32,
    ffn_dimension=128,
    encoder_layers=1,
    temporal_layers=1,
    attention_past_frames=4,
    depth_model_dimension=64,
    depth_num_heads=2,
    depth_head_dimension=32,
    depth_ffn_dimension=128,
    depth_layers=1,
    style_embedding_dimension=32,
)


def create_tiny_model() -> MagentaRT3LanguageModel:
    """The released token layout around a tiny random transformer, in float32 on the CPU."""
    torch.manual_seed(0)
    model = MagentaRT3LanguageModel(
        TINY_CONFIG, dtype=torch.float32, device=torch.device("cpu")
    )
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.normal_(std=0.5)
    return model.eval()


def create_random_codec() -> SpectroStreamCodec:
    """A full-size SpectroStream with small random weights and distinct codebook entries."""
    torch.manual_seed(1)
    codec = SpectroStreamCodec().eval()
    with torch.no_grad():
        for parameter in codec.parameters():
            parameter.normal_(std=0.05)
        codec.codebooks.normal_()
        codec.codebook_squared_norms.copy_(codec.codebooks.square().sum(dim=-1))
    return codec


@pytest.fixture(scope="module")
def tiny_model() -> MagentaRT3LanguageModel:
    return create_tiny_model()


@pytest.fixture(scope="module")
def random_codec() -> SpectroStreamCodec:
    return create_random_codec()


def create_engine(max_rows: int) -> MagentaRT3StreamEngine:
    return MagentaRT3StreamEngine(
        create_tiny_model(), create_random_codec(), max_rows=max_rows
    )


def music_like_input(frames: int, seed: int) -> torch.Tensor:
    """[frames, 1920, 2] of a decaying tone burst every 10 frames plus a little noise."""
    generator = torch.Generator().manual_seed(seed)
    samples = torch.arange(frames * 1920) / 48_000
    envelope = torch.exp(-((samples * 25) % 10) * 0.5)
    tone = torch.sin(2 * torch.pi * (110 + 20 * seed) * samples) * envelope * 0.5
    noise = torch.randn(frames * 1920, generator=generator) * 0.01
    return (tone + noise).view(frames, 1920, 1).expand(-1, -1, 2).contiguous()


class FakeMusicCoCa:
    """Text embeddings from a fixed table and tokens read off the embedding, recording every call."""

    def __init__(self) -> None:
        self.embedded_texts: list[str] = []
        self.tokenized: list[torch.Tensor] = []

    def embed_text(
        self, texts: list[str], *, use_mapper: bool, seed: int = 0
    ) -> torch.Tensor:
        assert use_mapper and seed == 0
        self.embedded_texts.extend(texts)
        return torch.stack([self.text_vector(text) for text in texts])

    def text_vector(self, text: str) -> torch.Tensor:
        vector = torch.zeros(768)
        vector[sum(map(ord, text)) % 768] = 1.0
        return vector

    def embed_audio(self, waveform: torch.Tensor) -> torch.Tensor:
        vector = torch.zeros(768)
        vector[767] = 1.0
        return vector

    def tokenize(self, embeddings: torch.Tensor) -> torch.Tensor:
        self.tokenized.append(embeddings)
        return (embeddings[:12] * 1000).round().long().clamp(0, 1023)
