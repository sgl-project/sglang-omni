# SPDX-License-Identifier: Apache-2.0
# Adapted from https://github.com/higurashi-ai/Haru (Apache-2.0), haru/haru/config.py in haru-speech 0.1.1.
"""The fields of a Haru checkpoint's config.json that serving reads."""

from __future__ import annotations

import math
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, model_validator


class CodecConfig(BaseModel):
    """VibeVoice codec between 24 kHz audio and continuous latents."""

    model_config = ConfigDict(frozen=True)

    latent_dim: int = 64
    base_channels: int = 32
    # Decoder order; the encoder applies them in reverse.
    ratios: tuple[int, ...] = (8, 5, 5, 4, 2, 2)
    encoder_depths: tuple[int, ...] = (3, 3, 3, 3, 3, 3, 8)
    decoder_depths: tuple[int, ...] = (8, 3, 3, 3, 3, 3, 3)
    norm_eps: float = 1e-5
    latent_std: float = 0.5

    @property
    def frame_samples(self) -> int:
        return math.prod(self.ratios)


class HeadConfig(BaseModel):
    """MeanFlow head from an LM hidden state to the next audio latent."""

    model_config = ConfigDict(frozen=True)

    hidden_size: int = 2560
    latent_dim: int = 64
    num_layers: int = 4
    ffn_ratio: float = 3.0
    norm_eps: float = 1e-5
    interval_embed: float = 7.0
    num_steps: int = 1


class BackboneConfig(BaseModel):
    """The backbone fields the speech components need; SGLang reads the rest."""

    model_config = ConfigDict(frozen=True)

    hidden_size: int
    vocab_size: int
    eos_token_id: int | None = None


class HaruConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    model_type: Literal["haru"] = "haru"
    sample_rate: int = 24_000
    frame_samples: int = 3200
    latent_dim: int = 64
    pad_token_id: int = 248076
    eop_token_id: int = 248071
    lm: BackboneConfig
    codec: CodecConfig = CodecConfig()
    head: HeadConfig = HeadConfig()

    @model_validator(mode="after")
    def validate_codec_frame_size(self) -> Self:
        if self.codec.frame_samples != self.frame_samples:
            raise ValueError(
                f"codec ratios produce {self.codec.frame_samples} samples per frame, "
                f"but the checkpoint declares {self.frame_samples}"
            )
        else:
            return self
