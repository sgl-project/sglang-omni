# SPDX-License-Identifier: Apache-2.0
# Adapted from magenta/magenta-realtime, Copyright 2026 Google LLC (Apache-2.0).
"""Magenta RealTime 3 checkpoint layout, language model hyperparameters and token layout (mrt3_base)."""

from __future__ import annotations

from dataclasses import dataclass

ROLE_NAMES: tuple[str, ...] = (
    "bass",
    "drums",
    "other",
    "bass+drums",
    "bass+other",
    "drums+other",
    "bass+drums+other",
)
MASKED_TOKEN = -1
# Note (Junnan Li): The released snapshot of google/magenta-realtime-3 (tag mrt3-3.0.0) and the files serving reads from it.
MAGENTA_RT3_REVISION = "d432ee581d834114ee99e1b11cca1b1d91f5b61b"
LANGUAGE_MODEL_CHECKPOINT = "checkpoints/mrt3_base.safetensors"
SPECTROSTREAM_DIRECTORY = "resources/spectrostream"
MUSICCOCA_DIRECTORY = "resources/musiccoca"
SERVING_FILE_PATTERNS = (
    LANGUAGE_MODEL_CHECKPOINT,
    f"{SPECTROSTREAM_DIRECTORY}/*.safetensors",
    f"{MUSICCOCA_DIRECTORY}/*",
)
# Note (Junnan Li): SpectroStream codes of silent audio, one per output codebook.
SILENT_SPECTROSTREAM_TOKENS: tuple[int, ...] = (
    681, 886, 404, 457, 991, 119, 1023, 35, 48, 121, 200, 6,
)  # fmt: skip
# Note (Junnan Li): The official stream state bakes in sampling key 42 for its single row.
DEFAULT_SAMPLING_SEED = 42
# Note (Junnan Li): Style tokens past this level are masked, the official evaluation setup.
DEFAULT_STYLE_RVQ_LEVELS = 6
# Note (Junnan Li): The official export scales decoded samples by this gain before int16 conversion.
OUTPUT_GAIN = 0.5
FRAMES_PER_SECOND = 25


@dataclass(frozen=True, kw_only=True)
class GuidanceTokenRange:
    """A guidance scale binned to a token: scale = minimum_scale + scale_step * token."""

    minimum_scale: float
    scale_step: float
    largest_token: int

    @property
    def maximum_scale(self) -> float:
        return self.minimum_scale + self.scale_step * self.largest_token


@dataclass(frozen=True, kw_only=True)
class MagentaRT3Config:
    model_dimension: int = 3072
    num_heads: int = 24
    head_dimension: int = 128
    ffn_dimension: int = 8192
    encoder_layers: int = 10
    temporal_layers: int = 10
    # Note (Junnan Li): Encoder self-attention and temporal self- and cross-attention see this many past frames plus the current one.
    attention_past_frames: int = 50

    depth_model_dimension: int = 1024
    depth_num_heads: int = 8
    depth_head_dimension: int = 128
    depth_ffn_dimension: int = 4096
    depth_layers: int = 6

    output_codebooks: int = 12
    codebook_size: int = 1024
    # Note (Junnan Li): Output ids are unique across codebooks: id = reserved_tokens + level * codebook_size + code.
    reserved_tokens: int = 6
    start_token: int = 0

    style_tokens: int = 12
    style_codebook_rows: int = 1031
    style_embedding_dimension: int = 768
    input_audio_codebooks: int = 8
    input_audio_codebook_rows: int = 1031
    role_rows: int = 14
    # Note (Junnan Li): Inputs trained with token dropout put row reserved_tokens at the mask token and raw tokens one row later.
    dropout_token_offset: int = 7
    guidance_token_offset: int = 6
    style_guidance: GuidanceTokenRange = GuidanceTokenRange(
        minimum_scale=-1.0, scale_step=0.2, largest_token=25
    )
    audio_guidance: GuidanceTokenRange = GuidanceTokenRange(
        minimum_scale=0.0, scale_step=0.1, largest_token=20
    )
    role_guidance: GuidanceTokenRange = GuidanceTokenRange(
        minimum_scale=-1.0, scale_step=0.2, largest_token=25
    )
    regular_embedding_rows: int = 8448

    rope_max_wavelength: float = 10_000.0
    norm_epsilon: float = 1e-6
    logit_soft_cap: float = 30.0
    # Note (Junnan Li): Temporal self-attention probabilities are weighted by 1 - max(0, rate - alpha ** distance) at inference.
    distance_weighting_rate: float = 0.999
    distance_weighting_alpha: float = 0.9

    # Note (Junnan Li): Recommended A2A starting point from the model card.
    temperature: float = 1.0
    top_k: int = 30
    style_guidance_scale: float = 1.4
    audio_guidance_scale: float = 0.6
    role_guidance_scale: float = 3.6

    @property
    def vocabulary_size(self) -> int:
        return self.reserved_tokens + self.output_codebooks * self.codebook_size

    @property
    def guidance_ranges(self) -> tuple[GuidanceTokenRange, ...]:
        return (self.style_guidance, self.audio_guidance, self.role_guidance)

    @property
    def regular_channel_rows(self) -> tuple[int, ...]:
        """Rows per channel of the audio, role and guidance embedding, in input order."""
        guidance_rows = tuple(
            guidance.largest_token + 1 + self.guidance_token_offset
            for guidance in self.guidance_ranges
        )
        return (
            (self.input_audio_codebook_rows,) * self.input_audio_codebooks
            + (self.role_rows,)
            + guidance_rows
        )

    @property
    def regular_channels(self) -> int:
        return len(self.regular_channel_rows)


MRT3_BASE = MagentaRT3Config()

__all__ = [
    "DEFAULT_SAMPLING_SEED",
    "DEFAULT_STYLE_RVQ_LEVELS",
    "FRAMES_PER_SECOND",
    "GuidanceTokenRange",
    "LANGUAGE_MODEL_CHECKPOINT",
    "MAGENTA_RT3_REVISION",
    "MASKED_TOKEN",
    "MRT3_BASE",
    "MUSICCOCA_DIRECTORY",
    "MagentaRT3Config",
    "OUTPUT_GAIN",
    "ROLE_NAMES",
    "SERVING_FILE_PATTERNS",
    "SILENT_SPECTROSTREAM_TOKENS",
    "SPECTROSTREAM_DIRECTORY",
]
