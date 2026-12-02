# SPDX-License-Identifier: Apache-2.0
# Note (Junnan Li): The checkpoint's config.yaml files carry layer and head counts but not these widths, windows or code layout.

from __future__ import annotations

from dataclasses import dataclass

# Note (Junnan Li): Both embed to exactly zero, as the released model's initial history and unconditional guidance rows do.
INITIAL_CODE = -1
NULL_CONDITION_ID = -1
SPEECH_AUDIO_CODEBOOKS = 8


@dataclass(frozen=True, kw_only=True)
class GestureLMSpec:
    # Note (Junnan Li): The released model emits upper body with hands, then lower body with the root, then face.
    codebooks_per_part: tuple[int, int, int] = (8, 8, 4)
    codebook_size: int = 2048
    dim: int = 256
    codebook_dim: int = 128
    condition_dim: int = 4096
    text_vocab: int = 32001
    audio_vocab: int = 2049
    ffn_dim: int = 672
    temporal_layers: int = 4
    temporal_heads: int = 2
    depth_layers: int = 2
    depth_heads: int = 1
    self_context: int = 25
    memory_context: int = 50
    num_speakers: int = 101
    rope_max_period: float = 10_000.0

    @property
    def num_codebooks(self) -> int:
        return sum(self.codebooks_per_part)

    @property
    def depth_steps(self) -> int:
        return self.num_codebooks - 1

    @property
    def pad_code(self) -> int:
        return self.codebook_size

    @property
    def lower_body_codebooks(self) -> range:
        # Note (Junnan Li): The released model's lower-body depth steps attend to no speech memory and skip guidance.
        start = self.codebooks_per_part[0]
        return range(start, start + self.codebooks_per_part[1])


@dataclass(frozen=True, kw_only=True)
class MotionCodecSpec:
    features: int
    codebooks: int
    num_layers: int
    num_heads: int
    dim: int = 256
    codebook_dim: int = 128
    codebook_size: int = 2048
    ffn_dim: int = 2048
    context: int = 25
    layer_scale: float = 0.01
    rope_max_period: float = 10_000.0
    n_filters: int = 256
    upsample_ratio: int = 2
    residual_blocks: int = 2
    kernel_size: int = 7
    last_kernel_size: int = 7
    residual_kernel_size: int = 3
    dilation_base: int = 2
    compress: int = 2


__all__ = [
    "INITIAL_CODE",
    "NULL_CONDITION_ID",
    "SPEECH_AUDIO_CODEBOOKS",
    "GestureLMSpec",
    "MotionCodecSpec",
]
