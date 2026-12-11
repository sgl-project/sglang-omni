# SPDX-License-Identifier: Apache-2.0
"""The rows Realization reads: a session's reference prefix once, then each block's plan and noisy media.

Ported from the Duo release (inclusionAI/Duo) duo/data/sequence.py and duo/data/sequence_materializer.py, for a session that generates one block at a time.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, replace

import torch

from sglang_omni.models.duo.block_spec import (
    AUDIO_LATENTS_PER_BLOCK,
    BLOCK_MS,
    FRAMES_PER_SECOND,
    VIDEO_LATENTS_PER_BLOCK,
    latent_spans_ms,
)

# Note (Junnan Li): The Duo release pads every sequence to a multiple of 128 rows, places time at 0.04 positions per millisecond and spreads a latent's patches over 32 spatial positions.
SEQUENCE_ROW_MULTIPLE = 128
POSITIONS_PER_MS = 0.04
SPATIAL_POSITIONS = 32
VIDEO_ROW_WIDTH = 96
AUDIO_ROW_WIDTH = 32


@dataclass(frozen=True)
class SequenceGroup:
    """Rows [start, end) of one kind: reference, shared, text, noisy, clean or padding. Rows outside the blocks have block -1."""

    kind: str
    block: int
    start: int
    end: int


@dataclass(frozen=True)
class RealizationSequence:
    video: torch.Tensor
    audio: torch.Tensor
    video_indices: torch.Tensor
    audio_indices: torch.Tensor
    text_indices: torch.Tensor
    positions: torch.Tensor
    tags: torch.Tensor
    roles: torch.Tensor
    time_ids: torch.Tensor
    groups: tuple[SequenceGroup, ...]
    refiner_text: torch.Tensor
    refiner_groups: tuple[SequenceGroup, ...]
    text_selection: torch.Tensor

    @property
    def device(self) -> torch.device:
        return self.video.device

    @property
    def length(self) -> int:
        return len(self.tags)

    def with_media(
        self, video: torch.Tensor, audio: torch.Tensor
    ) -> RealizationSequence:
        return replace(self, video=video, audio=audio)


def block_seed(seed: int, sample_id: str, block: int) -> int:
    return int(
        hashlib.sha256(f"{seed}:{sample_id}:{block}".encode()).hexdigest()[:15], 16
    )


def spatial_positions(height: int, width: int) -> list[torch.Tensor]:
    area = math.sqrt(height * width)
    return [
        (
            (1 - size / area) / 2
            + torch.arange(size // 2, dtype=torch.float64) * 2 / area
        )
        * SPATIAL_POSITIONS
        for size in (height, width)
    ]


def padded_layout(
    rows: int, groups: list[SequenceGroup]
) -> tuple[int, tuple[SequenceGroup, ...]]:
    length = max(
        SEQUENCE_ROW_MULTIPLE,
        math.ceil(rows / SEQUENCE_ROW_MULTIPLE) * SEQUENCE_ROW_MULTIPLE,
    )
    if length > rows:
        groups.append(SequenceGroup("padding", -1, rows, length))
    else:
        pass
    return length, tuple(groups)


def reference_sequence(
    reference: torch.Tensor, shared_h50: torch.Tensor, device: torch.device
) -> RealizationSequence:
    """The reference latent [24, 1, H, W] and the session's shared H50 rows, the KV prefix every block attends to."""
    channels, _, height, width = reference.shape
    video = (
        reference.reshape(channels, height // 2, 2, width // 2, 2)
        .permute(1, 3, 0, 2, 4)
        .reshape(-1, VIDEO_ROW_WIDTH)
    )
    reference_rows, shared_rows = len(video), len(shared_h50)
    rows = reference_rows + shared_rows
    length, groups = padded_layout(
        rows,
        [
            SequenceGroup("reference", -1, 0, reference_rows),
            SequenceGroup("shared", -1, reference_rows, rows),
        ],
    )
    positions = torch.zeros(length, 3, dtype=torch.float64)
    positions[:reference_rows, 1:] = torch.cartesian_prod(
        *spatial_positions(height, width)
    )
    positions[reference_rows:rows, 0] = torch.arange(
        -shared_rows, 0, dtype=torch.float64
    )
    tags = torch.zeros(length, dtype=torch.long)
    tags[reference_rows:rows] = 1
    roles = torch.full((length,), -1, dtype=torch.long)
    roles[:reference_rows] = 1
    return RealizationSequence(
        video=video.float()[None].to(device),
        audio=torch.zeros(1, 0, AUDIO_ROW_WIDTH, device=device),
        video_indices=torch.arange(reference_rows, device=device),
        audio_indices=torch.empty(0, dtype=torch.long, device=device),
        text_indices=torch.arange(reference_rows, rows, device=device),
        positions=positions.to(device),
        tags=tags.to(device),
        roles=roles.to(device),
        time_ids=torch.zeros(length, dtype=torch.long, device=device),
        groups=groups,
        refiner_text=shared_h50[None],
        refiner_groups=(SequenceGroup("shared", -1, 0, shared_rows),),
        text_selection=torch.arange(shared_rows, device=device),
    )


def block_sequence(
    block: int,
    shared_h50: torch.Tensor,
    plan_h50: torch.Tensor,
    height: int,
    width: int,
    device: torch.device,
) -> RealizationSequence:
    """The block's plan rows and its noisy video and audio rows, for latents of H x W."""
    plan_rows, shared_rows = len(plan_h50), len(shared_h50)
    audio_start = plan_rows + VIDEO_LATENTS_PER_BLOCK * height * width // 4
    rows = audio_start + 2 * AUDIO_LATENTS_PER_BLOCK
    length, groups = padded_layout(
        rows,
        [
            SequenceGroup("text", block, 0, plan_rows),
            SequenceGroup("noisy", block, plan_rows, rows),
        ],
    )
    start_ms = block * BLOCK_MS
    positions = torch.zeros(length, 3, dtype=torch.float64)
    positions[:plan_rows, 0] = start_ms * POSITIONS_PER_MS + torch.arange(
        plan_rows, dtype=torch.float64
    )
    heights, widths = spatial_positions(height, width)
    video = positions[plan_rows:audio_start].view(VIDEO_LATENTS_PER_BLOCK, -1, 3)
    # Note (Junnan Li): Times round through FP32 before FP64 storage, as in the Duo release.
    video[:, :, 0] = torch.tensor(
        [
            span[0] * POSITIONS_PER_MS
            for span in latent_spans_ms(round(start_ms * FRAMES_PER_SECOND / 1000))
        ]
    )[:, None]
    video[:, :, 1:] = torch.cartesian_prod(heights, widths)[None]
    positions[audio_start:rows, 0] = (
        start_ms * POSITIONS_PER_MS + torch.arange(AUDIO_LATENTS_PER_BLOCK)
    ).repeat(2)
    positions[audio_start : audio_start + AUDIO_LATENTS_PER_BLOCK, 2] = widths[0]
    positions[audio_start + AUDIO_LATENTS_PER_BLOCK : rows, 2] = widths[-1]
    tags = torch.zeros(length, dtype=torch.long)
    tags[:plan_rows] = 1
    tags[audio_start:rows] = 2
    roles = torch.full((length,), -1, dtype=torch.long)
    roles[:rows] = 1
    time_ids = torch.zeros(length, dtype=torch.long)
    time_ids[plan_rows:rows] = 1
    return RealizationSequence(
        video=torch.zeros(1, audio_start - plan_rows, VIDEO_ROW_WIDTH, device=device),
        audio=torch.zeros(1, rows - audio_start, AUDIO_ROW_WIDTH, device=device),
        video_indices=torch.arange(plan_rows, audio_start, device=device),
        audio_indices=torch.arange(audio_start, rows, device=device),
        text_indices=torch.arange(plan_rows, device=device),
        positions=positions.to(device),
        tags=tags.to(device),
        roles=roles.to(device),
        time_ids=time_ids.to(device),
        groups=groups,
        refiner_text=torch.cat((shared_h50, plan_h50.to(device)))[None],
        refiner_groups=(
            SequenceGroup("shared", -1, 0, shared_rows),
            SequenceGroup("text", block, shared_rows, shared_rows + plan_rows),
        ),
        text_selection=torch.arange(
            shared_rows, shared_rows + plan_rows, device=device
        ),
    )
