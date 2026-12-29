# SPDX-License-Identifier: Apache-2.0
"""Chunked SoVITS V5 mel synthesis: each chunk is prompted by the reference and the previous chunk's tail."""

from __future__ import annotations

import torch

from sglang_omni.models.gpt_sovits.sovits_v5.block_cache import BlockCacheConfig
from sglang_omni.models.gpt_sovits.sovits_v5.cfm import ConditionalFlowMatching

TOTAL_CHUNK_FRAMES = 1000
MAX_TARGET_CHUNK_FRAMES = 640
ROLLING_TAIL_FRAMES = 32
NOISE_TEMPERATURE = 0.875


def synthesize_mel(
    flow: ConditionalFlowMatching,
    reference_features: torch.Tensor,
    target_features: torch.Tensor,
    reference_mel: torch.Tensor,
    *,
    flow_steps: int,
    guidance_rate: float,
    target_lengths: list[int],
    generators: list[torch.Generator | None],
    block_cache_config: BlockCacheConfig,
) -> torch.Tensor:
    """Normalized mel [batch, mel, target frames] float32 for target_features [batch, 512, target frames].

    Targets are sorted longest first. References have the same frame count and each row keeps its own rolling tail.
    """
    reference_frames = reference_mel.shape[-1]
    assert reference_frames == reference_features.shape[-1] and reference_frames > 0
    chunk_frames = min(TOTAL_CHUNK_FRAMES - reference_frames, MAX_TARGET_CHUNK_FRAMES)
    batch, _, frames = target_features.shape
    reference_mel = reference_mel.expand(batch, -1, -1)
    reference_features = reference_features.expand(batch, -1, -1)
    prompt_mel, prompt_features = reference_mel, reference_features
    mel = reference_mel.new_zeros(batch, reference_mel.shape[1], frames)
    for start_frame in range(0, frames, chunk_frames):
        end_frame = min(start_frame + chunk_frames, frames)
        frame_lengths = [
            reference_frames + min(length, end_frame) - start_frame
            for length in target_lengths
            if length > start_frame
        ]
        active = len(frame_lengths)
        target_chunk = target_features[:active, :, start_frame:end_frame]
        conditioning = torch.cat(
            (prompt_features[:active], target_chunk), dim=-1
        ).transpose(1, 2)
        generated_mel = flow.sample(
            conditioning,
            prompt_mel[:active],
            flow_steps=flow_steps,
            guidance_rate=guidance_rate,
            temperature=NOISE_TEMPERATURE,
            frame_lengths=frame_lengths,
            generators=generators[:active],
            block_cache_config=block_cache_config,
        )[..., reference_frames:]
        mel[:active, :, start_frame:end_frame] = generated_mel
        if end_frame == frames:
            break
        else:
            pass
        # note (XXXXRT666): later chunks keep the reference prompt but end it with this chunk's last frames
        tail_frames = min(
            ROLLING_TAIL_FRAMES, reference_frames, generated_mel.shape[-1]
        )
        prefix_frames = reference_frames - tail_frames
        prompt_mel = torch.cat(
            (
                reference_mel[:active, :, :prefix_frames].float(),
                generated_mel[..., -tail_frames:],
            ),
            dim=-1,
        )
        prompt_features = torch.cat(
            (
                reference_features[:active, :, :prefix_frames],
                target_chunk[..., -tail_frames:],
            ),
            dim=-1,
        )
    return mel
