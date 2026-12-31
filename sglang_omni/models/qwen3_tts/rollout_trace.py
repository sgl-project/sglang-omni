# SPDX-License-Identifier: Apache-2.0
"""Serialize a Qwen3-TTS rollout into the meta_info.omni_rollout schema."""

from __future__ import annotations

import torch

from sglang_omni.scheduling.omni_rollout import (
    OmniRolloutTrace,
    build_codebook_rollout_trace,
)


def build_qwen3_tts_rollout_trace(
    semantic_ids: list[int],
    output_codes: list[torch.Tensor],
    *,
    semantic_logprobs: list[float],
    subtalker_logprobs: list[torch.Tensor],
    should_return_logprobs: bool,
    vocab_size: int,
) -> OmniRolloutTrace:
    """One row per talker step: codebook 0 is the id the talker drew, codebooks 1 to 15 the codes the subtalker drew for that frame.

    The step that draws the codec EOS runs no subtalker action, so its row keeps only codebook 0 in the action mask and holds 0 elsewhere.
    """
    frames = torch.stack(output_codes).to(device="cpu", dtype=torch.long)
    frame_count, codebook_count = frames.shape
    step_count = len(semantic_ids)
    actions = torch.zeros(step_count, codebook_count, dtype=torch.long)
    actions[:, 0] = torch.tensor(semantic_ids)
    actions[:frame_count, 1:] = frames[:, 1:]
    action_mask = torch.zeros(step_count, codebook_count, dtype=torch.bool)
    action_mask[:, 0] = True
    action_mask[:frame_count, 1:] = True
    if should_return_logprobs:
        logprobs = torch.zeros(step_count, codebook_count, dtype=torch.float32)
        logprobs[:, 0] = torch.tensor(semantic_logprobs)
        logprobs[:frame_count, 1:] = torch.stack(subtalker_logprobs).cpu()
    else:
        logprobs = None
    return build_codebook_rollout_trace(
        actions,
        action_mask=action_mask,
        logprobs=logprobs,
        vocab_size=vocab_size,
        model_family="qwen3_tts",
        stage="tts_engine",
        stream_name="qwen3_tts_codes",
    )
