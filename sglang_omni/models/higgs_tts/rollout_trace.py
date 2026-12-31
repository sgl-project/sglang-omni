# SPDX-License-Identifier: Apache-2.0
"""Serialize a Higgs rollout (delayed codes + logprobs) into the
meta_info.omni_rollout schema (issue #780 §1.1.1): one higgs_codes
discrete action stream with actions, logprobs, and the trainable-action mask.
"""

from __future__ import annotations

import torch

from sglang_omni.models.higgs_tts.utils import delay_pattern_action_mask
from sglang_omni.scheduling.omni_rollout import (
    OmniRolloutTrace,
    build_codebook_rollout_trace,
)


def build_omni_rollout_trace(
    delayed_codes: torch.Tensor,
    *,
    num_codebooks: int,
    codebook_vocab_size: int,
    delayed_logprobs: torch.Tensor | None = None,
    model_family: str = "higgs_tts",
    stage: str = "tts_engine",
    stream_name: str = "higgs_codes",
) -> OmniRolloutTrace:
    """Build the meta_info.omni_rollout dict from a delayed [L, N] code
    matrix and aligned [L, N] selected-action logprobs (None if not
    requested).

    The logprob contract is the sampler's canonical Higgs RL signal: fp32
    selected-action values from full-vocab log_softmax(logits / T) at the
    sampled code. Greedy rows (temperature ~= 0 or top_k == 1) use raw
    logits. Raises ValueError on shape disagreement or a non-finite logprob
    at a trainable action position.
    """
    if delayed_codes.ndim != 2:
        raise ValueError(
            f"delayed_codes must be 2-D [L, N], got shape {tuple(delayed_codes.shape)}"
        )
    else:
        pass
    L, N = delayed_codes.shape
    if N != num_codebooks:
        raise ValueError(
            f"delayed_codes has {N} codebooks but num_codebooks={num_codebooks}"
        )
    else:
        pass

    action_mask = delay_pattern_action_mask(delayed_codes)  # [L, N] bool

    if delayed_logprobs is not None:
        if tuple(delayed_logprobs.shape) != (L, N):
            raise ValueError(
                f"delayed_logprobs shape {tuple(delayed_logprobs.shape)} != "
                f"codes shape {(L, N)}"
            )
        else:
            pass
    else:
        pass

    return build_codebook_rollout_trace(
        delayed_codes,
        action_mask=action_mask,
        logprobs=delayed_logprobs,
        vocab_size=int(codebook_vocab_size),
        model_family=model_family,
        stage=stage,
        stream_name=stream_name,
    )


__all__ = ["build_omni_rollout_trace"]
