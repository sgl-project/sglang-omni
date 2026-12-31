# SPDX-License-Identifier: Apache-2.0
"""The meta_info.omni_rollout schema of /generate, shared by the audio models that return rollouts."""

from __future__ import annotations

from typing import Literal, TypedDict

import torch
from typing_extensions import Never

OMNI_ROLLOUT_VERSION = 1


class CodebookActionStream(TypedDict):
    name: str
    stage: str
    modality: Literal["audio"]
    action_type: Literal["discrete"]
    layout: Literal["codebook_2d"]
    flatten_order: Literal["time_major"]
    shape: list[int]
    vocab_size: int
    actions: list[list[int]]
    logprobs: list[list[float]] | None
    action_mask: list[list[int]]
    deterministic_mask: None
    channel_ids: list[int]
    channel_roles: list[str]


class OmniRolloutTrace(TypedDict):
    version: int
    model_family: str
    stages: list[str]
    total_action_count: int
    action_streams: list[CodebookActionStream]
    non_action_outputs: list[Never]


def build_codebook_rollout_trace(
    actions: torch.Tensor,
    *,
    action_mask: torch.Tensor,
    logprobs: torch.Tensor | None,
    vocab_size: int,
    model_family: str,
    stage: str,
    stream_name: str,
) -> OmniRolloutTrace:
    """Serialize sampled codes [steps, codebooks], the mask of the trainable ones and, if requested, their logprobs.

    Raises ValueError when a trainable action carries a non-finite logprob.
    """
    step_count, codebook_count = actions.shape
    if logprobs is None:
        serialized_logprobs = None
    elif not bool(torch.isfinite(logprobs[action_mask]).all()):
        raise ValueError(
            "non-finite logprob at a trainable action position; "
            "rollout logprob capture is inconsistent with the action mask"
        )
    else:
        serialized_logprobs = logprobs.to(torch.float32).tolist()
    stream: CodebookActionStream = {
        "name": stream_name,
        "stage": stage,
        "modality": "audio",
        "action_type": "discrete",
        "layout": "codebook_2d",
        "flatten_order": "time_major",
        "shape": [step_count, codebook_count],
        "vocab_size": vocab_size,
        "actions": actions.to(torch.long).tolist(),
        "logprobs": serialized_logprobs,
        "action_mask": action_mask.to(torch.int64).tolist(),
        # Omitted: action_mask==0 already marks every non-trainable position.
        "deterministic_mask": None,
        "channel_ids": list(range(codebook_count)),
        "channel_roles": [f"codebook_{index}" for index in range(codebook_count)],
    }
    return {
        "version": OMNI_ROLLOUT_VERSION,
        "model_family": model_family,
        "stages": [stage],
        "total_action_count": int(action_mask.sum().item()),
        "action_streams": [stream],
        "non_action_outputs": [],
    }
