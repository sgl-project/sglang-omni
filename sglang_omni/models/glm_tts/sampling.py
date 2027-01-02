# SPDX-License-Identifier: Apache-2.0
"""Batched repetition-aware sampling for the GLM-TTS audio vocabulary."""

import torch

from sglang_omni.models.glm_tts.constants import (
    END_OF_AUDIO,
    SPEECH_TOKEN_COUNT,
    SPEECH_TOKEN_START,
)

# note (Haoyang Ping): A single repeat in this window triggers a draw from the full distribution.
HISTORY_SIZE = 10
NUCLEUS_PROBABILITY = 0.8
NUCLEUS_SIZE = 25


def draw(probabilities: torch.Tensor) -> torch.Tensor:
    """Sample one token per row without synchronizing the host."""
    noise = torch.empty_like(probabilities).exponential_()
    return (probabilities / noise).argmax(dim=1, keepdim=True)


def sample_speech(
    logits: torch.Tensor,
    history: torch.Tensor,
    can_stop: torch.Tensor,
) -> torch.Tensor:
    """Sample speech or the user delimiter using absolute output IDs padded with -1."""
    speech = logits[:, SPEECH_TOKEN_START : SPEECH_TOKEN_START + SPEECH_TOKEN_COUNT]
    stop = logits[:, END_OF_AUDIO].masked_fill(~can_stop, -torch.inf)
    eligible = torch.cat((speech, stop[:, None]), dim=1).float()
    probabilities = eligible.softmax(dim=1)
    # note (Haoyang Ping): Normalizing only the top-k scores would cut off the nucleus too early.
    largest, indices = probabilities.topk(NUCLEUS_SIZE, dim=1)
    nucleus = largest.masked_fill(
        (largest.cumsum(dim=1) - largest) >= NUCLEUS_PROBABILITY, 0
    )
    candidate = indices.gather(1, draw(nucleus))
    repeated = (history == candidate + SPEECH_TOKEN_START).any(dim=1, keepdim=True)
    chosen = torch.where(repeated, draw(probabilities), candidate).squeeze(1)
    return torch.where(
        chosen == SPEECH_TOKEN_COUNT, END_OF_AUDIO, chosen + SPEECH_TOKEN_START
    )
