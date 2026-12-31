# SPDX-License-Identifier: Apache-2.0
"""Batched token sampling with independent random streams per request."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True, kw_only=True)
class MossSamplingParams:
    """Sampling policy shared by the text and audio channels."""

    do_sample: bool = False
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = -1
    repetition_penalty: float = 1.0


def rank_keys(scores: torch.Tensor) -> torch.Tensor:
    """Integer keys that sort like float32 scores, with the lower token first among equal scores."""
    bits = scores.view(torch.int32)
    ordered_bits = torch.where(bits < 0, bits ^ 0x7FFFFFFF, bits).long()
    tokens = torch.arange(scores.shape[-1], device=scores.device)
    return (ordered_bits << 32) - tokens


def sample_tokens(
    logits: torch.Tensor,
    seen_tokens: torch.Tensor,
    parameters: list[MossSamplingParams],
    exponential_noise: torch.Tensor | None,
) -> torch.Tensor:
    """Sample one token per row from logits of shape [batch, vocabulary].

    Args:
        seen_tokens: Tokens under the repetition penalty, shaped like logits.
        exponential_noise: One draw per token, or None when every row is greedy.
    """
    vocab_size = logits.shape[-1]
    penalty, temperature, top_p, top_k = (
        torch.tensor(
            [
                (
                    (row.repetition_penalty, row.temperature, row.top_p, row.top_k)
                    if row.do_sample
                    else (row.repetition_penalty, 1.0, 1.0, 1)
                )
                for row in parameters
            ],
            dtype=torch.float32,
            device=logits.device,
        )
        .T.unsqueeze(-1)
        .unbind()
    )
    penalized = torch.where(logits < 0, logits * penalty, logits / penalty)
    scores = torch.where(seen_tokens, penalized, logits)
    greedy_tokens = scores.argmax(dim=-1, keepdim=True)
    if exponential_noise is None:
        return greedy_tokens
    else:
        pass
    candidate_count = max(
        row.top_k if 0 < row.top_k < vocab_size else vocab_size
        for row in parameters
        if row.do_sample
    )
    scaled_scores = scores / temperature
    # note (XXXXRT666): topk may keep any of the tokens tied at its cutoff, and the cutoff here depends on the whole batch.
    candidate_tokens = rank_keys(scaled_scores).topk(candidate_count).indices
    candidate_scores = scaled_scores.gather(1, candidate_tokens)
    ranks = torch.arange(candidate_count, device=logits.device)
    probabilities = candidate_scores.masked_fill(
        (top_k > 0) & (ranks >= top_k), float("-inf")
    ).softmax(dim=-1)
    probabilities = probabilities.masked_fill(
        probabilities.cumsum(dim=-1) - probabilities >= top_p, 0.0
    )
    # note (XXXXRT666): the noise is indexed by token, so a draw does not depend on the other requests in the batch.
    choices = (probabilities / exponential_noise.gather(1, candidate_tokens)).argmax(
        dim=-1, keepdim=True
    )
    return torch.where(top_k == 1, greedy_tokens, candidate_tokens.gather(1, choices))
