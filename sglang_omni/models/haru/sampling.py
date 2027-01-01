# SPDX-License-Identifier: Apache-2.0
# Adapted from https://github.com/higurashi-ai/Haru (Apache-2.0), haru/haru/sampling.py in haru-speech 0.1.1.
"""Text-stream sampling, the DRY repetition penalty and incremental detokenization."""

from __future__ import annotations

import torch
from sglang.srt.utils import async_h2d
from tokenizers import Tokenizer

DRY_MULTIPLIER = 0.8
DRY_BASE = 1.75
DRY_LOOKBACK_TOKENS = 1024
DRY_MAX_MATCH_TOKENS = 32
DRY_MAX_PENALTY = 32.0


def dry_penalties(history: list[int]) -> dict[int, float]:
    """Penalty of every token that would extend an earlier repeat of the end of history."""
    last_index = len(history) - 1
    longest_matches: dict[int, int] = {}
    for match_end in range(
        last_index - 1, max(0, last_index - DRY_LOOKBACK_TOKENS) - 1, -1
    ):
        if history[match_end] != history[last_index]:
            continue
        else:
            match_length = 1
        while (
            match_length < DRY_MAX_MATCH_TOKENS
            and match_end - match_length >= 0
            and history[match_end - match_length] == history[last_index - match_length]
        ):
            match_length += 1
        next_token = history[match_end + 1]
        if match_length > longest_matches.get(next_token, 0):
            longest_matches[next_token] = match_length
        else:
            pass
    return {
        token: min(DRY_MAX_PENALTY, DRY_MULTIPLIER * DRY_BASE ** (match_length - 1))
        for token, match_length in longest_matches.items()
    }


class DryState:
    """Running DRY history of one text stream; exempt tokens never count."""

    def __init__(self, exempt_token_ids: set[int]) -> None:
        self.exempt_token_ids = exempt_token_ids
        self.history: list[int] = []
        self.penalties: dict[int, float] = {}

    def update(self, token: int) -> None:
        if token in self.exempt_token_ids:
            return
        else:
            self.history.append(token)
            self.history = self.history[
                -(DRY_LOOKBACK_TOKENS + DRY_MAX_MATCH_TOKENS + 1) :
            ]
            self.penalties = dry_penalties(self.history)


def apply_dry_batch(logits: torch.Tensor, states: list[DryState | None]) -> None:
    """Subtract the batch's sparse DRY penalties from logits in place."""
    rows: list[int] = []
    tokens: list[int] = []
    penalties: list[float] = []
    for row, state in enumerate(states):
        if state is not None:
            rows.extend([row] * len(state.penalties))
            tokens.extend(state.penalties)
            penalties.extend(state.penalties.values())
        else:
            pass
    if not penalties:
        return
    else:
        pass
    pairs = async_h2d(rows + tokens, dtype=torch.long, device=logits.device).view(2, -1)
    values = async_h2d(penalties, dtype=logits.dtype, device=logits.device)
    logits[pairs[0], pairs[1]] -= values


def sample_token(
    logits: torch.Tensor,
    temperature: float,
    top_k: int,
    top_p: float,
    generator: torch.Generator,
) -> torch.Tensor:
    """Token ids [B] drawn from float32 logits [B, vocabulary]; a zero temperature is greedy."""
    if temperature == 0:
        return logits.argmax(dim=-1)
    else:
        pass
    logits = logits / temperature
    if top_k < logits.shape[-1]:
        top_logits, top_token_ids = torch.topk(logits, top_k, dim=-1)
    else:
        top_logits, top_token_ids = torch.sort(logits, dim=-1, descending=True)
    probabilities = torch.softmax(top_logits, dim=-1)
    if top_p < 1:
        preceding_probability = probabilities.cumsum(dim=-1) - probabilities
        probabilities = probabilities * (preceding_probability < top_p)
    else:
        pass
    choice = torch.multinomial(probabilities, 1, generator=generator)
    return top_token_ids.gather(-1, choice)[:, 0]


class StreamDetokenizer:
    """Incremental text: a run of silent tokens reads as one space, and a character waits for all of its tokens."""

    def __init__(self, tokenizer: Tokenizer, silent_token_ids: set[int]) -> None:
        self.tokenizer = tokenizer
        self.silent_token_ids = silent_token_ids
        self.pending_token_ids: list[int] = []
        self.is_in_gap = False

    def push(self, token: int) -> str:
        if token in self.silent_token_ids:
            text = "" if self.is_in_gap else " "
            self.is_in_gap = True
            return text
        else:
            pass
        self.is_in_gap = False
        self.pending_token_ids.append(token)
        text = self.tokenizer.decode(self.pending_token_ids, skip_special_tokens=False)
        if text.endswith("\N{REPLACEMENT CHARACTER}"):
            return ""
        else:
            self.pending_token_ids.clear()
            return text
