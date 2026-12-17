# SPDX-License-Identifier: Apache-2.0
"""Find the token that continues a loop in generated text, on the host or for a batch of verify rows."""

import torch

MAX_WIDTH = 16
TOKEN_REPEATS = 4


def loop_length(width: int) -> int:
    """Tokens a repeated phrase covers before it counts as a loop: three turns and at least 12 tokens."""
    return width * max(3, (12 + width - 1) // width)


HISTORY_TOKENS = loop_length(MAX_WIDTH)


def loop_continuation(
    generated: list[int],
    *,
    pending: bool = False,
    digit_ids: frozenset[int] = frozenset(),
) -> int | None:
    """Detect a periodic suffix, optionally allowing one unresolved final token."""
    missing = int(pending)
    size = len(generated)
    stall = TOKEN_REPEATS - missing
    # Qwen emits one token per digit. Allow 100000 and use the longer
    # periodic suffix check below to catch sustained numeric loops.
    if (
        size >= stall
        and generated[-stall:] == generated[-1:] * stall
        and generated[-1] not in digit_ids
    ):
        return generated[-1]
    elif size + missing < 12 or generated[-1] not in generated[-MAX_WIDTH - 1 : -2]:
        return None
    else:
        pass
    for width in range(2, min((size + missing) // 3, MAX_WIDTH) + 1):
        if generated[-1] != generated[-1 - width]:
            continue
        else:
            length = loop_length(width) - missing
        if size >= length and generated[-length:-width] == generated[width - length :]:
            return generated[-width]
        else:
            continue
    return None


class VerifyLoopGuard:
    """Apply loop_continuation to every row of a speculative verify without reading tokens back.

    A verify row follows the committed output and the drafts before it, so each request slot keeps its last HISTORY_TOKENS committed tokens on the device.
    """

    def __init__(
        self, slots: int, digit_ids: frozenset[int], device: str | torch.device
    ) -> None:
        self.digit_ids = torch.tensor(sorted(digit_ids), device=device)
        # Distinct negative fillers never match a token or one another.
        self.filler = torch.arange(-HISTORY_TOKENS, 0, device=device)
        self.history = self.filler.repeat(slots, 1)
        widths = torch.arange(1, MAX_WIDTH + 1)
        lengths = torch.tensor(
            [TOKEN_REPEATS, *(loop_length(width) for width in widths[1:].tolist())]
        )
        # A phrase of width w repeats over its last L tokens when the last L - w equal those w earlier.
        compared = torch.arange(1, HISTORY_TOKENS - MAX_WIDTH + 1)
        self.newer = (HISTORY_TOKENS - compared).to(device)
        self.older = (
            (HISTORY_TOKENS - compared[None] - widths[:, None]).clamp(min=0).to(device)
        )
        self.is_unused = (compared[None] > (lengths - widths)[:, None]).to(device)

    def restart(
        self, slots: torch.Tensor, outputs: list[list[int]], next_ids: torch.Tensor
    ) -> None:
        """Begin each prefilled request with the output it kept through a retraction and its new token."""
        rows = self.filler.repeat(len(outputs), 1)
        for row, output in zip(rows, outputs, strict=True):
            if output:
                kept = torch.tensor(output[-HISTORY_TOKENS:], device=rows.device)
                row[-len(kept) :] = kept
            else:
                pass
        self.history[slots] = torch.cat([rows[:, 1:], next_ids.view(-1, 1)], dim=1)

    def commit(
        self, slots: torch.Tensor, token_ids: torch.Tensor, lengths: torch.Tensor
    ) -> None:
        """Append the leading lengths[i] tokens of row i."""
        extended = torch.cat([self.history[slots], token_ids], dim=1)
        kept = torch.arange(HISTORY_TOKENS, device=lengths.device) + lengths[:, None]
        self.history[slots] = extended.gather(1, kept)

    def block_loops(
        self,
        logits: torch.Tensor,
        slots: torch.Tensor,
        input_ids: torch.Tensor,
        is_guarded: torch.Tensor,
    ) -> None:
        """Mask the loop continuation in place.

        Args:
            logits: [requests, block, vocab].
            slots: [requests], the request slots.
            input_ids: [requests, block], the last committed token and then the drafts.
            is_guarded: [requests] bool.
        """
        tokens = torch.cat([self.history[slots], input_ids[:, 1:]], dim=1)
        suffixes = tokens.unfold(1, HISTORY_TOKENS, 1)
        is_periodic = (
            (suffixes[:, :, None, self.newer] == suffixes[:, :, self.older])
            | self.is_unused
        ).all(dim=-1)
        is_periodic[:, :, 0] &= ~torch.isin(suffixes[:, :, -1], self.digit_ids)
        is_loop = is_periodic.any(dim=-1) & is_guarded[:, None]
        # argmax returns the shortest repeated phrase.
        first = is_periodic.int().argmax(dim=-1, keepdim=True)
        continuation = suffixes.gather(2, HISTORY_TOKENS - 1 - first).clamp(min=0)
        penalty = torch.where(is_loop, -torch.inf, 0.0).to(logits.dtype)
        logits.scatter_add_(2, continuation, penalty[:, :, None])
