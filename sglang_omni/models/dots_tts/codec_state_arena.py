# SPDX-License-Identifier: Apache-2.0
"""Per-slot recurrent state for the incremental AudioVAE."""

from __future__ import annotations

import torch


class CodecStateArena:
    """Pack both LSTM tensors and decoder history into a single indexed commit."""

    def __init__(self, hidden: torch.Tensor, history_size: int) -> None:
        layers, slots, width = hidden.shape
        self.hidden_size = layers * width
        self.rows = hidden.new_zeros(slots, 2 * self.hidden_size + history_size)
        recurrent = self.rows[:, : 2 * self.hidden_size].view(slots, 2, layers, width)
        self.lstm_h, self.lstm_c = recurrent.permute(1, 2, 0, 3).unbind(0)
        self.history = self.rows[:, 2 * self.hidden_size :]

    def commit(
        self,
        slots: torch.Tensor,
        hidden_h: torch.Tensor,
        hidden_c: torch.Tensor,
        history: torch.Tensor,
    ) -> None:
        proposal = torch.cat(
            (
                hidden_h.transpose(0, 1).flatten(1),
                hidden_c.transpose(0, 1).flatten(1),
                history,
            ),
            dim=1,
        )
        self.rows.index_copy_(0, slots, proposal)
