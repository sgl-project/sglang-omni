# SPDX-License-Identifier: Apache-2.0
"""Applies a sampling step's penalties in one kernel launch."""

from __future__ import annotations

import torch
from sglang.srt.sampling.penalties import PenaltyRows
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
from sglang.srt.sampling.verify_rows import VerifyRows
from sglang.srt.utils.device import get_device_sm

from sglang_omni.platforms import current_platform

# note (ratish): the kernel stages rows with cp.async, which needs sm_80.
HAS_PENALTY_KERNEL = current_platform.is_cuda() and get_device_sm() >= 80


class OneKernelPenaltyRows(PenaltyRows):
    """The penalties of a step in which every row has one."""

    def apply(self, logits: torch.Tensor) -> None:
        # note (ratish): a decode row is a block of width one, whose only token the history already counts, so its value is not read.
        root_tokens = self.penalty_indices.view(-1, 1)
        self.apply_verify(logits, VerifyRows.block(root_tokens))


def install_penalty_kernel(sampling_info: SamplingBatchInfo) -> None:
    penalties = sampling_info.penalties
    if (
        HAS_PENALTY_KERNEL
        and penalties is not None
        and penalties.rows.numel() == penalties.batch_size
    ):
        sampling_info.penalties = OneKernelPenaltyRows(
            pool=penalties.pool,
            batch_size=penalties.batch_size,
            rows=penalties.rows,
            penalty_indices=penalties.penalty_indices,
            kinds=penalties.kinds,
        )
    else:
        pass
