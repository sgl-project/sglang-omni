# SPDX-License-Identifier: Apache-2.0
"""Point-mass speculative sampling for argmax drafts."""

from __future__ import annotations

import inspect

import torch
from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2

from sglang_omni.speculative.min_p_dflash import MinPDFlashWorker, verify_argmax_drafts


def test_argmax_draft_verify_commits_tokens_drawn_from_the_target_rows() -> None:
    """The first committed token follows row 0 and, after the first draft, the second follows row 1."""
    torch.manual_seed(0)
    request_count = 200_000
    target_rows = torch.tensor(
        [[0.5, 0.3, 0.2, 0.0], [0.1, 0.0, 0.6, 0.3], [0.25, 0.25, 0.25, 0.25]]
    )
    candidates = torch.tensor([[3, 1, 2]]).expand(request_count, -1)

    accepted_count, bonus = verify_argmax_drafts(
        candidates, target_rows.expand(request_count, -1, -1)
    )

    first_tokens = torch.where(accepted_count >= 1, 1, bonus)
    torch.testing.assert_close(
        torch.bincount(first_tokens, minlength=4) / request_count,
        target_rows[0],
        atol=0.01,
        rtol=0,
    )
    after_first_draft = accepted_count >= 1
    second_tokens = torch.where(
        accepted_count[after_first_draft] >= 2, 2, bonus[after_first_draft]
    )
    torch.testing.assert_close(
        torch.bincount(second_tokens, minlength=4) / second_tokens.numel(),
        target_rows[1],
        atol=0.01,
        rtol=0,
    )
    assert torch.equal(
        bonus[accepted_count == 2].unique(), torch.arange(4)
    ), "full acceptance draws from the last row"


def test_the_min_p_verify_overrides_the_accept_step_the_dflash_worker_calls() -> None:
    """A renamed or reshaped accept step would skip the min_p filter while the scheduler still admits min_p."""
    upstream_parameters = inspect.signature(
        DFlashWorkerV2._accept_block  # noqa: leading-underscore  # upstream spelling
    ).parameters
    override_parameters = inspect.signature(
        MinPDFlashWorker._accept_block  # noqa: leading-underscore  # upstream spelling
    ).parameters
    assert list(override_parameters) == list(upstream_parameters)
