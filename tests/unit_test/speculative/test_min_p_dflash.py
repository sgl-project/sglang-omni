# SPDX-License-Identifier: Apache-2.0
"""Point-mass speculative sampling for argmax drafts."""

from __future__ import annotations

import inspect
import logging
from types import SimpleNamespace

import pytest
import torch
from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2

import sglang_omni.speculative.min_p_dflash as min_p_dflash_module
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


@pytest.mark.parametrize(
    "method_name",
    (
        "_accept_block",
        "_can_skip_verify_logits",
        "_validate_phase1_sampling_support",
    ),
)
def test_the_min_p_verify_overrides_the_dflash_worker_hooks(
    method_name: str,
) -> None:
    """A renamed or reshaped DFlashWorkerV2 verify hook would bypass min_p or target-prob fallback."""
    upstream_parameters = inspect.signature(
        getattr(DFlashWorkerV2, method_name)
    ).parameters
    override_parameters = inspect.signature(
        getattr(MinPDFlashWorker, method_name)
    ).parameters
    assert list(override_parameters) == list(upstream_parameters)


@pytest.mark.parametrize("need_min_p_sampling", [False, True])
def test_min_p_worker_verifies_sampled_requests_without_triton_sampling_kernel(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    need_min_p_sampling: bool,
) -> None:
    """Without SGLang's sampled verify kernel (as on ROCm RDNA), sampled batches gather logits, emit no greedy-fallback warning, and verify against real target probabilities."""
    torch.manual_seed(0)
    monkeypatch.setattr(
        min_p_dflash_module, "is_dflash_sampling_verify_available", lambda: False
    )
    request_count = 64
    worker = MinPDFlashWorker.__new__(MinPDFlashWorker)
    worker.block_size = 2
    worker.selector = None
    worker.lilicorr = None
    worker._selector_sample = None  # noqa: leading-underscore  # upstream spelling
    worker._sharded_greedy_logits = (
        True  # noqa: leading-underscore  # upstream spelling
    )
    worker._warned_sampling_fallback = (
        False  # noqa: leading-underscore  # upstream spelling
    )
    worker._tp_sync = SimpleNamespace(
        sync=lambda site, tensor: None
    )  # noqa: leading-underscore  # upstream spelling
    sampling_info = SimpleNamespace(
        is_all_greedy=False,
        need_top_k_sampling=False,
        need_top_p_sampling=False,
        need_min_p_sampling=need_min_p_sampling,
        temperatures=torch.ones((request_count, 1), dtype=torch.float32),
        min_ps=torch.full(
            (request_count,),
            0.9 if need_min_p_sampling else 0.0,
            dtype=torch.float32,
        ),
        penalizer_orchestrator=None,
        has_custom_logit_processor=False,
        grammar_mask=None,
        logit_bias=None,
        sampling_mask_batch_indices=None,
    )
    greedy_sampling_info = SimpleNamespace(
        **{**sampling_info.__dict__, "is_all_greedy": True}
    )
    batch = SimpleNamespace(
        has_grammar=False,
        return_logprob=False,
        sampling_info=sampling_info,
    )
    row_zero_logits = (
        torch.tensor([-100.0, 0.0, 3.0])
        if need_min_p_sampling
        else torch.tensor([-100.0, 0.01, 0.0])
    )
    row_one_logits = torch.tensor([-100.0, -100.0, 50.0])
    next_token_logits = torch.stack((row_zero_logits, row_one_logits)).repeat(
        request_count, 1
    )
    candidates = torch.tensor([[0, 1]]).expand(request_count, -1)
    draft_input = SimpleNamespace(max_top_k=None, uniform_top_k_value=None)

    with caplog.at_level(logging.WARNING):
        worker._validate_phase1_sampling_support(  # noqa: leading-underscore  # upstream spelling
            batch
        )
    assert caplog.records == []
    assert (
        worker._can_skip_verify_logits(  # noqa: leading-underscore  # upstream spelling
            batch, sampling_info
        )
        is False
    )
    assert (
        worker._can_skip_verify_logits(  # noqa: leading-underscore  # upstream spelling
            batch, greedy_sampling_info
        )
        is True
    )

    accepted_count, commit_lengths, bonus, committed_tokens, _, _ = (
        worker._accept_block(  # noqa: leading-underscore  # upstream spelling
            candidates=candidates,
            next_token_logits=next_token_logits,
            sampling_info=sampling_info,
            draft_input=draft_input,
            prefix_lens=torch.ones(request_count, dtype=torch.long),
            bs=request_count,
        )
    )

    assert torch.equal(commit_lengths, accepted_count.long() + 1)
    assert bool((bonus == 2).all())
    if need_min_p_sampling:
        assert accepted_count.tolist() == [0] * request_count
        assert committed_tokens[:, 0].tolist() == [2] * request_count
    else:
        accepted_total = int((accepted_count == 1).sum().item())
        assert 0 < accepted_total < request_count
