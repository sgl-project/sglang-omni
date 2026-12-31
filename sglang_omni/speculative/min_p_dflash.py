# SPDX-License-Identifier: Apache-2.0
"""Point-mass DFlash verification with request seeds and min_p."""

from __future__ import annotations

from dataclasses import replace
from typing import TypeGuard

import torch
from sglang import LazyImport
from sglang.kernels.ops.speculative.dflash import (
    compute_dflash_correct_drafts_and_bonus,
)
from sglang.srt.model_executor.runner_utils.pool import borrow_graph_pool
from sglang.srt.runtime_context import get_spec
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
from sglang.srt.speculative.base_spec_worker import BaseSpecWorker
from sglang.srt.speculative.dflash_info_v2 import DFlashDraftInputV2
from sglang.srt.speculative.dflash_utils import build_speculative_verify_target_probs
from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2, _commit_accept
from sglang.srt.speculative.spec_tp_sync import SpecTpSyncSite
from sglang.srt.speculative.spec_utils import SIMULATE_ACC_LEN

from sglang_omni.platforms import current_platform
from sglang_omni.scheduling.types import SchedulerRequest

seeded_verify_noise: LazyImport = LazyImport(
    "sglang_omni.sampling.speculative_noise", "seeded_verify_noise"
)

MIN_ACCEPT_THRESHOLD_ACC = 1e-9
# note (goldenfox2025): A CUDA sort of float32 probabilities peaked at 11.2 input rows per row on H20 (PyTorch 2.14). Rehearse the actual tile at startup.
SORT_WORKSPACE_ROWS = 12


def filter_verify_probabilities(
    probabilities: torch.Tensor,
    sampling_info: SamplingBatchInfo,
    verify_requests: list[SchedulerRequest] | None = None,
) -> None:
    """Apply the target sampler's rank and nucleus masks in place, then normalize once."""
    request_count, block_size, vocab_size = probabilities.shape
    top_ks = sampling_info.top_ks[:request_count]
    top_ps = sampling_info.top_ps[:request_count]
    min_ps = sampling_info.min_ps[:request_count]
    flat = probabilities.view(-1, vocab_size)
    if sampling_info.need_top_k_sampling or sampling_info.need_top_p_sampling:
        # note (goldenfox2025): Tile positions, not whole requests. Even one large top-k request can exhaust the free space left by the probability matrix.
        tile_rows = max(1, request_count * block_size // SORT_WORKSPACE_ROWS)
        spans = [(0, flat.shape[0])]
        if verify_requests:
            spans = []
            for row, request in enumerate(verify_requests):
                params = request.data.req.sampling_params
                if params.top_k == 1 or (
                    params.top_k >= vocab_size and params.top_p == 1.0
                ):
                    continue
                elif spans and spans[-1][1] == row * block_size:
                    spans[-1] = (spans[-1][0], (row + 1) * block_size)
                else:
                    spans.append((row * block_size, (row + 1) * block_size))
        else:
            pass
        if not spans and not sampling_info.need_min_p_sampling:
            return
        else:
            pass
        limits = top_ks.repeat_interleave(block_size).view(-1, 1)
        cutoffs = top_ps.repeat_interleave(block_size).view(-1, 1)
        for start, stop in spans:
            for offset in range(start, stop, tile_rows):
                rows = slice(offset, min(offset + tile_rows, stop))
                values, indices = flat[rows].sort(dim=-1, descending=True)
                if sampling_info.need_top_p_sampling:
                    # note (goldenfox2025): CUDA uses a different, nondeterministic prefix scan for a single row. Keep the batched scan even on a one-row tail.
                    count = values.shape[0]
                    prefix = values.expand(max(count, 2), -1).cumsum(-1)[:count]
                    values.masked_fill_(
                        (cutoffs[rows] < 1) & (prefix.sub_(values) > cutoffs[rows]), 0
                    )
                    del prefix
                else:
                    pass
                if sampling_info.need_top_k_sampling:
                    ranks = torch.arange(
                        vocab_size, device=values.device, dtype=top_ks.dtype
                    )
                    values.masked_fill_(ranks >= limits[rows], 0)
                    del ranks
                else:
                    pass
                flat[rows].scatter_(1, indices, values)
                del values, indices
    else:
        pass
    if sampling_info.need_min_p_sampling:
        floor = min_ps[:, None, None] * probabilities.amax(-1, keepdim=True)
        probabilities.masked_fill_(probabilities < floor, 0)
    else:
        pass
    active = (top_ks < vocab_size) | (top_ps < 1) | (min_ps > 0)
    if sampling_info.sampling_seed is None:
        totals = probabilities.sum(-1, keepdim=True)
    else:
        # note (goldenfox2025): CUDA changes the float32 reduction order with batch size. Sum in float64 and limit the cast buffer to one float32 probability matrix.
        parts = flat.split(max(1, flat.shape[0] // 2))
        masses = torch.cat([part.sum(-1, dtype=torch.float64) for part in parts])
        totals = masses.to(probabilities.dtype).view(request_count, block_size, 1)
    probabilities.div_(torch.where(active[:, None, None] & (totals > 0), totals, 1.0))


def build_verify_target_probabilities(
    next_token_logits: torch.Tensor,
    sampling_info: SamplingBatchInfo,
    block_size: int,
    verify_requests: list[SchedulerRequest] | None = None,
) -> torch.Tensor:
    """Scale and filter each verify position without changing the target logits."""
    logits = next_token_logits.view(-1, block_size, next_token_logits.shape[-1])
    temperatures = sampling_info.temperatures[: logits.shape[0]].view(-1, 1, 1)
    probabilities = logits / temperatures
    torch.softmax(probabilities, dim=-1, out=probabilities)
    if (
        sampling_info.need_top_k_sampling
        or sampling_info.need_top_p_sampling
        or sampling_info.need_min_p_sampling
    ):
        filter_verify_probabilities(probabilities, sampling_info, verify_requests)
    else:
        pass
    return probabilities


def verify_argmax_drafts(
    candidates: torch.Tensor,
    target_probabilities: torch.Tensor,
    noise: tuple[torch.Tensor, torch.Tensor] | None = None,
    *,
    threshold_single: float,
    threshold_acc: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Accept a draft prefix and sample the first rejection's residual or the final row."""
    request_count, block_size = candidates.shape
    drafts = candidates[:, 1:].long()
    draft_probabilities = (
        target_probabilities[:, :-1].gather(2, drafts.unsqueeze(-1)).squeeze(-1)
    )
    uniforms = torch.rand_like(draft_probabilities) if noise is None else noise[0]
    # note (goldenfox2025): Each parent has one child, so the accumulated sibling probability is just that child's probability.
    accepts = (draft_probabilities > 0) & (
        (uniforms < draft_probabilities / max(threshold_acc, MIN_ACCEPT_THRESHOLD_ACC))
        | (draft_probabilities >= threshold_single)
    )
    accepted_count = accepts.long().cumprod(1).sum(1)
    bonus_row = target_probabilities[
        torch.arange(request_count, device=candidates.device), accepted_count
    ]
    is_rejected = accepted_count < block_size - 1
    rejected_drafts = candidates.gather(
        1, (accepted_count + 1).clamp_max(block_size - 1).unsqueeze(1)
    )
    rejected_indices = rejected_drafts.long()
    rejected_values = bonus_row.gather(1, rejected_indices).masked_fill(
        is_rejected.unsqueeze(1), 0.0
    )
    bonus_row.scatter_(1, rejected_indices, rejected_values)
    if noise is None:
        bonus = torch.multinomial(bonus_row, 1).squeeze(1)
    else:
        bonus_row.div_(noise[1])
        bonus = bonus_row.argmax(-1)
    return accepted_count, bonus


def is_min_p_dflash_worker(
    worker: BaseSpecWorker | None,
) -> TypeGuard[MinPDFlashWorker]:
    return isinstance(worker, MinPDFlashWorker)


class MinPDFlashWorker(DFlashWorkerV2):
    """Use the target's filtered distribution for seeded or min_p sampling."""

    @property
    def supports_request_seed(self) -> bool:
        """Whether point-mass verification honors each request's seed on this worker."""
        # note (goldenfox2025): Selector and LiLiCorr drafts can sample proposals. A confidence budget can trim individual verify blocks.
        return (
            current_platform.is_cuda()
            and self.selector is None
            and self.lilicorr is None
            and self.get_confidence_budget_prepare() is None
            and SIMULATE_ACC_LEN <= 0
        )

    def _measure_sampling_peak(  # noqa: leading-underscore  # native override
        self,
        *,
        candidates: torch.Tensor,
        target_logits: torch.Tensor,
        sampling_info: SamplingBatchInfo,
    ) -> int:
        """Include the sort workspace in the native borrow check and cache reservation."""
        native_peak = super()._measure_sampling_peak(
            candidates=candidates,
            target_logits=target_logits,
            sampling_info=sampling_info,
        )  # noqa: leading-underscore  # native rehearsal
        if not self.supports_request_seed:
            return native_peak
        else:
            pass
        # note (goldenfox2025): Native prewarm has no seeds. Exercise the seeded reduction as well as the sort without mutating its batch.
        seeded = replace(sampling_info, sampling_seed=candidates[:, 0])
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        with borrow_graph_pool(user="DFLASH verify probabilities"):
            build_verify_target_probabilities(target_logits, seeded, self.block_size)
        return max(native_peak, torch.cuda.max_memory_allocated() - base)

    def _accept_block(  # noqa: leading-underscore  # native override
        self,
        *,
        candidates: torch.Tensor,
        next_token_logits: torch.Tensor,
        sampling_info: SamplingBatchInfo | None,
        draft_input: DFlashDraftInputV2,
        prefix_lens: torch.Tensor,
        bs: int,
        target_predict: torch.Tensor | None = None,
        cutoff_verify_lens: torch.Tensor | None = None,
        verify_shard: torch.Tensor | None = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        selector_sample = self._selector_sample  # noqa: leading-underscore
        if (
            sampling_info is None
            or sampling_info.is_all_greedy
            or target_predict is not None
            # note (goldenfox2025): A selector or sampled LiLiCorr draft needs its own proposal distribution for rejection sampling.
            or selector_sample is not None
            or verify_shard is not None
            or cutoff_verify_lens is not None
            or SIMULATE_ACC_LEN > 0
            or (
                sampling_info.sampling_seed is None
                and not sampling_info.need_min_p_sampling
            )
        ):
            return super()._accept_block(  # noqa: leading-underscore  # native
                candidates=candidates,
                next_token_logits=next_token_logits,
                sampling_info=sampling_info,
                draft_input=draft_input,
                prefix_lens=prefix_lens,
                bs=bs,
                target_predict=target_predict,
                cutoff_verify_lens=cutoff_verify_lens,
                verify_shard=verify_shard,
            )
        else:
            pass
        speculation = get_spec()
        # note (goldenfox2025): The next graph replay can reclaim borrowed storage, so only scratch tensors may live in the pool.
        accepted_count = torch.empty(bs, dtype=torch.long, device=candidates.device)
        bonus = torch.empty_like(accepted_count)
        with borrow_graph_pool(user="DFLASH verify probabilities"):
            # note (goldenfox2025): FlashInfer 0.7.4 sorts deterministic top-k in the kernel up to 2048. Larger k can exceed the rehearsed workspace.
            k = draft_input.max_top_k
            if sampling_info.sampling_seed is None and k is not None and 0 < k <= 2048:
                target_probabilities = build_speculative_verify_target_probs(
                    next_token_logits=next_token_logits,
                    sampling_info=sampling_info,
                    draft_token_num=self.block_size,
                    bs=bs,
                    max_top_k=k,
                    uniform_top_k_value=draft_input.uniform_top_k_value,
                )
                floor = sampling_info.min_ps[
                    :bs, None, None
                ] * target_probabilities.amax(-1, keepdim=True)
                target_probabilities.masked_fill_(target_probabilities < floor, 0)
                target_probabilities.div_(target_probabilities.sum(-1, keepdim=True))
            else:
                target_probabilities = build_verify_target_probabilities(
                    next_token_logits,
                    sampling_info,
                    self.block_size,
                    self.target_worker.verify_requests,
                )
            if sampling_info.sampling_seed is None:
                noise = None
            else:
                noise = seeded_verify_noise(
                    sampling_info.sampling_seed,
                    prefix_lens,
                    draft_count=self.block_size - 1,
                    vocab_size=target_probabilities.shape[-1],
                )
            sampled_count, sampled_bonus = verify_argmax_drafts(
                candidates,
                target_probabilities,
                noise,
                threshold_single=float(speculation.speculative_accept_threshold_single),
                threshold_acc=float(speculation.speculative_accept_threshold_acc),
            )
            accepted_count.copy_(sampled_count)
            bonus.copy_(sampled_bonus)
            del target_probabilities, noise, sampled_count, sampled_bonus
        if sampling_info.is_any_greedy:
            # note (goldenfox2025): Top-k can break logit ties differently from greedy argmax.
            greedy_count, greedy_bonus = compute_dflash_correct_drafts_and_bonus(
                candidates=candidates,
                target_predict=next_token_logits.argmax(-1).view_as(candidates),
            )
            greedy = sampling_info.top_ks <= 1
            accepted_count = torch.where(greedy, greedy_count, accepted_count)
            bonus = torch.where(greedy, greedy_bonus, bonus)
        else:
            pass
        tp_sync = self._tp_sync  # noqa: leading-underscore  # upstream spelling
        tp_sync.sync(SpecTpSyncSite.DFLASH_ACCEPT_SAMPLE, accepted_count)
        tp_sync.sync(SpecTpSyncSite.DFLASH_ACCEPT_SAMPLE, bonus)
        committed_tokens, commit_lengths = _commit_accept(
            candidates, accepted_count, bonus
        )
        return (
            accepted_count.to(torch.int32),
            commit_lengths,
            bonus,
            committed_tokens,
            None,
            None,
        )
