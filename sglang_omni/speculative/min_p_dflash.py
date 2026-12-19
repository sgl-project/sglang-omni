# SPDX-License-Identifier: Apache-2.0
"""Point-mass DFlash verification with request seeds and min_p."""

from __future__ import annotations

import torch
from sglang.kernels.ops.speculative.dflash import (
    compute_dflash_correct_drafts_and_bonus,
)
from sglang.srt.model_executor.runner_utils.pool import borrow_graph_pool
from sglang.srt.runtime_context import get_spec
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
from sglang.srt.speculative.dflash_info_v2 import DFlashDraftInputV2
from sglang.srt.speculative.dflash_utils import build_speculative_verify_target_probs
from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2, _commit_accept
from sglang.srt.speculative.spec_tp_sync import SpecTpSyncSite
from sglang.srt.speculative.spec_utils import SIMULATE_ACC_LEN

from sglang_omni.platforms import current_platform
from sglang_omni.sampling.speculative_noise import seeded_verify_noise
from sglang_omni.speculative.dspark_sampling import filter_min_p

MIN_ACCEPT_THRESHOLD_ACC = 1e-9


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
    residual = torch.where(
        is_rejected.unsqueeze(1),
        bonus_row.scatter(1, rejected_drafts.long(), 0.0),
        bonus_row,
    )
    if noise is None:
        bonus = torch.multinomial(residual, 1).squeeze(1)
    else:
        bonus = (residual / noise[1]).argmax(-1)
    return accepted_count, bonus


class MinPDFlashWorker(DFlashWorkerV2):
    """Use the target's filtered distribution for seeded or min_p sampling."""

    @property
    def supports_request_seed(self) -> bool:
        """Whether point-mass verification honors each request's seed on this worker."""
        # note (goldenfox2025): verify_shard only fires for selector or sampled LiLiCorr drafts, and cutoff_verify_lens only fires when the verify planner is enabled.
        return (
            current_platform.is_cuda()
            and self.selector is None
            and self.lilicorr is None
            and self.get_confidence_budget_prepare() is None
            and SIMULATE_ACC_LEN <= 0
        )

    def _accept_block(  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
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
        if (
            sampling_info is None
            or sampling_info.is_all_greedy
            or (
                sampling_info.sampling_seed is None
                and not sampling_info.need_min_p_sampling
            )
            or target_predict is not None
            # note (goldenfox2025): A selector or sampled LiLiCorr draft needs its own proposal distribution for rejection sampling.
            or self._selector_sample is not None  # noqa: leading-underscore  # native
            or verify_shard is not None
            or cutoff_verify_lens is not None
            or SIMULATE_ACC_LEN > 0
        ):
            return super()._accept_block(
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
            target_probabilities = build_speculative_verify_target_probs(
                next_token_logits=next_token_logits,
                sampling_info=sampling_info,
                draft_token_num=self.block_size,
                bs=bs,
                max_top_k=draft_input.max_top_k,
                uniform_top_k_value=draft_input.uniform_top_k_value,
                use_sparse_topk=sampling_info.sampling_seed is None,
            )
            if sampling_info.need_min_p_sampling:
                min_ps = sampling_info.min_ps[:bs]
                filtered_probabilities = filter_min_p(target_probabilities, min_ps)
                target_probabilities = torch.where(
                    (min_ps > 0.0)[:, None, None],
                    filtered_probabilities,
                    target_probabilities,
                )
            else:
                pass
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
