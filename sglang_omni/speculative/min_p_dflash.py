# SPDX-License-Identifier: Apache-2.0
"""DFlash worker with min_p filtering and target-probability non-greedy verification fallback."""

from __future__ import annotations

import torch
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
from sglang.srt.speculative.dflash_info_v2 import DFlashDraftInputV2
from sglang.srt.speculative.dflash_utils import (
    build_speculative_verify_target_probs,
    is_dflash_sampling_verify_available,
)
from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2, _commit_accept
from sglang.srt.speculative.spec_tp_sync import SpecTpSyncSite
from sglang.srt.speculative.spec_utils import SIMULATE_ACC_LEN

from sglang_omni.speculative.dspark_sampling import filter_min_p


def verify_argmax_drafts(
    candidates: torch.Tensor, target_probabilities: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Speculative sampling for drafts proposed by argmax, a point-mass proposal.

    Each draft is accepted with its target probability; the first rejection draws the
    bonus from that row without the rejected token, and full acceptance from the last row.

    Args:
        candidates: [requests, block]; column 0 is the committed anchor.
        target_probabilities: [requests, block, vocab], row j conditioned on candidates[:, :j + 1].

    Returns:
        The accepted draft count and the bonus token of each request.
    """
    request_count, block_size = candidates.shape
    drafts = candidates[:, 1:].long()
    draft_probabilities = (
        target_probabilities[:, :-1].gather(2, drafts.unsqueeze(-1)).squeeze(-1)
    )
    accepts = torch.rand_like(draft_probabilities) < draft_probabilities
    accepted_count = accepts.long().cumprod(1).sum(1)
    bonus_row = target_probabilities[
        torch.arange(request_count, device=candidates.device), accepted_count
    ]
    is_rejected = accepted_count < block_size - 1
    rejected_drafts = drafts.gather(
        1, accepted_count.clamp(max=block_size - 2).unsqueeze(1)
    )
    residual = torch.where(
        is_rejected.unsqueeze(1),
        bonus_row.scatter(1, rejected_drafts, 0.0),
        bonus_row,
    )
    bonus = torch.multinomial(residual, 1).squeeze(1)
    return accepted_count, bonus


# note (wilsonzheng0327): the pinned SGLang's DFlash verify never applies min_p; once its verify does, this worker and the flag the thinker bootstrap sets with it go.
class MinPDFlashWorker(DFlashWorkerV2):
    """SGLang's DFlash worker, with min_p filtering and target-prob fallback when the sampled verify kernel is unavailable."""

    def _can_skip_verify_logits(  # noqa: leading-underscore  # upstream spelling
        self,
        batch: ScheduleBatch,
        sampling_info: SamplingBatchInfo | None,
    ) -> bool:
        if (
            SIMULATE_ACC_LEN <= 0
            and sampling_info is not None
            and not sampling_info.is_all_greedy
            and self._selector_sample
            is None  # noqa: leading-underscore  # upstream spelling
            and not is_dflash_sampling_verify_available()
        ):
            return False
        else:
            return super()._can_skip_verify_logits(batch, sampling_info)

    def _validate_phase1_sampling_support(  # noqa: leading-underscore  # upstream spelling
        self,
        batch: ScheduleBatch,
    ) -> None:
        if (
            self.selector is None
            and self.lilicorr is None
            and not is_dflash_sampling_verify_available()
        ):
            return None
        else:
            return super()._validate_phase1_sampling_support(batch)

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
        # A selector or LiLiCorr draft samples its candidates, so SGLang's verify keeps them.
        selector_sample = self._selector_sample  # noqa: leading-underscore
        if (
            SIMULATE_ACC_LEN > 0
            or sampling_info is None
            or sampling_info.is_all_greedy
            or (
                is_dflash_sampling_verify_available()
                and not sampling_info.need_min_p_sampling
            )
            or target_predict is not None
            or cutoff_verify_lens is not None
            or verify_shard is not None
            or selector_sample is not None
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
        # note (WEIXILIN0307): ROCm targets without SGLang's sampled verify kernel otherwise fall back to greedy argmax in DFlashWorkerV2.
        target_probabilities = build_speculative_verify_target_probs(
            next_token_logits=next_token_logits,
            sampling_info=sampling_info,
            draft_token_num=self.block_size,
            bs=bs,
            max_top_k=draft_input.max_top_k,
            uniform_top_k_value=draft_input.uniform_top_k_value,
        )
        if sampling_info.need_min_p_sampling:
            target_probabilities = filter_min_p(
                target_probabilities,
                sampling_info.min_ps[:bs],
            )
        else:
            pass
        accepted_count, bonus = verify_argmax_drafts(candidates, target_probabilities)
        # note (wilsonzheng0327): every TP rank draws its own coins, so rank 0's draw is shared.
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
