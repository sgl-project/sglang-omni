# SPDX-License-Identifier: Apache-2.0
"""Compiles the sampler's torch.compile'd functions while a model loads, in the forms
its default requests reach in the default no-grad mode, builds the penalty kernel, and
loads FlashInfer's sampling module when it draws those requests."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import torch
from sglang.kernels.ops.sampling.verify_penalties import apply_verify_penalties
from sglang.srt.layers.sampler import multinomial_with_seed
from sglang.srt.sampling.penalties import apply_scaling_penalties
from sglang.srt.utils import DynamicGradMode

from sglang_omni.platforms import current_platform
from sglang_omni.sampling.penalties import HAS_PENALTY_KERNEL

if current_platform.is_cuda():
    from flashinfer.sampling import top_k_top_p_sampling_from_probs
else:
    pass


class SeededSampler(Protocol):
    def __call__(
        self, scores: torch.Tensor, seeds: torch.Tensor, positions: torch.Tensor, /
    ) -> torch.Tensor: ...


@dataclass(frozen=True, kw_only=True)
class SamplerCompileForms:
    device: torch.device
    vocab_size: int
    seeded_log_probability_dtype: torch.dtype | None = None
    penalized_logits_dtype: torch.dtype | None = None
    should_load_flashinfer_sampling: bool = False


def compile_sampler_functions(
    forms: SamplerCompileForms, *, seeded_sampler: SeededSampler = multinomial_with_seed
) -> None:
    # note (ratish): the scheduler samples under DynamicGradMode; in its inference mode,
    # inputs allocated at load (seed buffers, graph outputs) still compile on first use.
    with DynamicGradMode():
        # note (ratish): Dynamo specializes a one-row batch; the entry built at two rows
        # is dynamic and serves every larger batch.
        for rows in (1, 2):
            shape = (rows, forms.vocab_size)
            # note (ratish): standalone tensors, as an entry built on one also serves
            # views of a graph buffer, while one built on a view guards its base.
            if forms.seeded_log_probability_dtype is not None:
                seeded_sampler(
                    torch.zeros(
                        shape,
                        dtype=forms.seeded_log_probability_dtype,
                        device=forms.device,
                    ),
                    torch.zeros(rows, dtype=torch.long, device=forms.device),
                    torch.zeros(rows, dtype=torch.long, device=forms.device),
                )
            else:
                pass
            if forms.penalized_logits_dtype is not None:
                apply_scaling_penalties(
                    logits=torch.zeros(
                        shape, dtype=forms.penalized_logits_dtype, device=forms.device
                    ),
                    scaling_penalties=torch.ones(
                        shape, dtype=torch.float32, device=forms.device
                    ),
                )
            else:
                pass
    if forms.penalized_logits_dtype is not None and HAS_PENALTY_KERNEL:
        row = torch.zeros((1, 1), dtype=torch.long, device=forms.device)
        apply_verify_penalties(
            logits=torch.zeros(
                (1, forms.vocab_size),
                dtype=forms.penalized_logits_dtype,
                device=forms.device,
            ),
            draft_tokens=row,
            next_child=None,
            next_sibling=None,
            batch_indices=row[0],
            penalty_indices=row[0],
            counts=torch.zeros(
                (1, forms.vocab_size), dtype=torch.int32, device=forms.device
            ),
            lens=torch.zeros(1, dtype=torch.int32, device=forms.device),
            frequency=None,
            presence=None,
            repetition=torch.ones(1, device=forms.device),
            min_new_tokens=None,
            stop_token_ids=None,
        )
    else:
        pass
    if forms.should_load_flashinfer_sampling:
        # note (ratish): the first call builds or loads FlashInfer's sampling module.
        top_k_top_p_sampling_from_probs(
            probs=torch.full(
                (1, forms.vocab_size), 1 / forms.vocab_size, device=forms.device
            ),
            top_k=1,
            top_p=1.0,
            filter_apply_order="joint",
        )
    else:
        pass
