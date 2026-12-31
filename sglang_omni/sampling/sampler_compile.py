# SPDX-License-Identifier: Apache-2.0
"""Compiles the sampler's torch.compile'd functions while a model loads, in the forms
its default requests reach in the default no-grad mode, and loads FlashInfer's
sampling module when it draws those requests."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from sglang.srt.layers.sampler import multinomial_with_seed
from sglang.srt.sampling.penaltylib.repetition_penalty import apply_scaling_penalties
from sglang.srt.utils import DynamicGradMode

from sglang_omni.platforms import current_platform
from sglang_omni.sampling.flashinfer_prewarm import (
    defer_flashinfer_sampling_load,
    is_flashinfer_sampling_load_deferred,
    register_deferred_flashinfer_load,
    start_flashinfer_sampling_prewarm,
    wait_flashinfer_sampling_prewarm,
)

if current_platform.is_cuda():
    from flashinfer.sampling import top_k_top_p_sampling_from_probs
else:
    pass


def warm_flashinfer_sampling_module(device: torch.device, vocab_size: int) -> None:
    """Trigger FlashInfer sampling module load without advancing default CUDA RNG."""

    # note (0xtoward): deferred load runs after worker seeding, so preserve default RNG state.
    saved_rng_state = (
        torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    )
    try:
        top_k_top_p_sampling_from_probs(
            probs=torch.full((1, vocab_size), 1 / vocab_size, device=device),
            top_k=1,
            top_p=1.0,
            filter_apply_order="joint",
        )
    finally:
        if saved_rng_state is not None:
            torch.cuda.set_rng_state(saved_rng_state, device)
        else:
            pass


@dataclass(frozen=True, kw_only=True)
class SamplerCompileForms:
    device: torch.device
    vocab_size: int
    seeded_log_probability_dtype: torch.dtype | None = None
    penalized_logits_dtype: torch.dtype | None = None
    should_load_flashinfer_sampling: bool = False


def compile_sampler_functions(forms: SamplerCompileForms) -> None:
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
                multinomial_with_seed(
                    logprobs=torch.zeros(
                        shape,
                        dtype=forms.seeded_log_probability_dtype,
                        device=forms.device,
                    ),
                    seed=torch.zeros(rows, dtype=torch.long, device=forms.device),
                    positions=torch.zeros(rows, dtype=torch.long, device=forms.device),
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
    if forms.should_load_flashinfer_sampling:
        if is_flashinfer_sampling_load_deferred():
            start_flashinfer_sampling_prewarm()
            device = forms.device
            vocab_size = forms.vocab_size
            register_deferred_flashinfer_load(
                lambda: warm_flashinfer_sampling_module(device, vocab_size),
                wait_flashinfer_sampling_prewarm,
            )
        else:
            wait_flashinfer_sampling_prewarm()
            # note (ratish): the first call builds or loads FlashInfer's sampling module.
            warm_flashinfer_sampling_module(forms.device, forms.vocab_size)
    else:
        pass


__all__ = [
    "SamplerCompileForms",
    "compile_sampler_functions",
    "defer_flashinfer_sampling_load",
    "start_flashinfer_sampling_prewarm",
    "wait_flashinfer_sampling_prewarm",
]
