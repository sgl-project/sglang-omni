# SPDX-License-Identifier: Apache-2.0
"""One kernel launch must leave the logits that the separate penalties leave, bit for bit."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from sglang.srt.sampling.penalties import PenaltyRows, PenaltyStatePool
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
from sglang.srt.sampling.sampling_params import SamplingParams

from sglang_omni.sampling.penalties import OneKernelPenaltyRows, install_penalty_kernel

VOCAB_SIZE = 3072
HISTORIES = ([5, 9, 9, 3071], [], [0, 17], [9])

pytestmark = [
    pytest.mark.accelerator,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required"),
]


def admitted_pool(
    sampling_params: list[dict[str, float | int | list[int]]], device: torch.device
) -> tuple[PenaltyStatePool, np.ndarray]:
    requests = [
        SimpleNamespace(
            penalty_index=None,
            output_ids=list(history),
            sampling_params=SamplingParams(**params),
            eos_token_ids=None,
            tokenizer=SimpleNamespace(
                eos_token_id=None, additional_stop_token_ids=None
            ),
        )
        for history, params in zip(HISTORIES, sampling_params, strict=True)
    ]
    pool = PenaltyStatePool(VOCAB_SIZE, device)
    pool.alloc(requests)
    pool.reset_history(requests)
    indices = [
        -1 if request.penalty_index is None else request.penalty_index
        for request in requests
    ]
    return pool, np.array(indices, dtype=np.int64)


def step_sampling_info(
    pool: PenaltyStatePool, indices: np.ndarray, device: torch.device
) -> SamplingBatchInfo:
    return SamplingBatchInfo(
        vocab_size=VOCAB_SIZE,
        device=str(device),
        penalties=PenaltyRows.build(
            pool, torch.tensor(indices, dtype=torch.int32, device=device), indices
        ),
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    "params",
    [
        {"repetition_penalty": 1.05},
        {
            "repetition_penalty": 1.2,
            "frequency_penalty": 0.5,
            "presence_penalty": 0.25,
            "min_new_tokens": 2,
            "stop_token_ids": [3, 3071],
        },
    ],
    ids=["repetition", "every-kind"],
)
def test_penalized_steps_equal_sglang_bit_for_bit(
    dtype: torch.dtype, params: dict[str, float | int | list[int]]
) -> None:
    torch.manual_seed(0)
    device = torch.device("cuda", torch.cuda.current_device())
    expected_pool, indices = admitted_pool([params] * len(HISTORIES), device)
    pool, _ = admitted_pool([params] * len(HISTORIES), device)

    for token_ids in ([9, 9, 1, 3071], [2, 9, 1, 0]):
        logits = torch.randn(len(HISTORIES), VOCAB_SIZE, dtype=dtype, device=device)
        expected_logits = logits.clone()
        next_token_ids = torch.tensor(token_ids, device=device)
        expected = step_sampling_info(expected_pool, indices, device).penalties
        expected.apply(expected_logits)
        expected.commit(next_token_ids)

        sampling_info = step_sampling_info(pool, indices, device)
        install_penalty_kernel(sampling_info)
        assert isinstance(sampling_info.penalties, OneKernelPenaltyRows)
        sampling_info.penalties.apply(logits)
        sampling_info.penalties.commit(next_token_ids)

        assert torch.equal(logits, expected_logits)


def test_a_step_with_an_unpenalized_row_is_left_to_sglang() -> None:
    """The kernel reads a history for every row, and an unpenalized row has none."""
    device = torch.device("cuda", torch.cuda.current_device())
    penalized = {"repetition_penalty": 1.05}
    pool, indices = admitted_pool([penalized, {}, penalized, penalized], device)
    sampling_info = step_sampling_info(pool, indices, device)
    step_penalties = sampling_info.penalties

    install_penalty_kernel(sampling_info)

    assert sampling_info.penalties is step_penalties
