# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from collections.abc import Iterator
from operator import attrgetter
from types import SimpleNamespace

import pytest
import torch
from sglang.srt.runtime_context import get_context, get_exec
from sglang.srt.sampling.logit_bias import LogitBiasEntries
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.sampling.sampling_params_pool import SamplingParamsPool, SamplingRows

from sglang_omni.vendor.sglang.sampling_params_pool import ArgmaxRowsPool

NUM_ROWS = 8
VOCAB_SIZE = 16


@pytest.fixture(autouse=True)
def published_config() -> Iterator[None]:
    with get_context().override_server_args():
        yield


def request(
    slot: int, logit_bias: dict[str, float] | None = None, **params: float
) -> SimpleNamespace:
    sampling_params = SamplingParams(**params)
    sampling_params.normalize(tokenizer=None)
    return SimpleNamespace(
        kv=SimpleNamespace(req_pool_idx=slot),
        sampling_params=sampling_params,
        penalty_index=None,
        filler_seed=None,
        logit_bias_entries=(
            None if logit_bias is None else LogitBiasEntries.parse(logit_bias)
        ),
    )


def gathered(pool: SamplingParamsPool, slots: list[int]) -> SamplingRows:
    indices = torch.tensor(slots, dtype=torch.int64)
    return pool.gather(indices, indices)


def assert_same_rows(rows: SamplingRows, expected: SamplingRows) -> None:
    assert rows.facts == expected.facts
    row_values = attrgetter(
        "temperatures", "top_ps", "top_ks", "min_ps", "sampling_seeds"
    )
    for value, wanted in zip(row_values(rows), row_values(expected), strict=True):
        if wanted is None:
            assert value is None
        else:
            assert value.dtype == wanted.dtype
            assert torch.equal(value, wanted)
    assert rows.penalties is None and expected.penalties is None
    assert rows.watermark is None and expected.watermark is None
    if expected.logit_bias is None:
        assert rows.logit_bias is None
    else:
        for value, wanted in zip(rows.logit_bias, expected.logit_bias, strict=True):
            assert torch.equal(value, wanted)


def test_every_batch_reads_the_rows_the_upstream_pool_reads() -> None:
    """A row that differed would sample a request with the settings of the slot's previous owner."""
    upstream = SamplingParamsPool(NUM_ROWS, VOCAB_SIZE, "cpu")
    pool = ArgmaxRowsPool(NUM_ROWS, VOCAB_SIZE, "cpu")

    def admit(*requests: SimpleNamespace) -> None:
        upstream.write(requests)
        pool.write(requests)

    def check(*batches: list[int]) -> None:
        for slots in batches:
            assert_same_rows(gathered(pool, slots), gathered(upstream, slots))

    admit(request(1, temperature=0.0), request(2, temperature=0.0))
    check([1], [2, 1])
    admit(
        request(3, temperature=0.7, top_p=0.9, top_k=20),
        request(4, temperature=0.0),
        request(5, temperature=0.0, logit_bias={"3": 1.5, "7": -2.0}),
        request(6, temperature=0.8, sampling_seed=11, min_p=0.1),
    )
    check([4, 1], [3], [3, 4], [1, 5, 2], [6, 3, 5, 4, 2, 1], [4, 1])
    admit(request(3, temperature=0.0), request(1, temperature=1.0))
    check([3, 4], [1], [1, 3], [5, 3, 1])
    admit(request(5, temperature=0.0), request(1, temperature=0.0))
    check([5, 1, 3], [6, 5, 1])


@pytest.mark.parametrize("is_deterministic", [False, True])
def test_the_table_always_holds_what_the_upstream_pool_writes(
    is_deterministic: bool,
) -> None:
    """Draft graphs read the table by slot with no gather, so a skipped write must leave the same entry behind."""
    with get_exec().deterministic.override(
        enable_deterministic_inference=is_deterministic
    ):
        upstream = SamplingParamsPool(NUM_ROWS, VOCAB_SIZE, "cpu")
        pool = ArgmaxRowsPool(NUM_ROWS, VOCAB_SIZE, "cpu")
        for requests in (
            [request(1, temperature=0.0), request(2, temperature=0.5)],
            [request(1, temperature=0.0), request(2, temperature=0.0)],
            [request(2, temperature=0.0), request(1, temperature=0.9, top_p=0.5)],
            [request(1, temperature=0.0), request(3, temperature=0.0)],
        ):
            upstream.write(requests)
            pool.write(requests)
            assert torch.equal(pool.table.values, upstream.table.values)
