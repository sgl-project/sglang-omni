# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from types import SimpleNamespace

import pytest
from sglang.srt.runtime_context import get_context, get_schedule, get_spec

from sglang_omni.vendor.sglang.schedule_batch import (
    count_new_decode_tokens,
    count_with_page_rounding,
)

KV_LENGTHS = [(4, 4), (4, 5), (4, 9), (7, 7), (0, 0), (12, 30)]


@pytest.mark.parametrize("page_size", [1, 4])
@pytest.mark.parametrize("speculative_algorithm", [None, "EAGLE"])
@pytest.mark.parametrize("selected_indices", [None, [1, 3], []])
def test_the_one_pass_count_equals_the_count_with_page_rounding(
    page_size: int,
    speculative_algorithm: str | None,
    selected_indices: list[int] | None,
) -> None:
    """A smaller count would let a decode step start without its slots, a larger one would retract requests for nothing."""
    batch = SimpleNamespace(
        token_to_kv_pool_allocator=SimpleNamespace(page_size=page_size),
        reqs=[
            SimpleNamespace(
                kv=SimpleNamespace(
                    kv_committed_len=committed, kv_allocated_len=allocated
                ),
                beam_group=SimpleNamespace(num_member_rows=3) if index == 1 else None,
            )
            for index, (committed, allocated) in enumerate(KV_LENGTHS)
        ],
    )
    with (
        get_context().override_server_args(),
        get_schedule().override(page_size=page_size),
        get_spec().override(
            speculative_algorithm=speculative_algorithm,
            speculative_num_steps=3,
            speculative_eagle_topk=1,
            speculative_num_draft_tokens=4,
        ),
    ):
        assert count_new_decode_tokens(
            batch, selected_indices
        ) == count_with_page_rounding(batch, selected_indices)
