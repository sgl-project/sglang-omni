"""Vendor wrapper for sglang.srt.managers.schedule_batch.

Patches applied to ScheduleBatch:
  - new_tokens_required_next_decode sums a decode step's new slots in one pass when a page is one token, where rounding to whole pages changes nothing.
"""

from __future__ import annotations

from sglang.srt.beam_search.batch_tail import num_beam_member_rows
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.mem_cache.allocation_sizing import get_decode_ahead

count_with_page_rounding = ScheduleBatch.new_tokens_required_next_decode


def count_new_decode_tokens(
    self: ScheduleBatch, selected_indices: list[int] | None = None
) -> int:
    if self.token_to_kv_pool_allocator.page_size != 1:
        return count_with_page_rounding(self, selected_indices)
    else:
        requests = (
            self.reqs
            if selected_indices is None
            else [self.reqs[index] for index in selected_indices]
        )
        ahead = get_decode_ahead()
        return sum(
            max(request.kv.kv_committed_len + ahead - request.kv.kv_allocated_len, 0)
            for request in requests
        ) + num_beam_member_rows(requests)


ScheduleBatch.new_tokens_required_next_decode = count_new_decode_tokens

__all__ = ["ScheduleBatch"]
