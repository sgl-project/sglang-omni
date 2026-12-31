"""Vendor wrapper for sglang.srt.sampling.sampling_params_pool.

Patches applied by build_argmax_rows_pools:
  - sglang.srt.mem_cache.kv_cache_configurator builds an ArgmaxRowsPool, so a request that only takes the argmax is written to the device table only when its slot held another kind of request, and a batch of such requests is not read back.
"""

from __future__ import annotations

import functools
from collections.abc import Sequence

import numpy as np
import torch
from sglang.srt.managers.req import Req
from sglang.srt.mem_cache import kv_cache_configurator
from sglang.srt.runtime_context import get_exec
from sglang.srt.sampling.sampling_batch_info import SamplingFacts
from sglang.srt.sampling.sampling_params_pool import (
    SamplingParamsPool,
    SamplingParamsTable,
    SamplingRows,
)
from sglang.srt.utils.device import async_h2d_tensor


def takes_only_argmax(request: Req) -> bool:
    """Whether the request's table entry is the one entry every plain argmax request has."""
    params = request.sampling_params
    return (
        params.top_k == 1
        and params.temperature == 1.0
        and params.top_p == 1.0
        and params.min_p == 0.0
        and params.sampling_seed is None
        and not request.filler_seed
        and request.penalty_index is None
        and request.logit_bias_entries is None
    )


class ArgmaxRowsPool(SamplingParamsPool):
    """A pool that knows which slots hold the plain argmax entry: it does not write that entry again, and reads batches of it from constants."""

    def __init__(
        self, num_rows: int, vocab_size: int, device: torch.device | str
    ) -> None:
        super().__init__(num_rows, vocab_size, device)
        # note (ratish): deterministic inference seeds every row, and a watermark adds fields to it.
        self.has_plain_entries = not (
            get_exec().deterministic.enable_deterministic_inference
            or self.table.num_watermark_fields > 0
        )
        self.is_argmax_host = np.zeros(num_rows, dtype=bool)
        entry = np.zeros((self.table.values.shape[0], 1), dtype=np.int32)
        entry.view(np.float32)[SamplingParamsTable.TEMPERATURE] = 1.0
        entry.view(np.float32)[SamplingParamsTable.TOP_P] = 1.0
        entry[SamplingParamsTable.TOP_K] = 1
        entry[SamplingParamsTable.PENALTY_INDEX] = -1
        entries = torch.from_numpy(np.repeat(entry, num_rows, axis=1)).to(device)
        floats = entries.view(torch.float32)
        self.argmax_entries = entries
        self.argmax_temperatures = floats[SamplingParamsTable.TEMPERATURE].view(-1, 1)
        self.argmax_top_ps = floats[SamplingParamsTable.TOP_P]
        self.argmax_top_ks = entries[SamplingParamsTable.TOP_K]
        self.argmax_min_ps = floats[SamplingParamsTable.MIN_P]
        self.argmax_facts = SamplingFacts.from_top_ks(
            1, 1, need_top_p=False, need_min_p=False
        )

    def write(self, reqs: Sequence[Req]) -> None:
        argmax_slots = []
        table_requests = []
        for request in reqs:
            if self.has_plain_entries and takes_only_argmax(request):
                argmax_slots.append(request.kv.req_pool_idx)
            else:
                table_requests.append(request)
        if table_requests:
            super().write(table_requests)
            table_slots = [request.kv.req_pool_idx for request in table_requests]
            self.is_argmax_host[table_slots] = False
        else:
            pass
        changed_slots = [slot for slot in argmax_slots if not self.is_argmax_host[slot]]
        if changed_slots:
            self.write_argmax_entries(changed_slots)
        else:
            pass

    def write_argmax_entries(self, slots: list[int]) -> None:
        self.top_ks_host[slots] = 1
        self.uses_top_p_host[slots] = False
        self.uses_min_p_host[slots] = False
        self.has_seed_host[slots] = False
        self.penalty_indices_host[slots] = -1
        self.logit_bias_store.counts_host[slots] = 0
        self.logit_bias_store.has_logit_bias_host[slots] = False
        self.is_argmax_host[slots] = True
        device_slots = async_h2d_tensor(
            torch.tensor(slots, dtype=torch.int64), self.table.values.device
        )
        self.table.values.index_copy_(
            1, device_slots, self.argmax_entries[:, : len(slots)]
        )

    def gather(
        self, req_pool_indices: torch.Tensor, req_pool_indices_cpu: torch.Tensor
    ) -> SamplingRows:
        slots = req_pool_indices_cpu.numpy()
        num_rows = slots.size
        if num_rows > 0 and self.is_argmax_host[slots].all():
            return SamplingRows(
                temperatures=self.argmax_temperatures[:num_rows],
                top_ps=self.argmax_top_ps[:num_rows],
                top_ks=self.argmax_top_ks[:num_rows],
                min_ps=self.argmax_min_ps[:num_rows],
                facts=self.argmax_facts,
                sampling_seeds=None,
                penalties=None,
                watermark=None,
                logit_bias=None,
            )
        else:
            return super().gather(req_pool_indices, req_pool_indices_cpu)


@functools.cache
def build_argmax_rows_pools() -> None:
    """Make every pool built after this call an ArgmaxRowsPool."""
    kv_cache_configurator.SamplingParamsPool = ArgmaxRowsPool
