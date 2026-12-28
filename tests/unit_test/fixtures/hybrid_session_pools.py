# SPDX-License-Identifier: Apache-2.0
"""SGLang's KV slots, request rows and recurrent states of a hybrid model on the CPU, with a stand-in model whose keys and states tell which tokens they come from."""

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from functools import reduce

import torch
from sglang.srt.configs.mamba_utils import Mamba2CacheParams, Mamba2StateShape
from sglang.srt.managers.schedule_batch import ReqKvInfo, ScheduleBatch
from sglang.srt.mem_cache.allocator import TokenToKVPoolAllocator
from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool, HybridReqToTokenPool
from sglang.srt.runtime_context import get_context

from sglang_omni.scheduling.sglang_backend.cache import create_tree_cache


def recurrent_state(token_ids: Sequence[int], start: int = 0) -> int:
    """The state the stand-in model reaches after these tokens, in this order; a cleared state is 0."""
    return reduce(lambda state, token: (3 * state + token) % 251, token_ids, start)


class HybridSessionPools:
    """The pools and their prefix cache; build it with hybrid_session_pools."""

    def __init__(
        self,
        *,
        kv_slot_count: int = 128,
        state_slot_count: int = 8,
        request_row_count: int = 8,
        context_length: int = 64,
    ) -> None:
        state_shape = Mamba2StateShape.create_full_rank(
            tp_world_size=1, intermediate_size=4, state_size=4, conv_kernel=4
        )
        self.request_rows = HybridReqToTokenPool(
            size=request_row_count,
            mamba_size=state_slot_count,
            mamba_spec_state_size=request_row_count,
            max_context_len=context_length,
            device="cpu",
            enable_memory_saver=False,
            cache_params=Mamba2CacheParams(shape=state_shape, layers=[0]),
            mamba_layer_ids=[0],
            enable_mamba_extra_buffer=False,
            enable_overlap_schedule=False,
        )
        kv_pool = HybridLinearKVPool(
            size=kv_slot_count,
            dtype=torch.float32,
            page_size=1,
            head_num=1,
            head_dim=8,
            full_attention_layer_ids=[1],
            device="cpu",
            mamba_pool=self.request_rows.mamba_pool,
        )
        self.allocator = TokenToKVPoolAllocator(
            kv_slot_count, torch.float32, "cpu", kv_pool, need_sort=False
        )
        self.allocator.state = self.request_rows.state
        self.tree_cache = create_tree_cache(self.request_rows, self.allocator, 1, None)
        self.keys = kv_pool.full_kv_pool.get_key_buffer(0)
        self.states = self.request_rows.mamba_pool.mamba_cache.temporal
        self.initial_free_counts = self.free_counts()

    def free_counts(self) -> list[int]:
        """Free KV slots, state slots and request rows."""
        pools = (self.allocator, self.allocator.state_slots, self.request_rows)
        return [pool.available_size() for pool in pools]

    def overwrite_free_memory(self) -> None:
        """Make whoever still reads memory that was given back read something else."""
        free_slots = self.allocator.alloc(self.allocator.available_size())
        self.keys[free_slots.long()] = -1
        self.allocator.free(free_slots)
        state_slots = self.allocator.state_slots
        free_states = state_slots.alloc(state_slots.available_size())
        self.states[:, free_states] = -1
        state_slots.free(free_states)

    def forward(self, batch: ScheduleBatch) -> None:
        """The stand-in model: the key of a position holds its token, and the state takes in one token after another."""
        if batch.mamba_clear_indices is not None:
            self.request_rows.mamba_pool.clear_slots(batch.mamba_clear_indices)
        else:
            pass
        for request in batch.reqs:
            token_ids = request.origin_input_ids + request.output_ids
            end = request.kv.kv_allocated_len
            start = request.prefix_len if batch.forward_mode.is_extend() else end - 1
            row = self.request_rows.req_to_token[request.kv.req_pool_idx]
            self.keys[row[start:end].long()] = torch.tensor(
                token_ids[start:end], dtype=self.keys.dtype
            ).view(-1, 1, 1)
            self.states[:, request.kv.mamba_pool_idx] = recurrent_state(
                token_ids[start:end], self.state_of(request.kv)
            )

    def state_of(self, record: ReqKvInfo) -> int:
        [state] = self.states[:, record.mamba_pool_idx].unique()
        return int(state)


@contextmanager
def hybrid_session_pools(**sizes: int) -> Iterator[HybridSessionPools]:
    """Build the pools under the engine settings a session stage of a hybrid model runs with."""
    # note (Yanchuan): SGLang writes and reads the request rows with Triton kernels where the machine supports them, and those refuse the CPU tensors of these pools; with this backend for prefills it uses torch.
    with get_context().override_server_args(
        prefill_attention_backend="torch_native",
        page_size=1,
        strip_thinking_cache=False,
        disable_radix_cache=True,
        enable_streaming_session=True,
        disable_overlap_schedule=True,
        chunked_prefill_size=-1,
        _mamba_cache_chunk_size=64,
    ):
        yield HybridSessionPools(**sizes)
