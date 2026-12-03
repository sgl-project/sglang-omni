# SPDX-License-Identifier: Apache-2.0
"""A compiled engine's MHA pool keeps K and V out of one allocation."""

from __future__ import annotations

import torch
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.srt.runtime_context import get_context

LAYER_NUM = 2
PAGE_SIZE = 16
HEAD_NUM = 2
HEAD_DIM = 128


def test_a_compiled_engine_pool_keeps_k_and_v_in_separate_storage() -> None:
    """K and V in one allocation made every compiled decode step clone all of it."""
    with get_context().override_server_args(enable_torch_compile=True):
        pool = MHATokenToKVPool(
            size=PAGE_SIZE * 7,
            page_size=PAGE_SIZE,
            dtype=torch.bfloat16,
            head_num=HEAD_NUM,
            head_dim=HEAD_DIM,
            layer_num=LAYER_NUM,
            device="cpu",
            enable_memory_saver=False,
            enable_alt_stream=False,
        )
    for layer_id in range(LAYER_NUM):
        k_buffer, v_buffer = pool.get_kv_buffer(layer_id)
        assert (
            k_buffer.untyped_storage().data_ptr()
            != v_buffer.untyped_storage().data_ptr()
        )
