# SPDX-License-Identifier: Apache-2.0
"""A session scheduler over CPU KV pools and a stand-in for the model, driven one pass of its event loop at a time."""

from collections.abc import Iterator
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from sglang.srt.mem_cache.allocator.base import BaseTokenToKVPoolAllocator
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.runtime_context import get_parallel
from sglang.srt.server_args import ServerArgs

from sglang_omni.model_runner.base import ModelRunner
from sglang_omni.proto.request import StagePayload
from sglang_omni.scheduling.message import IncomingMessage
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from sglang_omni.scheduling.sglang_backend.ar_session import ARSessionAdapter
from sglang_omni.scheduling.sglang_backend.request_data import SGLangARRequestData
from tests.unit_test.fixtures.pipeline_fakes import DenseModelConfig


@contextmanager
def session_scheduler_over_pools(
    monkeypatch: pytest.MonkeyPatch,
    adapter: ARSessionAdapter,
    *,
    request_pool: ReqToTokenPool,
    allocator: BaseTokenToKVPoolAllocator,
    tree_cache: UnifiedRadixCache,
    vocab_size: int,
    model_runner: ModelRunner[SGLangARRequestData],
) -> Iterator[OmniScheduler]:
    model_config = DenseModelConfig(
        vocab_size=vocab_size, context_len=request_pool.max_context_len
    )
    model_config.is_encoder_decoder = False
    model_config.hf_text_config = SimpleNamespace()
    model_config.think_end_ids = model_config.self_opened_think_start_ids = None
    model_runner_limits = SimpleNamespace(
        max_total_num_tokens=allocator.size,
        effective_max_total_num_tokens=allocator.size,
        max_running_requests=request_pool.size,
        is_hybrid_swa=False,
        prefill_aware_swa=False,
        attn_backend=None,
    )
    worker = SimpleNamespace(
        device="cpu", speculative_worker=None, model_runner=model_runner_limits
    )
    worker.gpu_id = worker.tp_rank = worker.random_seed = 0
    server_args = ServerArgs(model_path="dummy", enable_streaming_session=True)
    monkeypatch.setattr(OmniScheduler, "init_parallel_state", Mock())
    ranks = ("tp", "pp", "attn_tp", "attn_dp", "attn_cp", "moe_dp", "moe_ep")
    placement = {f"{name}_rank": 0 for name in ranks} | {"attn_dp_enabled": False}
    with get_parallel().override(tp_group=Mock(cpu_group=None), **placement):
        yield OmniScheduler(
            worker,
            tree_cache,
            request_pool,
            allocator,
            server_args,
            model_config,
            model_runner=model_runner,
            session_adapter=adapter,
        )


def run_pass(scheduler: OmniScheduler, *payloads: StagePayload) -> None:
    """Hand the operations to the inbox and run one pass of the event loop."""
    for payload in payloads:
        scheduler.inbox.put(IncomingMessage(payload.request_id, "new_request", payload))
    scheduler.running = True
    # note (Yanchuan): the loop counts each pass before it does anything else, so the second count ends it after one whole pass. Stopped inside a pass, it would drop the input.
    scheduler.increment_scheduler_iterations = Mock(side_effect=[None, StopIteration])
    with pytest.raises(StopIteration):
        scheduler.event_loop_normal()
    assert scheduler.increment_scheduler_iterations.call_count == 2
