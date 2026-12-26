# SPDX-License-Identifier: Apache-2.0
"""Result processing for a scheduler whose outputs are read by a thread of its own process."""

from __future__ import annotations

from typing import Protocol

from sglang.srt.managers.req import Req
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler_components.request_retirer import run_release_ops

from sglang_omni.vendor.sglang.batch_result_processor import (
    SchedulerBatchResultProcessor,
)


class ReleaseOperation(Protocol):
    """Gives back the cache row of one request a step finished."""

    def __call__(self) -> None: ...


class OmniBatchResultProcessor(SchedulerBatchResultProcessor):
    """Releases the requests a step finished before it sends their outputs, in a prefill here and in a decode step through the vendored stream_then_release, so building an output cannot read a finished request's cache row."""

    def _flush_prefill(  # noqa: leading-underscore  # upstream spelling
        self,
        batch: ScheduleBatch,
        stream_reqs: list[Req],
        kv_ops: list[ReleaseOperation],
        skip_stream_req: Req | None,
    ) -> None:
        run_release_ops(kv_ops)
        self.token_to_kv_pool_allocator.free_group_end()
        self.output_streamer.stream_output(
            stream_reqs, batch.return_logprob, skip_stream_req
        )
