"""Vendor wrapper for sglang.srt.managers.scheduler_components.batch_result_processor.

Patches applied to the module:
  - stream_then_release releases the finished requests of a step before it sends their outputs: a send wakes the stage thread of this process, and work after it waits for the interpreter lock while the card is idle.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Sequence

from sglang.srt.managers.req import Req
from sglang.srt.managers.scheduler_components import (
    batch_result_processor as upstream_module,
)
from sglang.srt.managers.scheduler_components.batch_result_processor import (
    SchedulerBatchResultProcessor,
)
from sglang.srt.managers.scheduler_components.request_retirer import run_release_ops

KNOWN_PARAMETERS = ("stream", "reqs", "release_ops")

parameters = tuple(inspect.signature(upstream_module.stream_then_release).parameters)
if parameters != KNOWN_PARAMETERS:
    raise RuntimeError(f"stream_then_release takes other parameters: {parameters}")
else:
    pass


def release_then_stream(
    stream: Callable[[], None],
    reqs: Sequence[Req],
    release_ops: list[Callable[[], None]],
) -> None:
    run_release_ops(release_ops)
    stream()


upstream_module.stream_then_release = release_then_stream

__all__ = ["SchedulerBatchResultProcessor"]
