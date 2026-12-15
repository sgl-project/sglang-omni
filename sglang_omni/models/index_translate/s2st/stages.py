# SPDX-License-Identifier: Apache-2.0
"""Stage factory for Index-Echo S2ST on the official PyTorch runtime."""

from __future__ import annotations

from pathlib import Path

from sglang_omni.proto.request import StagePayload
from sglang_omni.scheduling.simple_scheduler import SimpleScheduler
from sglang_omni.utils.device import resolve_concrete_device

from .runtime import IndexS2STRuntime


def create_index_s2st_executor(
    model_path: str,
    *,
    device: str | None = None,
    gpu_id: int | None = None,
) -> SimpleScheduler[StagePayload, StagePayload]:
    target_device = resolve_concrete_device(device, gpu_id)
    runtime = IndexS2STRuntime(Path(model_path), target_device)
    return SimpleScheduler(runtime, max_concurrency=1)


__all__ = ["create_index_s2st_executor"]
