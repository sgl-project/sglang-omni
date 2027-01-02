# SPDX-License-Identifier: Apache-2.0
"""Stage factories shared by VoxCPM 1.x and VoxCPM2."""

from __future__ import annotations

from collections.abc import Mapping

from sglang_omni.models.voxcpm_common.engine_builder import VoxCPMEngineBuilder
from sglang_omni.models.voxcpm_common.engine_io import VoxCPMSGLangRequestData
from sglang_omni.models.voxcpm_common.request_builders import build_voxcpm_state
from sglang_omni.models.voxcpm_common.scheduler import (
    DEFAULT_LENGTH_AGING_PATCHES_PER_STEP,
    DEFAULT_MAX_BACKFILL_BYPASSES,
)
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from sglang_omni.scheduling.pipeline_state import store_state
from sglang_omni.scheduling.simple_scheduler import SimpleScheduler


def create_voxcpm_preprocessing_executor(
    model_path: str, *, variant: str
) -> SimpleScheduler:
    del model_path
    if variant not in {"voxcpm", "voxcpm2"}:
        raise ValueError(f"unsupported VoxCPM variant: {variant}")
    else:
        pass
    return SimpleScheduler(
        lambda payload: store_state(
            payload, build_voxcpm_state(payload, variant=variant)
        ),
        max_concurrency=8,
    )


def create_voxcpm_tts_engine_executor(
    model_path: str,
    *,
    variant: str,
    device: str | None = None,
    gpu_id: int | None = None,
    dtype: str = "bfloat16",
    server_args_overrides: Mapping[str, object] | None = None,
    total_gpu_memory_fraction: float | None = None,
    length_aware_scheduling: bool = False,
    length_aging_patches_per_step: float = DEFAULT_LENGTH_AGING_PATCHES_PER_STEP,
    max_backfill_bypasses: int = DEFAULT_MAX_BACKFILL_BYPASSES,
) -> OmniScheduler[VoxCPMSGLangRequestData]:
    return VoxCPMEngineBuilder(
        variant=variant,
        total_gpu_memory_fraction=total_gpu_memory_fraction,
        length_aware_scheduling=length_aware_scheduling,
        length_aging_patches_per_step=length_aging_patches_per_step,
        max_backfill_bypasses=max_backfill_bypasses,
    ).build(
        model_path,
        device=device,
        gpu_id=gpu_id,
        dtype=dtype,
        server_args_overrides=server_args_overrides,
    )


__all__ = [
    "create_voxcpm_preprocessing_executor",
    "create_voxcpm_tts_engine_executor",
]
