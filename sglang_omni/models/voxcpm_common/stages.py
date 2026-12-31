# SPDX-License-Identifier: Apache-2.0
"""Stage factories shared by VoxCPM 1.x and VoxCPM2."""

from __future__ import annotations

from collections.abc import Mapping

from sglang_omni.models.voxcpm_common.engine_builder import VoxCPMEngineBuilder
from sglang_omni.models.voxcpm_common.engine_io import VoxCPMSGLangRequestData
from sglang_omni.models.voxcpm_common.request_builders import build_voxcpm_state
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
    reference_cache_max_bytes: int,
    max_reference_audio_seconds: float,
    device: str | None = None,
    gpu_id: int | None = None,
    dtype: str = "bfloat16",
    server_args_overrides: Mapping[str, object] | None = None,
    total_gpu_memory_fraction: float | None = None,
) -> OmniScheduler[VoxCPMSGLangRequestData]:
    return VoxCPMEngineBuilder(
        variant=variant,
        reference_cache_max_bytes=reference_cache_max_bytes,
        max_reference_audio_seconds=max_reference_audio_seconds,
        total_gpu_memory_fraction=total_gpu_memory_fraction,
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
