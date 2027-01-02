# SPDX-License-Identifier: Apache-2.0
"""Stage factories of VoxCPM 1.x and VoxCPM2."""

from __future__ import annotations

import os
from collections.abc import Mapping

import torch

from sglang_omni.models.voxcpm_common.engine_builder import VoxCPMEngineBuilder
from sglang_omni.models.voxcpm_common.engine_io import VoxCPMSGLangRequestData
from sglang_omni.models.voxcpm_common.hf_config import VoxCPM2Config
from sglang_omni.models.voxcpm_common.reference_encode import (
    VoxCPMReferenceEncodeHook,
    VoxCPMReferenceEncoder,
)
from sglang_omni.models.voxcpm_common.request_builders import build_voxcpm_state
from sglang_omni.models.voxcpm_common.weights import load_audiovae_from_model_path
from sglang_omni.proto.request import StagePayload
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from sglang_omni.scheduling.pipeline_state import store_state
from sglang_omni.scheduling.simple_scheduler import SimpleScheduler
from sglang_omni.utils.checkpoint import resolve_checkpoint
from sglang_omni.utils.device import resolve_concrete_device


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


def create_voxcpm2_reference_encode_executor(
    model_path: str,
    *,
    max_concurrency: int,
    device: str | None = None,
    gpu_id: int | None = None,
) -> SimpleScheduler[StagePayload, StagePayload]:
    resolved_device = resolve_concrete_device(device, gpu_id)
    checkpoint_dir = resolve_checkpoint(model_path)
    config_path = os.path.join(checkpoint_dir, "config.json")
    config = VoxCPM2Config.from_json_file(config_path)
    vae = load_audiovae_from_model_path(config, checkpoint_dir, version="v2")
    vae.to(device=resolved_device, dtype=torch.float32).eval()
    vae.optimize_for_inference()
    del vae.decoder
    encode_hook = VoxCPMReferenceEncodeHook(
        vae=vae,
        device=resolved_device,
        patch_size=config.patch_size,
        feat_dim=config.feat_dim,
        model_revision=checkpoint_dir,
    )
    encoder = VoxCPMReferenceEncoder(encode_hook)
    return SimpleScheduler(
        encoder.encode_payload,
        max_concurrency=max_concurrency,
        shutdown_callback=encode_hook.encode_executor.shutdown,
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
) -> OmniScheduler[VoxCPMSGLangRequestData]:
    return VoxCPMEngineBuilder(
        variant=variant,
        total_gpu_memory_fraction=total_gpu_memory_fraction,
    ).build(
        model_path,
        device=device,
        gpu_id=gpu_id,
        dtype=dtype,
        server_args_overrides=server_args_overrides,
    )


__all__ = [
    "create_voxcpm2_reference_encode_executor",
    "create_voxcpm_preprocessing_executor",
    "create_voxcpm_tts_engine_executor",
]
