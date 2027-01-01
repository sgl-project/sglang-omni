# SPDX-License-Identifier: Apache-2.0
"""YuE2 acoustic stage: scheduler and factory."""

import torch

from sglang_omni.models.yue2.payload_types import Yue2State
from sglang_omni.models.yue2.runtime import Yue2Runtime
from sglang_omni.platforms import current_platform
from sglang_omni.proto.request import StagePayload
from sglang_omni.scheduling.pipeline_state import load_state
from sglang_omni.scheduling.simple_scheduler import SimpleScheduler
from sglang_omni.utils.audio_payload import audio_waveform_payload
from sglang_omni.utils.device import resolve_concrete_device


def serving_device(
    resolved: torch.device, shared_weights_dir: str | None
) -> torch.device:
    if resolved.type == "cpu" and not current_platform.is_cpu():
        raise ValueError(
            "YuE2 serving requires an accelerator or an Omni CPU platform. "
            "For CPU serving, set SGLANG_USE_CPU_ENGINE=1 before launching, "
            "unset SGLANG_PLATFORM and SGLANG_OMNI_PLATFORM_SPEC if they select "
            "a non-CPU platform, and set SGLANG_PLUGINS to exclude any non-CPU "
            "platform plugin."
        )
    elif resolved.type == "cpu" and shared_weights_dir is not None:
        raise ValueError(
            "YuE2 cannot share AR weights between stages on CPU. Remove the "
            "shared_weights_dir override so that each stage loads its own weights."
        )
    else:
        return resolved


class Yue2AcousticScheduler(SimpleScheduler[StagePayload, StagePayload]):
    def __init__(self, runtime: Yue2Runtime) -> None:
        self.runtime = runtime
        super().__init__(self.render)

    def render(self, payload: StagePayload) -> StagePayload:
        state = load_state(payload, Yue2State)
        audio = self.runtime.render(
            state.semantic_prefix,
            state.semantic_tokens,
            state.seed,
            state.ode_steps,
            lambda: self.is_aborted(payload.request_id),
        )
        result = audio_waveform_payload(
            audio,
            sample_rate=self.runtime.vae.config.sample_rate,
            modality="audio",
            source_hint="YuE2",
            keep_channels=True,
        )
        result["finish_reason"] = state.finish_reason
        return StagePayload(
            request_id=payload.request_id, request=payload.request, data=result
        )


def create_acoustic_executor(
    model_path: str,
    *,
    vae_path: str,
    vae_core_frames: int,
    vae_halo_frames: int,
    fuse_projections: bool,
    fused_kernels: bool,
    share_ar_weights: bool,
    shared_weights_dir: str | None = None,
    gpu_id: int | None = None,
    device: str | None = None,
) -> Yue2AcousticScheduler:
    borrowed_weights_dir = shared_weights_dir if share_ar_weights else None
    resolved = serving_device(
        resolve_concrete_device(device, gpu_id), borrowed_weights_dir
    )
    if fused_kernels and resolved.type == "cpu":
        raise ValueError(
            "YuE2 fused_kernels requires CUDA. Remove the fused_kernels override on CPU."
        )
    else:
        pass
    runtime = Yue2Runtime.from_pretrained(
        model_path,
        vae_path,
        resolved,
        vae_core_frames=vae_core_frames,
        vae_halo_frames=vae_halo_frames,
        fuse_projections=fuse_projections,
        fused_kernels=fused_kernels,
        shared_weights_dir=borrowed_weights_dir,
    )
    return Yue2AcousticScheduler(runtime)
