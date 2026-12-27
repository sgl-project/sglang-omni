# SPDX-License-Identifier: Apache-2.0
"""Audio stage factory and scheduler for ACE Music."""

import logging

import torch

from sglang_omni.models.ace_music_flash.condition import Condition
from sglang_omni.models.ace_music_flash.payload_types import AceMusicFlashState
from sglang_omni.models.ace_music_flash.runtime import SAMPLE_RATE, AceMusicFlashRuntime
from sglang_omni.proto.request import StagePayload
from sglang_omni.scheduling.pipeline_state import load_state
from sglang_omni.scheduling.simple_scheduler import SimpleScheduler
from sglang_omni.utils.audio_payload import audio_waveform_payload
from sglang_omni.utils.checkpoint import resolve_checkpoint
from sglang_omni.utils.device import resolve_concrete_device

logger = logging.getLogger(__name__)


class AceMusicFlashAcousticScheduler(SimpleScheduler[StagePayload, StagePayload]):
    def __init__(self, runtime: AceMusicFlashRuntime) -> None:
        self.runtime = runtime
        super().__init__(self.render)

    def render(self, payload: StagePayload) -> StagePayload:
        state = load_state(payload, AceMusicFlashState)
        condition = Condition.from_json(state.condition_json)
        audio = self.runtime.render(
            state.music_tokens,
            condition,
            state.seed,
            lambda: self.is_aborted(payload.request_id),
        )
        result = audio_waveform_payload(
            audio,
            sample_rate=SAMPLE_RATE,
            modality="audio",
            source_hint="ACE Music",
            keep_channels=True,
        )
        result["finish_reason"] = state.finish_reason or "stop"
        return StagePayload(
            request_id=payload.request_id,
            request=payload.request,
            data=result,
        )


def create_acoustic_executor(
    model_path: str,
    *,
    dit_steps: int,
    dit_sampler: str,
    use_cudagraph: bool,
    gpu_id: int | None = None,
    device: str | None = None,
) -> AceMusicFlashAcousticScheduler:
    resolved_device = torch.device(resolve_concrete_device(device, gpu_id))
    if resolved_device.type != "cuda":
        raise ValueError("ACE Music acoustic inference requires a CUDA device")
    elif dit_sampler not in {"euler", "ab3"}:
        raise ValueError(f"Unsupported ACE Music DiT sampler {dit_sampler!r}")
    elif dit_steps < 1:
        raise ValueError("ACE Music dit_steps must be positive")
    else:
        pass
    runtime = AceMusicFlashRuntime(
        resolve_checkpoint(model_path),
        resolved_device,
        dit_steps=dit_steps,
        dit_sampler=dit_sampler,
        use_cudagraph=use_cudagraph,
    )
    logger.info(
        f"ACE Music acoustic executor ready device={resolved_device} "
        f"dit_steps={dit_steps} dit_sampler={dit_sampler}"
    )
    return AceMusicFlashAcousticScheduler(runtime)


__all__ = ["AceMusicFlashAcousticScheduler", "create_acoustic_executor"]
