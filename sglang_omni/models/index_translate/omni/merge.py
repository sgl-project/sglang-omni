# SPDX-License-Identifier: Apache-2.0
"""Fan-in merge for the Index-Translate-Omni pipeline."""

from __future__ import annotations

import torch

from sglang_omni.proto import StagePayload

from .payload_types import (
    AUDIO_STAGE,
    IMAGE_STAGE,
    EncoderOutputs,
    IndexOmniPipelineState,
    ThinkerInputs,
    ThinkerModelInputs,
)


def nonempty_tensor(value: object) -> bool:
    if isinstance(value, torch.Tensor):
        return value.numel() > 0
    else:
        return False


def collect_encoder_outputs(
    payloads: dict[str, StagePayload]
) -> dict[str, EncoderOutputs]:
    encoder_outs: dict[str, EncoderOutputs] = {}
    for payload in payloads.values():
        stage_state = IndexOmniPipelineState.from_dict(payload.data)
        for stage_name, outputs in stage_state.encoder_outs.items():
            if stage_name in (IMAGE_STAGE, AUDIO_STAGE):
                encoder_outs[stage_name] = outputs
            else:
                pass
    return encoder_outs


def build_thinker_inputs(
    state: IndexOmniPipelineState,
    encoder_outs: dict[str, EncoderOutputs],
) -> ThinkerInputs:
    has_image = IMAGE_STAGE in encoder_outs
    has_audio = AUDIO_STAGE in encoder_outs
    if has_image and has_audio:
        raise ValueError(
            "Index-Omni does not support mixed image and audio requests in one stage graph"
        )
    else:
        pass
    model_inputs: ThinkerModelInputs = {}
    if has_image:
        image_embeds = encoder_outs[IMAGE_STAGE].get("image_embeds")
        if nonempty_tensor(image_embeds):
            model_inputs["image_embeds"] = image_embeds
        else:
            raise ValueError("image_encoder produced no image embeddings")
    else:
        pass
    if has_audio:
        audio_embeds = encoder_outs[AUDIO_STAGE].get("audio_embeds")
        if nonempty_tensor(audio_embeds):
            model_inputs["audio_embeds"] = audio_embeds
        else:
            raise ValueError("audio_encoder produced no audio embeddings")
    else:
        pass
    return {"model_inputs": model_inputs, "media": state.media}


def merge_for_thinker(payloads: dict[str, StagePayload]) -> StagePayload:
    """Aggregate preprocessing and active encoder outputs into thinker inputs."""
    base = payloads.get("preprocessing") or next(iter(payloads.values()))
    state = IndexOmniPipelineState.from_dict(base.data)
    encoder_outs = collect_encoder_outputs(payloads)
    if state.encoder_outs:
        for stage_name, outputs in state.encoder_outs.items():
            if stage_name in (IMAGE_STAGE, AUDIO_STAGE):
                encoder_outs[stage_name] = outputs
            else:
                pass
    else:
        pass
    state.thinker_inputs = build_thinker_inputs(state, encoder_outs)
    state.media = {}
    state.encoder_inputs = {}
    state.encoder_outs = {}
    base.data = state.to_dict()
    return base


__all__ = [
    "build_thinker_inputs",
    "collect_encoder_outputs",
    "merge_for_thinker",
    "nonempty_tensor",
]
