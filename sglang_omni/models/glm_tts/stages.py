# SPDX-License-Identifier: Apache-2.0
"""Factories for GLM-TTS voice conditioning, autoregression and synthesis."""

from __future__ import annotations

from collections.abc import Mapping

import torch

from sglang_omni.models.glm_tts.constants import SAMPLE_RATE
from sglang_omni.models.glm_tts.engine import GlmTtsEngineBuilder, GlmTtsRequest
from sglang_omni.models.glm_tts.flow import GlmTtsFlow
from sglang_omni.models.glm_tts.preprocessing import GlmTtsState, preprocess
from sglang_omni.models.glm_tts.reference import GlmTtsReference
from sglang_omni.models.glm_tts.tokenizer import load_text_tokenizer
from sglang_omni.proto.request import StagePayload
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from sglang_omni.scheduling.pipeline_state import build_usage, load_state
from sglang_omni.scheduling.simple_scheduler import SimpleScheduler
from sglang_omni.utils.audio_payload import audio_waveform_payload
from sglang_omni.utils.checkpoint import resolve_checkpoint
from sglang_omni.utils.device import resolve_concrete_device
from sglang_omni.utils.json import JsonValue


def create_preprocessing_executor(
    model_path: str, *, device: str | None = None, gpu_id: int | None = None
) -> SimpleScheduler[StagePayload, StagePayload]:
    directory = resolve_checkpoint(model_path)
    tokenizer = load_text_tokenizer(directory)
    encoder = GlmTtsReference(directory, resolve_concrete_device(device, gpu_id))

    def prepare(payload: StagePayload) -> StagePayload:
        return preprocess(payload, tokenizer, encoder)

    return SimpleScheduler(prepare)


def create_engine_executor(
    model_path: str,
    *,
    device: str | None = None,
    gpu_id: int | None = None,
    dtype: str = "bfloat16",
    server_args_overrides: Mapping[str, JsonValue] | None = None,
    total_gpu_memory_fraction: float | None = None,
) -> OmniScheduler[GlmTtsRequest]:
    if server_args_overrides and server_args_overrides.get("tp_size", 1) != 1:
        raise ValueError("GLM-TTS supports tp_size=1 only")
    else:
        pass
    return GlmTtsEngineBuilder().build(
        model_path,
        device=device,
        gpu_id=gpu_id,
        dtype=dtype,
        server_args_overrides=server_args_overrides,
        total_gpu_memory_fraction=total_gpu_memory_fraction,
    )


def synthesize(payload: StagePayload, flow: GlmTtsFlow) -> StagePayload:
    state = load_state(payload, GlmTtsState)
    if (
        state.prompt_codes is None
        or state.prompt_mel is None
        or state.speaker_embedding is None
    ):
        raise ValueError("GLM-TTS vocoder requires the original voice reference")
    else:
        waveform = flow.synthesize(
            torch.tensor(state.speech_codes, dtype=torch.long),
            state.prompt_codes,
            state.prompt_mel,
            state.speaker_embedding,
        )
    payload.data = {
        **audio_waveform_payload(waveform, sample_rate=SAMPLE_RATE, modality="audio"),
        "usage": build_usage(state),
        "finish_reason": state.finish_reason,
    }
    return payload


def create_vocoder_executor(
    model_path: str, *, device: str | None = None, gpu_id: int | None = None
) -> SimpleScheduler[StagePayload, StagePayload]:
    flow = GlmTtsFlow(
        resolve_checkpoint(model_path), resolve_concrete_device(device, gpu_id)
    )

    def vocode(payload: StagePayload) -> StagePayload:
        return synthesize(payload, flow)

    return SimpleScheduler(vocode)
