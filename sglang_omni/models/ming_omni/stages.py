# SPDX-License-Identifier: Apache-2.0
"""（wenyao）Stage factories for Ming-Omni."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Literal, TypedDict, overload

import torch

from sglang_omni.models.ming_omni.components.voice_presets import load_voice_presets
from sglang_omni.models.ming_omni.io import (
    MingOmniPipelineState,
    StreamState,
    ThinkerOutput,
    UsagePromptInputs,
)
from sglang_omni.models.ming_omni.pipeline.next_stage import AUDIO_STAGE, IMAGE_STAGE
from sglang_omni.models.ming_omni.tp_utils import validate_stage_tp_support
from sglang_omni.proto import StagePayload
from sglang_omni.utils.cpu import automatic_video_decode_threads


def project_preprocessing_to_audio_encoder(payload: StagePayload) -> StagePayload:
    return project_preprocessing_to_encoder(payload, stage_name=AUDIO_STAGE)


def project_preprocessing_to_image_encoder(payload: StagePayload) -> StagePayload:
    return project_preprocessing_to_encoder(payload, stage_name=IMAGE_STAGE)


def project_preprocessing_to_mm_aggregate(payload: StagePayload) -> StagePayload:
    state = MingOmniPipelineState.from_dict(payload.data)
    projected = MingOmniPipelineState(
        prompt=dict(state.prompt) if isinstance(state.prompt, dict) else None,
        mm_inputs=dict(state.mm_inputs),
        encoder_inputs=project_encoder_input_metadata(state.encoder_inputs),
        stream_state=dict(state.stream_state),
    )
    return payload_with_state(payload, projected)


def project_encoder_to_mm_aggregate(payload: StagePayload) -> StagePayload:
    state = MingOmniPipelineState.from_dict(payload.data)
    stage_name = single_encoder_stage_name(state)
    projected = MingOmniPipelineState(
        encoder_outs={stage_name: state.encoder_outs.get(stage_name, {})}
    )
    return payload_with_state(payload, projected)


def project_thinker_to_decode(payload: StagePayload) -> StagePayload:
    return project_thinker_output(payload, keep_stream_state=True)


def project_thinker_to_talker(payload: StagePayload) -> StagePayload:
    return project_thinker_output(payload, keep_stream_state=False)


def project_thinker_to_segmenter(payload: StagePayload) -> StagePayload:
    return StagePayload(
        request_id=payload.request_id,
        request=payload.request,
        data={},
    )


def project_thinker_output(
    payload: StagePayload,
    *,
    keep_stream_state: bool,
) -> StagePayload:
    state = MingOmniPipelineState.from_dict(payload.data)
    projected = MingOmniPipelineState(
        prompt=project_prompt_for_usage(state.prompt),
        thinker_out=slim_thinker_out(state.thinker_out),
        stream_state=(
            copy_mutable_containers(state.stream_state) if keep_stream_state else {}
        ),
    )
    return payload_with_state(payload, projected)


def project_preprocessing_to_encoder(
    payload: StagePayload,
    *,
    stage_name: str,
) -> StagePayload:
    state = MingOmniPipelineState.from_dict(payload.data)
    stage_inputs = state.encoder_inputs.get(stage_name)
    projected_inputs = (
        {stage_name: dict(stage_inputs)} if isinstance(stage_inputs, dict) else {}
    )
    return payload_with_state(
        payload, MingOmniPipelineState(encoder_inputs=projected_inputs)
    )


def payload_with_state(
    payload: StagePayload, state: MingOmniPipelineState
) -> StagePayload:
    return StagePayload(
        request_id=payload.request_id,
        request=payload.request,
        data=state.to_dict(),
    )


class EncoderInputMetadata(TypedDict, total=False):
    cache_key: object
    _skip: Literal[True]


def project_encoder_input_metadata(
    encoder_inputs: Mapping[str, object],
) -> dict[str, EncoderInputMetadata]:
    projected: dict[str, EncoderInputMetadata] = {}
    for stage_name, stage_inputs in encoder_inputs.items():
        if not isinstance(stage_inputs, dict):
            continue
        else:
            pass
        metadata: EncoderInputMetadata = {}
        cache_key = stage_inputs.get("cache_key")
        if cache_key is not None:
            metadata["cache_key"] = cache_key
        else:
            pass
        if stage_inputs.get("_skip"):
            metadata["_skip"] = True
        else:
            pass
        if metadata:
            projected[stage_name] = metadata
        else:
            pass
    return projected


def project_prompt_for_usage(
    prompt: UsagePromptInputs | None,
) -> UsagePromptInputs | None:
    if not isinstance(prompt, dict):
        return None
    else:
        pass
    input_ids = prompt.get("input_ids")
    if input_ids is None:
        return None
    else:
        pass
    return {"input_ids": copy_mutable_containers(input_ids)}


def slim_thinker_out(thinker_out: ThinkerOutput | None) -> ThinkerOutput | None:
    if not isinstance(thinker_out, dict):
        return None
    else:
        pass

    projected: ThinkerOutput = {}
    if "output_ids" in thinker_out:
        projected["output_ids"] = copy_mutable_containers(thinker_out["output_ids"])
    else:
        pass
    if "step" in thinker_out:
        projected["step"] = copy_mutable_containers(thinker_out["step"])
    else:
        pass
    if "is_final" in thinker_out:
        projected["is_final"] = copy_mutable_containers(thinker_out["is_final"])
    else:
        pass
    if "finish_reason" in thinker_out:
        projected["finish_reason"] = copy_mutable_containers(
            thinker_out["finish_reason"]
        )
    else:
        pass

    projected["extra_model_outputs"] = {}
    return projected


@overload
def copy_mutable_containers(value: StreamState) -> StreamState: ...


@overload
def copy_mutable_containers(value: torch.Tensor) -> torch.Tensor: ...


@overload
def copy_mutable_containers(value: bool) -> bool: ...


@overload
def copy_mutable_containers(value: int) -> int: ...


@overload
def copy_mutable_containers(value: str) -> str: ...


@overload
def copy_mutable_containers(value: list[int]) -> list[int]: ...


@overload
def copy_mutable_containers(value: object) -> object: ...


def copy_mutable_containers(value: object) -> object:
    if isinstance(value, dict):
        return {key: copy_mutable_containers(item) for key, item in value.items()}
    else:
        pass
    if isinstance(value, list):
        return [copy_mutable_containers(item) for item in value]
    else:
        pass
    if isinstance(value, tuple):
        return tuple(copy_mutable_containers(item) for item in value)
    else:
        pass
    if isinstance(value, set):
        return {copy_mutable_containers(item) for item in value}
    else:
        pass
    if isinstance(value, bytearray):
        return bytearray(value)
    else:
        pass
    return value


def single_encoder_stage_name(state: MingOmniPipelineState) -> str:
    if len(state.encoder_outs) != 1:
        raise ValueError(
            f"Expected exactly one encoder output in payload, got {sorted(state.encoder_outs)}"
        )
    else:
        pass
    return next(iter(state.encoder_outs))


def create_preprocessing_executor(
    model_path: str, video_decode_threads: int | None = None
):
    from sglang_omni.models.ming_omni.components.preprocessor import MingPreprocessor
    from sglang_omni.scheduling.simple_scheduler import SimpleScheduler

    if video_decode_threads is None:
        video_decode_threads = automatic_video_decode_threads(1)
    else:
        pass
    preprocessor = MingPreprocessor(
        model_path=model_path, video_decode_threads=video_decode_threads
    )

    async def _preprocess(payload: StagePayload) -> StagePayload:
        return await preprocessor(payload)

    return SimpleScheduler(_preprocess)


def create_aggregate_executor():
    from sglang_omni.scheduling.simple_scheduler import SimpleScheduler

    def _identity(payload: StagePayload) -> StagePayload:
        return payload

    return SimpleScheduler(_identity)


def create_streaming_segmenter_executor(
    *,
    segment_min_tokens: int = 8,
    segment_max_tokens: int = 40,
    first_segment_min_tokens: int = 4,
    first_segment_max_wait_ms: int = 450,
):
    """Factory for the streaming TTS segmenter stage.

    Returns a stream-aware scheduler that consumes text deltas from the
    thinker's stream channel and emits speakable segments on its own
    stream channel to the talker stream stage.
    """
    from sglang_omni.models.ming_omni.components.streaming_segmenter import (
        MingStreamingSegmenterScheduler,
    )
    from sglang_omni.models.ming_omni.components.streaming_text import SegmenterConfig

    config = SegmenterConfig(
        segment_min_tokens=segment_min_tokens,
        segment_max_tokens=segment_max_tokens,
        first_segment_min_tokens=first_segment_min_tokens,
        first_segment_max_wait_ms=first_segment_max_wait_ms,
    )
    return MingStreamingSegmenterScheduler(config=config)


def create_audio_encoder_executor(
    model_path: str,
    *,
    device: str | None = None,
    gpu_id: int | None = None,
    dtype: str | None = None,
):
    from sglang_omni.models.ming_omni.components.audio_encoder import MingAudioEncoder
    from sglang_omni.scheduling.simple_scheduler import SimpleScheduler
    from sglang_omni.utils.device import resolve_concrete_device

    device = str(resolve_concrete_device(device, gpu_id))
    model = MingAudioEncoder(model_path=model_path, device=device, dtype=dtype)

    def _encode(payload: StagePayload) -> StagePayload:
        state = MingOmniPipelineState.from_dict(payload.data)
        inputs = state.encoder_inputs.get(AUDIO_STAGE)
        if not isinstance(inputs, dict) or not inputs:
            result = {}
        elif inputs.get("_skip"):
            skip_result = inputs.get("_result")
            result = skip_result if isinstance(skip_result, dict) else {}
        else:
            _meta = {"cache_key", "audio_placeholder_loc_lens"}
            model_inputs = {k: v for k, v in inputs.items() if k not in _meta}
            result = model(**model_inputs)
        state.encoder_outs[AUDIO_STAGE] = result if isinstance(result, dict) else {}
        state.engine_outputs[AUDIO_STAGE] = state.encoder_outs[AUDIO_STAGE]
        payload.data = state.to_dict()
        return payload

    return SimpleScheduler(_encode)


def create_image_encoder_executor(
    model_path: str,
    *,
    device: str | None = None,
    gpu_id: int | None = None,
    dtype: str | None = None,
    tp_rank: int = 0,
    tp_size: int = 1,
    nccl_port: int | None = None,
):
    from sglang_omni.models.ming_omni.components.image_encoder import MingImageEncoder
    from sglang_omni.scheduling.simple_scheduler import SimpleScheduler
    from sglang_omni.utils.device import resolve_concrete_device

    device = str(resolve_concrete_device(device, gpu_id))
    model = MingImageEncoder(
        model_path=model_path,
        device=device,
        dtype=dtype,
        tp_rank=tp_rank,
        tp_size=tp_size,
        nccl_port=nccl_port,
    )

    def _encode(payload: StagePayload) -> StagePayload:
        state = MingOmniPipelineState.from_dict(payload.data)
        inputs = state.encoder_inputs.get(IMAGE_STAGE)
        if not isinstance(inputs, dict) or not inputs:
            result = {}
        elif inputs.get("_skip"):
            skip_result = inputs.get("_result")
            result = skip_result if isinstance(skip_result, dict) else {}
        else:
            model_inputs = {k: v for k, v in inputs.items() if k != "cache_key"}
            result = model(**model_inputs)
        state.encoder_outs[IMAGE_STAGE] = result if isinstance(result, dict) else {}
        state.engine_outputs[IMAGE_STAGE] = state.encoder_outs[IMAGE_STAGE]
        payload.data = state.to_dict()
        return payload

    return SimpleScheduler(_encode)


def create_sglang_thinker_executor_from_config(
    model_path: str,
    *,
    device: str | None = None,
    gpu_id: int | None = None,
    tp_rank: int = 0,
    tp_size: int = 1,
    nccl_port: int | None = None,
    thinker_max_seq_len: int = 8192,
    server_args_overrides: Mapping[str, object] | None = None,
    enable_streaming_tts: bool = False,
    pd_role: Literal["prefill", "decode"] | None = None,
    pd_stage_name: str | None = None,
    pd_partner_stage: str | None = None,
    max_inflight_handoffs: int | None = None,
):
    if pd_role is not None:
        if pd_role not in ("prefill", "decode") or not pd_stage_name:
            raise ValueError(
                "PD requires an explicit stage name and prefill/decode role"
            )
        elif pd_role == "prefill" and not pd_partner_stage:
            raise ValueError("Prefill requires an explicit Decode partner stage")
        elif tp_size != 1:
            raise ValueError("PD thinker currently requires TP=1")
        elif enable_streaming_tts:
            raise ValueError("PD thinker currently supports text output only")
        else:
            pass
    else:
        pass
    validate_stage_tp_support(stage_name="thinker", tp_size=tp_size)

    from sglang_omni.models.ming_omni.bootstrap import create_thinker_scheduler
    from sglang_omni.models.ming_omni.registration import register_ming_hf_config
    from sglang_omni.scheduling.sglang_backend import (
        build_sglang_server_args,
        pin_resolved_device_type,
    )
    from sglang_omni.utils.device import resolve_concrete_device

    register_ming_hf_config()

    concrete_device = resolve_concrete_device(device, gpu_id)
    gpu_id = concrete_device.index or 0

    overrides = dict(server_args_overrides or {})
    overrides.setdefault("sampling_backend", "pytorch")
    overrides.setdefault("trust_remote_code", False)
    overrides["tp_size"] = tp_size
    pin_resolved_device_type(overrides, concrete_device.type)
    server_args = build_sglang_server_args(
        model_path,
        context_length=thinker_max_seq_len,
        **overrides,
    )
    return create_thinker_scheduler(
        server_args,
        pd_role=pd_role,
        pd_stage_name=pd_stage_name,
        pd_partner_stage=pd_partner_stage,
        max_inflight_handoffs=max_inflight_handoffs,
        model_path=model_path,
        gpu_id=gpu_id,
        tp_rank=tp_rank,
        tp_size=tp_size,
        nccl_port=nccl_port,
        enable_streaming_tts=enable_streaming_tts,
    )


def create_talker_executor(
    model_path: str,
    *,
    talker_model_path: str | None = None,
    device: str | None = None,
    gpu_id: int | None = None,
    voice: str = "DB30",
):
    from sglang_omni.models.ming_omni.components.talker_executor import (
        MingTalkerExecutor,
    )
    from sglang_omni.models.weight_loader import resolve_model_path
    from sglang_omni.scheduling.simple_scheduler import SimpleScheduler
    from sglang_omni.utils.device import resolve_concrete_device

    device = str(resolve_concrete_device(device, gpu_id))
    local_path = resolve_model_path(model_path)
    talker_dir = talker_model_path or str(Path(local_path) / "talker")
    executor = MingTalkerExecutor(
        model_path=local_path,
        voice_presets=load_voice_presets(talker_dir, voice),
        talker_model_path=talker_dir,
        device=device,
        voice=voice,
    )
    started = False

    async def _talk(payload: StagePayload) -> StagePayload:
        nonlocal started
        if not executor.should_generate_audio(payload):
            return executor.build_empty_audio_result(payload)
        else:
            pass
        if not started:
            await executor.start()
            started = True
        else:
            pass
        await executor.add_request(payload)
        return await executor.get_result()

    return SimpleScheduler(_talk)


def create_streaming_talker_executor(
    model_path: str,
    *,
    device: str | None = None,
    gpu_id: int | None = None,
    voice: str = "DB30",
):
    """Factory for the streaming TTS talker stage.

    Consumes text segments emitted by the segmenter and produces audio
    chunks on the outbox stream channel. Terminal stage — chunks go to
    the coordinator and out to the client.
    """
    from sglang_omni.models.ming_omni.components.streaming_talker import (
        MingStreamingTalkerScheduler,
    )
    from sglang_omni.models.weight_loader import resolve_model_path
    from sglang_omni.utils.device import resolve_concrete_device

    device = str(resolve_concrete_device(device, gpu_id))
    local_path = resolve_model_path(model_path)
    return MingStreamingTalkerScheduler(
        model_path=local_path,
        device=device,
        voice=voice,
        voice_presets=load_voice_presets(str(Path(local_path) / "talker"), voice),
    )


def create_decode_executor(model_path: str):
    from sglang_omni.models.ming_omni.components.streaming_detokenizer import (
        create_ming_streaming_detokenize_scheduler,
    )

    return create_ming_streaming_detokenize_scheduler(model_path)
