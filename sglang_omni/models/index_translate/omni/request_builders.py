# SPDX-License-Identifier: Apache-2.0
"""Routing, projection and request helpers for Index-Translate-Omni stages."""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass

import torch
from sglang.srt.managers.schedule_batch import (
    Modality,
    MultimodalDataItem,
    MultimodalInputs,
    Req,
)
from transformers import PreTrainedTokenizerBase

from sglang_omni.models.index_translate.omni.components.decoder import (
    IndexOmniDetokenizer,
)
from sglang_omni.models.index_translate.sampling import (
    resolve_sampling_params,
    sampling_number,
)
from sglang_omni.proto import StagePayload
from sglang_omni.scheduling.sglang_backend.request_data import SGLangARRequestData

from ..audio import IM_END
from .payload_types import (
    AUDIO_STAGE,
    IMAGE_STAGE,
    MM_AGGREGATE_STAGE,
    IndexOmniPipelineState,
    ThinkerOutput,
)

DEFAULT_MAX_NEW_TOKENS = 256


@dataclass(kw_only=True)
class IndexOmniThinkerRequestData(SGLangARRequestData):
    """SGLang AR request plus the thinker stage start time."""

    engine_start_s: float = 0.0


def payload_with_state(
    payload: StagePayload,
    state: IndexOmniPipelineState,
) -> StagePayload:
    return StagePayload(
        request_id=payload.request_id,
        request=payload.request,
        data=state.to_dict(),
    )


def active_encoder_stages(state: IndexOmniPipelineState) -> list[str]:
    return [
        stage_name
        for stage_name in (IMAGE_STAGE, AUDIO_STAGE)
        if stage_name in state.encoder_inputs
    ]


def resolve_preprocessing_next_stages(
    request_id: str,
    output: StagePayload,
) -> list[str]:
    del request_id
    state = IndexOmniPipelineState.from_dict(output.data)
    return [*active_encoder_stages(state), MM_AGGREGATE_STAGE]


def resolve_mm_aggregate_wait_sources(
    request_id: str,
    from_stage: str,
    payload: StagePayload,
) -> list[str] | None:
    del request_id
    if from_stage != "preprocessing":
        return None
    else:
        pass
    state = IndexOmniPipelineState.from_dict(payload.data)
    return ["preprocessing", *active_encoder_stages(state)]


def project_preprocessing_to_encoder(
    payload: StagePayload,
    *,
    stage_name: str,
) -> StagePayload:
    state = IndexOmniPipelineState.from_dict(payload.data)
    stage_inputs = state.encoder_inputs.get(stage_name)
    if stage_inputs is None:
        raise ValueError(
            f"preprocessing payload has no inputs for stage {stage_name!r}"
        )
    else:
        pass
    projected = IndexOmniPipelineState(
        encoder_inputs={stage_name: dict(stage_inputs)},
    )
    return payload_with_state(payload, projected)


def project_preprocessing_to_image_encoder(payload: StagePayload) -> StagePayload:
    return project_preprocessing_to_encoder(payload, stage_name=IMAGE_STAGE)


def project_preprocessing_to_audio_encoder(payload: StagePayload) -> StagePayload:
    return project_preprocessing_to_encoder(payload, stage_name=AUDIO_STAGE)


def project_preprocessing_to_mm_aggregate(payload: StagePayload) -> StagePayload:
    state = IndexOmniPipelineState.from_dict(payload.data)
    projected = IndexOmniPipelineState(
        prompt=state.prompt,
        media=state.media,
        encoder_inputs={stage_name: {} for stage_name in state.encoder_inputs},
        generation=state.generation,
        response=state.response,
    )
    return payload_with_state(payload, projected)


def project_encoder_to_mm_aggregate(payload: StagePayload) -> StagePayload:
    state = IndexOmniPipelineState.from_dict(payload.data)
    stage_names = [
        stage_name
        for stage_name in (IMAGE_STAGE, AUDIO_STAGE)
        if stage_name in state.encoder_outs
    ]
    if len(stage_names) != 1:
        raise ValueError(
            f"encoder payload must carry exactly one encoder output, got {stage_names}"
        )
    else:
        pass
    stage_name = stage_names[0]
    projected = IndexOmniPipelineState(
        encoder_outs={stage_name: dict(state.encoder_outs[stage_name])},
    )
    return payload_with_state(payload, projected)


def normalize_offsets(value: object) -> list[tuple[int, int]]:
    if not isinstance(value, list):
        raise ValueError("multimodal item offsets must be a list")
    else:
        pass
    offsets: list[tuple[int, int]] = []
    for entry in value:
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            raise ValueError(f"invalid multimodal item offset: {entry!r}")
        else:
            pass
        start, end = entry
        if not isinstance(start, int) or not isinstance(end, int):
            raise ValueError(f"invalid multimodal item offset: {entry!r}")
        else:
            pass
        offsets.append((start, end))
    return offsets


def build_multimodal_item(
    *,
    modality: Modality,
    embeddings: torch.Tensor,
    media_state: Mapping[str, object],
) -> MultimodalDataItem:
    identity = media_state.get("identity")
    if not isinstance(identity, str):
        raise ValueError("multimodal media state has no identity")
    else:
        pass
    item = MultimodalDataItem(
        modality=modality,
        precomputed_embeddings=embeddings,
    )
    item.set_identity(bytes.fromhex(identity))
    item.offsets = normalize_offsets(media_state.get("offsets"))
    return item


def build_multimodal_inputs(state: IndexOmniPipelineState) -> MultimodalInputs | None:
    thinker_inputs = state.thinker_inputs
    model_inputs = thinker_inputs.get("model_inputs")
    media = thinker_inputs.get("media")
    if not isinstance(model_inputs, dict) or not isinstance(media, dict):
        return None
    else:
        pass
    image_embeds = model_inputs.get("image_embeds")
    audio_embeds = model_inputs.get("audio_embeds")
    has_image = isinstance(image_embeds, torch.Tensor)
    has_audio = isinstance(audio_embeds, torch.Tensor)
    if has_image and has_audio:
        raise ValueError(
            "Index-Omni does not support mixed image and audio inputs in one request"
        )
    elif not has_image and not has_audio:
        return None
    else:
        pass
    prompt = state.prompt
    if prompt is None:
        raise ValueError("multimodal thinker inputs need a prompt")
    else:
        pass
    mrope_positions = prompt.get("mrope_positions")
    if not isinstance(mrope_positions, torch.Tensor):
        raise ValueError("multimodal prompt has no M-RoPE positions")
    else:
        pass
    mm_inputs = MultimodalInputs(mm_items=[])
    mm_inputs.mrope_positions = mrope_positions
    mrope_position_delta = prompt.get("mrope_position_delta")
    if isinstance(mrope_position_delta, torch.Tensor):
        mm_inputs.mrope_position_delta = mrope_position_delta
    else:
        pass
    if has_image:
        media_state = media.get("image")
        if not isinstance(media_state, dict):
            raise ValueError("image embeddings have no media metadata")
        else:
            pass
        item = build_multimodal_item(
            modality=Modality.IMAGE,
            embeddings=image_embeds,
            media_state=media_state,
        )
        token_id = media_state.get("token_id")
        num_tokens = media_state.get("num_tokens")
        if not isinstance(token_id, int) or not isinstance(num_tokens, int):
            raise ValueError("image media metadata needs token_id and num_tokens")
        else:
            pass
        mm_inputs.im_token_id = token_id
        mm_inputs.num_image_tokens = num_tokens
    else:
        media_state = media.get("audio")
        if not isinstance(media_state, dict):
            raise ValueError("audio embeddings have no media metadata")
        else:
            pass
        item = build_multimodal_item(
            modality=Modality.AUDIO,
            embeddings=audio_embeds,
            media_state=media_state,
        )
        token_id = media_state.get("token_id")
        num_tokens = media_state.get("num_tokens")
        if not isinstance(token_id, int) or not isinstance(num_tokens, int):
            raise ValueError("audio media metadata needs token_id and num_tokens")
        else:
            pass
        mm_inputs.audio_token_id = token_id
        mm_inputs.num_image_tokens = num_tokens
    mm_inputs.mm_items = [item]
    return mm_inputs


def resolve_max_new_tokens(
    state: IndexOmniPipelineState,
    params: Mapping[str, object],
    default: int,
) -> int:
    generation_value = state.generation.get("max_new_tokens")
    if isinstance(generation_value, int):
        return generation_value
    else:
        pass
    raw_value = params.get("max_new_tokens")
    if isinstance(raw_value, int):
        return raw_value
    elif isinstance(raw_value, str) and raw_value.isdigit():
        return int(raw_value)
    else:
        return default


def build_stop_token_ids(tokenizer: PreTrainedTokenizerBase) -> list[int]:
    stop_token_ids: list[int] = []
    for token_id in (
        tokenizer.eos_token_id,
        tokenizer.convert_tokens_to_ids(IM_END),
    ):
        if (
            isinstance(token_id, int)
            and token_id >= 0
            and token_id not in stop_token_ids
        ):
            stop_token_ids.append(token_id)
        else:
            pass
    return stop_token_ids


@dataclass(kw_only=True)
class IndexOmniThinkerRequestBuilder:
    tokenizer: PreTrainedTokenizerBase
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS

    def __post_init__(self) -> None:
        self.vocab_size = len(self.tokenizer)
        self.stop_token_ids = build_stop_token_ids(self.tokenizer)

    def __call__(self, payload: StagePayload) -> IndexOmniThinkerRequestData:
        state = IndexOmniPipelineState.from_dict(payload.data)
        prompt = state.prompt
        if prompt is None:
            raise ValueError("thinker request has no prompt")
        else:
            pass
        input_ids = prompt.get("input_ids")
        if not isinstance(input_ids, torch.Tensor):
            raise ValueError("thinker request has no prompt token ids")
        else:
            pass
        input_ids_list = input_ids.to(dtype=torch.long).tolist()
        params = payload.request.params or {}
        max_new_tokens = resolve_max_new_tokens(
            state,
            params,
            self.max_new_tokens,
        )
        mm_inputs = build_multimodal_inputs(state)
        sampling = resolve_sampling_params(
            params,
            max_new_tokens=max_new_tokens,
            stop_token_ids=self.stop_token_ids,
            vocab_size=self.vocab_size,
            model_name="Index-Omni",
        )
        extra_key: str | None = None
        media = state.thinker_inputs.get("media")
        if isinstance(media, dict):
            for modality in ("image", "audio"):
                media_state = media.get(modality)
                if isinstance(media_state, dict):
                    cache_key = media_state.get("cache_key")
                    if isinstance(cache_key, str):
                        extra_key = cache_key
                    else:
                        pass
                else:
                    pass
        else:
            pass
        request = Req(
            rid=payload.request_id,
            origin_input_text="",
            origin_input_ids=input_ids_list,
            sampling_params=sampling,
            vocab_size=self.vocab_size,
            extra_key=extra_key,
        )
        if mm_inputs is not None:
            request.multimodal_inputs = mm_inputs
        else:
            pass
        return IndexOmniThinkerRequestData(
            input_ids=torch.tensor(input_ids_list, dtype=torch.long),
            req=request,
            stage_payload=payload,
            max_new_tokens=max_new_tokens,
            temperature=sampling_number(params, "temperature", 0.0),
            top_p=sampling.top_p,
            top_k=sampling.top_k,
            repetition_penalty=sampling.repetition_penalty,
            engine_start_s=time.perf_counter(),
        )


@dataclass(kw_only=True)
class IndexOmniThinkerResultAdapter:
    """Finish the terminal thinker stage and return the client result data."""

    tokenizer: PreTrainedTokenizerBase

    def __call__(self, request: IndexOmniThinkerRequestData) -> StagePayload:
        payload = request.stage_payload
        if payload is None:
            raise ValueError("thinker request is missing its stage payload")
        else:
            pass
        state = IndexOmniPipelineState.from_dict(payload.data)
        output_ids = list(request.output_ids)
        thinker_out: ThinkerOutput = {
            "output_ids": output_ids,
            "step": len(output_ids),
            "is_final": True,
            "extra_model_outputs": {},
        }
        finish_reason = request.finish_reason
        if finish_reason is not None:
            thinker_out["finish_reason"] = finish_reason
        else:
            pass
        state.thinker_out = thinker_out
        response = dict(state.response)
        response["engine_time_s"] = time.perf_counter() - request.engine_start_s
        state.response = response
        terminal_payload = StagePayload(
            request_id=payload.request_id,
            request=payload.request,
            data=state.to_dict(),
        )
        return IndexOmniDetokenizer(tokenizer=self.tokenizer)(terminal_payload)


__all__ = [
    "DEFAULT_MAX_NEW_TOKENS",
    "IndexOmniThinkerRequestBuilder",
    "IndexOmniThinkerRequestData",
    "IndexOmniThinkerResultAdapter",
    "active_encoder_stages",
    "build_stop_token_ids",
    "project_encoder_to_mm_aggregate",
    "project_preprocessing_to_audio_encoder",
    "project_preprocessing_to_image_encoder",
    "project_preprocessing_to_mm_aggregate",
    "resolve_max_new_tokens",
    "resolve_mm_aggregate_wait_sources",
    "resolve_preprocessing_next_stages",
    "resolve_sampling_params",
    "sampling_number",
]
