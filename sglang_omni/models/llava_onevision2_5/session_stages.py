# SPDX-License-Identifier: Apache-2.0
"""The stages of a LLaVA-OneVision-2.5 session: the first two turn the frames of one append into embeddings and pass its question on, and the language model takes the step and writes the answers."""

from __future__ import annotations

import sys
from collections.abc import Mapping
from pathlib import Path

import torch
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from transformers import Qwen2VLImageProcessor

from sglang_omni.models.llava_onevision2_5.config import AnswerHistory
from sglang_omni.models.llava_onevision2_5.engine_builder import (
    LlavaOnevision25SessionEngineBuilder,
)
from sglang_omni.models.llava_onevision2_5.payloads import LiveStep, is_end_of_input
from sglang_omni.models.llava_onevision2_5.request_builders import (
    LlavaOnevision25RequestData,
)
from sglang_omni.models.llava_onevision2_5.request_options import option_error
from sglang_omni.models.llava_onevision2_5.stages import load_tokenizer
from sglang_omni.models.llava_onevision2_5.vision_encoder import (
    OnevisionEncoder,
    encode_visuals,
    load_vision_encoder,
)
from sglang_omni.models.llava_onevision2_5.visual_inputs import (
    INVALID_REQUEST_PREFIX,
    prepare_live_frame,
)
from sglang_omni.models.weight_loader import resolve_dtype
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import SessionIdentity, TimedChunk
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from sglang_omni.scheduling.session import (
    SessionContext,
    SessionHooks,
    SessionScheduler,
)
from sglang_omni.utils.checkpoint import resolve_checkpoint
from sglang_omni.utils.device import resolve_concrete_device
from sglang_omni.utils.json import JsonValue

# note (Yanchuan): the stages ahead of the language model keep nothing for a session, so the limit is left to that stage, whose refusal tells the client what the limit is.
UNLIMITED_OPEN_SESSIONS = sys.maxsize
# note (Yanchuan): the size limit of an append alone lets tens of thousands of tiny pictures through, and every session would wait for them.
MAX_FRAMES_PER_APPEND = 16


class LiveInput(BaseModel):
    """What a client appends for one step; its frames are encoded pictures that share the time of the append."""

    model_config = ConfigDict(extra="forbid")

    frames: list[bytes] = Field(default_factory=list, max_length=MAX_FRAMES_PER_APPEND)
    text: str | None = None


# note (Yanchuan): both stages ignore a cancelled append, because a control that preempts marks it here also when it only ends an answer, and the step needs its frames.
class LivePreprocessingHooks(SessionHooks):
    """Decode and resize the frames of one append; no append depends on another."""

    def __init__(self, image_processor: Qwen2VLImageProcessor) -> None:
        self.image_processor = image_processor

    def open(self, session_identity: SessionIdentity, request: OmniRequest) -> None:
        pass

    def close(self, session_identity: SessionIdentity) -> None:
        pass

    def append(
        self, chunk: TimedChunk, payload: StagePayload, context: SessionContext
    ) -> StagePayload:
        if is_end_of_input(chunk):
            return payload
        elif not isinstance(chunk.payload, dict):
            raise ValueError(
                f"{INVALID_REQUEST_PREFIX} an append is a map with frames, text or both"
            )
        else:
            pass
        try:
            live_input = LiveInput.model_validate(chunk.payload)
        except ValidationError as error:
            raise option_error(error) from error
        question = (live_input.text or "").strip() or None
        if question is None and not live_input.frames:
            raise ValueError(
                f"{INVALID_REQUEST_PREFIX} an append needs a frame or a question"
            )
        else:
            pass
        milliseconds = round(chunk.t_start_ms)
        payload.data = LiveStep(
            visuals=[
                prepare_live_frame(frame, milliseconds, self.image_processor)
                for frame in live_input.frames
            ],
            embeddings=[],
            milliseconds=milliseconds,
            question=question,
        ).to_dict()
        return payload


class LiveVisionHooks(SessionHooks):
    """Encode the frames of one append and pass them on as CPU embeddings, which the session keeps."""

    def __init__(
        self, encoder: OnevisionEncoder, *, device: torch.device, dtype: torch.dtype
    ) -> None:
        self.encoder = encoder
        self.device = device
        self.dtype = dtype

    def open(self, session_identity: SessionIdentity, request: OmniRequest) -> None:
        pass

    def close(self, session_identity: SessionIdentity) -> None:
        pass

    def append(
        self, chunk: TimedChunk, payload: StagePayload, context: SessionContext
    ) -> StagePayload:
        if is_end_of_input(chunk):
            return payload
        else:
            live_step = LiveStep.from_dict(payload.data)
        if live_step.visuals:
            [embeddings] = encode_visuals(
                self.encoder,
                [live_step.visuals],
                device=self.device,
                dtype=self.dtype,
            )
            live_step.replace_patches(embeddings)
            payload.data = live_step.to_dict()
        else:
            pass
        return payload


def create_session_preprocessing_scheduler(model_path: str) -> SessionScheduler:
    return SessionScheduler(
        LivePreprocessingHooks(
            Qwen2VLImageProcessor.from_pretrained(resolve_checkpoint(model_path))
        ),
        max_open_sessions=UNLIMITED_OPEN_SESSIONS,
    )


def create_session_vision_scheduler(
    model_path: str,
    *,
    device: str | None = None,
    gpu_id: int | None = None,
    dtype: str,
) -> SessionScheduler:
    concrete_device = resolve_concrete_device(device, gpu_id)
    encoder_dtype = resolve_dtype(dtype)
    encoder = load_vision_encoder(
        Path(resolve_checkpoint(model_path)),
        device=concrete_device,
        dtype=encoder_dtype,
    )
    # note (Yanchuan): the KV pool takes most of the memory the weights leave, so the frames of two sessions are not encoded at once.
    return SessionScheduler(
        LiveVisionHooks(encoder, device=concrete_device, dtype=encoder_dtype),
        max_open_sessions=UNLIMITED_OPEN_SESSIONS,
        max_concurrency=1,
    )


def create_session_thinker_scheduler(
    model_path: str,
    *,
    device: str | None = None,
    gpu_id: int | None = None,
    dtype: str,
    max_sessions: int,
    max_answers_per_session: int,
    answer_max_tokens: int,
    answer_history: AnswerHistory,
    server_args_overrides: Mapping[str, JsonValue] | None = None,
    total_gpu_memory_fraction: float | None = None,
) -> OmniScheduler[LlavaOnevision25RequestData]:
    """The language model with room for every session, which runs their steps and answers together."""
    concrete_device = resolve_concrete_device(device, gpu_id)
    checkpoint_directory = resolve_checkpoint(model_path)
    return LlavaOnevision25SessionEngineBuilder(
        tokenizer=load_tokenizer(checkpoint_directory),
        max_sessions=max_sessions,
        max_answers_per_session=max_answers_per_session,
        answer_max_tokens=answer_max_tokens,
        answer_history=answer_history,
    ).build(
        checkpoint_directory,
        device=concrete_device.type,
        gpu_id=concrete_device.index,
        dtype=dtype,
        server_args_overrides=server_args_overrides,
        total_gpu_memory_fraction=total_gpu_memory_fraction,
    )
