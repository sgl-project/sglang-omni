# SPDX-License-Identifier: Apache-2.0
"""Request routing of the Sophon-Realtime speech pipeline: which stages a request reaches and what each one receives."""

from __future__ import annotations

from collections.abc import Mapping

from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.scheduling.simple_scheduler import SimpleScheduler

THINKER = "thinker"
DECODE = "decode"
TALKER = "tts_engine"
VOCODER = "vocoder"

ChatMessage = Mapping[str, object]


def output_modalities(payload: StagePayload) -> set[str]:
    metadata = payload.request.metadata
    modalities = (
        metadata.get("output_modalities") if isinstance(metadata, dict) else None
    )
    if isinstance(modalities, str):
        return {modalities.lower()}
    elif isinstance(modalities, (list, tuple, set)):
        return {str(modality).lower() for modality in modalities}
    else:
        return set()


def chat_messages(payload: StagePayload) -> list[ChatMessage]:
    """The messages of a chat completions request; empty for other endpoints."""
    inputs = payload.request.inputs
    if isinstance(inputs, dict):
        inputs = inputs.get("messages")
    else:
        pass
    if isinstance(inputs, list):
        return [message for message in inputs if isinstance(message, dict)]
    else:
        return []


def content_parts(message: ChatMessage) -> list[ChatMessage]:
    content = message.get("content")
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    elif isinstance(content, list):
        return [part for part in content if isinstance(part, dict)]
    else:
        return []


def thinker_params(payload: StagePayload) -> dict[str, object]:
    """Request parameters with the chat's system text as instructions, its user text as prompt, and the thinker's stage parameters on top."""
    params = dict(payload.request.params)
    for message in chat_messages(payload):
        text = "".join(
            str(part.get("text") or "")
            for part in content_parts(message)
            if part.get("type") == "text"
        )
        role = message.get("role")
        if text and role == "system":
            params.setdefault("instructions", text)
        elif text and role == "user":
            params.setdefault("prompt", text)
        else:
            pass
    stage_params = params.get("stage_params")
    if isinstance(stage_params, dict) and isinstance(stage_params.get("thinker"), dict):
        params.update(stage_params["thinker"])
    else:
        pass
    return params


def wants_speech(payload: StagePayload) -> bool:
    """Speech is produced only when the client asks for audio output, and never for a turn question."""
    if thinker_params(payload).get("turn_question"):
        return False
    else:
        return "audio" in output_modalities(payload)


def says_text(payload: StagePayload) -> bool:
    """A text the talker says as given (talker option text): the thinker is not asked."""
    stage_params = payload.request.params.get("stage_params")
    talker = stage_params.get("talker") if isinstance(stage_params, dict) else None
    return isinstance(talker, dict) and isinstance(talker.get("text"), str)


def stream_targets(payload: StagePayload | None) -> list[str]:
    """Stages that get the thinker's reply token by token in the speech pipeline."""
    if payload is None:
        return []
    else:
        targets = [TALKER] if wants_speech(payload) else []
        if payload.request.params.get("stream", False):
            targets.append(DECODE)
        else:
            pass
        return targets


def preprocessing_next_stages(request_id: str, output: StagePayload) -> list[str]:
    if says_text(output):
        return [TALKER]
    elif wants_speech(output):
        return [THINKER, TALKER]
    else:
        return [THINKER]


def thinker_stream_done_targets(request_id: str, output: StagePayload) -> list[str]:
    return stream_targets(output)


def terminal_stages(request: OmniRequest) -> list[str]:
    payload = StagePayload(request_id="", request=request, data={})
    if says_text(payload):
        return [VOCODER]
    elif wants_speech(payload):
        return [DECODE, VOCODER]
    else:
        return [DECODE]


def project_preprocessing_to_talker(payload: StagePayload) -> StagePayload:
    """The talker needs only the request, for its voice and language; its text arrives by stream."""
    return StagePayload(request_id=payload.request_id, request=payload.request, data={})


async def pass_through(payload: StagePayload) -> StagePayload:
    return payload


def create_preprocessing_executor() -> SimpleScheduler[StagePayload, StagePayload]:
    """Identity stage that routes the request to the thinker and, when speech is wanted, to the talker."""
    return SimpleScheduler[StagePayload, StagePayload](pass_through)
