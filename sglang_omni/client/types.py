# SPDX-License-Identifier: Apache-2.0
"""Client request, streaming, and result types."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Literal, NotRequired, TypedDict

from sglang_omni.scheduling.types import SpecTokensDetailsDict, TranscriptWord


class TokenUsageDict(TypedDict):
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None


class OutputTokenDetailsDict(TypedDict):
    text_tokens: int
    audio_tokens: int


class ResponseUsageDict(TypedDict):
    input_tokens: int | None
    output_tokens: int | None
    total_tokens: int | None
    output_token_details: NotRequired[OutputTokenDetailsDict]


def speech_response_usage(
    input_tokens: int, text_tokens: int, audio_tokens: int
) -> ResponseUsageDict:
    """Usage of one spoken response in the Realtime shape: the context the model read as input, and its text and audio tokens as output."""
    output_tokens = text_tokens + audio_tokens
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "output_token_details": {
            "text_tokens": text_tokens,
            "audio_tokens": audio_tokens,
        },
    }


class UsageInfoDict(TokenUsageDict, total=False):
    engine_time_s: float
    speech_input_tokens: int
    speech_output_tokens: int


# note (Yucheng Hu): finish reason reported on speech surfaces when the model
# did not say how generation ended.
UNKNOWN_FINISH_REASON = "unknown"


@dataclass(frozen=True, kw_only=True)
class DiarizationSegment:
    """One speaker's active interval, in seconds from the recording start."""

    start: float
    end: float
    speaker: str


@dataclass(frozen=True, kw_only=True)
class DiarizationResult:
    """Standalone speaker activity, with overlapping intervals permitted."""

    duration: float
    segments: list[DiarizationSegment]


@dataclass(frozen=True, kw_only=True)
class TranscriptHypothesis:
    """One beam search hypothesis, with its token IDs, per-token and cumulative log-probs, and length-normalized score."""

    text: str
    cum_logprob: float
    score: float
    finish_reason: str
    token_ids: list[int] = field(default_factory=list)
    token_logprobs: list[float] = field(default_factory=list)
    words: list[TranscriptWord] | None = None


DiarizationOperation = Literal["open", "append", "finish", "close", "reset"]


@dataclass
class Message:
    """Chat-style message."""

    role: str
    content: object

    def to_dict(self) -> dict[str, object]:
        return {"role": self.role, "content": self.content}


@dataclass
class UsageInfo:
    """Token usage details."""

    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    engine_time_s: float | None = None
    speech_input_tokens: int | None = None
    speech_output_tokens: int | None = None

    @classmethod
    def from_dict(cls, data: Mapping[str, object] | None) -> "UsageInfo | None":
        if not data:
            return None
        else:
            pass
        return cls(
            prompt_tokens=data.get("prompt_tokens"),
            completion_tokens=data.get("completion_tokens"),
            total_tokens=data.get("total_tokens"),
            engine_time_s=data.get("engine_time_s"),
            speech_input_tokens=data.get("speech_input_tokens"),
            speech_output_tokens=data.get("speech_output_tokens"),
        )

    def to_dict(self) -> UsageInfoDict:
        d: UsageInfoDict = {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
        }
        if self.engine_time_s is not None:
            d["engine_time_s"] = self.engine_time_s
        else:
            pass
        if self.speech_input_tokens is not None:
            d["speech_input_tokens"] = self.speech_input_tokens
        else:
            pass
        if self.speech_output_tokens is not None:
            d["speech_output_tokens"] = self.speech_output_tokens
        else:
            pass
        return d

    def to_response_usage(self) -> ResponseUsageDict:
        """Usage in the input/output shape of the Realtime and speech streaming APIs; speech counts win over the chat counters when set."""
        input_tokens = (
            self.speech_input_tokens
            if self.speech_input_tokens is not None
            else self.prompt_tokens
        )
        output_tokens = (
            self.speech_output_tokens
            if self.speech_output_tokens is not None
            else self.completion_tokens
        )
        total_tokens = (
            input_tokens + output_tokens
            if input_tokens is not None and output_tokens is not None
            else self.total_tokens
        )
        return {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": total_tokens,
        }


@dataclass
class SamplingParams:
    """Sampling configuration."""

    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    min_p: float | None = None
    epsilon_cutoff: float | None = None
    repetition_penalty: float | None = None
    stop: list[str] = field(default_factory=list)
    stop_token_ids: list[int] = field(default_factory=list)
    seed: int | None = None
    max_new_tokens: int | None = None
    # note (zheyuan-lin): last, so a positional caller keeps the slots it already had.
    presence_penalty: float | None = None

    def to_dict(self) -> dict[str, object]:
        # note (ratish): a field the caller left unset stays out, so the stage
        # request builder applies its own model default.
        values: dict[str, object] = {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "min_p": self.min_p,
            "epsilon_cutoff": self.epsilon_cutoff,
            "repetition_penalty": self.repetition_penalty,
            "seed": self.seed,
            "max_new_tokens": self.max_new_tokens,
            "presence_penalty": self.presence_penalty,
        }
        return {
            **{name: value for name, value in values.items() if value is not None},
            "stop": list(self.stop),
            "stop_token_ids": list(self.stop_token_ids),
        }


@dataclass
class GenerateRequest:
    """Client-level request (API-agnostic)."""

    model: str | None = None

    prompt: str | dict[str, object] | None = None
    prompt_token_ids: list[int] | None = None
    messages: list[Message] | None = None

    sampling: SamplingParams = field(default_factory=SamplingParams)
    stage_sampling: dict[str, SamplingParams] | None = None
    stage_params: dict[str, dict[str, object]] | None = None
    extra_params: dict[str, object] = field(default_factory=dict)
    stream: bool = True
    max_tokens: int | None = None

    # Multi-modal support
    output_modalities: list[str] | None = None
    multimodal_train_inputs: dict[str, object] | None = None

    metadata: dict[str, object] = field(default_factory=dict)

    # Replicas from Client.assign_replica_bindings, for requests that must share them.
    replica_bindings: dict[str, int] | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "model": self.model,
            "prompt": self.prompt,
            "prompt_token_ids": self.prompt_token_ids,
            "messages": [m.to_dict() for m in self.messages] if self.messages else None,
            "sampling": self.sampling.to_dict(),
            "stage_sampling": (
                {key: params.to_dict() for key, params in self.stage_sampling.items()}
                if self.stage_sampling
                else None
            ),
            "stage_params": self.stage_params,
            "extra_params": dict(self.extra_params),
            "stream": self.stream,
            "max_tokens": self.max_tokens,
            "output_modalities": self.output_modalities,
            "multimodal_train_inputs": self.multimodal_train_inputs,
            "metadata": dict(self.metadata),
            "replica_bindings": self.replica_bindings,
        }


@dataclass
class GenerateChunk:
    """Streaming chunk from the client."""

    request_id: str
    index: int = 0
    token_ids: list[int] = field(default_factory=list)
    text: str = ""
    logprobs: list[float] | None = None
    output_token_logprobs: list[list[float | int]] | None = None
    omni_rollout: dict[str, object] | None = None
    # OpenAI-style per-token entries (token, token_id, logprob, top_logprobs) of a model that reports them in its result.
    text_logprobs: list[dict[str, object]] | None = None
    finish_reason: str | None = None
    # note (Yucheng Hu): None preserves typed producers; empty marks a synthetic terminal reason.
    model_finish_reason: str | None = None
    usage: UsageInfo | None = None
    weight_version: str | None = None
    spec_tokens_details: SpecTokensDetailsDict | None = None
    stage_id: int | None = None
    stage_name: str | None = None
    modality: str = "text"
    language: str | None = None
    audio_data: object = None
    media: list[dict[str, object]] | None = None
    sample_rate: int | None = None
    diarization: DiarizationResult | None = None
    image: str | None = None  # base64-encoded PNG from the terminal result
    n_best: list[TranscriptHypothesis] | None = None
    no_speech_prob: float | None = None
    language_probability: float | None = None

    @property
    def reported_finish_reason(self) -> str:
        if self.model_finish_reason is None:
            return self.finish_reason or ""
        else:
            return self.model_finish_reason

    def to_dict(self) -> dict[str, object]:
        return {
            "request_id": self.request_id,
            "index": self.index,
            "token_ids": list(self.token_ids),
            "text": self.text,
            "logprobs": self.logprobs,
            "output_token_logprobs": self.output_token_logprobs,
            "omni_rollout": self.omni_rollout,
            "finish_reason": self.finish_reason,
            "model_finish_reason": self.reported_finish_reason,
            "usage": self.usage.to_dict() if self.usage else None,
            "weight_version": self.weight_version,
            "stage_id": self.stage_id,
            "stage_name": self.stage_name,
            "modality": self.modality,
            "language": self.language,
            "audio_data": self.audio_data,
            "media": self.media,
            "sample_rate": self.sample_rate,
            "image": self.image,
        }


@dataclass(frozen=True)
class UMMSegment:
    """One accepted output of an interleaved (UMM) request, in order.

    data is None only in the final result of a streamed request, which already
    delivered each segment with its data.
    """

    execution_id: str
    segment_index: int
    kind: str
    data: object = None

    @classmethod
    def from_dict(cls, value: object) -> UMMSegment:
        fields = {"type", "execution_id", "segment_index", "kind", "data"}
        if (
            not isinstance(value, dict)
            or value.get("type") != "segment"
            or not set(value) <= fields
            or not isinstance(value.get("execution_id"), str)
            or type(value.get("segment_index")) is not int
            or value["segment_index"] < 0
            or not isinstance(value.get("kind"), str)
        ):
            raise ValueError(f"Invalid UMM segment {value!r:.200}")
        else:
            return cls(
                value["execution_id"],
                value["segment_index"],
                value["kind"],
                value.get("data"),
            )

    def to_dict(self) -> dict[str, object]:
        result: dict[str, object] = {
            "type": "segment",
            "execution_id": self.execution_id,
            "segment_index": self.segment_index,
            "kind": self.kind,
        }
        if self.data is not None:
            result["data"] = self.data
        else:
            pass
        return result


@dataclass
class UMMGenerateChunk(GenerateChunk):
    """A chunk of an interleaved (UMM) request.

    A streamed chunk carries one segment. The final chunk lists every segment,
    and its text joins the text segments that carry data.
    """

    segment: UMMSegment | None = None
    segments: list[UMMSegment] | None = None

    def to_dict(self) -> dict[str, object]:
        result = super().to_dict()
        if self.segment is not None:
            result["segment"] = self.segment.to_dict()
        else:
            pass
        if self.segments is not None:
            result["segments"] = [segment.to_dict() for segment in self.segments]
        else:
            pass
        return result


class AbortLevel(Enum):
    """Abort severity."""

    SOFT = "soft"
    HARD = "hard"


@dataclass
class AbortResult:
    """Abort response from the client."""

    success: bool
    level_applied: AbortLevel
    partial_output: GenerateChunk | None = None


# ---------------------------------------------------------------------------
# High-level result types
# ---------------------------------------------------------------------------


@dataclass
class CompletionAudio:
    """Audio data from a non-streaming completion."""

    id: str
    data: str  # base64
    transcript: str | None = None


@dataclass
class CompletionResult:
    """Result of a non-streaming completion call."""

    request_id: str
    text: str
    audio: CompletionAudio | None = None
    # Saved media of a generation stage. Delivered files belong to the
    # caller. The server removes them only when it drops the completion
    # before any caller receives it.
    media: list[dict[str, object]] | None = None
    finish_reason: str = "stop"
    usage: UsageInfo | None = None
    output_token_logprobs: list[list[float | int]] | None = None
    omni_rollout: dict[str, object] | None = None
    text_logprobs: list[dict[str, object]] | None = None
    weight_version: str | None = None
    spec_tokens_details: SpecTokensDetailsDict | None = None
    language: str | None = None
    diarization: DiarizationResult | None = None
    image: str | None = None  # base64-encoded PNG
    n_best: list[TranscriptHypothesis] | None = None
    no_speech_prob: float | None = None
    language_probability: float | None = None


@dataclass
class CompletionStreamChunk:
    """A single chunk from a streaming completion call."""

    request_id: str
    text: str = ""
    modality: str = "text"
    audio_b64: str | None = None  # already base64-encoded
    finish_reason: str | None = None
    usage: UsageInfo | None = None
    spec_tokens_details: SpecTokensDetailsDict | None = None
    stage_name: str | None = None


@dataclass
class UMMCompletionResult(CompletionResult):
    """Result of an interleaved (UMM) request.

    text joins the text segments, and segments keeps every accepted output in
    order with its data.
    """

    segments: list[UMMSegment] = field(default_factory=list)


@dataclass
class UMMCompletionStreamChunk(CompletionStreamChunk):
    """A streamed chunk of an interleaved (UMM) request with its segment."""

    segment: UMMSegment | None = None


@dataclass
class SpeechResult:
    """Result of a text-to-speech call."""

    audio_bytes: bytes
    mime_type: str
    format: str
    sample_rate: int | None = None
    duration_seconds: float | None = None
    usage: UsageInfo | None = None
    spec_tokens_details: SpecTokensDetailsDict | None = None
    finish_reason: str = UNKNOWN_FINISH_REASON
    text: str | None = None


class ClientError(Exception):
    """Error raised by the Client layer."""
