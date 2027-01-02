# SPDX-License-Identifier: Apache-2.0
"""OpenAI-compatible request/response protocol definitions."""

from __future__ import annotations

import base64
import binascii
import math
from typing import Annotated, Literal

from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    field_validator,
    model_serializer,
    model_validator,
)

from sglang_omni.client.audio import (
    MAX_AUDIO_OUTPUT_SAMPLE_RATE,
    MIN_AUDIO_OUTPUT_SAMPLE_RATE,
)
from sglang_omni.client.types import UsageInfo
from sglang_omni.scheduling.types import SpecTokensDetailsDict, TranscriptWord

SpeechOutputSampleRate = Annotated[
    int,
    Field(
        ge=MIN_AUDIO_OUTPUT_SAMPLE_RATE, le=MAX_AUDIO_OUTPUT_SAMPLE_RATE, strict=True
    ),
]


# note (dundysm): SGLang's sampler takes a signed 64-bit seed and msgpack cannot
# encode an integer past 2**64 - 1, so a seed outside int64 is rejected with the
# request instead of failing inside the pipeline.
SAMPLING_SEED_MIN = -(2**63)
SAMPLING_SEED_MAX = 2**63 - 1
SamplingSeed = Annotated[int, Field(ge=SAMPLING_SEED_MIN, le=SAMPLING_SEED_MAX)]


class UsageResponse(BaseModel):
    """Token usage statistics."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class SpecTokensDetails(BaseModel):
    """Per-request speculative decoding statistics."""

    spec_accept_rate: float | None = None
    spec_accept_length: float
    spec_num_correct_drafts: int
    spec_num_proposed_drafts: int | None = None
    spec_verify_ct: int
    spec_correct_drafts_histogram: list[int]

    @model_serializer(mode="wrap")
    def drop_unknown_rate(
        self, handler: SerializerFunctionWrapHandler
    ) -> dict[str, object]:
        data = handler(self)
        if self.spec_accept_rate is None:
            data.pop("spec_accept_rate", None)
            data.pop("spec_num_proposed_drafts", None)
        else:
            pass
        return data


class TranscriptionHypothesis(BaseModel):
    """One beam search hypothesis, with its token IDs, per-token and cumulative log-probs, and length-normalized score."""

    text: str
    cum_logprob: float
    score: float
    finish_reason: str
    token_ids: list[int] = Field(default_factory=list)
    token_logprobs: list[float] = Field(default_factory=list)
    words: list[TranscriptWord] | None = None


class TranscriptionChunkProbabilities(BaseModel):
    """Start-of-transcript probabilities for one decoded chunk of a long upload."""

    start: float
    end: float
    no_speech_prob: float | None = None
    language_probability: float | None = None

    @model_serializer(mode="wrap")
    def drop_unset_fields(
        self, handler: SerializerFunctionWrapHandler
    ) -> dict[str, object]:
        data = handler(self)
        for field_name in ("no_speech_prob", "language_probability"):
            if data.get(field_name) is None:
                data.pop(field_name, None)
            else:
                pass
        return data


class SglExt(BaseModel):
    """Response-level extension fields outside the OpenAI schema."""

    spec_tokens_details: SpecTokensDetails | None = None
    n_best: list[TranscriptionHypothesis] | None = None
    no_speech_prob: float | None = None
    language_probability: float | None = None
    # The language language_probability is for, which a client leaving language unset learns here.
    language: str | None = None
    chunk_probabilities: list[TranscriptionChunkProbabilities] | None = None

    @model_serializer(mode="wrap")
    def drop_unset_fields(
        self, handler: SerializerFunctionWrapHandler
    ) -> dict[str, object]:
        data = handler(self)
        for field_name in (
            "spec_tokens_details",
            "n_best",
            "no_speech_prob",
            "language_probability",
            "language",
            "chunk_probabilities",
        ):
            if data.get(field_name) is None:
                data.pop(field_name, None)
            else:
                pass
        return data


def build_sglext(
    return_spec_tokens_details: bool,
    spec_tokens_details: SpecTokensDetailsDict | None,
    n_best: list[TranscriptionHypothesis] | None = None,
    no_speech_prob: float | None = None,
    language_probability: float | None = None,
    language: str | None = None,
    chunk_probabilities: list[TranscriptionChunkProbabilities] | None = None,
) -> SglExt | None:
    details = (
        SpecTokensDetails(**spec_tokens_details)
        if return_spec_tokens_details and spec_tokens_details is not None
        else None
    )
    resolved_chunk_probabilities = chunk_probabilities or None
    if (
        details is None
        and n_best is None
        and no_speech_prob is None
        and language_probability is None
        and language is None
        and resolved_chunk_probabilities is None
    ):
        return None
    else:
        return SglExt(
            spec_tokens_details=details,
            n_best=n_best,
            no_speech_prob=no_speech_prob,
            language_probability=language_probability,
            language=language,
            chunk_probabilities=resolved_chunk_probabilities,
        )


class ChatMessage(BaseModel):
    """A single message in a chat conversation."""

    role: str
    content: object = None
    name: str | None = None
    tool_calls: list[dict[str, object]] | None = None
    tool_call_id: str | None = None


class ChatCompletionAudio(BaseModel):
    """Audio data returned in a chat completion response."""

    id: str
    data: str  # base64-encoded audio
    expires_at: int | None = None
    transcript: str | None = None


class ImageGenerationParams(BaseModel):
    """Per-request image generation and editing controls (sglang-omni extension).

    Text-to-image defaults to 1024x1024; edits follow the input image grid.
    """

    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    mode: Literal["normal", "thinking"] = "normal"
    decode_mode: Literal["normal", "decoder-turbo"] = "normal"
    decoder_steps: int | None = Field(default=None, ge=1)
    seed: int | None = None
    cfg_scale: float = Field(default=1.0, ge=1.0)
    cfg_text_scale: float | None = Field(default=None, ge=0.0)
    cfg_image_scale: float = Field(default=0.0, ge=0.0)
    cfg_rescale: float = Field(default=0.7, ge=0.0, le=1.0)
    image_h: int | None = Field(default=None, ge=32, multiple_of=32)
    image_w: int | None = Field(default=None, ge=32, multiple_of=32)
    dllm_steps: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def validate_decoder_steps(self) -> ImageGenerationParams:
        if self.decode_mode == "normal" and self.decoder_steps == 1:
            raise ValueError(
                "normal decoding requires decoder_steps >= 2; use decoder-turbo "
                "for a one-step request"
            )
        else:
            pass
        return self


class ChatTemplateKwargs(BaseModel):
    """Chat template switches; unknown ones are ignored."""

    enable_thinking: bool | None = None
    # Most tokens a thought may take before the answer must start.
    thinking_budget: int | None = Field(default=None, ge=1)


class ChatCompletionRequest(BaseModel):
    """OpenAI-compatible chat completion request."""

    model_config = ConfigDict(populate_by_name=True)

    model: str | None = None
    messages: list[ChatMessage]

    # Sampling parameters
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    min_p: float | None = None
    repetition_penalty: float | None = None
    presence_penalty: float | None = Field(default=None, ge=-2.0, le=2.0)
    max_tokens: int | None = Field(default=None, ge=1)
    max_completion_tokens: int | None = Field(default=None, ge=1)
    stop: str | list[str] | None = None
    seed: SamplingSeed | None = None
    num_beams: int | None = Field(default=None, ge=1)
    beam_width: int | None = Field(default=None, ge=1)
    beam_search_diversity_rate: float | None = None
    beam_search_diversity_mode: str | None = None
    beam_search_length_penalty: float | None = None
    beam_search_early_stopping: bool | str | None = None
    logprobs: bool | None = None
    enable_thinking: bool | None = None

    # Streaming
    stream: bool = False

    # Read by MiniCPM-o's chat; other models ignore it.
    chat_template_kwargs: ChatTemplateKwargs | None = None

    # Multi-modal output control
    modalities: list[str] | None = None  # e.g. ["text", "audio"]

    # Audio output configuration
    audio: dict[str, object] | None = None  # {"voice": "...", "format": "wav"}

    # Audio input (sglang-omni extension)
    # Can be a list of audio file paths (local paths or URLs)
    audios: list[str] | None = None

    # Image input (sglang-omni extension)
    # Can be a list of image file paths (local paths or URLs)
    images: list[str] | None = None

    # Video input (sglang-omni extension)
    # Can be a list of video file paths (local paths or URLs)
    videos: list[str] | None = None
    video_fps: float | None = None
    video_max_frames: int | None = None
    video_min_pixels: int | None = None
    video_max_pixels: int | None = None
    video_total_pixels: int | None = None
    use_audio_in_video: bool | None = None

    # Per-request multimodal processor overrides (vLLM OpenAI extension)
    mm_processor_kwargs: dict[str, object] | None = None

    # Per-stage sampling overrides (sglang-omni specific)
    stage_sampling: dict[str, dict[str, object]] | None = None
    stage_params: dict[str, dict[str, object]] | None = None

    # Talker-specific overrides for Qwen3-Omni speech output
    talker_temperature: float | None = None
    talker_top_p: float | None = None
    talker_top_k: int | None = None
    talker_repetition_penalty: float | None = None
    talker_max_new_tokens: int | None = None

    # Misc
    return_spec_tokens_details: bool = False
    request_id: str | None = None
    user: str | None = None

    @property
    def thinking(self) -> bool | None:
        """The thinking switch in either spelling; None when the request leaves it open."""
        if self.enable_thinking is not None or self.chat_template_kwargs is None:
            return self.enable_thinking
        else:
            return self.chat_template_kwargs.enable_thinking

    @model_validator(mode="after")
    def validate_input_present(self) -> ChatCompletionRequest:
        if not self.messages and not (self.audios or self.images or self.videos):
            raise ValueError(
                "messages must not be empty without audios, images or videos"
            )
        else:
            pass
        return self

    @model_validator(mode="after")
    def validate_beam_width(self) -> ChatCompletionRequest:
        if (
            self.num_beams is not None
            and self.beam_width is not None
            and self.num_beams != self.beam_width
        ):
            raise ValueError("num_beams and beam_width must agree when both are set")
        else:
            pass
        return self

    @property
    def effective_beam_width(self) -> int | None:
        return self.num_beams if self.num_beams is not None else self.beam_width

    @field_validator("stage_sampling")
    @classmethod
    def validate_stage_sampling_seed(
        cls, value: dict[str, dict[str, object]] | None
    ) -> dict[str, dict[str, object]] | None:
        # note (dundysm): chat stage_sampling stays an untyped dict, so its
        # per-stage seed gets the same int64 bound as the top-level seed here.
        for stage_name, params in (value or {}).items():
            seed = params.get("seed")
            if (
                isinstance(seed, int)
                and not isinstance(seed, bool)
                and not SAMPLING_SEED_MIN <= seed <= SAMPLING_SEED_MAX
            ):
                raise ValueError(
                    f"stage_sampling.{stage_name}.seed must be in "
                    f"[-2**63, 2**63 - 1], got {seed}"
                )
            else:
                pass
        return value

    @property
    def effective_max_tokens(self) -> int | None:
        return self.max_completion_tokens or self.max_tokens


class ChatCompletionChoice(BaseModel):
    """A single choice in a chat completion response."""

    index: int = 0
    message: dict[str, object]
    finish_reason: str | None = "stop"
    # {"content": [{token, token_id, logprob, top_logprobs}, ...]} when the model reports text log-probabilities.
    logprobs: dict[str, object] | None = None


class ChatCompletionResponse(BaseModel):
    """OpenAI-compatible chat completion response."""

    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: list[ChatCompletionChoice]
    usage: UsageResponse | None = None
    sglext: SglExt | None = None

    @model_serializer(mode="wrap")
    def drop_unset_sglext(
        self, handler: SerializerFunctionWrapHandler
    ) -> dict[str, object]:
        data = handler(self)
        if self.sglext is None:
            data.pop("sglext", None)
        else:
            pass
        return data


class ChatCompletionStreamDelta(BaseModel):
    """Delta content in a streaming chunk."""

    role: str | None = None
    content: str | None = None
    reasoning_content: str | None = None
    audio: ChatCompletionAudio | None = None


class ChatCompletionStreamChoice(BaseModel):
    """A single choice in a streaming chunk."""

    index: int = 0
    delta: ChatCompletionStreamDelta
    finish_reason: str | None = None


class ChatCompletionStreamResponse(BaseModel):
    """OpenAI-compatible streaming chunk."""

    id: str
    object: str = "chat.completion.chunk"
    created: int
    model: str
    choices: list[ChatCompletionStreamChoice]
    usage: UsageResponse | None = None
    sglext: SglExt | None = None


class RolloutSamplingParams(BaseModel):
    """Typed sampling params for POST /generate."""

    model_config = ConfigDict(extra="forbid")

    temperature: float | None = Field(default=None, ge=0.0)
    top_p: float | None = Field(default=None, gt=0.0, le=1.0)
    top_k: int | None = None
    min_p: float | None = Field(default=None, ge=0.0, le=1.0)
    repetition_penalty: float | None = Field(default=None, gt=0.0)
    stop: str | list[str] | None = None
    stop_token_ids: list[int] | None = None
    seed: SamplingSeed | None = None
    max_new_tokens: int | None = Field(default=None, ge=1)
    max_tokens: int | None = Field(default=None, ge=1)
    num_beams: int | None = Field(default=None, ge=1)
    beam_width: int | None = Field(default=None, ge=1)
    beam_search_diversity_rate: float | None = None
    beam_search_diversity_mode: str | None = None
    beam_search_length_penalty: float | None = None
    beam_search_early_stopping: bool | str | None = None

    @model_validator(mode="after")
    def validate_beam_width(self) -> RolloutSamplingParams:
        if (
            self.num_beams is not None
            and self.beam_width is not None
            and self.num_beams != self.beam_width
        ):
            raise ValueError("num_beams and beam_width must agree when both are set")
        else:
            pass
        return self

    @property
    def effective_beam_width(self) -> int | None:
        return self.num_beams if self.num_beams is not None else self.beam_width


class RolloutMessage(BaseModel):
    """Chat message for POST /generate (role and content required)."""

    role: str = Field(min_length=1)
    content: str | list[object]


_SERIALIZED_DTYPE_ITEMSIZE = {
    "float64": 8,
    "float32": 4,
    "float16": 2,
    "bfloat16": 2,
    "int64": 8,
    "int32": 4,
    "int16": 2,
    "int8": 1,
    "uint8": 1,
    "bool": 1,
}


class SerializedMultimodalTensor(BaseModel):
    """One processor tensor encoded for JSON transport."""

    dtype: str = Field(min_length=1)
    shape: list[int]
    data: str

    @model_validator(mode="after")
    def validate_payload(self) -> SerializedMultimodalTensor:
        itemsize = _SERIALIZED_DTYPE_ITEMSIZE.get(self.dtype)
        if itemsize is None:
            raise ValueError(f"unsupported tensor dtype {self.dtype!r}")
        else:
            pass
        if any(dim < 0 for dim in self.shape):
            raise ValueError(f"invalid tensor shape {self.shape}")
        else:
            pass
        try:
            raw_len = len(base64.b64decode(self.data, validate=True))
        except binascii.Error as exc:
            raise ValueError("tensor data is not valid base64") from exc
        expected = math.prod(self.shape) * itemsize
        if raw_len != expected:
            raise ValueError(
                f"tensor data has {raw_len} bytes, expected {expected} "
                f"for shape={self.shape} dtype={self.dtype}"
            )
        else:
            pass
        return self


class SerializedMultimodalInputs(BaseModel):
    """Processor outputs shared by Miles training and SGLang Omni rollout."""

    version: Literal[1] = 1
    tensors: dict[str, SerializedMultimodalTensor] = Field(min_length=1)


# Token ids are stored as signed 64-bit integers.
TOKEN_ID_STORAGE_BOUND = 1 << 63


class RolloutGenerateRequest(BaseModel):
    """Rollout request for POST /generate; set exactly one of
    input_ids, prompt, messages."""

    model_config = ConfigDict(populate_by_name=True)

    model: str | None = None

    input_ids: list[int] | None = Field(default=None, min_length=1)
    prompt: str | None = None
    messages: list[RolloutMessage] | None = Field(default=None, min_length=1)

    sampling_params: RolloutSamplingParams = Field(
        default_factory=RolloutSamplingParams
    )
    stream: bool = False
    stage_sampling: dict[str, RolloutSamplingParams] | None = None
    stage_params: dict[str, dict[str, object]] | None = None
    output_modalities: list[str] | None = None

    multimodal_train_inputs: SerializedMultimodalInputs | None = None

    metadata: dict[str, object] | None = None

    return_logprob: bool = True
    return_omni_rollout: bool = False
    return_routed_experts: bool = False
    return_indexer_topk: bool = False

    @field_validator("input_ids")
    @classmethod
    def validate_input_ids(cls, input_ids: list[int] | None) -> list[int] | None:
        # One located error keeps the 422 small for a long invalid prompt.
        for index, token_id in enumerate(input_ids or ()):
            if not 0 <= token_id < TOKEN_ID_STORAGE_BOUND:
                raise ValueError(
                    f"input_ids[{index}] is {token_id}. "
                    "Token ids must be in [0, 2**63)."
                )
            else:
                pass
        return input_ids


# VoxCPM passes seeds directly to torch.Generator, which accepts both signed
# and unsigned 64-bit values.
VoxCPMSamplingSeed = Annotated[int, Field(ge=SAMPLING_SEED_MIN, le=2**64 - 1)]
UINT64_SEED_ARCHITECTURES = frozenset(
    {
        "voxcpm",
        "voxcpm2",
        "VoxCPM",
        "VoxCPM1",
        "VoxCPM2",
        "VoxCPMForConditionalGeneration",
        "VoxCPM1ForConditionalGeneration",
        "VoxCPM2ForConditionalGeneration",
        "VoxCPM2TalkerForConditionalGeneration",
    }
)


class VoxCPMRolloutSamplingParams(RolloutSamplingParams):
    seed: VoxCPMSamplingSeed | None = None


class VoxCPMRolloutGenerateRequest(RolloutGenerateRequest):
    sampling_params: VoxCPMRolloutSamplingParams = Field(
        default_factory=VoxCPMRolloutSamplingParams
    )
    stage_sampling: dict[str, VoxCPMRolloutSamplingParams] | None = None


class VoxCPMChatCompletionRequest(ChatCompletionRequest):
    seed: VoxCPMSamplingSeed | None = None

    @field_validator("stage_sampling")
    @classmethod
    def validate_stage_sampling_seed(
        cls, value: dict[str, dict[str, object]] | None
    ) -> dict[str, dict[str, object]] | None:
        for stage_name, params in (value or {}).items():
            seed = params.get("seed")
            if (
                isinstance(seed, int)
                and not isinstance(seed, bool)
                and not SAMPLING_SEED_MIN <= seed <= 2**64 - 1
            ):
                raise ValueError(
                    f"stage_sampling.{stage_name}.seed must be in "
                    f"[-2**63, 2**64 - 1], got {seed}"
                )
        return value


class GenerateFinishReason(BaseModel):
    """Finish status for a rollout generation."""

    type: str
    length: int | None = None


class GenerateAudio(BaseModel):
    """Audio payload for a rollout generation."""

    data: str | None = None
    path: str | None = None
    format: str | None = None
    sample_rate: int | None = None


class GenerateMetaInfo(BaseModel):
    """Rollout meta_info block."""

    finish_reason: GenerateFinishReason
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    weight_version: str | None = None
    request_metadata: dict[str, object] | None = None
    output_token_logprobs: list[object] | None = None
    omni_rollout: dict[str, object] | None = None


class GenerateResponse(BaseModel):
    """Response body for POST /generate."""

    text: str = ""
    audio: GenerateAudio | None = None
    meta_info: GenerateMetaInfo


SUPPORTED_TTS_RESPONSE_FORMATS = frozenset({"wav", "mp3", "flac", "pcm", "aac", "opus"})
SUPPORTED_TTS_LANGUAGES = frozenset(
    {
        "Auto",
        "Chinese",
        "English",
        "Japanese",
        "Korean",
        "German",
        "French",
        "Russian",
        "Portuguese",
        "Spanish",
        "Italian",
    }
)
SUPPORTED_TTS_TASK_TYPES = frozenset({"Base", "CustomVoice", "VoiceDesign"})
TTS_SPEED_MIN = 0.25
TTS_SPEED_MAX = 4.0
DEFAULT_TTS_BATCH_MAX_ITEMS = 32


class SpeechReference(BaseModel):
    """Reference item for voice cloning in /v1/audio/speech."""

    audio_path: str | None = None
    ref_audio: str | None = None
    audio: str | None = None
    data: str | None = None
    media_type: str | None = None
    text: str | None = None
    vq_codes: list[list[int]] | list[int] | None = None
    speaker_embedding: list[float] | None = None


class CreateSpeechRequest(BaseModel):
    """OpenAI-compatible text-to-speech request.

    Standard OpenAI fields plus extensions for advanced TTS models
    (e.g. voice cloning, style instructions).
    """

    model_config = ConfigDict(populate_by_name=True)

    # Standard OpenAI fields
    model: str | None = None
    input: str
    voice: str = Field(
        default="default",
        validation_alias=AliasChoices("voice", "speaker"),
    )
    response_format: str = "wav"
    sample_rate: SpeechOutputSampleRate | None = None
    speed: float = 1.0
    stream: bool = False
    stream_format: Literal["audio", "sse"] = "audio"

    # Advanced TTS extensions
    task_type: str | None = None  # e.g. "Base", "CustomVoice", "VoiceDesign"
    language: str | None = None
    instructions: str | None = None  # style/emotion instructions

    # Voice cloning parameters
    ref_audio: str | None = None  # path or URL to reference audio
    ref_text: str | None = None  # transcript of reference audio
    references: list[SpeechReference] | None = None  # S2-Pro-style refs
    x_vector_only_mode: bool | None = None
    stream_codec_output: bool | None = None
    suppress_bootstrap_silence: bool | None = None
    token_count: int | None = None  # MOSS-TTS duration token target
    duration_tokens: int | None = None  # alias for token_count
    initial_codec_chunk_frames: int | None = Field(default=None, ge=0)

    # Generation parameters
    max_new_tokens: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    epsilon_cutoff: float | None = None
    repetition_penalty: float | None = None
    seed: int | None = None
    prepend_silence: bool | None = None
    condition_buckets: dict[str, int | None] | None = None
    condition_values: dict[str, float | None] | None = None

    cfg_value: float | None = Field(default=None, ge=0.0)
    inference_timesteps: int | None = Field(default=None, gt=0)
    min_len: int | None = Field(default=None, ge=0)
    streaming_prefix_len: int | None = Field(default=None, gt=0)
    reference_mode: Literal["ref_continuation"] | None = None

    # Per-stage overrides (sglang-omni specific)
    stage_params: dict[str, dict[str, object]] | None = None

    return_spec_tokens_details: bool = False


class SpeechBatchItem(BaseModel):
    """One item in a batch text-to-speech request."""

    model_config = ConfigDict(populate_by_name=True, extra="allow")

    model: object = None
    input: object = None
    voice: object = Field(
        default=None,
        validation_alias=AliasChoices("voice", "speaker"),
    )
    response_format: object = None
    sample_rate: object = None
    speed: object = None
    stream: object = None
    task_type: object = None
    language: object = None
    instructions: object = None
    ref_audio: object = None
    ref_text: object = None
    references: object = None
    x_vector_only_mode: object = None
    stream_codec_output: object = None
    suppress_bootstrap_silence: object = None
    token_count: object = None
    duration_tokens: object = None
    max_new_tokens: object = None
    initial_codec_chunk_frames: object = None
    temperature: object = None
    top_p: object = None
    top_k: object = None
    epsilon_cutoff: object = None
    repetition_penalty: object = None
    seed: object = None
    prepend_silence: object = None
    condition_buckets: object = None
    condition_values: object = None
    cfg_value: object = None
    inference_timesteps: object = None
    min_len: object = None
    streaming_prefix_len: object = None
    reference_mode: object = None
    stage_params: object = None


class CreateSpeechBatchRequest(BaseModel):
    """Batch text-to-speech request with shared defaults and item overrides."""

    model_config = ConfigDict(populate_by_name=True)

    model: str | None = None
    items: list[SpeechBatchItem]
    voice: str = Field(
        default="default",
        validation_alias=AliasChoices("voice", "speaker"),
    )
    response_format: str = "wav"
    sample_rate: SpeechOutputSampleRate | None = None
    speed: float = 1.0
    stream: bool = False
    task_type: str | None = None
    language: str | None = None
    instructions: str | None = None
    ref_audio: str | None = None
    ref_text: str | None = None
    references: list[SpeechReference] | None = None
    x_vector_only_mode: bool | None = None
    stream_codec_output: bool | None = None
    suppress_bootstrap_silence: bool | None = None
    token_count: int | None = None
    duration_tokens: int | None = None
    max_new_tokens: int | None = None
    initial_codec_chunk_frames: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    epsilon_cutoff: float | None = None
    repetition_penalty: float | None = None
    seed: int | None = None
    prepend_silence: bool | None = None
    condition_buckets: dict[str, int | None] | None = None
    condition_values: dict[str, float | None] | None = None
    cfg_value: float | None = Field(default=None, ge=0.0)
    inference_timesteps: int | None = Field(default=None, gt=0)
    min_len: int | None = Field(default=None, ge=0)
    streaming_prefix_len: int | None = Field(default=None, gt=0)
    reference_mode: Literal["ref_continuation"] | None = None
    stage_params: dict[str, dict[str, object]] | None = None


class SpeechBatchResult(BaseModel):
    """One item result in a batch text-to-speech response."""

    index: int
    status: str
    audio_data: str | None = None
    format: str | None = None
    media_type: str | None = None
    sample_rate: int | None = None
    finish_reason: str | None = None
    text: str | None = None
    error: dict[str, object] | None = None


class SpeechStreamOutcome(BaseModel):
    """Terminal state of a finished speech audio stream."""

    request_id: str
    finish_reason: str
    usage: UsageInfo | None = None
    sglext: SglExt | None = None

    @model_serializer(mode="wrap")
    def drop_unset_sglext(
        self, handler: SerializerFunctionWrapHandler
    ) -> dict[str, object]:
        data = handler(self)
        if self.sglext is None:
            data.pop("sglext", None)
        else:
            pass
        return data


class SpeechBatchResponse(BaseModel):
    """Batch text-to-speech response preserving item order."""

    id: str
    results: list[SpeechBatchResult]
    total: int
    succeeded: int
    failed: int


class SpeechStreamSessionConfig(BaseModel):
    """Configuration for /v1/audio/speech/stream WebSocket sessions."""

    model_config = ConfigDict(populate_by_name=True)

    model: str | None = None
    voice: str = Field(
        default="default",
        validation_alias=AliasChoices("voice", "speaker"),
    )
    response_format: str = "pcm"
    sample_rate: SpeechOutputSampleRate | None = None
    speed: float = 1.0
    stream_audio: bool = False
    split_granularity: str = "sentence"
    task_type: str | None = None
    language: str | None = None
    instructions: str | None = None
    ref_audio: str | None = None
    ref_text: str | None = None
    references: list[SpeechReference] | None = None
    x_vector_only_mode: bool | None = None
    stream_codec_output: bool | None = None
    suppress_bootstrap_silence: bool | None = None
    token_count: int | None = None
    duration_tokens: int | None = None
    max_new_tokens: int | None = None
    initial_codec_chunk_frames: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    epsilon_cutoff: float | None = None
    repetition_penalty: float | None = None
    seed: int | None = None
    prepend_silence: bool | None = None
    condition_buckets: dict[str, int | None] | None = None
    condition_values: dict[str, float | None] | None = None
    cfg_value: float | None = Field(default=None, ge=0.0)
    inference_timesteps: int | None = Field(default=None, gt=0)
    min_len: int | None = Field(default=None, ge=0)
    streaming_prefix_len: int | None = Field(default=None, gt=0)
    reference_mode: Literal["ref_continuation"] | None = None
    stage_params: dict[str, dict[str, object]] | None = None


class UploadedVoiceMetadata(BaseModel):
    """Metadata returned for an uploaded TTS voice sample."""

    name: str
    consent: str
    created_at: int
    file_size: int
    mime_type: str
    ref_text: str | None = None
    speaker_description: str | None = None


class VoiceListResponse(BaseModel):
    """Voice registry response for /v1/audio/voices."""

    voices: list[str]
    uploaded_voices: list[UploadedVoiceMetadata]
    cache_stats: dict[str, int] = Field(
        description="API-process uploaded-voice reference cache counters."
    )


class TranscriptionUsage(BaseModel):
    """Duration-based usage info for a transcription response."""

    type: str = "duration"
    seconds: int


class TranscriptionResponse(BaseModel):
    """OpenAI-compatible transcription response."""

    text: str
    usage: TranscriptionUsage | None = None
    finish_reason: str | None = None
    sglext: SglExt | None = None
    # How many keyterms reached the model; absent when the request sent none.
    applied_keyterms: int | None = None


class TranscriptionSegment(BaseModel):
    """A transcript segment with timestamps (OpenAI verbose_json)."""

    id: int
    start: float
    end: float
    text: str


class TranscriptionVerboseResponse(BaseModel):
    """OpenAI-compatible verbose_json transcription response."""

    task: str = "transcribe"
    language: str | None = None
    duration: float | None = None
    text: str
    segments: list[TranscriptionSegment] = Field(default_factory=list)
    usage: TranscriptionUsage | None = None
    finish_reason: str | None = None
    sglext: SglExt | None = None
    applied_keyterms: int | None = None


class TranscriptionTextDeltaEvent(BaseModel):
    """OpenAI-compatible streaming transcription delta event (SSE)."""

    type: str = "transcript.text.delta"
    delta: str


class TranscriptionTextDoneEvent(BaseModel):
    """OpenAI-compatible streaming transcription terminal event (SSE)."""

    type: str = "transcript.text.done"
    text: str
    usage: TranscriptionUsage | None = None
    finish_reason: str | None = None
    sglext: SglExt | None = None


class ModelPermission(BaseModel):
    """Model permission info."""

    id: str = "modelperm-default"
    object: str = "model_permission"
    allow_create_engine: bool = False
    allow_sampling: bool = True
    allow_logprobs: bool = True


class ModelCard(BaseModel):
    """A single model entry."""

    id: str
    object: str = "model"
    created: int = 0
    owned_by: str = "sglang-omni"
    permission: list[ModelPermission] = Field(
        default_factory=lambda: [ModelPermission()]
    )
    root: str | None = None


class ModelList(BaseModel):
    """Response for GET /v1/models."""

    object: str = "list"
    data: list[ModelCard] = Field(default_factory=list)


class AdminRequestBase(BaseModel):
    """Common admin request routing controls."""

    stages: list[str] | None = None
    timeout_s: float | None = None


class PauseGenerationRequest(AdminRequestBase):
    mode: str = "abort"


class ContinueGenerationRequest(AdminRequestBase):
    torch_empty_cache: bool = True


class UpdateWeightFromDiskRequest(AdminRequestBase):
    model_path: str
    load_format: str | None = None
    abort_all_requests: bool = False
    weight_version: str | None = None
    is_async: bool = False
    torch_empty_cache: bool = False
    keep_pause: bool = False
    recapture_cuda_graph: bool = False
    token_step: int = 0
    flush_cache: bool = True
    manifest: dict[str, object] | None = None


class UpdateWeightsFromTensorRequest(AdminRequestBase):
    serialized_named_tensors: list[object] | None = None
    load_format: str | None = None
    flush_cache: bool = True
    abort_all_requests: bool = False
    weight_version: str | None = None
    disable_draft_model: bool | None = None
    torch_empty_cache: bool = False


class UpdateWeightsFromDistributedRequest(AdminRequestBase):
    names: list[str]
    dtypes: list[str]
    shapes: list[list[int]]
    group_name: str = "weight_update_group"
    flush_cache: bool = True
    abort_all_requests: bool = False
    weight_version: str | None = None
    load_format: str | None = None
    torch_empty_cache: bool = False


class InitWeightsUpdateGroupRequest(AdminRequestBase):
    master_address: str
    master_port: int
    world_size: int
    rank_offset: int = 0
    group_name: str = "weight_update_group"
    backend: str = "nccl"


class DestroyWeightsUpdateGroupRequest(AdminRequestBase):
    group_name: str = "weight_update_group"


class WeightsCheckerRequest(AdminRequestBase):
    action: str = "checksum"
