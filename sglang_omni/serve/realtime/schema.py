"""Shared realtime configuration and wire value types."""

from __future__ import annotations

import base64
import binascii
from typing import Annotated, Literal

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    field_validator,
    model_validator,
    with_config,
)
from typing_extensions import NotRequired, Required, TypedDict

from sglang_omni.audio.segmentation import MinimumSpeechDurationMs
from sglang_omni.proto.avatar import (
    MAX_AVATAR_PROMPT_CHARACTERS,
    MAX_AVATAR_SEED,
    AvatarSetting,
    check_avatar_image,
    decode_avatar_image,
)
from sglang_omni.serve.realtime.reference_audio import (
    MAX_REFERENCE_AUDIO_BYTES,
    normalize_reference_wav,
)

JsonValue = str | int | float | bool | None | list["JsonValue"] | dict[str, "JsonValue"]
JsonObject = dict[str, JsonValue]
SessionType = Literal["realtime", "transcription"]
SessionState = Literal["CREATED", "OPEN", "CLOSING", "CLOSED"]
MAX_EVENT_ID_LENGTH = 256
Interaction = Literal["native", "turn_based"]
TailPolicy = Literal["flush", "pad", "reject"]
FinishMode = Literal["input_end", "natural"]
DEFAULT_MAX_TAIL_UNITS = 60
MAX_TAIL_UNITS = 120
PartialStyle = Literal["append_only", "revising"]
ToolChoice = Literal["auto", "none", "required"]


class AudioFormat(TypedDict):
    type: str
    rate: int
    # Note (Junnan Li): Interleaved channels; a format without it is mono.
    channels: NotRequired[Annotated[int, Field(ge=1)]]


class PluginPortDict(TypedDict):
    modality: str
    format: str
    params: dict[str, object]


class ImageFormat(TypedDict):
    types: list[str]
    max_bytes: int
    max_frames_per_unit: int
    max_slice_nums: int
    default_max_slice_nums: int
    max_stack_frames: int
    max_stack_slice_nums: int


class TurnDetectionConfig(TypedDict, total=False):
    type: str
    threshold: float | None
    prefix_padding_ms: int | None
    silence_duration_ms: int | None
    min_speech_duration_ms: MinimumSpeechDurationMs | None
    eagerness: str | None
    interrupt_response: bool


class AudioInputConfig(TypedDict, total=False):
    format: AudioFormat
    turn_detection: TurnDetectionConfig | None


class AudioOutputConfig(TypedDict, total=False):
    format: AudioFormat


class AudioConfig(TypedDict, total=False):
    input: AudioInputConfig
    output: AudioOutputConfig


class TimebaseConfig(TypedDict, total=False):
    microturn_ms: Annotated[float, Field(gt=0)] | None
    native_unit_ms: int


def disabled_or_positive_top_k(top_k: int) -> int:
    # Note (ruoyu): The talker sampler takes -1 for disabled or a positive count; refusing 0 here keeps a hot update from failing inside the session after it was acknowledged.
    if top_k == 0:
        raise ValueError("talker_top_k must be -1 (disabled) or at least 1")
    else:
        return top_k


@with_config(ConfigDict(extra="forbid", allow_inf_nan=False))
class MagentaRT3StylePrompt(TypedDict, total=False):
    text: Required[Annotated[str, Field(min_length=1)]]
    weight: Annotated[float, Field(gt=0)]


@with_config(ConfigDict(extra="forbid", allow_inf_nan=False))
class MagentaRT3SamplingConfig(TypedDict, total=False):
    """Magenta RealTime 3 controls: style tokens (-1 masks a level) or weighted text style prompts, target role, the three binned guidance scales, the decay of its attention to its own past output and forced silence."""

    style_tokens: Annotated[
        list[Annotated[int, Field(ge=-1, le=1023)]],
        Field(min_length=12, max_length=12),
    ]
    # Note (Junnan Li): The official engine mixes at most six weighted prompts.
    style_prompts: Annotated[
        list[MagentaRT3StylePrompt], Field(min_length=1, max_length=6)
    ]
    style_rvq_levels: Annotated[int, Field(ge=0, le=12)]
    role: (
        Literal[
            "bass",
            "drums",
            "other",
            "bass+drums",
            "bass+other",
            "drums+other",
            "bass+drums+other",
        ]
        | None
    )
    style_guidance_scale: Annotated[float, Field(ge=-1, le=4)]
    audio_guidance_scale: Annotated[float, Field(ge=0, le=2)]
    role_guidance_scale: Annotated[float, Field(ge=-1, le=4)]
    distance_alpha: Annotated[float, Field(gt=0, le=1)]
    forced_silence: bool
    forced_silence_s: Annotated[float, Field(ge=0)]


class SamplingConfig(TypedDict, total=False):
    temperature: Annotated[float, Field(ge=0, le=2)]
    top_k: Annotated[int, Field(ge=-1)]
    top_p: Annotated[float, Field(gt=0, le=1)]
    repetition_penalty: Annotated[float, Field(ge=1)]
    listen_prob_scale: Annotated[float, Field(ge=0)]
    length_penalty: Annotated[float, Field(gt=0)]
    greedy: bool
    force_listen_count: Annotated[int, Field(ge=0)]
    max_new_tokens_per_unit: Annotated[int, Field(ge=1)]
    repetition_window_size: Annotated[int, Field(ge=1)]
    listen_speak_decision_mode: Literal["legacy", "binary"]
    speak_threshold: Annotated[float, Field(gt=0, lt=1)]
    strict_unit: bool
    log_prob: bool
    talker_temperature: Annotated[float, Field(ge=0, le=2)]
    talker_repetition_penalty: Annotated[float, Field(ge=1)]
    duplex_protocol: Literal["chat", "fc"]
    non_spoken_budget_while_listening: Annotated[int, Field(ge=0)]
    non_spoken_budget_while_speaking: Annotated[int, Field(ge=0)]
    tts_pad_protocol: Literal["legacy", "revised"]
    talker_top_k: Annotated[
        int, Field(ge=-1), AfterValidator(disabled_or_positive_top_k)
    ]
    talker_top_p: Annotated[float, Field(gt=0, le=1)]
    talker_max_new_tokens: Annotated[int, Field(ge=1)]
    min_p: Annotated[float, Field(ge=0, le=1)]
    audio_temperature: Annotated[float, Field(ge=0, le=2)]
    audio_top_k: Annotated[int, Field(ge=-1)]
    max_new_tokens: Annotated[int, Field(ge=1)]
    seed: Annotated[int, Field(ge=0)]
    guidance_scale: Annotated[float, Field(ge=1, le=2)]
    speak_first: bool
    eop_bias: float
    dry: bool
    magenta_rt3: MagentaRT3SamplingConfig


class AudioReference(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    media_type: Literal["audio/wav"]
    data: bytes = Field(repr=False)

    @field_validator("data", mode="before", json_schema_input_type=str)
    @classmethod
    def decode_wav(cls, value: JsonValue) -> bytes:
        if not isinstance(value, str):
            raise ValueError("reference audio must be base64 text")
        elif len(value) > (MAX_REFERENCE_AUDIO_BYTES + 2) // 3 * 4:
            raise ValueError("reference audio exceeds byte limit")
        else:
            pass
        try:
            audio = base64.b64decode(value, validate=True)
        except (ValueError, binascii.Error) as exc:
            raise ValueError("invalid base64 reference audio") from exc
        if len(audio) > MAX_REFERENCE_AUDIO_BYTES:
            raise ValueError("reference audio exceeds byte limit")
        else:
            return normalize_reference_wav(audio)


class AvatarImage(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    media_type: Literal["image/png", "image/jpeg"]
    data: bytes = Field(repr=False)

    @field_validator("data", mode="before", json_schema_input_type=str)
    @classmethod
    def decode_image(cls, value: JsonValue) -> bytes:
        if not isinstance(value, str):
            raise ValueError("avatar image must be base64 text")
        else:
            return decode_avatar_image(value)

    @model_validator(mode="after")
    def check_image(self) -> "AvatarImage":
        check_avatar_image(self.data, self.media_type)
        return self


class AvatarConfig(TypedDict, total=False):
    image: AvatarImage
    prompt: Annotated[str, Field(max_length=MAX_AVATAR_PROMPT_CHARACTERS)]
    seed: Annotated[int, Field(ge=0, le=MAX_AVATAR_SEED)]


class SessionExtension(TypedDict, total=False):
    interaction: Interaction
    tail_policy: TailPolicy
    finish_mode: FinishMode
    max_tail_units: Annotated[int, Field(ge=1, le=MAX_TAIL_UNITS)]
    timebase: TimebaseConfig
    sampling: SamplingConfig
    priority_output_control: bool
    tentative_barge_in: bool
    voice: str
    reference_audio: AudioReference
    tts_reference_audio: AudioReference
    max_slice_nums: Annotated[int, Field(ge=1)]
    # Options of the Session's nodes by node name, for a graph whose nodes take options (a cascade).
    nodes: dict[str, dict[str, object]]
    stack_frames: Annotated[int, Field(ge=1)]
    avatar: AvatarConfig
    # Options of the deployment's own engine by name, for an engine that takes them per session (Sophon-Realtime v2)
    engine: dict[str, object]
    post_audio_instructions: str


class FunctionTool(TypedDict, total=False):
    type: Required[Literal["function"]]
    name: Required[str]
    description: str
    parameters: dict[str, object]


class SessionConfiguration(TypedDict, total=False):
    type: SessionType
    model: str
    instructions: str
    output_modalities: list[str]
    audio: AudioConfig
    tools: list[FunctionTool]
    tool_choice: ToolChoice
    sglang: SessionExtension


class Rejection(TypedDict):
    field: str
    requested: float | list[str]
    reason: str
    granted: list[str] | None


class GrantedCapabilities(TypedDict, total=False):
    interaction: Interaction
    native_full_duplex: bool
    proactive_output: bool
    turn_control: list[str | None]
    client_commit: bool
    input_modalities: list[str]
    output_modalities: list[str]
    input_image_format: ImageFormat
    input_audio_format: AudioFormat
    input_audio_formats: list[AudioFormat]
    output_audio_format: AudioFormat
    output_audio_formats: list[AudioFormat]
    native_unit_ms: int
    first_unit_ms: int
    microturn_ms: str | float | None
    tail_policy: TailPolicy
    supports_server_interrupt: bool
    supports_truncate: bool
    supports_cancel: bool
    supports_resume: bool
    supports_natural_finish: bool
    supports_priority_output_control: bool
    supports_tentative_barge_in: bool
    tentative_barge_in: bool
    partial_style: PartialStyle
    pressure_policy: Literal["reject"]
    strict_order: bool
    sampling_parameters: list[str]
    supports_reference_audio: bool
    avatar_settings: list[AvatarSetting]
    supports_instruction_updates: bool
    supports_sampling_updates: bool
    supports_text_injection: bool
    skips_screen_blocks: bool
    voices: list[str]
    input_audio_channels: list[int]
    output_audio_channels: list[int]
    plugin_output_ports: list[PluginPortDict]
    limits: dict[str, int | float]
    rejections: list[Rejection]


class CapabilityResponse(GrantedCapabilities):
    model: str


class SessionUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    session: SessionConfiguration


class ClientEvent(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    event_id: str = Field(min_length=1, max_length=MAX_EVENT_ID_LENGTH)


class SessionUpdateEvent(ClientEvent):
    type: Literal["session.update"]
    session: dict[str, object]


class AppendMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    seq: int
    t_start_ms: float | None = None


class AudioAppendEvent(ClientEvent):
    type: Literal["input_audio_buffer.append"]
    audio: str
    sglang: AppendMetadata


class ImageAppendMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    t_ms: float


class ImageAppendEvent(ClientEvent):
    type: Literal["sglang.input_image.append"]
    image: str
    sglang: ImageAppendMetadata


class ConversationItemTruncateEvent(ClientEvent):
    type: Literal["conversation.item.truncate"]
    item_id: str
    content_index: int
    audio_end_ms: float


class FunctionCallOutputItem(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    type: Literal["function_call_output"]
    call_id: str = Field(min_length=1)
    output: str


class InputTextContent(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    type: Literal["input_text"]
    text: str


class MessageItem(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    type: Literal["message"]
    role: Literal["user", "system"]
    content: list[InputTextContent] = Field(min_length=1)


ConversationItem = Annotated[
    FunctionCallOutputItem | MessageItem,
    Field(discriminator="type"),
]


class ConversationItemCreateEvent(ClientEvent):
    """A function call output or an injected text message for the open session."""

    type: Literal["conversation.item.create"]
    item: ConversationItem


# The longest text a client asks the session to speak
MAX_SPOKEN_TEXT_LENGTH = 4000


class SayEvent(ClientEvent):
    """Words the session speaks verbatim in its voice, after what it is saying now."""

    type: Literal["sglang.say"]
    text: str = Field(min_length=1, max_length=MAX_SPOKEN_TEXT_LENGTH)


class SessionCommandEvent(ClientEvent):
    type: Literal[
        "input_audio_buffer.clear",
        "sglang.input_audio.end",
        "session.close",
        "input_audio_buffer.commit",
        "response.create",
        "response.cancel",
    ]


CLIENT_EVENT: TypeAdapter[
    SessionUpdateEvent
    | AudioAppendEvent
    | ImageAppendEvent
    | ConversationItemTruncateEvent
    | ConversationItemCreateEvent
    | SayEvent
    | SessionCommandEvent
] = TypeAdapter(
    Annotated[
        SessionUpdateEvent
        | AudioAppendEvent
        | ImageAppendEvent
        | ConversationItemTruncateEvent
        | ConversationItemCreateEvent
        | SayEvent
        | SessionCommandEvent,
        Field(discriminator="type"),
    ]
)
