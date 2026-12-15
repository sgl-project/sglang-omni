# SPDX-License-Identifier: Apache-2.0
"""Model manifest specifications and prompt layouts for AmphionLive-1.0."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, NotRequired, Protocol, TypedDict

from sglang_omni.utils.json import JsonValue

INPUT_SAMPLE_RATE_HZ = 16000
OUTPUT_SAMPLE_RATE_HZ = 48000
DEFAULT_MAX_PATCHES = 500
DEFAULT_YIELD_AUDIO_BANDED = True
MAX_SPEECH_GRACE_FRAMES = 20
FRAME_DURATION_MS = 80
FRAME_SAMPLES = 1280
PCM16_BYTES_PER_SAMPLE = 2
PCM16_AMPLITUDE_SCALE = 32768.0
MAX_ASSISTANT_INSTRUCTIONS_CHARS = 4000
MAX_SESSION_INSTRUCTIONS_CHARS = 12000

AMPHIONLIVE_MANIFEST_FILENAME = "amphionlive.json"
FRONTEND_CONTRACT_FILENAME = "frontend_contract.json"
DUPLEX_HEADS_FILENAME = "duplex_heads.safetensors"
CHINESE_PROMPTS_FILENAME = "system_prompts_zh.json"
DELEGATION_PROMPTS_V5_1_FILENAME = "serving_delegation_prompts_v5_1.json"

AMPHIONLIVE_INSERT_FORMAT = "amphionlive_insert"
AMPHIONLIVE_OUTPUT_FORMAT = "amphionlive"
TALKER_SPEAKING_CONTROL_TYPE = "amphionlive.talker_speaking"

ModelArchitectureType = Literal["qwen3_5_text", "qwen3"]
YieldReadoutMode = Literal["real", "null", "either"]
SessionMode = Literal["qa", "delegation"]
ReplyDoneReason = Literal[
    "eos",
    "yield",
    "next_reply",
    "session_end",
    "cut",
    "max_patches",
    "eos_drain_timeout",
]
PromptLanguage = Literal["en", "zh"]
PromptProfile = Literal["training", "9b_reproduction"]

V5_1_CONTRACT_SHA256 = (
    "2d66759e17302a24a1e2e49dd340a1fed9862adac5d4de259932c68c8ecd57ab"
)
CHECKPOINT_PROMPT_PROFILES: dict[
    tuple[ModelArchitectureType, int, int, int, int], PromptProfile
] = {
    ("qwen3", 151936, 1024, 28, 3072): "training",
    ("qwen3", 151936, 2048, 28, 6144): "training",
    ("qwen3", 151936, 2560, 36, 9728): "training",
    ("qwen3_5_text", 248320, 4096, 32, 12288): "9b_reproduction",
}

SUPPORTED_BACKBONE_MODEL_TYPES: tuple[ModelArchitectureType, ...] = (
    "qwen3_5_text",
    "qwen3",
)
SUPPORTED_YIELD_READOUT_MODES: tuple[YieldReadoutMode, ...] = (
    "real",
    "null",
    "either",
)
SUPPORTED_SESSION_MODES: tuple[SessionMode, ...] = ("qa", "delegation")
SUPPORTED_PROMPT_LANGUAGES: tuple[PromptLanguage, ...] = ("en", "zh")

JsonObject = dict[str, JsonValue]


class ToolCallPayload(TypedDict):
    name: str
    arguments: dict[str, str]
    text: str
    delegate_mode: NotRequired[str]


class AmphionLiveFramePayload(TypedDict):
    frame_index: int
    reply_id: int | None
    reply_started: bool
    reply_forced: bool
    reply_text_delta: str
    reply_text: str
    reply_finished: bool
    reply_done_reason: ReplyDoneReason | None
    previous_reply_finished: bool
    previous_reply_id: int | None
    previous_reply_text: str
    previous_reply_done_reason: ReplyDoneReason | None
    yield_fired: bool
    yield_prob: float
    tool_calls: list[ToolCallPayload]
    micro_timings: dict[str, float]


class ThinkerFramePayload(AmphionLiveFramePayload):
    eos: bool
    speech_delay_frames: int
    reply_token_id: int | None


class TalkerStepPayload(AmphionLiveFramePayload):
    talker_speaking: bool
    pcm_patches: list[bytes]
    output_sample_rate_hz: int


DEFAULT_V5_1_DELEGATION_PROMPTS: dict[PromptLanguage, str] = {
    "en": (
        "You are a voice agent. You talk with the user; a background coding agent "
        "does the work in their workspace.\n"
        "Use an available frontend tool when it directly and fully satisfies the "
        "user's request. Use delegate for workspace tasks, and for looking things "
        "up (the web, live or recent information, specific facts, or anything the "
        "user asks to search), when the available frontend tools cannot fully "
        "handle them. Follow each tool's description and input schema."
    ),
    "zh": (
        "\u4f60\u662f\u4e00\u4e2a\u8bed\u97f3\u667a\u80fd\u4f53\u3002"
        "\u4f60\u8d1f\u8d23\u548c\u7528\u6237\u5bf9\u8bdd\uff0c"
        "\u540e\u53f0\u7684\u7f16\u7a0b\u667a\u80fd\u4f53\u5728"
        "\u7528\u6237\u7684\u5de5\u4f5c\u533a\u91cc\u5b8c\u6210"
        "\u5b9e\u9645\u5de5\u4f5c\u3002\n"
        "\u5f53\u67d0\u4e2a\u53ef\u7528\u7684\u524d\u7aef\u5de5\u5177"
        "\u80fd\u76f4\u63a5\u3001\u5b8c\u6574\u5730\u6ee1\u8db3\u7528\u6237"
        "\u7684\u8bf7\u6c42\u65f6\uff0c\u4f7f\u7528\u8be5\u5de5\u5177\u3002"
        "\u53ef\u7528\u7684\u524d\u7aef\u5de5\u5177\u65e0\u6cd5\u5b8c\u6574"
        "\u5904\u7406\u7684\u5de5\u4f5c\u533a\u4efb\u52a1\uff0c\u4ee5\u53ca"
        "\u9700\u8981\u67e5\u627e\u7684\u4fe1\u606f\uff08\u7f51\u4e0a\u3001"
        "\u5b9e\u65f6\u6216\u6700\u65b0\u7684\u4fe1\u606f\u3001\u5177\u4f53"
        "\u4e8b\u5b9e\uff0c\u6216\u7528\u6237\u8981\u6c42\u641c\u7d22\u7684"
        "\u5185\u5bb9\uff09\uff0c\u4f7f\u7528 delegate\u3002"
        "\u6309\u7167\u6bcf\u4e2a\u5de5\u5177\u7684\u63cf\u8ff0\u548c"
        "\u8f93\u5165 schema \u8c03\u7528\u3002"
    ),
}

DEFAULT_CHINESE_SYSTEM_PROMPTS: dict[str, str] = {
    (
        "You are a voice assistant. You talk with the user and answer their questions directly.\n"
        "Inputs: the user's voice; [USER TEXT #n] for typed or pasted text and [USER TEXT #n SUMMARY] "
        "for a long paste; [USER IMAGE #n] for images; and [USER TYPING].\n"
        "Use an available tool when it directly and fully satisfies the user's request. "
        "Follow each tool's description and input schema."
    ): (
        "用户通过语音和你交谈，你直接回答他们的问题。\n"
        "输入：用户语音；[USER TEXT #n] 为输入或粘贴的文本，长粘贴为 [USER TEXT #n SUMMARY]；"
        "[USER IMAGE #n] 为图片；[USER TYPING]。\n"
        "当某个可用的工具能直接、完整地满足用户的请求时，使用该工具。按照每个工具的描述和输入 schema 调用。"
    ),
    (
        "You are a helpful voice assistant. You talk with the user by voice "
        "and answer their questions directly."
    ): (
        "\u4f60\u662f\u4e00\u540d\u4e50\u4e8e\u52a9\u4eba\u7684\u8bed\u97f3"
        "\u52a9\u624b\u3002\u4f60\u901a\u8fc7\u8bed\u97f3\u4e0e\u7528\u6237"
        "\u4ea4\u8c08\uff0c\u76f4\u63a5\u56de\u7b54\u7528\u6237\u7684"
        "\u95ee\u9898\u3002"
    ),
    (
        "You are the voice of a coding assistant. You talk with the user; a "
        "background coding agent does the work in their workspace.\n"
        "Inputs: the user's voice; [USER TEXT #n] for typed or pasted text "
        "and [USER TEXT #n SUMMARY] for a long paste; [USER IMAGE #n] for "
        "images; [USER TYPING]; and <tool_response> events from the agent: "
        "progress, or result with done, failed or stopped.\n"
        "Use an available frontend tool when it directly and fully satisfies "
        "the user's request. Use delegate for workspace tasks, and for looking "
        "things up (the web, live or recent information, specific facts, or "
        "anything the user asks to search), when the available frontend tools "
        "cannot fully handle them. Follow each tool's description and input "
        "schema."
    ): (
        "\u4f60\u662f\u4e00\u4e2a\u7f16\u7a0b\u52a9\u624b\u7684\u8bed\u97f3"
        "\u3002\u4f60\u8d1f\u8d23\u548c\u7528\u6237\u5bf9\u8bdd\uff0c"
        "\u540e\u53f0\u7684\u7f16\u7a0b\u667a\u80fd\u4f53\u5728\u7528\u6237"
        "\u7684\u5de5\u4f5c\u533a\u91cc\u5b8c\u6210\u5b9e\u9645\u5de5\u4f5c"
        "\u3002\n"
        "\u8f93\u5165\u5305\u62ec\uff1a\u7528\u6237\u7684\u8bed\u97f3\uff1b"
        "[USER TEXT #n] \u8868\u793a\u7528\u6237\u8f93\u5165\u6216\u7c98\u8d34"
        "\u7684\u6587\u5b57\uff0c[USER TEXT #n SUMMARY] \u8868\u793a\u957f"
        "\u7c98\u8d34\u7684\u6458\u8981\uff1b[USER IMAGE #n] \u8868\u793a"
        "\u56fe\u7247\uff1b[USER TYPING]\uff1b\u4ee5\u53ca\u667a\u80fd\u4f53"
        "\u53d1\u6765\u7684 <tool_response> \u4e8b\u4ef6\uff1a\u8fdb\u5ea6"
        "\uff0c\u6216\u7ed3\u679c\uff08done\u3001failed \u6216 stopped"
        "\uff09\u3002\n"
        "\u5f53\u67d0\u4e2a\u53ef\u7528\u7684\u524d\u7aef\u5de5\u5177\u80fd"
        "\u76f4\u63a5\u3001\u5b8c\u6574\u5730\u6ee1\u8db3\u7528\u6237\u7684"
        "\u8bf7\u6c42\u65f6\uff0c\u4f7f\u7528\u8be5\u5de5\u5177\u3002"
        "\u53ef\u7528\u7684\u524d\u7aef\u5de5\u5177\u65e0\u6cd5\u5b8c\u6574"
        "\u5904\u7406\u7684\u5de5\u4f5c\u533a\u4efb\u52a1\uff0c\u4ee5\u53ca"
        "\u9700\u8981\u67e5\u627e\u7684\u4fe1\u606f\uff08\u7f51\u4e0a\u3001"
        "\u5b9e\u65f6\u6216\u6700\u65b0\u7684\u4fe1\u606f\u3001\u5177\u4f53"
        "\u4e8b\u5b9e\uff0c\u6216\u7528\u6237\u8981\u6c42\u641c\u7d22\u7684"
        "\u5185\u5bb9\uff09\uff0c\u4f7f\u7528 delegate\u3002"
        "\u6309\u7167\u6bcf\u4e2a\u5de5\u5177\u7684\u63cf\u8ff0\u548c"
        "\u8f93\u5165 schema \u8c03\u7528\u3002"
    ),
}


class TokenEncoding(Protocol):
    input_ids: list[int]


class ChatTemplateTokenizer(Protocol):
    def apply_chat_template(
        self,
        conversation: list[dict[str, str]],
        *,
        tools: list[JsonObject] | None = None,
        tokenize: bool = False,
        enable_thinking: bool = False,
    ) -> str: ...

    def __call__(
        self, text: str, *, add_special_tokens: bool = False
    ) -> TokenEncoding: ...

    def convert_tokens_to_ids(self, token: str) -> int: ...


def normalize_json_value(raw_value: object, *, field_name: str) -> JsonValue:
    if raw_value is None or isinstance(raw_value, (str, bool, int, float)):
        return raw_value
    elif isinstance(raw_value, list):
        return [
            normalize_json_value(element, field_name=field_name)
            for element in raw_value
        ]
    elif isinstance(raw_value, Mapping):
        normalized: JsonObject = {}
        for field_key, field_value in raw_value.items():
            if not isinstance(field_key, str):
                raise ValueError(f"{field_name} mapping keys must be strings")
            else:
                normalized[field_key] = normalize_json_value(
                    field_value, field_name=field_name
                )
        return normalized
    else:
        raise ValueError(
            f"{field_name} contains unsupported JSON value type {type(raw_value).__name__}"
        )


def normalize_json_object(raw_value: object, *, field_name: str) -> JsonObject:
    normalized = normalize_json_value(raw_value, field_name=field_name)
    if not isinstance(normalized, dict):
        raise ValueError(f"{field_name} must be a JSON object")
    else:
        return normalized


def require_int(mapping: Mapping[str, object], field_name: str) -> int:
    field_value = mapping.get(field_name)
    if isinstance(field_value, bool) or not isinstance(field_value, int):
        raise ValueError(f"Expected integer for {field_name!r}, got {field_value!r}")
    else:
        return field_value


def require_float(mapping: Mapping[str, object], field_name: str) -> float:
    field_value = mapping.get(field_name)
    if isinstance(field_value, bool) or not isinstance(field_value, (int, float)):
        raise ValueError(f"Expected float for {field_name!r}, got {field_value!r}")
    else:
        return float(field_value)


def require_bool(mapping: Mapping[str, object], field_name: str) -> bool:
    field_value = mapping.get(field_name)
    if not isinstance(field_value, bool):
        raise ValueError(f"Expected boolean for {field_name!r}, got {field_value!r}")
    else:
        return field_value


def require_str(mapping: Mapping[str, object], field_name: str) -> str:
    field_value = mapping.get(field_name)
    if not isinstance(field_value, str):
        raise ValueError(f"Expected string for {field_name!r}, got {field_value!r}")
    else:
        return field_value


def optional_int(mapping: Mapping[str, object], field_name: str, default: int) -> int:
    if mapping.get(field_name) is None:
        return default
    else:
        return require_int(mapping, field_name)


def optional_float(
    mapping: Mapping[str, object], field_name: str, default: float
) -> float:
    if mapping.get(field_name) is None:
        return default
    else:
        return require_float(mapping, field_name)


def optional_bool(
    mapping: Mapping[str, object], field_name: str, default: bool
) -> bool:
    if mapping.get(field_name) is None:
        return default
    else:
        return require_bool(mapping, field_name)


def optional_str(mapping: Mapping[str, object], field_name: str, default: str) -> str:
    if mapping.get(field_name) is None:
        return default
    else:
        return require_str(mapping, field_name)


@dataclass(frozen=True, kw_only=True)
class YieldAudioSpec:
    """Architecture parameters for CausalAudioYieldHead."""

    audio_dim: int = 1024
    dim: int = 1024
    window_frames: int = 37
    num_layers: int = 4
    num_heads: int = 8
    ffn_mult: int = 4
    null_hidden: bool = True
    banded: bool = DEFAULT_YIELD_AUDIO_BANDED

    @classmethod
    def from_mapping(
        cls,
        raw_mapping: Mapping[str, object],
        *,
        banded: bool = DEFAULT_YIELD_AUDIO_BANDED,
    ) -> YieldAudioSpec:
        return cls(
            audio_dim=optional_int(raw_mapping, "audio_dim", cls.audio_dim),
            dim=optional_int(raw_mapping, "dim", cls.dim),
            window_frames=optional_int(raw_mapping, "window_frames", cls.window_frames),
            num_layers=optional_int(raw_mapping, "num_layers", cls.num_layers),
            num_heads=optional_int(raw_mapping, "num_heads", cls.num_heads),
            ffn_mult=optional_int(raw_mapping, "ffn_mult", cls.ffn_mult),
            null_hidden=optional_bool(raw_mapping, "null_hidden", cls.null_hidden),
            banded=banded,
        )


@dataclass(frozen=True, kw_only=True)
class DecodePresetSpec:
    """Turn-taking and yield-head decode thresholds for a checkpoint family."""

    yield_readout: YieldReadoutMode = "real"
    yield_threshold: float = 0.03
    yield_window: int = 3
    min_user_speech_frames: int = 3
    yield_speech_grace_frames: int = 3
    start_pad_bias: float = -1.5
    bias_window_start_frames: int = 10
    bias_window_end_frames: int = 38
    eos_threshold: float = 0.8

    @property
    def bias_window(self) -> tuple[int, int]:
        return (self.bias_window_start_frames, self.bias_window_end_frames)

    def with_overrides(self, overrides: Mapping[str, JsonValue]) -> DecodePresetSpec:
        readout = self.yield_readout
        if "yield_readout" in overrides and overrides["yield_readout"] is not None:
            raw_readout = require_str(overrides, "yield_readout")
            if raw_readout == "real":
                readout = "real"
            elif raw_readout == "null":
                readout = "null"
            elif raw_readout == "either":
                readout = "either"
            else:
                raise ValueError(f"Unsupported yield_readout {raw_readout!r}")
        else:
            pass

        bias_start = self.bias_window_start_frames
        bias_end = self.bias_window_end_frames
        if "bias_window" in overrides and overrides["bias_window"] is not None:
            raw_window = overrides["bias_window"]
            if not isinstance(raw_window, (list, tuple)) or len(raw_window) != 2:
                raise ValueError("bias_window must be a 2-element sequence of ints")
            else:
                first_frame, second_frame = raw_window[0], raw_window[1]
                if (
                    isinstance(first_frame, bool)
                    or not isinstance(first_frame, int)
                    or isinstance(second_frame, bool)
                    or not isinstance(second_frame, int)
                ):
                    raise ValueError("bias_window elements must be integers")
                else:
                    bias_start = first_frame
                    bias_end = second_frame
        else:
            pass

        return DecodePresetSpec(
            yield_readout=readout,
            yield_threshold=optional_float(
                overrides, "yield_threshold", self.yield_threshold
            ),
            yield_window=optional_int(overrides, "yield_window", self.yield_window),
            min_user_speech_frames=optional_int(
                overrides, "min_user_speech_frames", self.min_user_speech_frames
            ),
            yield_speech_grace_frames=optional_int(
                overrides,
                "yield_speech_grace_frames",
                self.yield_speech_grace_frames,
            ),
            start_pad_bias=optional_float(
                overrides, "start_pad_bias", self.start_pad_bias
            ),
            bias_window_start_frames=bias_start,
            bias_window_end_frames=bias_end,
            eos_threshold=optional_float(
                overrides, "eos_threshold", self.eos_threshold
            ),
        )

    @classmethod
    def from_mapping(cls, raw_mapping: Mapping[str, JsonValue]) -> DecodePresetSpec:
        return cls().with_overrides(raw_mapping)


DECODE_PRESET_V3 = DecodePresetSpec(
    yield_threshold=0.25,
    min_user_speech_frames=0,
    yield_speech_grace_frames=0,
    bias_window_start_frames=6,
)

DECODE_PRESET_V4_1 = DecodePresetSpec()


@dataclass(frozen=True, kw_only=True)
class AmphionLiveSpec:
    """Unified AmphionLive-1.0 serving manifest loaded from amphionlive.json."""

    model_dir: Path
    model_type: ModelArchitectureType
    hidden_size: int
    vocab_size: int
    pad_token_id: int
    im_start_token_id: int
    im_end_token_id: int
    tool_open_token_id: int
    tool_close_token_id: int
    speech_delay_frames: int = 1
    user_frame_lag: int = 1
    encoder_prime_frames: int = 76
    att_context_size: tuple[int, int] = (56, 1)
    encoder_dim: int = 1024
    fusion_dim: int = 1024
    fusion_window_frames: int = 37
    open_user_norm: bool = False
    yield_audio: YieldAudioSpec | None = None
    fused_call_after_reply: bool = True
    header_frames: int = 0
    decode_preset: DecodePresetSpec = field(default_factory=DecodePresetSpec)
    frontend_contract_sha256: str | None = None

    @property
    def left_context_frames(self) -> int:
        return self.att_context_size[0]

    @property
    def num_lookahead_tokens(self) -> int:
        return self.att_context_size[1]

    @property
    def is_hybrid_backbone(self) -> bool:
        return self.model_type == "qwen3_5_text"

    @property
    def encoder_dir(self) -> Path:
        return self.model_dir / "encoder"

    @property
    def duplex_heads_path(self) -> Path:
        return self.model_dir / DUPLEX_HEADS_FILENAME

    @property
    def frontend_contract_path(self) -> Path:
        return self.model_dir / FRONTEND_CONTRACT_FILENAME

    @classmethod
    def from_model_dir(cls, model_dir: str | Path) -> AmphionLiveSpec:
        resolved_dir = Path(model_dir).expanduser().resolve()
        manifest_path = resolved_dir / AMPHIONLIVE_MANIFEST_FILENAME
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"AmphionLive manifest not found at {manifest_path}"
            )
        else:
            pass
        raw_manifest: JsonValue = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(raw_manifest, dict):
            raise ValueError(f"Expected JSON object in {manifest_path}")
        else:
            pass

        raw_model_type = require_str(raw_manifest, "model_type")
        model_type: ModelArchitectureType
        if raw_model_type == "qwen3_5_text":
            model_type = "qwen3_5_text"
        elif raw_model_type == "qwen3":
            model_type = "qwen3"
        else:
            raise ValueError(
                f"Unsupported AmphionLive model_type {raw_model_type!r}; "
                f"expected one of {SUPPORTED_BACKBONE_MODEL_TYPES}"
            )

        raw_att_context = raw_manifest.get(
            "att_context_size", list(cls.att_context_size)
        )
        if not isinstance(raw_att_context, list) or len(raw_att_context) != 2:
            raise ValueError("att_context_size must be a 2-element list of integers")
        else:
            left_context, right_context = raw_att_context[0], raw_att_context[1]
            if (
                isinstance(left_context, bool)
                or not isinstance(left_context, int)
                or isinstance(right_context, bool)
                or not isinstance(right_context, int)
            ):
                raise ValueError("att_context_size elements must be integers")
            else:
                att_context_size = (left_context, right_context)

        raw_yield_config = raw_manifest.get("yield_audio_config")
        yield_audio_banded = optional_bool(
            raw_manifest, "yield_audio_banded", YieldAudioSpec.banded
        )
        if raw_yield_config is None:
            yield_audio: YieldAudioSpec | None = None
        elif isinstance(raw_yield_config, Mapping):
            yield_audio = YieldAudioSpec.from_mapping(
                raw_yield_config, banded=yield_audio_banded
            )
        else:
            raise ValueError("yield_audio_config must be a JSON object or null")

        raw_decode_preset = raw_manifest.get("decode_preset")
        default_preset = (
            DECODE_PRESET_V4_1
            if yield_audio is not None and yield_audio.null_hidden
            else DECODE_PRESET_V3
        )
        if raw_decode_preset is None:
            decode_preset = default_preset
        elif isinstance(raw_decode_preset, Mapping):
            decode_preset = default_preset.with_overrides(raw_decode_preset)
        else:
            raise ValueError("decode_preset must be a JSON object or null")

        raw_contract_hash = raw_manifest.get("frontend_contract_sha256")
        if raw_contract_hash is None:
            frontend_contract_sha256: str | None = None
        elif isinstance(raw_contract_hash, str):
            frontend_contract_sha256 = raw_contract_hash
        else:
            raise ValueError("frontend_contract_sha256 must be a string or null")

        return cls(
            model_dir=resolved_dir,
            model_type=model_type,
            hidden_size=require_int(raw_manifest, "hidden_size"),
            vocab_size=require_int(raw_manifest, "vocab_size"),
            pad_token_id=require_int(raw_manifest, "pad_id"),
            im_start_token_id=require_int(raw_manifest, "im_start_id"),
            im_end_token_id=require_int(raw_manifest, "im_end_id"),
            tool_open_token_id=require_int(raw_manifest, "tool_open_id"),
            tool_close_token_id=require_int(raw_manifest, "tool_close_id"),
            speech_delay_frames=optional_int(
                raw_manifest, "speech_delay_frames", cls.speech_delay_frames
            ),
            user_frame_lag=optional_int(
                raw_manifest, "user_frame_lag", cls.user_frame_lag
            ),
            encoder_prime_frames=optional_int(
                raw_manifest, "encoder_prime_frames", cls.encoder_prime_frames
            ),
            att_context_size=att_context_size,
            encoder_dim=optional_int(raw_manifest, "encoder_dim", cls.encoder_dim),
            fusion_dim=optional_int(raw_manifest, "fusion_dim", cls.fusion_dim),
            fusion_window_frames=optional_int(
                raw_manifest, "fusion_window_frames", cls.fusion_window_frames
            ),
            open_user_norm=optional_bool(
                raw_manifest, "open_user_norm", cls.open_user_norm
            ),
            yield_audio=yield_audio,
            fused_call_after_reply=optional_bool(
                raw_manifest, "fused_call_after_reply", cls.fused_call_after_reply
            ),
            header_frames=optional_int(
                raw_manifest, "header_frames", cls.header_frames
            ),
            decode_preset=decode_preset,
            frontend_contract_sha256=frontend_contract_sha256,
        )


@dataclass(frozen=True, kw_only=True)
class ToolSchemaSpec:
    """Single function tool definition rendered into the chat template."""

    name: str
    description: str
    parameters: JsonObject

    def to_function_schema(self) -> JsonObject:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
        }

    def to_chat_tool(self) -> JsonObject:
        return {
            "type": "function",
            "function": self.to_function_schema(),
        }

    @classmethod
    def from_mapping(cls, raw_mapping: Mapping[str, object]) -> ToolSchemaSpec:
        return cls(
            name=require_str(raw_mapping, "name"),
            description=require_str(raw_mapping, "description"),
            parameters=normalize_json_object(
                raw_mapping.get("parameters"), field_name="parameters"
            ),
        )


@dataclass(frozen=True, kw_only=True)
class DelegateToolOverride:
    """Context-time override for the delegate tool description and required fields."""

    description: str
    required: tuple[str, ...]

    @classmethod
    def from_mapping(cls, raw_mapping: Mapping[str, object]) -> DelegateToolOverride:
        raw_required = raw_mapping.get("required")
        if not isinstance(raw_required, list) or not all(
            isinstance(field_name, str) for field_name in raw_required
        ):
            raise ValueError(
                "delegate_tool_override.required must be a list of strings"
            )
        else:
            pass
        return cls(
            description=require_str(raw_mapping, "description"),
            required=tuple(raw_required),
        )


@dataclass(frozen=True, kw_only=True)
class FrontendContract:
    """Verified training frontend contract loaded from frontend_contract.json."""

    protocol: str
    system_prompt: str
    qa_system_prompt: str
    tool_schemas: tuple[ToolSchemaSpec, ...]
    sha256: str
    qa_sha256: str
    qa_unified_system_prompt: str = ""
    delegate_tool_override: DelegateToolOverride | None = None
    tool_text_rewrites: tuple[tuple[str, str], ...] = ()

    def frontend_tools(self, *, for_context: bool = True) -> list[JsonObject]:
        override = self.delegate_tool_override if for_context else None
        rendered_tools: list[JsonObject] = []
        for schema in self.tool_schemas:
            if override is not None and schema.name == "delegate":
                updated_parameters: JsonObject = dict(schema.parameters)
                updated_parameters["required"] = list(override.required)
                overridden_schema = ToolSchemaSpec(
                    name=schema.name,
                    description=override.description,
                    parameters=updated_parameters,
                )
                rendered_tools.append(overridden_schema.to_chat_tool())
            else:
                rendered_tools.append(schema.to_chat_tool())
        return rendered_tools

    @classmethod
    def from_file(
        cls,
        contract_path: str | Path,
        *,
        expected_sha256: str | None = None,
    ) -> FrontendContract:
        resolved_path = Path(contract_path)
        if not resolved_path.is_file():
            raise FileNotFoundError(f"Frontend contract not found at {resolved_path}")
        else:
            pass
        raw_contract = json.loads(resolved_path.read_text(encoding="utf-8"))
        if not isinstance(raw_contract, dict):
            raise ValueError(f"Expected JSON object in {resolved_path}")
        else:
            pass

        raw_schemas = raw_contract.get("tool_schemas")
        if not isinstance(raw_schemas, list) or not all(
            isinstance(schema, Mapping) for schema in raw_schemas
        ):
            raise ValueError(f"{resolved_path}: tool_schemas must be a list of objects")
        else:
            tool_schemas = tuple(
                ToolSchemaSpec.from_mapping(schema) for schema in raw_schemas
            )

        raw_override = raw_contract.get("delegate_tool_override")
        if raw_override is None:
            delegate_override: DelegateToolOverride | None = None
        elif isinstance(raw_override, Mapping):
            delegate_override = DelegateToolOverride.from_mapping(raw_override)
        else:
            raise ValueError(
                f"{resolved_path}: delegate_tool_override must be an object or null"
            )

        raw_rewrites = raw_contract.get("tool_text_rewrites", [])
        if not isinstance(raw_rewrites, list):
            raise ValueError(f"{resolved_path}: tool_text_rewrites must be a list")
        else:
            rewrites: list[tuple[str, str]] = []
            for pair in raw_rewrites:
                if (
                    not isinstance(pair, list)
                    or len(pair) != 2
                    or not isinstance(pair[0], str)
                    or not isinstance(pair[1], str)
                ):
                    raise ValueError(
                        f"{resolved_path}: tool_text_rewrites entries must be [old, new] strings"
                    )
                else:
                    rewrites.append((pair[0], pair[1]))

        qa_system_prompt = require_str(raw_contract, "qa_system_prompt")
        contract = cls(
            protocol=optional_str(raw_contract, "protocol", "duplex_v5"),
            system_prompt=require_str(raw_contract, "system_prompt"),
            qa_system_prompt=qa_system_prompt,
            qa_unified_system_prompt=optional_str(
                raw_contract, "qa_unified_system_prompt", qa_system_prompt
            ),
            tool_schemas=tool_schemas,
            sha256=require_str(raw_contract, "sha256"),
            qa_sha256=require_str(raw_contract, "qa_sha256"),
            delegate_tool_override=delegate_override,
            tool_text_rewrites=tuple(rewrites),
        )
        serialized_tools = json.dumps(
            contract.frontend_tools(for_context=False),
            separators=(",", ":"),
            ensure_ascii=False,
        )
        computed_sha256 = hashlib.sha256(
            f"{contract.system_prompt}\n{serialized_tools}".encode("utf-8")
        ).hexdigest()
        if computed_sha256 != contract.sha256:
            raise ValueError(
                f"{resolved_path}: prompt and tools hash to {computed_sha256}, "
                f"expected {contract.sha256}"
            )
        else:
            pass
        computed_qa_sha256 = hashlib.sha256(
            contract.qa_system_prompt.encode("utf-8")
        ).hexdigest()
        if computed_qa_sha256 != contract.qa_sha256:
            raise ValueError(
                f"{resolved_path}: qa_system_prompt hashes to {computed_qa_sha256}, "
                f"expected {contract.qa_sha256}"
            )
        else:
            pass
        if expected_sha256 is not None and contract.sha256 != expected_sha256:
            raise ValueError(
                f"{resolved_path}: contract hash {contract.sha256} does not match "
                f"manifest hash {expected_sha256}"
            )
        else:
            pass
        return contract


@dataclass(frozen=True, kw_only=True)
class SessionToolSelection:
    """Session-specific tool schemas paired with excluded contract tool names."""

    tools: tuple[ToolSchemaSpec, ...] = ()
    without: frozenset[str] = field(default_factory=frozenset)


@dataclass(frozen=True, kw_only=True)
class SessionPromptContext:
    """Resolved per-session system text, tool selection, and normalized memories."""

    system_text: str
    tool_selection: SessionToolSelection
    memories: tuple[str, ...]


def format_saved_memories(notes: Sequence[str]) -> str:
    """Format saved memory lines appended to the delegation system prompt."""
    normalized_notes = [" ".join(note.split()) for note in notes if note.strip()]
    if not normalized_notes:
        return ""
    else:
        bullet_lines = "\n".join(f"- {note}" for note in normalized_notes)
        return f"Saved memories:\n{bullet_lines}"


def format_frontend_system_text(
    system_prompt: str,
    memories: Sequence[str] = (),
) -> str:
    """Render the contract delegation prompt with optional saved memories."""
    memories_block = format_saved_memories(memories)
    if memories_block:
        return f"{system_prompt}\n\n{memories_block}"
    else:
        return system_prompt


def parse_session_tools(
    raw_tools: object,
    contract: FrontendContract,
) -> tuple[ToolSchemaSpec, ...]:
    """Validate and rewrite client-declared session tools against a contract."""
    if raw_tools is None:
        return ()
    elif not isinstance(raw_tools, list):
        raise ValueError(
            "session_tools must be a list of {name, description, parameters} objects"
        )
    else:
        pass

    parsed_tools: list[ToolSchemaSpec] = []
    for raw_tool in raw_tools:
        if not isinstance(raw_tool, Mapping):
            raise ValueError(
                "session_tools entries must be {name, description, parameters} objects"
            )
        else:
            parsed_tools.append(ToolSchemaSpec.from_mapping(raw_tool))

    reserved_names = {schema.name for schema in contract.tool_schemas}
    declared_names = [tool.name for tool in parsed_tools]
    if len(set(declared_names)) != len(declared_names) or (
        reserved_names & set(declared_names)
    ):
        raise ValueError(
            f"session_tools names must be unique and not in {sorted(reserved_names)}"
        )
    else:
        pass

    if parsed_tools and contract.tool_text_rewrites:
        serialized = json.dumps(
            [tool.to_function_schema() for tool in parsed_tools],
            ensure_ascii=False,
        )
        for old_text, new_text in contract.tool_text_rewrites:
            serialized = serialized.replace(old_text, new_text)
        rewritten_raw = json.loads(serialized)
        assert isinstance(rewritten_raw, list)
        parsed_tools = [ToolSchemaSpec.from_mapping(entry) for entry in rewritten_raw]
    else:
        pass
    return tuple(parsed_tools)


def load_optional_string_mapping(path: Path) -> dict[str, str]:
    if not path.is_file():
        return {}
    else:
        raw_mapping = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw_mapping, dict) or not all(
            isinstance(field_key, str) and isinstance(field_value, str)
            for field_key, field_value in raw_mapping.items()
        ):
            raise ValueError(f"{path}: expected JSON object mapping strings to strings")
        else:
            return dict(raw_mapping)


class SessionPromptLayout:
    """Chat-template prompt builder shared across Qwen3.5 9B and Qwen3 4B/1.7B."""

    def __init__(
        self,
        tokenizer: ChatTemplateTokenizer,
        contract: FrontendContract,
        *,
        assistant_instructions: str = "",
        qa_assistant_prompt: bool = False,
        memory_tool: bool | None = None,
        prompt_profile: PromptProfile = "9b_reproduction",
        chinese_system_prompts: Mapping[str, str] | None = None,
        delegation_prompts_v5_1: Mapping[PromptLanguage, str] | None = None,
    ) -> None:
        if len(assistant_instructions) > MAX_ASSISTANT_INSTRUCTIONS_CHARS:
            raise ValueError(
                f"assistant_instructions must be at most {MAX_ASSISTANT_INSTRUCTIONS_CHARS} characters"
            )
        else:
            pass
        self.tokenizer: ChatTemplateTokenizer = tokenizer
        self.contract: FrontendContract = contract
        self.assistant_instructions: str = assistant_instructions.strip()
        self.qa_assistant_prompt: bool = bool(qa_assistant_prompt)
        self.prompt_profile: PromptProfile = prompt_profile
        training = prompt_profile == "training"
        self.suppress_memory_calls: bool = training and not memory_tool
        self.display_only_memory: bool = training and memory_tool is None
        self.frontend_tools: list[JsonObject] = [
            tool
            for tool in contract.frontend_tools(for_context=not training)
            if memory_tool
            or self.display_only_memory
            or (
                isinstance(tool["function"], dict)
                and tool["function"].get("name") != "memory"
            )
        ]
        self.delegate_mode: str | None = (
            "steer"
            if not training and contract.delegate_tool_override is not None
            else None
        )
        self.chinese_system_prompts: dict[str, str] = {
            **DEFAULT_CHINESE_SYSTEM_PROMPTS,
            **(dict(chinese_system_prompts) if chinese_system_prompts else {}),
        }
        self.delegation_prompts_v5_1: dict[PromptLanguage, str] = {
            **DEFAULT_V5_1_DELEGATION_PROMPTS,
            **(dict(delegation_prompts_v5_1) if delegation_prompts_v5_1 else {}),
        }

        rendered_probe = tokenizer.apply_chat_template(
            [
                {"role": "user", "content": "U"},
                {"role": "assistant", "content": "A"},
            ],
            tokenize=False,
            enable_thinking=False,
        )
        assistant_section = rendered_probe.split("<|im_end|>", 1)[1]
        reply_header, reply_tail = assistant_section.split("A", 1)
        if not reply_header.startswith(
            "<|im_start|>assistant"
        ) or not reply_tail.startswith("<|im_end|>"):
            raise ValueError(f"Unexpected chat template layout: {rendered_probe!r}")
        else:
            pass
        self.header_ids: list[int] = self.encode_text(reply_header)
        self.im_end_token_id: int = int(tokenizer.convert_tokens_to_ids("<|im_end|>"))

    @classmethod
    def from_spec(
        cls,
        tokenizer: ChatTemplateTokenizer,
        spec: AmphionLiveSpec,
        *,
        assistant_instructions: str = "",
        qa_assistant_prompt: bool = False,
        memory_tool: bool | None = None,
    ) -> SessionPromptLayout:
        contract = FrontendContract.from_file(
            spec.frontend_contract_path,
            expected_sha256=spec.frontend_contract_sha256,
        )
        backbone_config_path = spec.model_dir / "config.json"
        if contract.sha256 == V5_1_CONTRACT_SHA256 and backbone_config_path.is_file():
            backbone_config = json.loads(
                backbone_config_path.read_text(encoding="utf-8")
            )
            checkpoint = (
                backbone_config.get("model_type"),
                backbone_config.get("vocab_size"),
                backbone_config.get("hidden_size"),
                backbone_config.get("num_hidden_layers"),
                backbone_config.get("intermediate_size"),
            )
            prompt_profile = CHECKPOINT_PROMPT_PROFILES.get(
                checkpoint, "9b_reproduction"
            )
        else:
            prompt_profile = "9b_reproduction"
        chinese_prompts = load_optional_string_mapping(
            spec.model_dir / CHINESE_PROMPTS_FILENAME
        )
        raw_delegation = load_optional_string_mapping(
            spec.model_dir / DELEGATION_PROMPTS_V5_1_FILENAME
        )
        delegation_overrides: dict[PromptLanguage, str] = {}
        if "en" in raw_delegation:
            delegation_overrides["en"] = raw_delegation["en"]
        else:
            pass
        if "zh" in raw_delegation:
            delegation_overrides["zh"] = raw_delegation["zh"]
        else:
            pass
        return cls(
            tokenizer=tokenizer,
            contract=contract,
            assistant_instructions=assistant_instructions,
            qa_assistant_prompt=qa_assistant_prompt,
            memory_tool=memory_tool,
            prompt_profile=prompt_profile,
            chinese_system_prompts=chinese_prompts,
            delegation_prompts_v5_1=delegation_overrides,
        )

    def encode_text(self, text: str) -> list[int]:
        return list(self.tokenizer(text, add_special_tokens=False).input_ids)

    def system_text(
        self,
        mode: SessionMode,
        memories: Sequence[str] = (),
        *,
        language: PromptLanguage = "en",
        account_instructions: str = "",
        instructions: str = "",
        base_prompt: bool = True,
        without_delegate: bool = False,
    ) -> str:
        """Render the system prompt for a session mode, language, and operator instructions."""
        if instructions and not base_prompt:
            return instructions
        elif instructions and mode == "delegation" and not without_delegate:
            return f"{self.contract.system_prompt}\n\n{instructions}"
        else:
            pass

        if language not in SUPPORTED_PROMPT_LANGUAGES:
            raise ValueError(
                f"prompt_language must be one of {SUPPORTED_PROMPT_LANGUAGES}"
            )
        else:
            pass

        use_qa_prompt = mode == "qa" and (
            bool(instructions) or not self.qa_assistant_prompt
        )
        if use_qa_prompt:
            base_text = self.contract.qa_system_prompt
        elif mode == "delegation" and without_delegate:
            base_text = (
                self.contract.qa_unified_system_prompt or self.contract.qa_system_prompt
            )
        elif (
            mode == "delegation"
            and self.prompt_profile == "9b_reproduction"
            and self.contract.protocol == "duplex_v5_1"
        ):
            base_text = self.delegation_prompts_v5_1[language]
        else:
            base_text = self.contract.system_prompt

        if self.prompt_profile == "training" and language == "zh":
            base_text = self.chinese_system_prompts.get(base_text, base_text)
        else:
            pass
        if instructions:
            return f"{base_text}\n\n{instructions}" if base_text else instructions
        elif not use_qa_prompt and not self.suppress_memory_calls:
            base_text = format_frontend_system_text(base_text, memories)
        else:
            pass

        guideline_parts = [
            part for part in (self.assistant_instructions, account_instructions) if part
        ]
        if guideline_parts:
            guidelines = "\n\n".join(guideline_parts)
            return f"{base_text}\n\nConversation guidelines:\n{guidelines}"
        else:
            return base_text

    def tool_block(
        self,
        tools: bool | SessionToolSelection = True,
    ) -> list[JsonObject] | None:
        """Build the tool schema list passed to apply_chat_template."""
        if isinstance(tools, SessionToolSelection):
            contract_tools = [
                tool
                for tool in self.frontend_tools
                if isinstance(tool["function"], dict)
                and tool["function"].get("name") not in tools.without
            ]
            session_entries = [tool.to_chat_tool() for tool in tools.tools]
            return contract_tools + session_entries
        elif tools:
            return list(self.frontend_tools)
        elif self.qa_assistant_prompt:
            memory_only = [
                tool
                for tool in self.frontend_tools
                if isinstance(tool["function"], dict)
                and tool["function"].get("name") == "memory"
            ]
            return memory_only if memory_only else None
        else:
            return None

    def system_token_ids(
        self,
        text: str,
        tools: bool | SessionToolSelection = True,
    ) -> list[int]:
        rendered = self.tokenizer.apply_chat_template(
            [{"role": "system", "content": text}],
            tools=self.tool_block(tools),
            tokenize=False,
            enable_thinking=False,
        )
        return self.encode_text(rendered)

    def message_token_ids(self, role: str, text: str) -> list[int]:
        return self.encode_text(f"<|im_start|>{role}\n{text}<|im_end|>")

    def build_session_context(
        self,
        session_params: Mapping[str, object],
        *,
        mode: SessionMode,
        language: PromptLanguage = "en",
        memories: Sequence[str] = (),
        account_instructions: str = "",
    ) -> SessionPromptContext:
        """Resolve per-session prompt text, tool overrides, and memories from open params."""
        raw_instructions = session_params.get("instructions", "")
        if raw_instructions is None:
            instructions = ""
        elif (
            isinstance(raw_instructions, str)
            and len(raw_instructions) <= MAX_SESSION_INSTRUCTIONS_CHARS
        ):
            instructions = raw_instructions.strip()
        else:
            raise ValueError(
                f"instructions must be text of at most {MAX_SESSION_INSTRUCTIONS_CHARS} characters"
            )

        raw_base_prompt = session_params.get("base_prompt", True)
        if not isinstance(raw_base_prompt, bool) or (
            not raw_base_prompt and not instructions
        ):
            raise ValueError("base_prompt=False requires non-empty instructions")
        else:
            base_prompt = raw_base_prompt

        effective_memories: tuple[str, ...] = (
            () if instructions or self.suppress_memory_calls else tuple(memories)
        )
        parsed_tools = parse_session_tools(
            session_params.get("session_tools"), self.contract
        )
        raw_without = session_params.get("without_tools", [])
        contract_tool_names = {schema.name for schema in self.contract.tool_schemas}
        if (
            not isinstance(raw_without, list)
            or any(
                not isinstance(tool_name, str) or tool_name not in contract_tool_names
                for tool_name in raw_without
            )
            or (raw_without and not parsed_tools)
        ):
            raise ValueError(
                "without_tools must name contract tools and accompany session_tools"
            )
        else:
            without_tools = frozenset(raw_without)

        if instructions and self.display_only_memory:
            without_tools = without_tools | {"memory"}
        else:
            pass
        rendered_system = self.system_text(
            mode,
            effective_memories,
            language=language,
            account_instructions=account_instructions,
            instructions=instructions,
            base_prompt=base_prompt,
            without_delegate="delegate" in without_tools,
        )
        return SessionPromptContext(
            system_text=rendered_system,
            tool_selection=SessionToolSelection(
                tools=parsed_tools,
                without=without_tools,
            ),
            memories=effective_memories,
        )
