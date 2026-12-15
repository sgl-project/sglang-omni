# SPDX-License-Identifier: Apache-2.0
"""AmphionLive model manifest, audio yield settings and decode presets."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import field, fields, replace
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, StrictBool, StrictFloat, StrictInt, TypeAdapter
from pydantic.dataclasses import dataclass

from sglang_omni.models.amphionlive.json_fields import read_bool
from sglang_omni.utils.json import JsonValue

BIAS_WINDOW = TypeAdapter(tuple[StrictInt, StrictInt])
DEFAULT_MAX_PATCHES = 500
DEFAULT_YIELD_AUDIO_BANDED = True

AMPHIONLIVE_MANIFEST_FILENAME = "amphionlive.json"
FRONTEND_CONTRACT_FILENAME = "frontend_contract.json"
DUPLEX_HEADS_FILENAME = "duplex_heads.safetensors"

ModelArchitectureType = Literal["qwen3_5_text", "qwen3"]
YieldReadoutMode = Literal["real", "null", "either"]

SUPPORTED_BACKBONE_MODEL_TYPES: tuple[ModelArchitectureType, ...] = (
    "qwen3_5_text",
    "qwen3",
)


@dataclass(frozen=True, kw_only=True)
class YieldAudioSpec:
    """Architecture parameters for CausalAudioYieldHead."""

    audio_dim: StrictInt = 1024
    dim: StrictInt = 1024
    window_frames: StrictInt = 37
    num_layers: StrictInt = 4
    num_heads: StrictInt = 8
    ffn_mult: StrictInt = 4
    null_hidden: StrictBool = True
    banded: StrictBool = DEFAULT_YIELD_AUDIO_BANDED


@dataclass(frozen=True, kw_only=True)
class DecodePresetSpec:
    """Turn-taking and yield-head decode thresholds for a checkpoint family."""

    yield_readout: YieldReadoutMode = "real"
    yield_threshold: StrictFloat = 0.03
    yield_window: StrictInt = 3
    min_user_speech_frames: StrictInt = 3
    yield_speech_grace_frames: StrictInt = 3
    start_pad_bias: StrictFloat = -1.5
    bias_window_start_frames: StrictInt = 10
    bias_window_end_frames: StrictInt = 38
    eos_threshold: StrictFloat = 0.8

    @property
    def bias_window(self) -> tuple[int, int]:
        return (self.bias_window_start_frames, self.bias_window_end_frames)

    def with_overrides(self, overrides: Mapping[str, JsonValue]) -> DecodePresetSpec:
        updates = {
            setting.name: overrides[setting.name]
            for setting in fields(self)
            if setting.name
            not in ("bias_window_start_frames", "bias_window_end_frames")
            and overrides.get(setting.name) is not None
        }
        window = overrides.get("bias_window")
        if window is not None:
            start, end = BIAS_WINDOW.validate_python(window)
            updates.update(bias_window_start_frames=start, bias_window_end_frames=end)
        else:
            pass
        return replace(self, **updates)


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
    hidden_size: StrictInt
    vocab_size: StrictInt
    pad_token_id: Annotated[StrictInt, Field(validation_alias="pad_id")]
    im_start_token_id: Annotated[StrictInt, Field(validation_alias="im_start_id")]
    im_end_token_id: Annotated[StrictInt, Field(validation_alias="im_end_id")]
    tool_open_token_id: Annotated[StrictInt, Field(validation_alias="tool_open_id")]
    tool_close_token_id: Annotated[StrictInt, Field(validation_alias="tool_close_id")]
    speech_delay_frames: StrictInt = 1
    user_frame_lag: StrictInt = 1
    encoder_prime_frames: StrictInt = 76
    att_context_size: tuple[StrictInt, StrictInt] = (56, 1)
    encoder_dim: StrictInt = 1024
    fusion_dim: StrictInt = 1024
    fusion_window_frames: StrictInt = 37
    open_user_norm: StrictBool = False
    yield_audio: YieldAudioSpec | None = None
    fused_call_after_reply: StrictBool = True
    header_frames: StrictInt = 0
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
        manifest: JsonValue = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            raise ValueError(f"Expected JSON object in {manifest_path}")
        else:
            pass

        banded = read_bool(manifest, "yield_audio_banded", YieldAudioSpec.banded)
        audio_config = manifest.get("yield_audio_config")
        if audio_config is None:
            yield_audio = None
        elif isinstance(audio_config, dict):
            audio_settings = {
                setting_name: setting_value
                for setting_name, setting_value in audio_config.items()
                if setting_value is not None
            }
            audio_settings["banded"] = banded
            yield_audio = YieldAudioSpec(**audio_settings)
        else:
            raise ValueError("yield_audio_config must be a JSON object or null")

        preset = (
            DECODE_PRESET_V4_1
            if yield_audio and yield_audio.null_hidden
            else DECODE_PRESET_V3
        )
        overrides = manifest.get("decode_preset")
        if isinstance(overrides, dict):
            preset = preset.with_overrides(overrides)
        elif overrides is not None:
            raise ValueError("decode_preset must be a JSON object or null")
        else:
            pass

        settings = {
            setting_name: setting_value
            for setting_name, setting_value in manifest.items()
            if setting_value is not None or setting_name == "att_context_size"
        }
        settings.update(
            model_dir=resolved_dir, yield_audio=yield_audio, decode_preset=preset
        )
        return cls(**settings)
