# SPDX-License-Identifier: Apache-2.0
"""Pipeline and variant configurations for AmphionLive-1.0 full-duplex serving."""

from __future__ import annotations

from typing import ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

from sglang_omni.admission import REQUEST_TO_TOKEN_SLOTS_RESERVED_FOR_RETAINED_KV
from sglang_omni.config.schema import (
    EngineArgs,
    EngineStageConfig,
    FactoryArgs,
    PipelineConfig,
    PlacementConfig,
    StageConfig,
)
from sglang_omni.models.amphionlive.spec import (
    OUTPUT_SAMPLE_RATE_HZ,
    PromptLanguage,
    SessionMode,
    YieldReadoutMode,
)

AMPHIONLIVE_ARCHITECTURE = "AmphionLiveForConditionalGeneration"
AMPHIONLIVE_PACKAGE = "sglang_omni.models.amphionlive"
PERCEPTION_STAGE = "perception"
THINKER_STAGE = "thinker"
TALKER_STAGE = "talker"

DEFAULT_MAX_SESSIONS_9B = 8
DEFAULT_MAX_SESSIONS_4B = 16
DEFAULT_MAX_SESSIONS_1_7B = 24
DEFAULT_ODE_STEPS = 10
DEFAULT_LEAD_TRIM_MS = 160
DEFAULT_COALESCE_MS = 16.0
EXTRA_THINKER_REQUEST_SLOTS = 4
MIN_THINKER_MAX_QUEUED_REQUESTS = 64
DEFAULT_VOICE = "serena"
DEFAULT_MODE: SessionMode = "qa"
DEFAULT_PROMPT_LANGUAGE: PromptLanguage = "en"

PERCEPTION_GPU_MEMORY_FRACTION = 0.10
THINKER_GPU_MEMORY_FRACTION_9B = 0.55
THINKER_GPU_MEMORY_FRACTION_4B = 0.35
THINKER_GPU_MEMORY_FRACTION_1_7B = 0.25
TALKER_GPU_MEMORY_FRACTION_9B = 0.25
TALKER_GPU_MEMORY_FRACTION_4B = 0.38
TALKER_GPU_MEMORY_FRACTION_1_7B = 0.50
TALKER_GPU_MEMORY_FRACTION = TALKER_GPU_MEMORY_FRACTION_9B
FLASH_TTS_OUTPUT_SAMPLE_RATE_HZ = 24000

TalkerBackendKind = Literal["native_dots", "flash_tts"]
QuantizationKind = Literal["awq", "gptq", "fp8", "w4a16"]
OutputSampleRateHz = Literal[24000, 48000]


class AmphionLiveDecodeConfig(BaseModel):
    """Deployment defaults for turn-taking and yield-head decode settings."""

    model_config = ConfigDict(extra="forbid")

    yield_readout: YieldReadoutMode | None = None
    yield_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    yield_window: int | None = Field(default=None, ge=1)
    min_user_speech_frames: int | None = Field(default=None, ge=0)
    yield_speech_grace_frames: int | None = Field(default=None, ge=0)
    start_pad_bias: float | None = None
    bias_window: tuple[int, int] | None = None
    eos_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    replay_barge_in: bool = True

    @model_validator(mode="after")
    def validate_bias_window(self) -> "AmphionLiveDecodeConfig":
        if self.bias_window is not None:
            start_frame, end_frame = self.bias_window
            if start_frame < 0 or end_frame < start_frame:
                raise ValueError(
                    "bias_window must satisfy 0 <= start_frame <= end_frame"
                )
            else:
                pass
        else:
            pass
        return self

    def to_override_dict(self) -> dict[str, JsonValue]:
        """Return non-None decode fields formatted for session request params."""
        overrides: dict[str, JsonValue] = {"replay_barge_in": self.replay_barge_in}
        if self.yield_readout is not None:
            overrides["yield_readout"] = self.yield_readout
        else:
            pass
        if self.yield_threshold is not None:
            overrides["yield_threshold"] = self.yield_threshold
        else:
            pass
        if self.yield_window is not None:
            overrides["yield_window"] = self.yield_window
        else:
            pass
        if self.min_user_speech_frames is not None:
            overrides["min_user_speech_frames"] = self.min_user_speech_frames
        else:
            pass
        if self.yield_speech_grace_frames is not None:
            overrides["yield_speech_grace_frames"] = self.yield_speech_grace_frames
        else:
            pass
        if self.start_pad_bias is not None:
            overrides["start_pad_bias"] = self.start_pad_bias
        else:
            pass
        if self.bias_window is not None:
            overrides["bias_window"] = [self.bias_window[0], self.bias_window[1]]
        else:
            pass
        if self.eos_threshold is not None:
            overrides["eos_threshold"] = self.eos_threshold
        else:
            pass
        return overrides


def build_amphionlive_stages(
    *,
    thinker_gpu_memory_fraction: float,
    talker_gpu_memory_fraction: float = TALKER_GPU_MEMORY_FRACTION_9B,
) -> list[StageConfig]:
    """Create the three-stage Perception -> Thinker -> Talker session pipeline."""
    return [
        StageConfig(
            name=PERCEPTION_STAGE,
            process=PERCEPTION_STAGE,
            gpu=0,
            gpu_memory_fraction=PERCEPTION_GPU_MEMORY_FRACTION,
            factory_path=f"{AMPHIONLIVE_PACKAGE}.perception.create_perception_scheduler",
            factory=FactoryArgs(dtype="float32"),
            next=THINKER_STAGE,
        ),
        EngineStageConfig(
            name=THINKER_STAGE,
            process=THINKER_STAGE,
            gpu=0,
            gpu_memory_fraction=thinker_gpu_memory_fraction,
            factory_path=f"{AMPHIONLIVE_PACKAGE}.thinker.create_thinker_scheduler",
            factory=FactoryArgs(dtype="bfloat16"),
            engine=EngineArgs(enable_torch_compile=False),
            next=TALKER_STAGE,
        ),
        StageConfig(
            name=TALKER_STAGE,
            process=TALKER_STAGE,
            gpu=0,
            gpu_memory_fraction=talker_gpu_memory_fraction,
            factory_path=f"{AMPHIONLIVE_PACKAGE}.talker.create_talker_scheduler",
            factory=FactoryArgs(dtype="bfloat16"),
            terminal=True,
        ),
    ]


def amphionlive_9b_stages_factory() -> list[StageConfig]:
    return build_amphionlive_stages(
        thinker_gpu_memory_fraction=THINKER_GPU_MEMORY_FRACTION_9B,
        talker_gpu_memory_fraction=TALKER_GPU_MEMORY_FRACTION_9B,
    )


def amphionlive_4b_stages_factory() -> list[StageConfig]:
    return build_amphionlive_stages(
        thinker_gpu_memory_fraction=THINKER_GPU_MEMORY_FRACTION_4B,
        talker_gpu_memory_fraction=TALKER_GPU_MEMORY_FRACTION_4B,
    )


def amphionlive_1_7b_stages_factory() -> list[StageConfig]:
    return build_amphionlive_stages(
        thinker_gpu_memory_fraction=THINKER_GPU_MEMORY_FRACTION_1_7B,
        talker_gpu_memory_fraction=TALKER_GPU_MEMORY_FRACTION_1_7B,
    )


class AmphionLivePipelineConfig(PipelineConfig):
    """Native full-duplex pipeline config for AmphionLive-1.0."""

    architecture: ClassVar[str] = AMPHIONLIVE_ARCHITECTURE
    realtime_deployment_factory: ClassVar[str] = (
        f"{AMPHIONLIVE_PACKAGE}.realtime.create_realtime_deployment"
    )
    is_realtime_only: ClassVar[bool] = True
    stage_config_types: ClassVar[dict[str, type[StageConfig]]] = {
        THINKER_STAGE: EngineStageConfig,
    }

    model_path: str
    max_sessions: int = Field(default=DEFAULT_MAX_SESSIONS_9B, ge=1)
    talker_backend: TalkerBackendKind = "native_dots"
    flash_tts_model_path: str | None = None
    ode_steps: int = Field(default=DEFAULT_ODE_STEPS, ge=1, le=50)
    quantization: QuantizationKind | None = None
    idle_pause: bool = False
    default_voice: str = DEFAULT_VOICE
    default_mode: SessionMode = DEFAULT_MODE
    default_prompt_language: PromptLanguage = DEFAULT_PROMPT_LANGUAGE
    output_sample_rate_hz: OutputSampleRateHz = OUTPUT_SAMPLE_RATE_HZ
    lead_trim_ms: int = Field(default=DEFAULT_LEAD_TRIM_MS, ge=0)
    coalesce_ms: float = Field(default=DEFAULT_COALESCE_MS, ge=0.0, le=80.0)
    enable_cuda_graph: bool = True
    decode: AmphionLiveDecodeConfig = Field(default_factory=AmphionLiveDecodeConfig)
    entry_stage: str = PERCEPTION_STAGE
    placement: PlacementConfig = Field(
        default_factory=lambda: PlacementConfig(
            require_memory_fraction_for_colocation=False
        )
    )
    stages: list[StageConfig] = Field(default_factory=amphionlive_9b_stages_factory)

    def stage_factory_kwargs(self, stage_name: str) -> dict[str, JsonValue]:
        if stage_name == PERCEPTION_STAGE:
            return {
                "max_open_sessions": self.max_sessions,
                "idle_pause": self.idle_pause,
                "enable_cuda_graph": self.enable_cuda_graph,
            }
        elif stage_name == THINKER_STAGE:
            extra_slots = max(
                REQUEST_TO_TOKEN_SLOTS_RESERVED_FOR_RETAINED_KV,
                EXTRA_THINKER_REQUEST_SLOTS,
            )
            request_slots = self.max_sessions + extra_slots
            max_queued_requests = max(
                MIN_THINKER_MAX_QUEUED_REQUESTS, self.max_sessions * 8
            )
            server_args_overrides: dict[str, JsonValue] = {
                "max_running_requests": request_slots,
                "max_queued_requests": max_queued_requests,
                "attention_backend": "triton",
                "page_size": 1,
                "disable_radix_cache": True,
                "disable_overlap_schedule": True,
                "chunked_prefill_size": -1,
                "enable_return_hidden_states": True,
                "enable_streaming_session": True,
            }
            if self.quantization is not None:
                server_args_overrides["quantization"] = self.quantization
            else:
                pass
            return {
                "max_open_sessions": self.max_sessions,
                "idle_pause": self.idle_pause,
                "quantization": self.quantization,
                "enable_prefill_cuda_graph": self.enable_cuda_graph,
                "prefill_coalesce_wait_ms": self.coalesce_ms,
                "server_args_overrides": server_args_overrides,
            }
        elif stage_name == TALKER_STAGE:
            return {
                "max_open_sessions": self.max_sessions,
                "talker_backend": self.talker_backend,
                "flash_tts_model_path": self.flash_tts_model_path,
                "ode_steps": self.ode_steps,
                "output_sample_rate_hz": self.output_sample_rate_hz,
                "default_voice": self.default_voice,
                "enable_cuda_graph": self.enable_cuda_graph,
                "lead_trim_ms": self.lead_trim_ms,
            }
        else:
            return dict(super().stage_factory_kwargs(stage_name))


class AmphionLive9BPipelineConfig(AmphionLivePipelineConfig):
    """Flagship AmphionLive-1.0 9B hybrid Qwen3.5 full-duplex configuration."""

    max_sessions: int = Field(default=DEFAULT_MAX_SESSIONS_9B, ge=1)
    stages: list[StageConfig] = Field(default_factory=amphionlive_9b_stages_factory)


class AmphionLive4BPipelineConfig(AmphionLivePipelineConfig):
    """Edge-tier AmphionLive-1.0 4B Qwen3 full-duplex configuration."""

    max_sessions: int = Field(default=DEFAULT_MAX_SESSIONS_4B, ge=1)
    stages: list[StageConfig] = Field(default_factory=amphionlive_4b_stages_factory)


class AmphionLive17BPipelineConfig(AmphionLivePipelineConfig):
    """Lightweight AmphionLive-1.0 1.7B Qwen3 full-duplex configuration."""

    max_sessions: int = Field(default=DEFAULT_MAX_SESSIONS_1_7B, ge=1)
    stages: list[StageConfig] = Field(default_factory=amphionlive_1_7b_stages_factory)


class AmphionLiveFlashTTSPipelineConfig(AmphionLivePipelineConfig):
    """AmphionLive configuration pairing Thinker with a pluggable Flash TTS backend."""

    talker_backend: TalkerBackendKind = "flash_tts"
    output_sample_rate_hz: OutputSampleRateHz = FLASH_TTS_OUTPUT_SAMPLE_RATE_HZ


EntryClass = AmphionLivePipelineConfig
Variants: dict[str, type[AmphionLivePipelineConfig]] = {
    "9b": AmphionLive9BPipelineConfig,
    "4b": AmphionLive4BPipelineConfig,
    "1_7b": AmphionLive17BPipelineConfig,
    "flash_tts": AmphionLiveFlashTTSPipelineConfig,
}

__all__ = [
    "AMPHIONLIVE_ARCHITECTURE",
    "AmphionLive17BPipelineConfig",
    "AmphionLive4BPipelineConfig",
    "AmphionLive9BPipelineConfig",
    "AmphionLiveDecodeConfig",
    "AmphionLiveFlashTTSPipelineConfig",
    "AmphionLivePipelineConfig",
    "EntryClass",
    "PERCEPTION_STAGE",
    "TALKER_STAGE",
    "THINKER_STAGE",
    "Variants",
]
