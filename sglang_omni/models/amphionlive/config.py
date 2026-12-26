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
    SessionControlEdgeConfig,
    SessionNodeConfig,
    StageConfig,
)
from sglang_omni.models.amphionlive.frame_payloads import (
    AMPHIONLIVE_OUTPUT_FORMAT,
    MAX_SPEECH_GRACE_FRAMES,
    OUTPUT_SAMPLE_RATE_HZ,
    TALKER_SPEAKING_CONTROL_TYPE,
)
from sglang_omni.models.amphionlive.prompt_layout import SessionMode
from sglang_omni.models.amphionlive.prompt_profiles import PromptLanguage
from sglang_omni.models.amphionlive.spec import DEFAULT_MAX_PATCHES, YieldReadoutMode
from sglang_omni.proto.streams import INTERRUPT

AMPHIONLIVE_ARCHITECTURE = "AmphionLiveForConditionalGeneration"
AMPHIONLIVE_PACKAGE = "sglang_omni.models.amphionlive"
PERCEPTION_STAGE = "perception"
THINKER_STAGE = "thinker"
TALKER_STAGE = "talker"
FRAME_OUTPUT_STAGE = "frame_out"
VOCODER_STAGE = "vocoder"
SPEECH_FRAME_FORMAT = "amphionlive.frame"
TOOL_REJECTION_FORMAT = "amphionlive.tool_rejected"

DEFAULT_MAX_SESSIONS = 1
DEFAULT_ODE_STEPS = 10
DEFAULT_DIT_PATCH_CAPACITY = 128
DEFAULT_ENABLE_CUDA_GRAPH = True
DEFAULT_IDLE_PAUSE = False
DEFAULT_LEAD_TRIM_MS = 160
DEFAULT_COALESCE_MS = 10.0
EXTRA_THINKER_REQUEST_SLOTS = max(REQUEST_TO_TOKEN_SLOTS_RESERVED_FOR_RETAINED_KV, 4)
MIN_THINKER_MAX_QUEUED_REQUESTS = 64
QUEUED_REQUESTS_PER_SESSION = 8
DEFAULT_VOICE = "serena"
DEFAULT_MODE: SessionMode = "qa"
DEFAULT_PROMPT_LANGUAGE: PromptLanguage = "en"

# note (bianyutong): The three processes share one GPU and reserve at least 10% outside their combined memory budgets.
PERCEPTION_GPU_MEMORY_FRACTION = 0.10
THINKER_GPU_MEMORY_FRACTION_9B = 0.55
THINKER_GPU_MEMORY_FRACTION_4B = 0.35
THINKER_GPU_MEMORY_FRACTION_1_7B = 0.25
TALKER_GPU_MEMORY_FRACTION_9B = 0.25
TALKER_GPU_MEMORY_FRACTION_4B = 0.38
TALKER_GPU_MEMORY_FRACTION_1_7B = 0.50

QuantizationKind = Literal["awq", "gptq", "fp8", "w4a16"]
OutputSampleRateHz = Literal[48000]


def thinker_server_defaults(
    max_open_sessions: int, quantization: QuantizationKind | None = None
) -> dict[str, str | int | bool]:
    defaults: dict[str, str | int | bool] = {
        "max_running_requests": max_open_sessions + EXTRA_THINKER_REQUEST_SLOTS,
        "attention_backend": "triton",
        "page_size": 1,
        "disable_radix_cache": True,
        "disable_overlap_schedule": True,
        "chunked_prefill_size": -1,
        "enable_return_hidden_states": True,
        "enable_streaming_session": True,
    }
    if quantization is not None:
        defaults["quantization"] = quantization
    else:
        pass
    return defaults


class AmphionLiveWindow(BaseModel):
    """Opt-in token watermarks for the hybrid Thinker."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    sliding_window_mode: Literal["off", "basic"] = "off"
    window_high_tokens: int = Field(default=12288, ge=1)
    window_low_tokens: int = Field(default=8192, ge=1)

    @model_validator(mode="after")
    def validate_watermarks(self) -> AmphionLiveWindow:
        if self.window_low_tokens >= self.window_high_tokens:
            raise ValueError("window_low_tokens must be less than window_high_tokens")
        else:
            return self


class AmphionLiveDecodeConfig(BaseModel):
    """Deployment defaults for turn-taking and yield-head decode settings."""

    model_config = ConfigDict(extra="forbid")

    yield_readout: YieldReadoutMode | None = None
    yield_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    yield_window: int | None = Field(default=None, ge=1)
    min_user_speech_frames: int | None = Field(default=None, ge=0)
    yield_speech_grace_frames: int | None = Field(
        default=None, ge=0, le=MAX_SPEECH_GRACE_FRAMES
    )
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


def build_amphionlive_stages(
    *,
    thinker_gpu_memory_fraction: float,
    talker_gpu_memory_fraction: float,
) -> list[StageConfig]:
    """Separate input acknowledgement from reply synthesis across three processes."""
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
            factory_path=f"{AMPHIONLIVE_PACKAGE}.engine_builder.create_thinker_scheduler",
            factory=FactoryArgs(dtype="bfloat16"),
            engine=EngineArgs(enable_torch_compile=False),
            next=FRAME_OUTPUT_STAGE,
        ),
        StageConfig(
            name=FRAME_OUTPUT_STAGE,
            process=THINKER_STAGE,
            factory_path=f"{AMPHIONLIVE_PACKAGE}.frame_out.create_frame_output",
            terminal=True,
        ),
        EngineStageConfig(
            name=TALKER_STAGE,
            process=TALKER_STAGE,
            gpu=0,
            gpu_memory_fraction=talker_gpu_memory_fraction,
            factory_path=f"{AMPHIONLIVE_PACKAGE}.talker_engine.create_speech_engine",
            factory=FactoryArgs(dtype="bfloat16"),
            next=VOCODER_STAGE,
            stream_to=[VOCODER_STAGE],
        ),
        StageConfig(
            name=VOCODER_STAGE,
            process=TALKER_STAGE,
            gpu=0,
            factory_path=f"{AMPHIONLIVE_PACKAGE}.vocoder.create_speech_vocoder",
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
        TALKER_STAGE: EngineStageConfig,
    }
    session_nodes: dict[str, SessionNodeConfig] = {
        "input_route": SessionNodeConfig(
            stages=[PERCEPTION_STAGE, THINKER_STAGE, FRAME_OUTPUT_STAGE],
            inputs=[
                "input",
                SessionControlEdgeConfig(
                    kind="control", source="input", event=TALKER_SPEAKING_CONTROL_TYPE
                ),
            ],
        ),
        "speech": SessionNodeConfig(
            stages=[TALKER_STAGE, VOCODER_STAGE],
            inputs=[
                f"input_route:{SPEECH_FRAME_FORMAT}",
                SessionControlEdgeConfig(
                    kind="control", source="input_route", event=INTERRUPT, preempt=True
                ),
            ],
        ),
    }
    session_publish: dict[str, list[str]] = {
        "input_route": [TOOL_REJECTION_FORMAT],
        "speech": [AMPHIONLIVE_OUTPUT_FORMAT],
    }

    model_path: str
    mps: Literal["off", "on", "auto"] = "auto"
    max_sessions: int = Field(default=DEFAULT_MAX_SESSIONS, ge=1)
    ode_steps: int = Field(default=DEFAULT_ODE_STEPS, ge=1, le=50)
    dit_patch_capacity: int = Field(
        default=DEFAULT_DIT_PATCH_CAPACITY, strict=True, ge=1, le=DEFAULT_MAX_PATCHES
    )
    quantization: QuantizationKind | None = None
    idle_pause: bool = DEFAULT_IDLE_PAUSE
    default_voice: str = DEFAULT_VOICE
    default_mode: SessionMode = DEFAULT_MODE
    default_prompt_language: PromptLanguage = DEFAULT_PROMPT_LANGUAGE
    output_sample_rate_hz: OutputSampleRateHz = OUTPUT_SAMPLE_RATE_HZ
    lead_trim_ms: int = Field(default=DEFAULT_LEAD_TRIM_MS, ge=0)
    coalesce_ms: float = Field(default=DEFAULT_COALESCE_MS, ge=0.0, le=80.0)
    enable_cuda_graph: bool = DEFAULT_ENABLE_CUDA_GRAPH
    enable_incremental_audio_vae: bool = True
    window: AmphionLiveWindow = Field(default_factory=AmphionLiveWindow)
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
                "enable_cuda_graph": self.enable_cuda_graph,
            }
        elif stage_name == THINKER_STAGE:
            server_args_overrides = thinker_server_defaults(self.max_sessions)
            server_args_overrides["max_queued_requests"] = max(
                MIN_THINKER_MAX_QUEUED_REQUESTS,
                self.max_sessions * QUEUED_REQUESTS_PER_SESSION,
            )
            return {
                "max_open_sessions": self.max_sessions,
                "quantization": self.quantization,
                "enable_prefill_cuda_graph": self.enable_cuda_graph,
                "prefill_coalesce_wait_ms": self.coalesce_ms,
                **self.window.model_dump(),
                "server_args_overrides": server_args_overrides,
            }
        elif stage_name == FRAME_OUTPUT_STAGE:
            return {"max_open_sessions": self.max_sessions}
        elif stage_name == VOCODER_STAGE:
            return {
                "max_open_sessions": self.max_sessions,
                "enable_cuda_graph": self.enable_cuda_graph,
                "output_sample_rate_hz": self.output_sample_rate_hz,
                "enable_incremental_audio_vae": self.enable_incremental_audio_vae,
                "lead_trim_ms": self.lead_trim_ms,
            }
        elif stage_name == TALKER_STAGE:
            return {
                "max_open_sessions": self.max_sessions,
                "ode_steps": self.ode_steps,
                "dit_patch_capacity": self.dit_patch_capacity,
                "default_voice": self.default_voice,
                "enable_cuda_graph": self.enable_cuda_graph,
                "eos_threshold": self.decode.eos_threshold,
            }
        else:
            return dict(super().stage_factory_kwargs(stage_name))


class AmphionLive9BPipelineConfig(AmphionLivePipelineConfig):
    """Flagship AmphionLive-1.0 9B hybrid Qwen3.5 full-duplex configuration."""

    stages: list[StageConfig] = Field(default_factory=amphionlive_9b_stages_factory)


class AmphionLive4BPipelineConfig(AmphionLivePipelineConfig):
    """Edge-tier AmphionLive-1.0 4B Qwen3 full-duplex configuration."""

    stages: list[StageConfig] = Field(default_factory=amphionlive_4b_stages_factory)


class AmphionLive17BPipelineConfig(AmphionLivePipelineConfig):
    """Lightweight AmphionLive-1.0 1.7B Qwen3 full-duplex configuration."""

    stages: list[StageConfig] = Field(default_factory=amphionlive_1_7b_stages_factory)


EntryClass = AmphionLivePipelineConfig
Variants: dict[str, type[AmphionLivePipelineConfig]] = {
    "9b": AmphionLive9BPipelineConfig,
    "4b": AmphionLive4BPipelineConfig,
    "1_7b": AmphionLive17BPipelineConfig,
}

__all__ = [
    "AMPHIONLIVE_ARCHITECTURE",
    "AmphionLive17BPipelineConfig",
    "AmphionLive4BPipelineConfig",
    "AmphionLive9BPipelineConfig",
    "AmphionLiveDecodeConfig",
    "AmphionLivePipelineConfig",
    "EntryClass",
    "PERCEPTION_STAGE",
    "TALKER_STAGE",
    "THINKER_STAGE",
    "Variants",
]
