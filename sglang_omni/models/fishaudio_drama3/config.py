# SPDX-License-Identifier: Apache-2.0
"""Pipeline configuration for Fish Audio Drama 3 TTS."""

from __future__ import annotations

from typing import ClassVar, Literal

from pydantic import Field, PositiveInt

from sglang_omni.config.schema import (
    EngineStageConfig,
    FactoryArgs,
    PipelineConfig,
    StageConfig,
    stage_process_name,
)
from sglang_omni.config.topology import compile_logical_processes
from sglang_omni.platforms import current_platform
from sglang_omni.utils.cpu import effective_cpu_count

PACKAGE = "sglang_omni.models.fishaudio_drama3"
DEFAULT_CONTEXT_LENGTH = 16384
DEFAULT_MAX_RUNNING_REQUESTS = 16
# A request that sets no max_new_tokens fills the remaining context up to this.
DEFAULT_MAX_NEW_TOKENS_CAP = 2048
# A prompt with more rows is refused before admission (HTTP 400).
DEFAULT_MAX_PROMPT_ROWS = 8192
DEFAULT_STREAM_STRIDE = 4
DEFAULT_STREAM_FOLLOWUP_STRIDE_RAMP = (10, 12, 32)
DEFAULT_STREAM_FOLLOWUP_STRIDE = 64
DEFAULT_STREAM_WINDOW_BATCH_SIZE = 4
DEFAULT_FIRST_FRAME_CUDA_GRAPHS = True
DEFAULT_FIRST_FRAME_CUDA_GRAPH_MAX_REQUESTS = 16
DEFAULT_GDN_PREFILL_CUDA_GRAPHS = True
DEFAULT_TRITON_SAMPLING = True
# Under reference sampling, what replaces a main-token first draw that repeats one of
# the last 16 main tokens: the most probable candidate, or a draw at 1.0 / 0.95 / 30.
ReferenceSamplingFallback = Literal["argmax", "ras"]
DEFAULT_REFERENCE_SAMPLING = False
DEFAULT_REFERENCE_SAMPLING_FALLBACK: ReferenceSamplingFallback = "argmax"
DEFAULT_TOWER_FUSED_LAYERS = True
DEFAULT_ENABLE_ASYNC_DECODE = False
DEFAULT_ASYNC_DECODE_MIN_BATCH_SIZE = 1
# The codec of the public S2-Pro release, pinned to an immutable commit.
DEFAULT_CODEC_PATH = "fishaudio/s2-pro@1de9996b6be38b745688de084d87a5633f714e4e"
PREPROCESSING_TOTAL_RESERVE_BYTES = "6GiB"
DEFAULT_STAGE_GPU = None if current_platform.is_cpu() else 0
TTS_ENGINE_GPU_MEMORY_FRACTION = None if current_platform.is_cpu() else 0.65
VOCODER_GPU_MEMORY_FRACTION = None if current_platform.is_cpu() else 0.15
# The CPU codec runs eagerly in fp32: bf16 autocast, the fp16 decoder's Triton kernels and device graphs need an accelerator.
DEFAULT_REFERENCE_ENCODE_DTYPE: Literal["float32", "bfloat16"] = (
    "float32" if current_platform.is_cpu() else "bfloat16"
)
DEFAULT_DECODE_DTYPE: Literal["float32", "float16"] = (
    "float32" if current_platform.is_cpu() else "float16"
)
DEFAULT_WINDOW_CUDA_GRAPHS = not current_platform.is_cpu()
# The engine process runs three OpenMP teams (main, engine and vocoder threads). When they total more threads than its NUMA node has cores, libgomp sleeps at every barrier and generation slows about tenfold.
CPU_OPENMP_TEAMS = 3
CPU_MAX_OPENMP_THREADS = 32
VOCODER_WINDOW_FIELDS = (
    "stream_stride",
    "stream_followup_stride_ramp",
    "stream_followup_stride",
)


class Drama3PreprocessingFactoryArgs(FactoryArgs):
    max_concurrency: int = Field(default=8, ge=1)
    reference_encode_dtype: Literal["float32", "bfloat16"] = (
        DEFAULT_REFERENCE_ENCODE_DTYPE
    )
    max_reference_audio_seconds: float = Field(default=60.0, gt=0)
    # note (Wenyao Gao): 0 encodes every reference eagerly.
    reference_encode_graph_max_seconds: float = Field(default=20.0, ge=0)


class Drama3PreprocessingStageConfig(StageConfig):
    factory: Drama3PreprocessingFactoryArgs = Field(
        default_factory=Drama3PreprocessingFactoryArgs
    )


class Drama3EngineFactoryArgs(FactoryArgs):
    """Engine knobs; max_new_tokens is the most a request may set and bounds one that
    sets none, and preprocessing refuses prompts by the same max_prompt_rows."""

    context_length: int = Field(default=DEFAULT_CONTEXT_LENGTH, gt=0)
    max_running_requests: int = Field(default=DEFAULT_MAX_RUNNING_REQUESTS, ge=1)
    max_new_tokens: int = Field(default=DEFAULT_MAX_NEW_TOKENS_CAP, gt=0)
    max_prompt_rows: int = Field(default=DEFAULT_MAX_PROMPT_ROWS, ge=2)
    first_frame_cuda_graphs: bool = DEFAULT_FIRST_FRAME_CUDA_GRAPHS
    first_frame_cuda_graph_max_requests: int = Field(
        default=DEFAULT_FIRST_FRAME_CUDA_GRAPH_MAX_REQUESTS, ge=1
    )
    gdn_prefill_cuda_graphs: bool = DEFAULT_GDN_PREFILL_CUDA_GRAPHS
    triton_sampling: bool = DEFAULT_TRITON_SAMPLING
    # None: the factory's default (off, and the argmax fallback).
    reference_sampling: bool | None = None
    reference_sampling_fallback: ReferenceSamplingFallback | None = None
    tower_fused_layers: bool = DEFAULT_TOWER_FUSED_LAYERS
    enable_async_decode: bool = DEFAULT_ENABLE_ASYNC_DECODE
    async_decode_min_batch_size: int = Field(
        default=DEFAULT_ASYNC_DECODE_MIN_BATCH_SIZE, ge=1
    )


class Drama3EngineStageConfig(EngineStageConfig):
    factory: Drama3EngineFactoryArgs = Field(default_factory=Drama3EngineFactoryArgs)


class Drama3VocoderFactoryArgs(FactoryArgs):
    """Codec path (shared with preprocessing) and the streaming window schedule, in frames."""

    codec_path: str = DEFAULT_CODEC_PATH
    stream_stride: int = Field(default=DEFAULT_STREAM_STRIDE, ge=1)
    stream_followup_stride_ramp: tuple[PositiveInt, ...] = (
        DEFAULT_STREAM_FOLLOWUP_STRIDE_RAMP
    )
    stream_followup_stride: int = Field(default=DEFAULT_STREAM_FOLLOWUP_STRIDE, ge=1)
    stream_overlap_tokens: int = Field(default=32, ge=0)
    stream_crossfade_samples: int = Field(default=0, ge=0)
    # note (Wenyao Gao): one non-streaming request per decode, since its CUDA graph
    # replays at batch 1 and a batch would decode eagerly, padded to its longest
    # request, after a batching wait.
    max_batch_size: int = Field(default=1, ge=1)
    max_batch_wait_ms: int = Field(default=2, ge=0)
    stateful_decode: bool = False
    stateful_gemm_upsample: bool | None = None
    stateful_folded_codebooks: bool | None = None
    stateful_fuse_snake_history: bool | None = None
    stateful_compile_attention: bool | None = None
    window_cuda_graphs: bool = DEFAULT_WINDOW_CUDA_GRAPHS
    # note (Wenyao Gao): with window_cuda_graphs, non-streaming requests of up to this
    # many frames also replay a CUDA graph, padded to a multiple of 8 frames; 0
    # decodes them eagerly.
    non_streaming_cuda_graph_max_frames: int = Field(default=512, ge=0)
    stream_window_batch_size: int = Field(
        default=DEFAULT_STREAM_WINDOW_BATCH_SIZE, ge=1
    )
    decode_dtype: Literal["float32", "float16"] = DEFAULT_DECODE_DTYPE
    # Incremental streams decode only new frames, needing float16 on CUDA; elsewhere,
    # and with "overlap", windows re-decode stream_overlap_tokens frames each.
    stream_decode: Literal["incremental", "overlap"] = "incremental"
    max_stream_batch_size: int = Field(default=16, ge=1)
    stream_slot_count: int = Field(default=256, ge=1)
    # Bounds inbox ingestion before a ready decode step.
    decode_step_message_budget: int = Field(default=8, ge=1)


class Drama3VocoderStageConfig(StageConfig):
    factory: Drama3VocoderFactoryArgs = Field(default_factory=Drama3VocoderFactoryArgs)


class Drama3PipelineConfig(PipelineConfig):
    """preprocessing → tts_engine → vocoder."""

    architecture: ClassVar[str] = "FishOmniModel"
    requires_model_capabilities: ClassVar[bool] = True
    supported_speech_fields: ClassVar[frozenset[str] | None] = frozenset(
        {
            "model",
            "input",
            "voice",
            "response_format",
            "sample_rate",
            "speed",
            "stream",
            "stream_format",
            "references",
            "ref_audio",
            "ref_text",
            "task_type",
            "max_new_tokens",
            "temperature",
            "top_p",
            "top_k",
            "epsilon_cutoff",
            "repetition_penalty",
            "stream_audio",
            "split_granularity",
        }
    )
    stage_config_types: ClassVar[dict[str, type[StageConfig]]] = {
        "preprocessing": Drama3PreprocessingStageConfig,
        "tts_engine": Drama3EngineStageConfig,
        "vocoder": Drama3VocoderStageConfig,
    }

    model_path: str
    stages: list[StageConfig] = [
        Drama3PreprocessingStageConfig(
            name="preprocessing",
            process="preprocessing",
            factory_path=f"{PACKAGE}.stages.create_preprocessing_executor",
            gpu=DEFAULT_STAGE_GPU,
            total_reserve_bytes=PREPROCESSING_TOTAL_RESERVE_BYTES,
            next="tts_engine",
        ),
        Drama3EngineStageConfig(
            name="tts_engine",
            process="pipeline",
            factory_path=f"{PACKAGE}.stages.create_tts_engine_executor",
            gpu=DEFAULT_STAGE_GPU,
            gpu_memory_fraction=TTS_ENGINE_GPU_MEMORY_FRACTION,
            next="vocoder",
            stream_to=["vocoder"],
        ),
        Drama3VocoderStageConfig(
            name="vocoder",
            process="pipeline",
            factory_path=f"{PACKAGE}.stages.create_vocoder_executor",
            gpu=DEFAULT_STAGE_GPU,
            gpu_memory_fraction=VOCODER_GPU_MEMORY_FRACTION,
            terminal=True,
            can_accept_stream_before_payload=True,
        ),
    ]

    def uses_stateful_codec(self) -> bool:
        factory = self.stage_named("vocoder").factory
        assert isinstance(factory, Drama3VocoderFactoryArgs)
        return factory.stateful_decode

    def model_post_init(self, __context: object = None) -> None:
        engine = self.stage_named("tts_engine")
        vocoder = self.stage_named("vocoder")
        # note (Wenyao Gao): a tensor-parallel stage holds its process alone, and
        # stateful decoding needs the vocoder's own, so for either the vocoder leaves
        # the engine's process.
        if (
            engine.tp_size > 1 or vocoder.tp_size > 1 or self.uses_stateful_codec()
        ) and vocoder.process == stage_process_name(engine):
            vocoder.process = vocoder.name
        else:
            pass
        super().model_post_init(__context)
        preprocessing_extra = (
            self.stage_named("preprocessing").factory.model_extra or {}
        )
        for field_name, owner in (
            ("max_prompt_rows", "tts_engine"),
            ("codec_path", "vocoder"),
        ):
            if field_name in preprocessing_extra:
                raise ValueError(
                    f"Drama 3 preprocessing takes {field_name} from the {owner} "
                    f"stage; set stages.{owner}.factory.{field_name} instead"
                )
            else:
                pass
        engine_extra = self.stage_named("tts_engine").factory.model_extra or {}
        for field_name in VOCODER_WINDOW_FIELDS:
            if field_name in engine_extra:
                raise ValueError(
                    f"Drama 3's tts_engine takes {field_name} from the vocoder "
                    f"stage; set stages.vocoder.factory.{field_name} instead"
                )
            else:
                pass
        vocoder_factory = self.stage_named("vocoder").factory
        assert isinstance(vocoder_factory, Drama3VocoderFactoryArgs)
        if "stateful_max_streams" in (vocoder_factory.model_extra or {}):
            raise ValueError(
                "Drama 3's vocoder takes stateful_max_streams from the tts_engine "
                "stage; set stages.tts_engine.factory.max_running_requests instead"
            )
        elif (
            vocoder_factory.stateful_decode and vocoder_factory.stream_crossfade_samples
        ):
            raise ValueError("stateful_decode requires stream_crossfade_samples=0")
        elif vocoder_factory.stateful_decode:
            logical_process_plan, _ = compile_logical_processes(self)
            vocoder_stage = self.stage_named("vocoder")
            if (
                vocoder_stage.tp_size != 1
                or any(
                    process.num_replicas != 1
                    for process in logical_process_plan.processes
                )
                or any(stage.route_fn is not None for stage in self.stages)
                or logical_process_plan.process_of("vocoder").stage_names
                != ("vocoder",)
            ):
                raise ValueError(
                    "stateful_decode requires a dedicated TP1 vocoder process, "
                    "single replicas, and fixed routing"
                )
            else:
                pass
        else:
            pass
        if self.stage_named("vocoder").factory.max_new_tokens is not None:
            raise ValueError(
                "Drama 3's vocoder takes max_new_tokens from the tts_engine stage; "
                "set stages.tts_engine.factory.max_new_tokens instead"
            )
        else:
            pass

    def stage_factory_kwargs(
        self, stage_name: str
    ) -> dict[str, int | str | tuple[int, ...]]:
        engine_factory = self.stage_named("tts_engine").factory
        vocoder_factory = self.stage_named("vocoder").factory
        assert isinstance(engine_factory, Drama3EngineFactoryArgs)
        assert isinstance(vocoder_factory, Drama3VocoderFactoryArgs)
        if stage_name == "preprocessing":
            return {
                "max_prompt_rows": engine_factory.max_prompt_rows,
                "codec_path": vocoder_factory.codec_path,
            }
        elif stage_name == "tts_engine":
            return {
                "stream_stride": vocoder_factory.stream_stride,
                "stream_followup_stride_ramp": vocoder_factory.stream_followup_stride_ramp,
                "stream_followup_stride": vocoder_factory.stream_followup_stride,
            }
        elif stage_name == "vocoder":
            stateful_decode = self.uses_stateful_codec()
            engine_stage = self.stage_named("tts_engine")
            assert isinstance(engine_stage, Drama3EngineStageConfig)
            engine_overrides = (
                engine_stage.engine.overrides()
                if engine_stage.engine is not None
                else {}
            )
            capacity = engine_overrides.get(
                "max_running_requests", engine_factory.max_running_requests
            )
            if (
                not isinstance(capacity, int)
                or isinstance(capacity, bool)
                or capacity < 1
            ):
                raise ValueError(
                    "tts_engine max_running_requests must be a positive integer"
                )
            else:
                pass
            optimized_default = stateful_decode
            return {
                "max_new_tokens": engine_factory.max_new_tokens,
                "stateful_max_streams": capacity,
                "stateful_decode": stateful_decode,
                "stateful_gemm_upsample": optimized_default,
                "stateful_folded_codebooks": optimized_default,
                "stateful_fuse_snake_history": optimized_default,
                "stateful_compile_attention": optimized_default,
            }
        else:
            return {}

    def resolved_stage_env_defaults(self, stage_name: str) -> dict[str, str]:
        env_defaults = super().resolved_stage_env_defaults(stage_name)
        process_name = stage_process_name(self.stage_named(stage_name))
        # A value written on any stage of the process wins.
        if (
            current_platform.is_cpu()
            and "OMP_NUM_THREADS" not in env_defaults
            and not any(
                "OMP_NUM_THREADS" in stage.env
                for stage in self.stages
                if stage_process_name(stage) == process_name
            )
        ):
            cores = min(
                effective_cpu_count(),
                current_platform.get_process_thread_budget() or CPU_MAX_OPENMP_THREADS,
            )
            env_defaults["OMP_NUM_THREADS"] = str(
                min(max(cores // CPU_OPENMP_TEAMS, 1), CPU_MAX_OPENMP_THREADS)
            )
        else:
            pass
        return env_defaults

    def supports_uploaded_voice_references(self) -> bool:
        return True


EntryClass = Drama3PipelineConfig
