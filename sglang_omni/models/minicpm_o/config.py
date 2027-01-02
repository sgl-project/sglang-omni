# SPDX-License-Identifier: Apache-2.0
"""Pipeline configuration for MiniCPM-o."""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar, Literal

from pydantic import Field, model_validator

from sglang_omni.config import (
    EngineStageConfig,
    FactoryArgs,
    PipelineConfig,
    PlacementConfig,
    StageConfig,
)
from sglang_omni.models.minicpm_o.components.token2wav.flow_graph_shapes import (
    SEEDTTS_EN_DENSE_PACKED_DIT_CUDA_GRAPH_SHAPES,
    build_default_flow_cuda_graph_shapes,
)
from sglang_omni.models.minicpm_o.native_config import (
    MiniCPMODuplexPipelineConfig,
    resolve_thread_defaults,
)
from sglang_omni.utils.checkpoint import names_hub_repo

PKG = "sglang_omni.models.minicpm_o"
THINKER_STAGE = "thinker"
AUDIO_ENCODER_STAGE = "audio_encoder"
VL_ONLY_DSPARK_DRAFT = "openbmb/MiniCPM-o-5_5-VL-only-DSpark"
VL_ONLY_DSPARK_AUDIO_INPUT_ERROR = (
    "audio input is not supported with the MiniCPM-o 5.5 VL-only DSpark draft"
)
# PyTorch gives a smaller value higher priority, so this runs ahead of the default stream.
CODE2WAV_DECODE_STREAM_PRIORITY = -1
# note (ericligit05): the speech thinker and talker load in two processes on one GPU. Without a budget each
# sizes its KV pool from the memory free when it wins the GPU startup lock, so the start order decides the split.
SPEECH_THINKER_GPU_MEMORY_FRACTION = 0.68
SPEECH_TALKER_GPU_MEMORY_FRACTION = 0.15


def preprocessing_stage(*, gpu: int, process: str) -> StageConfig:
    return StageConfig(
        name="preprocessing",
        gpu=gpu,
        process=process,
        factory_path=f"{PKG}.stages.create_preprocessing_executor",
        factory=FactoryArgs(max_concurrency=4),
        next=["image_encoder", "audio_encoder", "thinker"],
        route_fn=f"{PKG}.routing.resolve_preprocessing_next_stages",
        project_payload={
            "image_encoder": (f"{PKG}.routing.project_preprocessing_to_image_encoder"),
            "audio_encoder": (f"{PKG}.routing.project_preprocessing_to_audio_encoder"),
            "thinker": (f"{PKG}.routing.project_preprocessing_to_thinker"),
        },
    )


def image_encoder_stage(*, gpu: int, process: str) -> StageConfig:
    return StageConfig(
        name="image_encoder",
        process=process,
        factory_path=f"{PKG}.stages.create_image_encoder_executor",
        gpu=gpu,
        next="thinker",
        project_payload={"thinker": f"{PKG}.routing.project_encoder_to_thinker"},
    )


class MiniCPMOAudioEncoderFactoryArgs(FactoryArgs):
    """Batching and device graph settings for the offline audio encoder."""

    enable_encoder_cuda_graph: bool | None = None


class MiniCPMOAudioEncoderStageConfig(StageConfig):
    factory: MiniCPMOAudioEncoderFactoryArgs = Field(
        default_factory=MiniCPMOAudioEncoderFactoryArgs
    )


def audio_encoder_stage(*, gpu: int, process: str) -> MiniCPMOAudioEncoderStageConfig:
    return MiniCPMOAudioEncoderStageConfig(
        name=AUDIO_ENCODER_STAGE,
        process=process,
        factory_path=f"{PKG}.stages.create_audio_encoder_executor",
        # note (wirybeaver): the frame budget admits eight full 30-second chunks.
        factory=MiniCPMOAudioEncoderFactoryArgs(
            max_batch_size=8,
            max_batch_wait_ms=0,
            max_batch_mel_frames=24000,
        ),
        gpu=gpu,
        disable_direct_cuda_ipc_payload=True,
        next="thinker",
        project_payload={"thinker": f"{PKG}.routing.project_encoder_to_thinker"},
    )


def thinker_stage(
    *,
    gpu: int,
    process: str,
    speech_enabled: bool = False,
    gpu_memory_fraction: float | None = None,
) -> StageConfig:
    return EngineStageConfig(
        name="thinker",
        process=process,
        gpu_memory_fraction=gpu_memory_fraction,
        factory_path=f"{PKG}.stages.create_sglang_thinker_executor_from_config",
        factory=FactoryArgs(max_seq_len=8192, enable_async_decode=True),
        gpu=gpu,
        wait_for=["preprocessing", "image_encoder", "audio_encoder"],
        wait_for_fn=f"{PKG}.routing.resolve_thinker_wait_sources",
        merge_fn=f"{PKG}.merge.merge_for_thinker",
        next=["decode", "talker"] if speech_enabled else "decode",
        route_fn=(
            f"{PKG}.routing.resolve_thinker_next_stages" if speech_enabled else None
        ),
        stream_to=["decode"],
        project_payload={
            "decode": f"{PKG}.routing.project_thinker_to_decode",
            **(
                {"talker": f"{PKG}.routing.project_thinker_to_talker"}
                if speech_enabled
                else {}
            ),
        },
    )


def decode_stage(*, process: str) -> StageConfig:
    return StageConfig(
        name="decode",
        process=process,
        factory_path=f"{PKG}.stages.create_decode_executor",
        terminal=True,
        can_accept_stream_before_payload=True,
    )


def talker_stage(
    *, gpu: int, process: str, gpu_memory_fraction: float | None = None
) -> StageConfig:
    return EngineStageConfig(
        name="talker",
        process=process,
        gpu_memory_fraction=gpu_memory_fraction,
        factory_path=f"{PKG}.stages.create_sglang_talker_executor_from_config",
        factory=FactoryArgs(max_seq_len=4096),
        gpu=gpu,
        next="code2wav",
        project_payload={
            "code2wav": f"{PKG}.routing.project_talker_to_code2wav",
        },
    )


class MiniCPMOCode2WavFactoryArgs(FactoryArgs):
    """Optional Flow and HiFT execution settings for Code2Wav."""

    hift_cuda_graph_capture_shapes: tuple[tuple[int, int], ...] = ()
    enable_flow_cuda_graph: bool = True
    flow_cuda_graph_capture_shapes: tuple[tuple[int, int], ...] = Field(
        default_factory=build_default_flow_cuda_graph_shapes
    )
    packed_dit_cuda_graph_capture_shapes: tuple[tuple[int, int], ...] = (
        SEEDTTS_EN_DENSE_PACKED_DIT_CUDA_GRAPH_SHAPES
    )


class MiniCPMOCode2WavStageConfig(StageConfig):
    factory: MiniCPMOCode2WavFactoryArgs = Field(
        default_factory=MiniCPMOCode2WavFactoryArgs
    )


def code2wav_stage(*, gpu: int, process: str) -> MiniCPMOCode2WavStageConfig:
    return MiniCPMOCode2WavStageConfig(
        name="code2wav",
        process=process,
        factory_path=f"{PKG}.stages.create_code2wav_executor",
        factory=MiniCPMOCode2WavFactoryArgs(
            max_batch_size=16,
            max_batch_wait_ms=0,
            batch_wait_when_idle=False,
            # note (Dayuxiaoshui): flow activations fit the FP16 range, whose
            # wider mantissa keeps the mel closer to FP32 than BF16 does.
            dtype="float16",
            enable_dit_torch_compile=True,
            enable_hift_torch_compile=True,
            # note (Dayuxiaoshui): the compiled dense DiT beats the eager packed
            # path even on mixed-length, mixed-reference batches.
            enable_flow_variable_length=False,
            reference_workers=8,
            prompt_cache_capacity=32,
            decode_stream_priority=CODE2WAV_DECODE_STREAM_PRIORITY,
            # note (Dayuxiaoshui): compiles the packed DiT, which only runs when
            # enable_flow_variable_length is on.
            enable_flow_block_compile=False,
        ),
        # Note (Chenyang): As a general comment and my usual understanding
        # of SGLang Omni, SGLang Omni has a poor runtime which leads to a
        # underutilized GPU/SMs. To address this, we recommend users to set
        # batchs for your compute but never wait for grouping the batchs.
        # As SGLang Omni Runtime moves better, we shall probably wait several
        # ms for grouping the batchs, but right now, set it to 0.0.
        gpu=gpu,
        wait_for=["talker", "reference"],
        wait_for_fn=f"{PKG}.routing.resolve_code2wav_wait_sources",
        merge_fn=f"{PKG}.merge.merge_for_code2wav",
        terminal=True,
    )


def text_stages() -> list[StageConfig]:
    return [
        preprocessing_stage(gpu=0, process="pipeline"),
        # note (MayDomine): the thinker initializes the TP group reused by encoders.
        thinker_stage(gpu=0, process="pipeline"),
        image_encoder_stage(process="pipeline", gpu=0),
        audio_encoder_stage(process="pipeline", gpu=0),
        decode_stage(process="pipeline"),
    ]


def speech_stages() -> list[StageConfig]:
    preprocessing = preprocessing_stage(gpu=0, process="pipeline")
    preprocessing.next.append("reference")
    preprocessing.route_fn = f"{PKG}.routing.resolve_speech_preprocessing_next_stages"
    preprocessing.project_payload["reference"] = (
        f"{PKG}.routing.project_preprocessing_to_reference"
    )
    return [
        preprocessing,
        StageConfig(
            name="reference",
            process="pipeline",
            factory_path=f"{PKG}.stages.create_reference_executor",
            factory=FactoryArgs(
                max_concurrency=8, cache_entries=32, cache_bytes=64 * 1024**2
            ),
            next="code2wav",
        ),
        # note (MayDomine): the thinker initializes the TP group reused by encoders.
        thinker_stage(
            gpu=0,
            process="pipeline",
            speech_enabled=True,
            gpu_memory_fraction=SPEECH_THINKER_GPU_MEMORY_FRACTION,
        ),
        image_encoder_stage(process="pipeline", gpu=0),
        audio_encoder_stage(process="pipeline", gpu=0),
        decode_stage(process="pipeline"),
        # note (MayDomine): each engine requires a separate process-global TP group.
        talker_stage(
            gpu=0,
            process="talker",
            gpu_memory_fraction=SPEECH_TALKER_GPU_MEMORY_FRACTION,
        ),
        # note (zhaochenyang20): sharing a CUDA context lets the stage streams overlap.
        # note (0xtoward): under MPS, its own process keeps vocoding off the talker's GIL.
        code2wav_stage(gpu=0, process="code2wav"),
    ]


class MiniCPMOPipelineConfig(PipelineConfig):
    """Text-output pipeline with image and audio encoder fan-in."""

    architecture: ClassVar[str] = "MiniCPMO"
    # note(justkyriecai): Realtime-Venus checkpoints are MiniCPM-o 4.5 fine-tunes under their own architecture name.
    architecture_aliases: ClassVar[tuple[str, ...]] = ("RealtimeVenusOmni",)

    stage_config_types: ClassVar[dict[str, type[StageConfig]]] = {
        THINKER_STAGE: EngineStageConfig,
        AUDIO_ENCODER_STAGE: MiniCPMOAudioEncoderStageConfig,
    }

    model_path: str
    # note (MayDomine): The checkpoint's processor and vision encoder must agree on
    # this: 16x merges four patches once inside the tower and once at the end, 4x
    # only at the end. Changing one side alone desynchronises the prompt's image
    # placeholders from the encoder's token count.
    downsample_mode: Literal["16x", "4x"] = "16x"
    stages: list[StageConfig] = Field(default_factory=text_stages)

    def resolved_stage_env_defaults(self, stage_name: str) -> dict[str, str]:
        return {
            **resolve_thread_defaults(self, stage_name),
            **super().resolved_stage_env_defaults(stage_name),
        }

    def stage_factory_kwargs(self, stage_name: str) -> dict[str, object]:
        kwargs = dict(super().stage_factory_kwargs(stage_name))
        if stage_name in ("preprocessing", "image_encoder"):
            kwargs["downsample_mode"] = self.downsample_mode
        else:
            pass
        return kwargs

    def supports_beam_search(self) -> bool:
        """The thinker request builder decodes beam_width > 1."""
        return True

    def audio_input_error(self) -> str | None:
        stage = next(
            (stage for stage in self.stages if stage.name == THINKER_STAGE), None
        )
        engine = getattr(stage, "engine", None)
        if engine is None:
            return None
        else:
            pass
        draft_model_path = engine.overrides().get("speculative_draft_model_path")
        if isinstance(draft_model_path, str) and (
            names_hub_repo(draft_model_path, VL_ONLY_DSPARK_DRAFT)
            or Path(draft_model_path).name == Path(VL_ONLY_DSPARK_DRAFT).name
        ):
            return VL_ONLY_DSPARK_AUDIO_INPUT_ERROR
        else:
            pass
        return None


class MiniCPMOSpeechPipelineConfig(MiniCPMOPipelineConfig):
    """Text and speech pipeline producing one waveform per request."""

    stage_config_types: ClassVar[dict[str, type[StageConfig]]] = {
        THINKER_STAGE: EngineStageConfig,
        AUDIO_ENCODER_STAGE: MiniCPMOAudioEncoderStageConfig,
        "talker": EngineStageConfig,
        "code2wav": MiniCPMOCode2WavStageConfig,
    }

    # note (MayDomine): each engine manages its own static memory fraction.
    placement: PlacementConfig = Field(
        default_factory=lambda: PlacementConfig(
            require_memory_fraction_for_colocation=False
        )
    )

    terminal_stages_fn: str | None = f"{PKG}.routing.resolve_terminal_stages"
    stages: list[StageConfig] = Field(default_factory=speech_stages)
    mps: Literal["off", "on", "auto"] = "auto"

    @model_validator(mode="after")
    def keep_written_engine_memory(self) -> MiniCPMOSpeechPipelineConfig:
        # note (ericligit05): as in the duplex config, a memory size the deployment writes for an engine wins over
        # the default budget, so its mem_fraction_static, max_total_tokens or kv_cache_bytes keeps its old meaning.
        defaults = {
            THINKER_STAGE: SPEECH_THINKER_GPU_MEMORY_FRACTION,
            "talker": SPEECH_TALKER_GPU_MEMORY_FRACTION,
        }
        for stage in self.stages:
            if (
                stage.name in defaults
                and stage.gpu_memory_fraction == defaults[stage.name]
                and stage.engine is not None
                and (
                    stage.engine.mem_fraction_static is not None
                    or stage.engine.max_total_tokens is not None
                    or stage.engine.kv_cache_bytes is not None
                )
            ):
                stage.gpu_memory_fraction = None
            else:
                pass
        return self

    def stage_factory_kwargs(self, stage_name: str) -> dict[str, object]:
        kwargs = dict(super().stage_factory_kwargs(stage_name))
        if stage_name in (THINKER_STAGE, "preprocessing"):
            kwargs["speech_enabled"] = True
        else:
            pass
        return kwargs

    def resolved_stage_env_defaults(self, stage_name: str) -> dict[str, str]:
        # note (ratish): this module loads without the serving stack; the platform comes with it.
        from sglang_omni.platforms import current_platform

        env_defaults = super().resolved_stage_env_defaults(stage_name)
        if stage_name == "talker" and current_platform.is_cuda():
            # note (ratish): a graph load whose batch and token count are not padded skips the reset pass over its input slots, and its dense integer inputs copy in one launch.
            env_defaults.setdefault("SGLANG_OPT_CUDA_GRAPH_FILL_FAST_PATH", "1")
        else:
            pass
        return env_defaults


EntryClass = MiniCPMOSpeechPipelineConfig

Variants = {
    "session": MiniCPMODuplexPipelineConfig,
    "text": MiniCPMOPipelineConfig,
    "speech": MiniCPMOSpeechPipelineConfig,
}
