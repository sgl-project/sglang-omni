# SPDX-License-Identifier: Apache-2.0
"""Pipeline configuration for Zonos3 TTS: preprocessing -> tts_engine -> vocoder."""

from __future__ import annotations

import logging
from typing import ClassVar

import torch
from pydantic import Field

from sglang_omni.config.runtime import requires_factory_gpu_id
from sglang_omni.config.schema import (
    EngineArgs,
    EngineStageConfig,
    FactoryArgs,
    PipelineConfig,
    StageConfig,
)
from sglang_omni.models.zonos3.hf_config import (
    ARCHITECTURE,
    chat_weight_directory,
    checkpoint_weight_bytes,
)
from sglang_omni.platforms import current_platform
from sglang_omni.utils.cpu import compute_process_thread_defaults
from sglang_omni.utils.gpu_compat import get_compute_capability
from sglang_omni.utils.gpu_memory import get_gpu_device_info

logger = logging.getLogger(__name__)

PACKAGE = "sglang_omni.models.zonos3"
TTS_ENGINE_GPU_MEMORY_FRACTION = 0.3
# note (zhaochenyang20): Searched on SeedTTS EN at concurrency 16 on one H200; 16 running requests exhaust the linear-attention state slots and stall admission.
MAX_RUNNING_REQUESTS = 64
CUDA_GRAPH_MAX_BATCH_SIZE = 64
CHAT_TENSOR_PARALLEL_SIZE = 2
# note (zhaochenyang20): On H200 the colocated encoder and bf16 model use 119.10 GiB before 3.51 GiB of hybrid state. Reserve the extra budget for those costs, not larger weights.
CHAT_SINGLE_GPU_WEIGHT_FRACTION = 0.84
CHAT_SINGLE_GPU_ENGINE_MEMORY_FRACTION = 0.88
# note (zhaochenyang20): With 12 codec slots, the stream decoder ran out of memory at 64 concurrent requests on two H100s with a 0.83 engine fraction.
CHAT_TENSOR_PARALLEL_ENGINE_MEMORY_FRACTION = 0.81
# note (zhaochenyang20): On two H100s each codec process shares one GPU with an engine rank. The per-process budgets only apply to this placement.
CHAT_PREPROCESSING_GPU_MEMORY_FRACTION = 0.06
CHAT_VOCODER_GPU_MEMORY_FRACTION = 0.08
CHAT_STREAM_SLOTS = 12
# note (XXXXRT666): Small leaves the codec a few GiB of each H100, so it encodes and decodes whole clips one at a time; with Mini's batches the vocoder ran out of memory on a long clip at concurrency 64.
CHAT_MAX_ENCODE_BATCH = 1
CHAT_MAX_FULL_DECODE_BATCH = 1
# note (XXXXRT666): Streams without a slot decode their prefixes in groups of two to four rows. On one H100 four rows of 64 frames take 8.5 ms as a graph and about 32 ms eagerly; the graphs within this budget take 0.7 GiB.
CHAT_MAX_CAPTURED_BATCH_FRAMES = 512
# note (zhaochenyang20): Each chat vocoder ring reserves its attention window plus the longest pass. A 96-frame cap saves 503.75 MiB across 12 live slots and scratch.
CHAT_PASS_FRAME_BUCKETS = (16, 32, 48, 64, 96)
# note (zhaochenyang20): The original chat stream sent 16 frames in its first pass, including one held back for the next synthesis boundary.
CHAT_INITIAL_CHUNK_FRAMES = 15


class Zonos3PreprocessingFactoryArgs(FactoryArgs):
    max_reference_seconds: float = Field(default=60.0, gt=0)
    # Longest input clip of a chat-layout request: audio to transcribe, translate or discuss.
    max_input_seconds: float = Field(default=600.0, gt=0)
    # Codec-silence frames that open every audio stream (0.2 s at 15 frames per second) and are not emitted.
    silence_prefill_frames: int = Field(default=3, ge=0)
    # Requests preprocessed at once; unset, 4, or on CUDA twice max_encode_batch if that is more.
    max_concurrency: int | None = Field(default=None, ge=1)
    # Reference lanes encoded together, on CUDA only.
    max_encode_batch: int = Field(default=4, ge=1)


class Zonos3PreprocessingStageConfig(StageConfig):
    factory: Zonos3PreprocessingFactoryArgs = Field(
        default_factory=Zonos3PreprocessingFactoryArgs
    )


class Zonos3EngineFactoryArgs(FactoryArgs):
    """max_new_tokens is the frame budget of a request that sets none."""

    context_length: int = Field(default=8192, gt=0)
    max_running_requests: int = Field(default=MAX_RUNNING_REQUESTS, ge=1)
    max_new_tokens: int = Field(default=2048, gt=0)
    cuda_graph: bool = True
    # note (zhaochenyang20): Decoding one step ahead hides the device step behind the host bookkeeping; SeedTTS EN on one H100 ran 13% more requests per second both non-streaming (3 ABBA pairs) and streaming (4 ABBA pairs), with first audio 16 ms earlier.
    async_decode: bool = True


class Zonos3EngineStageConfig(EngineStageConfig):
    factory: Zonos3EngineFactoryArgs = Field(default_factory=Zonos3EngineFactoryArgs)


class Zonos3VocoderFactoryArgs(FactoryArgs):
    # note (zhaochenyang20): Batched due-only vocoder steps keep a 12-16 frame first chunk in time (first audio 0.77 s vs 1.10 s for 6 frames); once the engine sends codes per vocoder chunk, 16 frames delayed first audio to 0.85 s and 12 frames brought it to 0.77 s at the same C50 (SeedTTS EN on one H100).
    initial_chunk_frames: int = Field(default=12, ge=1)
    steady_chunk_frames: int = Field(default=16, ge=1)
    # note (zhaochenyang20): SeedTTS EN at concurrency 16 averaged about two due streams per step on one H100, and a cap of 8 was no faster than 4.
    max_step_streams: int = Field(default=4, ge=1)
    # note (zhaochenyang20): A slot keeps a stream's codec state (241 MiB of key/value rings) so its decodes run only its new frames; SeedTTS EN at concurrency 16 on one H100 then streamed 7% more requests per second with first audio at 0.26 s instead of 0.29 s (6 ABBA pairs). A stream without a free slot decodes its whole prefix as before: at concurrency 48, 32 slots left 20% of streams slotless and streamed 29.8 requests per second, against 34.7 with one slot per running request (2 runs each) and 29.4 with none. With the default 64 running requests those 65 slots, scratch included, take 15.3 GiB after the engine sizes its cache; concurrency 64 held at most 59 of them, and the H100 peaked at 45 of its 80 GiB. Slots run only on sm90 GPUs, the only ones measured. None takes one slot per running request of the engine; a number overrides it.
    stream_slots: int | None = Field(default=None, ge=0)
    # note (zhaochenyang20): A stream's first decode carries 13 frames and its last one the rest, about 60 frames on SeedTTS EN; one H100 pass costs about 8.5 ms plus 0.04 ms per frame of each row.
    pass_frame_buckets: tuple[int, ...] = (16, 32, 48, 64, 96, 128)
    use_shared_device_graph: bool = False
    # Whole clips of non-streaming requests decoded together, on CUDA only.
    max_full_decode_batch: int = Field(default=8, ge=1, le=8)
    # Rows times frames of the largest whole-prefix or whole-clip decode captured before serving on CUDA, where larger ones run eager; the default captures eight rows of 256 frames.
    max_captured_batch_frames: int = Field(default=2048, ge=256)


class Zonos3VocoderStageConfig(StageConfig):
    factory: Zonos3VocoderFactoryArgs = Field(default_factory=Zonos3VocoderFactoryArgs)


class Zonos3PipelineConfig(PipelineConfig):
    architecture: ClassVar[str] = ARCHITECTURE
    architecture_aliases: ClassVar[tuple[str, ...]] = (
        "Zonos3MiniForConditionalGeneration",
        "Zonos3SmallForConditionalGeneration",
    )
    requires_model_capabilities: ClassVar[bool] = True
    stage_config_types: ClassVar[dict[str, type[StageConfig]]] = {
        "preprocessing": Zonos3PreprocessingStageConfig,
        "tts_engine": Zonos3EngineStageConfig,
        "vocoder": Zonos3VocoderStageConfig,
    }

    model_path: str
    stages: list[StageConfig] = [
        Zonos3PreprocessingStageConfig(
            name="preprocessing",
            process="pipeline",
            factory_path=f"{PACKAGE}.stages.create_preprocessing_executor",
            gpu=0,
            next="tts_engine",
        ),
        Zonos3EngineStageConfig(
            name="tts_engine",
            process="pipeline",
            factory_path=f"{PACKAGE}.stages.create_tts_engine_executor",
            gpu=0,
            gpu_memory_fraction=TTS_ENGINE_GPU_MEMORY_FRACTION,
            engine=EngineArgs(cuda_graph_max_bs=CUDA_GRAPH_MAX_BATCH_SIZE),
            next="vocoder",
            stream_to=["vocoder"],
        ),
        Zonos3VocoderStageConfig(
            name="vocoder",
            process="pipeline",
            factory_path=f"{PACKAGE}.stages.create_vocoder_executor",
            gpu=0,
            terminal=True,
            can_accept_stream_before_payload=True,
        ),
    ]

    def validate_general(self) -> None:
        # note (zhaochenyang20): The resolver rebuilds with explicit stages after applying file and CLI overrides.
        if (
            self.model_path
            and "stages" not in self.model_fields_set
            and not current_platform.is_cpu()
            and torch.cuda.is_available()
        ):
            weight_directory = chat_weight_directory(self.model_path)
        else:
            weight_directory = None
        if weight_directory is not None:
            weight_bytes = checkpoint_weight_bytes(weight_directory)
            weight_size_description = (
                f"{weight_bytes} bytes" if weight_bytes is not None else "unknown size"
            )
            preprocessing_stage = self.stage_named("preprocessing")
            engine_stage = self.stage_named("tts_engine")
            vocoder_stage = self.stage_named("vocoder")
            assert isinstance(preprocessing_stage, Zonos3PreprocessingStageConfig)
            assert isinstance(vocoder_stage, Zonos3VocoderStageConfig)
            preprocessing_stage.factory.max_encode_batch = CHAT_MAX_ENCODE_BATCH
            vocoder_stage.factory.max_full_decode_batch = CHAT_MAX_FULL_DECODE_BATCH
            vocoder_stage.factory.max_captured_batch_frames = (
                CHAT_MAX_CAPTURED_BATCH_FRAMES
            )
            vocoder_stage.factory.stream_slots = CHAT_STREAM_SLOTS
            vocoder_stage.factory.pass_frame_buckets = CHAT_PASS_FRAME_BUCKETS
            vocoder_stage.factory.initial_chunk_frames = CHAT_INITIAL_CHUNK_FRAMES
            vocoder_stage.factory.use_shared_device_graph = True
            first_device_memory_bytes = get_gpu_device_info(0).total_memory_bytes
            if (
                weight_bytes is not None
                and first_device_memory_bytes is not None
                and weight_bytes
                <= first_device_memory_bytes * CHAT_SINGLE_GPU_WEIGHT_FRACTION
            ):
                engine_stage.gpu_memory_fraction = (
                    CHAT_SINGLE_GPU_ENGINE_MEMORY_FRACTION
                )
            elif torch.cuda.device_count() >= CHAT_TENSOR_PARALLEL_SIZE:
                second_device_memory_bytes = get_gpu_device_info(1).total_memory_bytes
                if (
                    weight_bytes is None
                    or first_device_memory_bytes is None
                    or second_device_memory_bytes is None
                    or weight_bytes
                    > CHAT_TENSOR_PARALLEL_SIZE
                    * min(first_device_memory_bytes, second_device_memory_bytes)
                    * CHAT_TENSOR_PARALLEL_ENGINE_MEMORY_FRACTION
                ):
                    logger.warning(
                        f"Cannot confirm that GPUs 0 and 1 fit the chat weights ({weight_size_description}) within the default engine budget. Check stage placement overrides."
                    )
                else:
                    pass
                engine_stage.process = "tts_engine"
                engine_stage.tp_size = CHAT_TENSOR_PARALLEL_SIZE
                engine_stage.gpu = list(range(CHAT_TENSOR_PARALLEL_SIZE))
                engine_stage.gpu_memory_fraction = (
                    CHAT_TENSOR_PARALLEL_ENGINE_MEMORY_FRACTION
                )
                preprocessing_stage.gpu = 0
                preprocessing_stage.gpu_memory_fraction = (
                    CHAT_PREPROCESSING_GPU_MEMORY_FRACTION
                )
                vocoder_stage.process = "vocoder"
                vocoder_stage.gpu = 1
                vocoder_stage.gpu_memory_fraction = CHAT_VOCODER_GPU_MEMORY_FRACTION
            else:
                engine_stage.gpu_memory_fraction = (
                    CHAT_SINGLE_GPU_ENGINE_MEMORY_FRACTION
                )
                logger.warning(
                    f"Cannot confirm that GPU 0 fits the chat weights ({weight_size_description}) within the default engine budget. Check device visibility and stage placement overrides."
                )
        else:
            pass
        super().validate_general()

    def resolved_stage_env_defaults(self, stage_name: str) -> dict[str, str]:
        # The engine and the codec stages run OpenMP teams at once in one process; a team per NUMA node's cores each made streaming and batched decode several times slower on CPU.
        return {
            **compute_process_thread_defaults(
                self, stage_name, self.stage_config_types, current_platform
            ),
            **super().resolved_stage_env_defaults(stage_name),
        }

    def has_sm9_pair(self, engine_stage: StageConfig) -> bool:
        """Decide on one capture grid before the launcher narrows device visibility."""
        gpu_ids = engine_stage.gpu
        if (
            engine_stage.tp_size != CHAT_TENSOR_PARALLEL_SIZE
            or not isinstance(gpu_ids, list)
            or len(gpu_ids) != CHAT_TENSOR_PARALLEL_SIZE
            or len(set(gpu_ids)) != CHAT_TENSOR_PARALLEL_SIZE
            or engine_stage.factory.device is not None
            or requires_factory_gpu_id(engine_stage, self)
            or {"CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER"}.intersection(
                self.resolved_stage_env_defaults(engine_stage.name)
            )
        ):
            return False
        else:
            pass
        # note (zhaochenyang20): NVML and CUDA can order numeric device IDs differently on mixed hosts.
        try:
            return all(
                (capability := get_compute_capability(gpu_id)) is not None
                and capability[0] == 9
                and torch.cuda.get_device_capability(gpu_id) == capability
                for gpu_id in gpu_ids
            )
        except (RuntimeError, AssertionError):
            return False

    def stage_factory_kwargs(self, stage_name: str) -> dict[str, int | bool]:
        if stage_name == "preprocessing":
            engine_factory = self.stage_named("tts_engine").factory
            assert isinstance(engine_factory, Zonos3EngineFactoryArgs)
            return {"max_new_tokens": engine_factory.max_new_tokens}
        elif stage_name == "tts_engine":
            engine_stage = self.stage_named(stage_name)
            if "has_sm9_pair" in (engine_stage.factory.model_extra or {}):
                raise ValueError(
                    "tts_engine.has_sm9_pair is determined by GPU placement"
                )
            else:
                pass
            vocoder_factory = self.stage_named("vocoder").factory
            assert isinstance(vocoder_factory, Zonos3VocoderFactoryArgs)
            return {
                "has_sm9_pair": self.has_sm9_pair(engine_stage),
                "vocoder_initial_chunk_frames": vocoder_factory.initial_chunk_frames,
                "vocoder_steady_chunk_frames": vocoder_factory.steady_chunk_frames,
            }
        elif stage_name == "vocoder":
            engine_factory = self.stage_named("tts_engine").factory
            assert isinstance(engine_factory, Zonos3EngineFactoryArgs)
            # A stream never has more frames than its context holds.
            return {
                "max_stream_frames": engine_factory.context_length,
                "max_running_requests": engine_factory.max_running_requests,
            }
        else:
            return {}

    def supports_uploaded_voice_references(self) -> bool:
        return True

    def supports_audio_translation(self) -> bool:
        """A chat-layout checkpoint translates speech; the speech-only layout does not."""
        return chat_weight_directory(self.model_path, require_weights=False) is not None

    def supports_chat_logprobs(self) -> bool:
        """The preprocessing stage reports text token logprobs when requested."""
        return True


EntryClass = Zonos3PipelineConfig
