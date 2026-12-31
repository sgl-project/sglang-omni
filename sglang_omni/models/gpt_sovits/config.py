# SPDX-License-Identifier: Apache-2.0
"""Pipeline configuration for GPT-SoVITS: preprocessing -> tts_engine -> vocoder."""

from __future__ import annotations

from contextlib import AbstractContextManager
from typing import ClassVar, Literal

import torch
from pydantic import Field

from sglang_omni.config.schema import (
    EngineStageConfig,
    FactoryArgs,
    PipelineConfig,
    StageConfig,
)
from sglang_omni.models.gpt_sovits.hf_config import ARCHITECTURE, MAX_SEMANTIC_TOKENS
from sglang_omni.models.gpt_sovits.sovits.config import SoVITSVersion
from sglang_omni.models.gpt_sovits.sovits_v5.block_cache import BlockCacheMode
from sglang_omni.platforms import current_platform
from sglang_omni.platforms.device_graph import DeviceGraphPool, ReplayableGraph
from sglang_omni.platforms.npu import validate_npu_graph_environment

PACKAGE = "sglang_omni.models.gpt_sovits"
MAX_REQUEST_CHARACTERS = 10_000
DEFAULT_FLOW_STEPS: dict[SoVITSVersion, int] = {"v5dev": 32, "v5turbo": 4}
DEFAULT_BLOCK_CACHE_THRESHOLD = 0.02
DEFAULT_BLOCK_CACHE_WARMUP_STEPS = 8
# note (XXXXRT666): the throughput settings measured on H200 apply only to V5dev with NVIDIA float16 graphs.
CUDA_V5DEV_FLOW_STEPS = 16
CUDA_V5DEV_CACHE_THRESHOLD = 0.05
CUDA_V5DEV_CACHE_WARMUP_STEPS = 1
# note (XXXXRT666): with 32-wide heads Triton decodes as fast as FA3 at small batches and faster from 32 requests (measured on H200)
ATTENTION_BACKEND = "triton"
ModelDtype = Literal["float32", "float16", "bfloat16"]


def graph_pool(device: torch.device) -> DeviceGraphPool:
    if device.type == "npu":
        validate_npu_graph_environment("GPT-SoVITS")
    else:
        pass
    return torch.get_device_module(device).graph_pool_handle()


def capture_graph(
    stream: torch.Stream, pool: DeviceGraphPool
) -> AbstractContextManager[ReplayableGraph]:
    """Capture on the stage's own stream without checking other serving threads."""
    backend = current_platform.get_device_graph_backend(stream.device)
    assert backend is not None
    return backend.capture(stream=stream, pool=pool, thread_local_errors=True)


class GPTSoVITSPreprocessingFactoryArgs(FactoryArgs):
    """Text frontend, BERT and the reference encoders (HuBERT, SoVITS quantizer, speaker verification) on the stage's GPU."""

    # note (XXXXRT666): against fp32 on one H200, fp16 HuBERT codes matched 3962 of 3986 frames and bf16 3779; BERT max abs error 0.04 vs 0.32
    dtype: ModelDtype = "float16"
    max_concurrency: int = Field(default=1, ge=1)
    # note (XXXXRT666): keeps the features of recently used transcripts and reference clips on the GPU (at most 192 MB) so a repeated voice skips the frontend, BERT and the reference encoders
    reference_cache: bool = True


class GPTSoVITSPreprocessingStageConfig(StageConfig):
    factory: GPTSoVITSPreprocessingFactoryArgs = Field(
        default_factory=GPTSoVITSPreprocessingFactoryArgs
    )


class GPTSoVITSEngineFactoryArgs(FactoryArgs):
    """AR rows share one KV pool sized for split sentences."""

    # note (XXXXRT666): greedy decoding matched the float32 engine's tokens on 10 of 11 cases in fp16 and 2 of 11 in bf16 (one H200)
    dtype: ModelDtype = "float16"
    # note (XXXXRT666): 32 rows of 1536 positions use about 2.25 GiB of FP16 KV cache.
    context_length: int = Field(default=1536, ge=1)
    unsplit_context_length: int = Field(default=3072, ge=1)
    max_sentence_tokens: int = Field(default=768, ge=1, le=MAX_SEMANTIC_TOKENS)
    max_running_requests: int = Field(default=32, ge=1)
    cuda_graph: bool = True
    # note (XXXXRT666): launches each decode step before the previous one's tokens reach the host; the sampler state is on the GPU, so the draws are unchanged
    async_decode: bool = True
    # note (XXXXRT666): CUDA only; torch.compile of the draw distribution at startup
    compile_sampler: bool = True
    # note (XXXXRT666): CUDA and Ascend with cuda_graph; replays the whole per-step draw as one graph per padded batch size
    sampler_cuda_graph: bool = True
    # note (XXXXRT666): Linux only; keeps every CPU the stage may run on out of deep C-states, whose ~150 us exit delays each thread wakeup, at the cost of holding those CPUs at full load. B200 host with C6 on, V2 Pro AR32: C128 786x -> 972x; no change on an H200 host with C6 off.
    keep_cpus_awake: bool = False


class GPTSoVITSEngineStageConfig(EngineStageConfig):
    factory: GPTSoVITSEngineFactoryArgs = Field(
        default_factory=GPTSoVITSEngineFactoryArgs
    )


class GPTSoVITSVocoderFactoryArgs(FactoryArgs):
    """SoVITS waveform and flow precision. V5 keeps the first waveform stage in float32."""

    # note (XXXXRT666): against fp32 on one H200, v2 waveform SNR is 52 dB with an fp16 generator and 35 dB in bf16; V5 mel SNR is 61-64 dB with an fp16 flow model and 42-44 dB in bf16
    dtype: ModelDtype = "float16"
    # note (XXXXRT666): the checkpoint and device determine the cache policy before graph capture.
    block_cache: BlockCacheMode = "auto"
    block_cache_threshold: float | None = Field(default=None, ge=0.0)
    block_cache_warmup_steps: int | None = Field(default=None, ge=0)
    block_cache_downsample: int = Field(default=4, ge=1)


class GPTSoVITSVocoderStageConfig(StageConfig):
    factory: GPTSoVITSVocoderFactoryArgs = Field(
        default_factory=GPTSoVITSVocoderFactoryArgs
    )


class GPTSoVITSPipelineConfig(PipelineConfig):
    """One reference clip with its transcript; Chinese, English or mixed text."""

    architecture: ClassVar[str] = ARCHITECTURE
    server_warmup_request_factory: ClassVar[str | None] = (
        f"{PACKAGE}.request_builders.build_server_warmup_request"
        if current_platform.is_cuda() or current_platform.is_npu()
        else None
    )
    max_speech_input_chars: ClassVar[int] = MAX_REQUEST_CHARACTERS
    required_speech_reference_count: ClassVar[int | None] = 1
    speech_reference_text_required: ClassVar[bool] = True
    speech_request_validator_factory: ClassVar[str | None] = (
        f"{PACKAGE}.request_builders.GPTSoVITSSpeechRequestValidator"
    )
    stage_config_types: ClassVar[dict[str, type[StageConfig]]] = {
        "preprocessing": GPTSoVITSPreprocessingStageConfig,
        "tts_engine": GPTSoVITSEngineStageConfig,
        "vocoder": GPTSoVITSVocoderStageConfig,
    }

    model_path: str
    stages: list[StageConfig] = [
        GPTSoVITSPreprocessingStageConfig(
            name="preprocessing",
            process="pipeline",
            factory_path=f"{PACKAGE}.stages.create_preprocessing_executor",
            gpu=0,
            next="tts_engine",
            stream_to=["tts_engine"],
            stream_done_to_fn=f"{PACKAGE}.scheduler.engine_stream_targets",
        ),
        GPTSoVITSEngineStageConfig(
            name="tts_engine",
            process="pipeline",
            factory_path=f"{PACKAGE}.stages.create_tts_engine_executor",
            gpu=0,
            next="vocoder",
            can_accept_stream_before_payload=True,
            stream_to=["vocoder"],
            stream_done_to_fn=f"{PACKAGE}.scheduler.vocoder_stream_targets",
        ),
        GPTSoVITSVocoderStageConfig(
            name="vocoder",
            process="pipeline",
            factory_path=f"{PACKAGE}.stages.create_vocoder_executor",
            gpu=0,
            terminal=True,
            can_accept_stream_before_payload=True,
        ),
    ]

    def stage_factory_kwargs(self, stage_name: str) -> dict[str, int | None]:
        if stage_name not in ("tts_engine", "preprocessing") or not (
            current_platform.is_cuda() or current_platform.is_npu()
        ):
            return {}
        else:
            engine = self.stage_named("tts_engine")
            vocoder = self.stage_named("vocoder")
        if (
            not engine.process
            or engine.process != vocoder.process
            or engine.gpu != vocoder.gpu
            or "vocoder" not in engine.stream_to
            or not vocoder.can_accept_stream_before_payload
        ):
            return {}
        else:
            assert isinstance(vocoder.factory, GPTSoVITSVocoderFactoryArgs)
        if stage_name == "tts_engine":
            return {"prefix_rows": vocoder.factory.max_batch_size}
        else:
            frontend = self.stage_named("preprocessing")
        if (
            frontend.process == engine.process
            and frontend.gpu == engine.gpu
            and "tts_engine" in frontend.stream_to
            and engine.can_accept_stream_before_payload
        ):
            return {"stream_first_sentence": True}
        else:
            return {}

    def resolved_env_defaults(self) -> dict[str, str]:
        defaults = super().resolved_env_defaults()
        if current_platform.is_npu():
            defaults.setdefault("PER_STREAM_QUEUE", "1")
        else:
            pass
        return defaults

    def resolved_stage_env_defaults(self, stage_name: str) -> dict[str, str]:
        defaults = super().resolved_stage_env_defaults(stage_name)
        stage = self.stage_named(stage_name)
        if isinstance(stage, GPTSoVITSEngineStageConfig) and current_platform.is_npu():
            defaults.setdefault("SGLANG_NPU_USE_TRITON_PREFIX_KV_CACHE_STORE", "1")
        elif (
            isinstance(stage, GPTSoVITSEngineStageConfig) and current_platform.is_cuda()
        ):
            overrides = stage.engine.overrides() if stage.engine else {}
            backend = overrides.get("decode_attention_backend") or overrides.get(
                "attention_backend", ATTENTION_BACKEND
            )
            # note (XXXXRT666): Triton builds decode metadata on the device from live sequence lengths and request indices.
            if (
                backend == "triton"
                and overrides.get("dtype", stage.factory.dtype) == "float16"
                and not overrides.get(
                    "disable_cuda_graph", not stage.factory.cuda_graph
                )
            ):
                defaults.setdefault("SGLANG_ENABLE_METADATA_GLUE_GRAPH", "1")
            else:
                pass
        else:
            pass
        return defaults

    def supports_uploaded_voice_references(self) -> bool:
        return True


EntryClass = GPTSoVITSPipelineConfig
