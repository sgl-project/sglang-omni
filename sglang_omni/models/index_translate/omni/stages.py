# SPDX-License-Identifier: Apache-2.0
"""Stage factories for the five-stage Index-Translate-Omni pipeline."""

from __future__ import annotations

from collections.abc import Mapping

import torch
from sglang.srt.managers.mm_schedule import init_mm_embedding_cache
from sglang.srt.server_args import ServerArgs
from transformers import AutoTokenizer

from sglang_omni.models.index_translate.checkpoint_omni import prepare_split_views
from sglang_omni.models.index_translate.constants import DEFAULT_OMNI_CONTEXT_LENGTH
from sglang_omni.models.index_translate.omni.components.audio_encoder import (
    IndexOmniAudioEncoder,
)
from sglang_omni.models.index_translate.omni.components.image_encoder import (
    IndexOmniImageEncoder,
)
from sglang_omni.models.index_translate.omni.components.preprocessor import (
    DEFAULT_MAX_IMAGE_BYTES,
    IndexOmniPreprocessor,
)
from sglang_omni.models.index_translate.registration import (
    register_multimodal_architectures,
)
from sglang_omni.profiler.event_recorder import emit
from sglang_omni.proto import StagePayload
from sglang_omni.scheduling.bootstrap import InfrastructureOptions
from sglang_omni.scheduling.engine_factory import (
    AsrEngineBuilder,
    GenerationDefaults,
    SchedulerExtras,
)
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from sglang_omni.scheduling.simple_scheduler import SimpleScheduler
from sglang_omni.utils.device import resolve_concrete_device

from .payload_types import AUDIO_STAGE, IMAGE_STAGE, IndexOmniPipelineState
from .request_builders import (
    IndexOmniThinkerRequestBuilder,
    IndexOmniThinkerRequestData,
    IndexOmniThinkerResultAdapter,
)

DEFAULT_MAX_NEW_TOKENS = 256
DEFAULT_ENCODER_MEM_RESERVE = 0.05
MIN_COLOCATED_MEM_FRACTION = 0.1


def run_image_encoder_payload(
    model: IndexOmniImageEncoder,
    payload: StagePayload,
) -> StagePayload:
    state = IndexOmniPipelineState.from_dict(payload.data)
    inputs = state.encoder_inputs.get(IMAGE_STAGE)
    if not isinstance(inputs, dict):
        raise ValueError("image_encoder payload has no image inputs")
    else:
        pass
    pixel_values = inputs.get("pixel_values")
    image_grid_thw = inputs.get("image_grid_thw")
    if not isinstance(pixel_values, torch.Tensor) or not isinstance(
        image_grid_thw, torch.Tensor
    ):
        raise ValueError("image_encoder needs pixel_values and image_grid_thw tensors")
    else:
        pass
    with torch.no_grad():
        outputs = model(pixel_values=pixel_values, image_grid_thw=image_grid_thw)
    projected = IndexOmniPipelineState(
        encoder_outs={IMAGE_STAGE: dict(outputs)},
    )
    return StagePayload(
        request_id=payload.request_id,
        request=payload.request,
        data=projected.to_dict(),
    )


def run_audio_encoder_payload(
    model: IndexOmniAudioEncoder,
    payload: StagePayload,
) -> StagePayload:
    state = IndexOmniPipelineState.from_dict(payload.data)
    inputs = state.encoder_inputs.get(AUDIO_STAGE)
    if not isinstance(inputs, dict):
        raise ValueError("audio_encoder payload has no audio inputs")
    else:
        pass
    input_features = inputs.get("input_features")
    if not isinstance(input_features, torch.Tensor):
        raise ValueError("audio_encoder needs an input_features tensor")
    else:
        pass
    feature_attention_mask = inputs.get("feature_attention_mask")
    audio_feature_lengths = inputs.get("audio_feature_lengths")
    if feature_attention_mask is not None and not isinstance(
        feature_attention_mask, torch.Tensor
    ):
        raise ValueError("audio feature_attention_mask must be a tensor")
    else:
        pass
    if audio_feature_lengths is not None and not isinstance(
        audio_feature_lengths, torch.Tensor
    ):
        raise ValueError("audio audio_feature_lengths must be a tensor")
    else:
        pass
    with torch.no_grad():
        outputs = model(
            input_features=input_features,
            feature_attention_mask=feature_attention_mask,
            audio_feature_lengths=audio_feature_lengths,
        )
    projected = IndexOmniPipelineState(
        encoder_outs={AUDIO_STAGE: dict(outputs)},
    )
    return StagePayload(
        request_id=payload.request_id,
        request=payload.request,
        data=projected.to_dict(),
    )


def create_preprocessing_executor(
    model_path: str,
    *,
    max_seq_len: int | None = None,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    max_concurrency: int = 1,
    min_pixels: int = 65536,
    max_pixels: int = 1048576,
    max_audio_seconds: float = 120.0,
    max_image_bytes: int = DEFAULT_MAX_IMAGE_BYTES,
) -> SimpleScheduler[StagePayload, StagePayload]:
    preprocessor = IndexOmniPreprocessor(
        model_path=model_path,
        max_seq_len=max_seq_len,
        max_new_tokens=max_new_tokens,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
        max_audio_seconds=max_audio_seconds,
        max_image_bytes=max_image_bytes,
    )
    return SimpleScheduler[StagePayload, StagePayload](
        preprocessor,
        max_concurrency=max_concurrency,
    )


def create_image_encoder_executor(
    model_path: str,
    *,
    device: str | None = None,
    gpu_id: int | None = None,
    dtype: str = "float32",
) -> SimpleScheduler[StagePayload, StagePayload]:
    concrete_device = str(resolve_concrete_device(device, gpu_id))
    model = IndexOmniImageEncoder(
        model_path=model_path,
        device=concrete_device,
        dtype=dtype,
    )

    def encode(payload: StagePayload) -> StagePayload:
        emit(
            request_id=payload.request_id,
            stage=None,
            event_name="encoder_start",
            metadata={"modality": "image", "batch_size": 1},
        )
        try:
            return run_image_encoder_payload(model, payload)
        finally:
            emit(
                request_id=payload.request_id,
                stage=None,
                event_name="encoder_end",
                metadata={"modality": "image", "batch_size": 1},
            )

    return SimpleScheduler[StagePayload, StagePayload](encode)


def create_audio_encoder_executor(
    model_path: str,
    *,
    device: str | None = None,
    gpu_id: int | None = None,
    dtype: str | None = None,
) -> SimpleScheduler[StagePayload, StagePayload]:
    concrete_device = str(resolve_concrete_device(device, gpu_id))
    model = IndexOmniAudioEncoder(
        model_path=model_path,
        device=concrete_device,
        dtype=dtype,
    )

    def encode(payload: StagePayload) -> StagePayload:
        emit(
            request_id=payload.request_id,
            stage=None,
            event_name="encoder_start",
            metadata={"modality": "audio", "batch_size": 1},
        )
        try:
            return run_audio_encoder_payload(model, payload)
        finally:
            emit(
                request_id=payload.request_id,
                stage=None,
                event_name="encoder_end",
                metadata={"modality": "audio", "batch_size": 1},
            )

    return SimpleScheduler[StagePayload, StagePayload](encode)


def create_mm_aggregate_executor(
    *,
    device: str | None = None,
    gpu_id: int | None = None,
) -> SimpleScheduler[StagePayload, StagePayload]:
    del device, gpu_id

    def aggregate(payload: StagePayload) -> StagePayload:
        return payload

    return SimpleScheduler[StagePayload, StagePayload](aggregate)


class IndexOmniThinkerEngineBuilder(AsrEngineBuilder[IndexOmniThinkerRequestData]):
    """Build the OmniScheduler around the language-only thinker stage."""

    model_name = "Index-Omni-Thinker"
    supports_context_length_override = True

    def __init__(
        self,
        *,
        max_running_requests: int,
        max_new_tokens: int,
        mem_fraction_static: float | None,
        mm_embedding_cache_size_bytes: int,
        tp_rank: int,
        nccl_port: int | None,
        context_length: int,
    ) -> None:
        self.max_running_requests = max_running_requests
        self.max_new_tokens = max_new_tokens
        self.mem_fraction_static = mem_fraction_static
        self.mm_embedding_cache_size_bytes = mm_embedding_cache_size_bytes
        self.tp_rank = tp_rank
        self.nccl_port = nccl_port
        self.context_length = context_length
        self.model_arch_override: str | None = None

    def resolve_checkpoint(self, model_path: str) -> str:
        views = prepare_split_views(model_path)
        self.model_arch_override = views.thinker_architecture
        return str(views.language)

    def infra_kwargs(self) -> InfrastructureOptions:
        return {"tp_rank": self.tp_rank, "nccl_port": self.nccl_port}

    def resolve_context_length(
        self,
        checkpoint_dir: str,
        *,
        server_args_overrides: Mapping[str, object] | None = None,
    ) -> int:
        del checkpoint_dir, server_args_overrides
        return self.context_length

    def pre_infra_setup(self, checkpoint_dir: str) -> None:
        register_multimodal_architectures()
        tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir)
        self.request_builder = IndexOmniThinkerRequestBuilder(
            tokenizer=tokenizer,
            max_new_tokens=self.max_new_tokens,
        )
        self.result_adapter = IndexOmniThinkerResultAdapter(tokenizer=tokenizer)

    def generation_defaults(self, *, dtype: str) -> GenerationDefaults:
        return {
            "max_running_requests": self.max_running_requests,
            "disable_cuda_graph": True,
            "disable_overlap_schedule": True,
            # Qwen3.5 mixes linear-attention layers; the radix cache only
            # restores attention KV, not the GatedDeltaNet state.
            "disable_radix_cache": True,
            "enable_torch_compile": False,
            "attention_backend": "triton",
            "mem_fraction_static": self.mem_fraction_static,
            "max_prefill_tokens": 8192,
            "chunked_prefill_size": 8192,
            "sampling_backend": "pytorch",
            "dtype": dtype,
        }

    def customize_server_args(self, server_args: ServerArgs) -> None:
        del server_args

    def make_adapters(
        self,
        model: torch.nn.Module,
    ) -> tuple[IndexOmniThinkerRequestBuilder, IndexOmniThinkerResultAdapter]:
        del model
        init_mm_embedding_cache(self.mm_embedding_cache_size_bytes)
        return self.request_builder, self.result_adapter

    def extra_scheduler_kwargs(self) -> SchedulerExtras[IndexOmniThinkerRequestData]:
        return {}


def create_thinker_executor(
    model_path: str,
    *,
    device: str | None = None,
    gpu_id: int | None = None,
    dtype: str = "bfloat16",
    max_running_requests: int = 2,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    mem_fraction_static: float | None = None,
    encoder_mem_reserve: float = DEFAULT_ENCODER_MEM_RESERVE,
    context_length: int = DEFAULT_OMNI_CONTEXT_LENGTH,
    mm_embedding_cache_size_bytes: int = 0,
    tp_rank: int = 0,
    tp_size: int = 1,
    nccl_port: int | None = None,
    total_gpu_memory_fraction: float | None = None,
    server_args_overrides: Mapping[str, object] | None = None,
) -> OmniScheduler[IndexOmniThinkerRequestData]:
    resolved_mem_fraction = mem_fraction_static
    if resolved_mem_fraction is None and total_gpu_memory_fraction is not None:
        resolved_mem_fraction = round(
            float(total_gpu_memory_fraction) - float(encoder_mem_reserve),
            3,
        )
        if resolved_mem_fraction < MIN_COLOCATED_MEM_FRACTION:
            raise ValueError(
                "thinker gpu_memory_fraction minus encoder_mem_reserve is below "
                f"the safe floor {MIN_COLOCATED_MEM_FRACTION}; got "
                f"{resolved_mem_fraction:.3f}"
            )
        else:
            pass
    else:
        pass
    builder = IndexOmniThinkerEngineBuilder(
        max_running_requests=max_running_requests,
        max_new_tokens=max_new_tokens,
        mem_fraction_static=resolved_mem_fraction,
        mm_embedding_cache_size_bytes=mm_embedding_cache_size_bytes,
        tp_rank=tp_rank,
        nccl_port=nccl_port,
        context_length=context_length,
    )
    return builder.build(
        model_path,
        device=device,
        gpu_id=gpu_id,
        dtype=dtype,
        server_args_overrides={**(server_args_overrides or {}), "tp_size": tp_size},
    )


__all__ = [
    "create_audio_encoder_executor",
    "create_image_encoder_executor",
    "create_mm_aggregate_executor",
    "create_preprocessing_executor",
    "create_thinker_executor",
]
