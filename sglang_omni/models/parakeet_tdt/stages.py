# SPDX-License-Identifier: Apache-2.0
"""Transformers-backed, dynamically batched Parakeet TDT transcription."""

import logging
import math
import time
from importlib.util import find_spec
from typing import Literal

import numpy as np
import torch
from pydantic import BaseModel, Field
from transformers import (
    AutoProcessor,
    BatchFeature,
    ParakeetFeatureExtractor,
    ParakeetForTDT,
    ParakeetProcessor,
)
from transformers.utils import PaddingStrategy, TensorType

try:
    from torchao.prototype.mx_formats import NVFP4DynamicActivationNVFP4WeightConfig
    from torchao.quantization import (
        Float8DynamicActivationFloat8WeightConfig,
        PerRow,
        quantize_,
    )
    from torchao.quantization.quantize_.common import KernelPreference
except ImportError:
    NVFP4DynamicActivationNVFP4WeightConfig = None
    Float8DynamicActivationFloat8WeightConfig = None
    PerRow = None
    quantize_ = None
    KernelPreference = None

from sglang_omni.models.parakeet_tdt.config import MAX_AUDIO_DURATION_SECONDS
from sglang_omni.preprocessing.transcription import PreparedAudio, prepare_audio
from sglang_omni.proto.request import StagePayload
from sglang_omni.scheduling.simple_scheduler import SimpleScheduler
from sglang_omni.utils.device import resolve_device_spec

SAMPLE_RATE = 16000
# note (Mayank Jain): all-zero padding rows otherwise produce zero FP8 scales and NaNs.
MIN_FP8_ACTIVATION_MAGNITUDE = 1e-12
logger = logging.getLogger(__name__)


class DeviceParakeetFeatureExtractor(ParakeetFeatureExtractor):
    """Keep padded audio and lengths on the spectrogram computation device."""

    compute_device: torch.device = torch.device("cpu")

    def pad(
        self,
        processed_features: (
            BatchFeature
            | list[BatchFeature]
            | dict[str, BatchFeature]
            | dict[str, list[BatchFeature]]
            | list[dict[str, BatchFeature]]
        ),
        padding: bool | str | PaddingStrategy = True,
        max_length: int | None = None,
        truncation: bool = False,
        pad_to_multiple_of: int | None = None,
        return_attention_mask: bool | None = None,
        return_tensors: str | TensorType | None = None,
    ) -> BatchFeature:
        features = super().pad(
            processed_features,
            padding=padding,
            max_length=max_length,
            truncation=truncation,
            pad_to_multiple_of=pad_to_multiple_of,
            return_attention_mask=return_attention_mask,
            return_tensors=return_tensors,
        )
        return features.to(self.compute_device)


def encoder_feed_forward_linear(module: torch.nn.Module, name: str) -> bool:
    return isinstance(module, torch.nn.Linear) and any(
        component in {"feed_forward1", "feed_forward2"} for component in name.split(".")
    )


class ParakeetTdtParameters(BaseModel):
    """Reject decoding controls that greedy TDT cannot honor."""

    language: str | None = Field(default=None, pattern=r"^(auto|[a-z]{2})$")
    task: Literal["transcribe"] = "transcribe"
    temperature: Literal[0.0] | None = None
    prompt: Literal[""] | None = None
    repetition_penalty: Literal[1.0] | None = None
    beam_width: Literal[1] | None = None
    beam_search_diversity_rate: Literal[0.0] | None = None
    max_new_tokens: int | None = Field(default=None, gt=0, strict=True)
    segment_timestamps: Literal[False] = False
    detect_language: Literal[False] = False


class ParakeetTdtRunner:
    """Own one model instance; generate calls run serially on the scheduler."""

    def __init__(
        self,
        model_path: str,
        *,
        device: str,
        dtype: Literal["float32", "float16", "bfloat16"],
        max_new_tokens: int | None,
        quantization: Literal["none", "fp8", "nvfp4"] | None = None,
        compile_feed_forward: bool = False,
        max_audio_seconds: float = MAX_AUDIO_DURATION_SECONDS,
        leading_silence_seconds: float = 0.0,
    ) -> None:
        self.device: torch.device = torch.device(device)
        if not math.isfinite(max_audio_seconds) or not 0 < max_audio_seconds <= 120:
            raise ValueError("max_audio_seconds must be finite and within (0, 120]")
        elif (
            not math.isfinite(leading_silence_seconds)
            or not 0 <= leading_silence_seconds <= 5
        ):
            raise ValueError("leading_silence_seconds must be finite and within [0, 5]")
        else:
            self.max_audio_seconds = max_audio_seconds
            self.leading_silence_samples = round(leading_silence_seconds * SAMPLE_RATE)
        quantization = "none" if quantization is None else quantization
        if quantization not in {"none", "fp8", "nvfp4"}:
            raise ValueError(f"Unsupported TDT quantization: {quantization}")
        elif quantization == "none":
            pass
        elif dtype != "bfloat16" or self.device.type != "cuda":
            raise ValueError("TDT quantization requires bfloat16 on a CUDA device")
        elif quantize_ is None:
            raise ValueError(
                "TDT quantization requires compatible torchao (tested: 0.18.0)"
            )
        else:
            capability = torch.cuda.get_device_capability(self.device)
            minimum_capability = (8, 9) if quantization == "fp8" else (10, 0)
            if capability < minimum_capability:
                raise ValueError(
                    f"{quantization} requires SM {minimum_capability} or newer"
                )
            elif quantization == "nvfp4" and find_spec("mslk") is None:
                raise ValueError(
                    "NVFP4 requires mslk for fused activation quantization"
                )
            else:
                pass
        self.dtype: torch.dtype = {
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
        }[dtype]
        self.max_new_tokens: int | None = max_new_tokens
        self.processor: ParakeetProcessor = AutoProcessor.from_pretrained(model_path)
        self.feature_extractor: DeviceParakeetFeatureExtractor = (
            DeviceParakeetFeatureExtractor.from_pretrained(model_path)
        )
        self.feature_extractor.compute_device = self.device
        self.model: ParakeetForTDT = (
            ParakeetForTDT.from_pretrained(model_path, dtype=self.dtype)
            .to(self.device)
            .eval()
        )
        if quantization == "none":
            pass
        else:
            configuration = (
                Float8DynamicActivationFloat8WeightConfig(
                    granularity=PerRow(),
                    kernel_preference=KernelPreference.TORCH,
                    activation_value_lb=MIN_FP8_ACTIVATION_MAGNITUDE,
                )
                if quantization == "fp8"
                else NVFP4DynamicActivationNVFP4WeightConfig(use_triton_kernel=True)
            )
            linear_count = sum(
                encoder_feed_forward_linear(module, name)
                for name, module in self.model.encoder.named_modules()
            )
            if linear_count == 0:
                raise ValueError("No Parakeet encoder FFN linear layers found")
            else:
                quantize_(
                    self.model.encoder,
                    configuration,
                    filter_fn=encoder_feed_forward_linear,
                )
                logger.info(
                    f"Using {quantization} for {linear_count} encoder FFN linear layers; remaining layers use BF16"
                )
        if quantization != "none" or compile_feed_forward:
            for block in self.model.encoder.layers:
                for feed_forward in (block.feed_forward1, block.feed_forward2):
                    feed_forward.compile(
                        fullgraph=True, dynamic=True, mode="max-autotune-no-cudagraphs"
                    )
            logger.info("Compiled encoder feed-forward blocks with dynamic shapes")
        else:
            pass

    def __call__(self, payload: StagePayload) -> StagePayload:
        result = self.run_batch([payload])[0]
        if isinstance(result, Exception):
            raise result
        else:
            return result

    @torch.inference_mode()
    def run_batch(self, payloads: list[StagePayload]) -> list[StagePayload | Exception]:
        started_at_seconds = time.perf_counter()
        results: dict[int, StagePayload | Exception] = {}
        prepared_audio: dict[int, PreparedAudio] = {}
        groups: dict[int | None, list[int]] = {}
        for index, payload in enumerate(payloads):
            try:
                parameters = ParakeetTdtParameters.model_validate(
                    payload.request.params
                )
                prepared_audio[index] = prepare_audio(
                    payload,
                    source_name="Parakeet TDT",
                    target_sample_rate=SAMPLE_RATE,
                    max_duration_s=self.max_audio_seconds,
                )
            except ValueError as error:
                results[index] = ValueError(f"Parakeet TDT request: {error}")
                continue
            else:
                token_limit = (
                    parameters.max_new_tokens
                    if parameters.max_new_tokens is not None
                    else self.max_new_tokens
                )
                groups.setdefault(token_limit, []).append(index)

        for token_limit, indices in groups.items():
            waveforms = [prepared_audio[index].waveform for index in indices]
            if self.leading_silence_samples:
                waveforms = [
                    np.pad(waveform, (self.leading_silence_samples, 0))
                    for waveform in waveforms
                ]
            else:
                pass
            inputs = self.feature_extractor(
                waveforms,
                sampling_rate=SAMPLE_RATE,
                padding=True,
                return_attention_mask=True,
                return_tensors="pt",
                device=str(self.device),
            ).to(self.device, dtype=self.dtype)
            generation_options = (
                {} if token_limit is None else {"max_new_tokens": token_limit}
            )
            model_started_at_seconds = time.perf_counter()
            generated = self.model.generate(
                **inputs,
                **generation_options,
                do_sample=False,
                return_dict_in_generate=False,
            )
            texts = self.processor.batch_decode(
                generated.sequences, skip_special_tokens=True
            )
            model_latency_seconds = time.perf_counter() - model_started_at_seconds
            for index, text in zip(indices, texts, strict=True):
                payload = payloads[index]
                results[index] = StagePayload(
                    request_id=payload.request_id,
                    request=payload.request,
                    data={
                        "text": text.strip(),
                        "language": None,
                        "duration_s": prepared_audio[index].duration_s,
                        "asr_latency_s": time.perf_counter() - started_at_seconds,
                        "model_latency_s": model_latency_seconds,
                        "usage": {"engine_time_s": model_latency_seconds},
                        "modality": "text",
                    },
                )
        return [results[index] for index in range(len(payloads))]


def create_parakeet_tdt_executor(
    model_path: str,
    *,
    device: str | None = None,
    gpu_id: int | None = None,
    dtype: Literal["float32", "float16", "bfloat16"] = "float32",
    max_batch_size: int = 8,
    max_batch_wait_ms: float = 2.0,
    max_new_tokens: int | None = None,
    quantization: Literal["none", "fp8", "nvfp4"] | None = None,
    compile_feed_forward: bool = False,
    max_audio_seconds: float = MAX_AUDIO_DURATION_SECONDS,
    leading_silence_seconds: float = 0.0,
) -> SimpleScheduler[StagePayload, StagePayload]:
    if max_batch_size < 1 or (max_new_tokens is not None and max_new_tokens < 1):
        raise ValueError("Batch size and output-token limits must be positive")
    elif not math.isfinite(max_batch_wait_ms) or max_batch_wait_ms < 0:
        raise ValueError("max_batch_wait_ms must be finite and non-negative")
    else:
        runner = ParakeetTdtRunner(
            model_path,
            device=resolve_device_spec(device, gpu_id),
            dtype=dtype,
            max_new_tokens=max_new_tokens,
            quantization=quantization,
            compile_feed_forward=compile_feed_forward,
            max_audio_seconds=max_audio_seconds,
            leading_silence_seconds=leading_silence_seconds,
        )
        return SimpleScheduler(
            runner,
            batch_compute_fn=runner.run_batch,
            max_batch_size=max_batch_size,
            max_batch_wait_ms=max_batch_wait_ms,
        )
