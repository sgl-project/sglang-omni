# SPDX-License-Identifier: Apache-2.0
"""Factories for preprocessing, AR generation, text decoding and the vocoder."""

from collections.abc import Mapping
from functools import partial

from transformers import AutoTokenizer

from sglang_omni.models.moss_speech.codec import (
    DEFAULT_CODEC,
    MossSpeechCodec,
    resolve_codec_directory,
)
from sglang_omni.models.moss_speech.engine_builder import MossSpeechEngineBuilder
from sglang_omni.models.moss_speech.hf_config import (
    MossSpeechConfig,
    ensure_moss_speech_config_registered,
)
from sglang_omni.models.moss_speech.request_builders import (
    MossSpeechSGLangRequestData,
    decode_text,
    preprocess_request,
)
from sglang_omni.proto.request import StagePayload
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from sglang_omni.scheduling.simple_scheduler import SimpleScheduler
from sglang_omni.utils.device import resolve_concrete_device


def create_preprocessing_executor(
    model_path: str,
    *,
    codec_path: str = DEFAULT_CODEC,
    device: str | None = None,
    gpu_id: int | None = None,
) -> SimpleScheduler[StagePayload, StagePayload]:
    concrete_device = resolve_concrete_device(device, gpu_id)
    ensure_moss_speech_config_registered()
    config = MossSpeechConfig.from_pretrained(model_path)
    config.validate_token_ids()
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False)
    codec = MossSpeechCodec(
        resolve_codec_directory(codec_path),
        concrete_device,
        load_decoder=False,
    )
    return SimpleScheduler(
        partial(
            preprocess_request, tokenizer=tokenizer, audio_encoder=codec, config=config
        ),
        shutdown_callback=codec.close,
    )


def create_ar_engine_executor(
    model_path: str,
    *,
    device: str | None = None,
    gpu_id: int | None = None,
    total_gpu_memory_fraction: float | None = None,
    process_total_gpu_memory_fraction: float | None = None,
    server_args_overrides: Mapping[str, object] | None = None,
) -> OmniScheduler[MossSpeechSGLangRequestData]:
    return MossSpeechEngineBuilder().build(
        model_path,
        device=device,
        gpu_id=gpu_id,
        dtype="bfloat16",
        server_args_overrides=server_args_overrides,
        total_gpu_memory_fraction=(
            process_total_gpu_memory_fraction
            if process_total_gpu_memory_fraction is not None
            else total_gpu_memory_fraction
        ),
    )


def create_text_decode_executor(
    model_path: str,
) -> SimpleScheduler[StagePayload, StagePayload]:
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False)
    return SimpleScheduler(partial(decode_text, tokenizer=tokenizer))


def create_audio_vocoder_executor(
    model_path: str,
    *,
    codec_path: str = DEFAULT_CODEC,
    device: str | None = None,
    gpu_id: int | None = None,
) -> SimpleScheduler[StagePayload, StagePayload]:
    """The codec has its own checkpoint; model_path is part of the factory interface."""
    concrete_device = resolve_concrete_device(device, gpu_id)
    codec = MossSpeechCodec(
        resolve_codec_directory(codec_path),
        concrete_device,
        load_decoder=True,
    )
    return SimpleScheduler(codec.decode, shutdown_callback=codec.close)
