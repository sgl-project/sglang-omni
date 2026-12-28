# SPDX-License-Identifier: Apache-2.0
"""Stage factories for the Qwen3-TTS Base pipeline."""

from __future__ import annotations

import functools
import logging
import os
import threading
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Literal, TypedDict

import torch
from transformers.models.mimi.modeling_mimi import MimiEuclideanCodebook

from sglang_omni.models.qwen3_tts.compat import (
    apply_qwen_tts_transformers_compatibility_patches,
)
from sglang_omni.models.qwen3_tts.config import (
    load_qwen3_tts_checkpoint_config,
    normalize_qwen3_tts_model_type,
)
from sglang_omni.models.qwen3_tts.reference_encoder_cuda_graph import (
    DEFAULT_QWEN3_TTS_REFERENCE_ENCODER_BUCKET_FRAMES,
    pad_convs_by_integers,
)
from sglang_omni.models.qwen3_tts.request_builders import (
    Qwen3TTSReferenceEncoderStats,
    Qwen3TTSSGLangRequestData,
    Qwen3TTSStreamCodeBatching,
    bind_preprocessing_thread_device,
    cleanup_prepared_qwen3_tts_request,
    preprocess_qwen3_tts_payload,
    qwen3_tts_reference_encoder_stats,
)
from sglang_omni.models.qwen3_tts.streaming_vocoder import (
    DEFAULT_QWEN3_TTS_LEFT_CONTEXT_FRAMES,
    DEFAULT_QWEN3_TTS_STREAM_FOLLOWUP_STRIDE,
    DEFAULT_QWEN3_TTS_STREAM_STRIDE,
    Qwen3TTSStreamingVocoderScheduler,
    UnsupportedAdminData,
    is_async_decode,
    resolve_stream_chunk_schedule,
)
from sglang_omni.models.weight_loader import load_weights_by_prefix
from sglang_omni.platforms import current_platform
from sglang_omni.proto.admin import ADMIN_MODEL_INFO
from sglang_omni.proto.request import StagePayload
from sglang_omni.scheduling.threaded_simple_scheduler import ThreadedSimpleScheduler
from sglang_omni.utils.checkpoint import resolve_checkpoint as _resolve_checkpoint
from sglang_omni.utils.device import resolve_concrete_device
from sglang_omni.utils.hf import use_text_rope
from sglang_omni.utils.json import JsonValue

if current_platform.is_npu():
    import torch_npu
else:
    torch_npu = None

if TYPE_CHECKING:
    from qwen_tts import Qwen3TTSTokenizer

    from sglang_omni.scheduling.omni_scheduler import OmniScheduler
else:
    pass

logger = logging.getLogger(__name__)

_SPEECH_TOKENIZERS: dict[tuple[str, str, str, str | None], "Qwen3TTSTokenizer"] = {}
_SPEECH_TOKENIZERS_LOCK = threading.Lock()

_QWEN_TTS_INSTALL_HINT = (
    "Qwen3-TTS support requires the official `qwen-tts` package:\n"
    "    apt-get update && apt-get install -y sox\n"
    "    uv pip install --no-deps sox einops\n"
    "    uv pip install --no-deps qwen-tts==0.1.1\n"
    "`--no-deps` is required on both lines: qwen-tts pins Transformers 4.57.3, "
    "and resolving sox lifts numpy past the numba==0.65.1 ceiling. See "
    "docs/cookbook/qwen3_tts.md."
)

_NPU_UNSUPPORTED_ATTN_IMPLEMENTATIONS = frozenset(
    {"flash_attention_2", "flash_attention_3", "flash_attention_4"}
)

# note (luojiaxuan): on SeedTTS EN x-vector-only clones, masking two frames cuts
# the share of onsets past 160 ms from 95% to 47% (1.7B Base) and from 86% to 23%
# (0.6B Base); a third frame changes nothing further.
DEFAULT_LEADING_SILENCE_MASK_FRAMES = 2


def resolve_qwen3_tts_attn_implementation(
    device: str | torch.device,
    attn_implementation: str | None,
) -> str | None:
    device_type = str(device).strip().partition(":")[0].lower()
    if not current_platform.is_npu() or device_type != "npu":
        return attn_implementation
    else:
        pass
    if attn_implementation in _NPU_UNSUPPORTED_ATTN_IMPLEMENTATIONS:
        raise ValueError(
            "Qwen3-TTS speech tokenizer cannot use "
            f"attn_implementation={attn_implementation!r} on NPU; use 'sdpa'"
        )
    else:
        pass
    return attn_implementation or "sdpa"


def load_float32_encoder_weights(
    tokenizer: "Qwen3TTSTokenizer", checkpoint_dir: str
) -> None:
    """Give the codec encoder its float32 checkpoint weights and build its codebook tables from them; the decoder is untouched."""
    # note (ratish): the encoder's quantizers pick each codeword by nearest distance, which bf16 rounding flips, so the encoder keeps the checkpoint's float32.
    encoder = tokenizer.model.encoder
    encoder.to(torch.float32)
    encoder.load_state_dict(
        load_weights_by_prefix(
            os.path.join(checkpoint_dir, "speech_tokenizer"), prefix="encoder."
        )
    )
    # note (ratish): a table built lazily by the first encode sits inside that encode's float32 activations and keeps them reserved when the KV pool is sized.
    for module in encoder.modules():
        if isinstance(module, MimiEuclideanCodebook):
            module.embed
        else:
            pass


def load_qwen3_tts_tokenizer(
    model_path: str,
    *,
    device: str,
    dtype: str,
    attn_implementation: str | None,
    float32_encoder: bool,
) -> "Qwen3TTSTokenizer":
    apply_qwen_tts_transformers_compatibility_patches()
    try:
        from qwen_tts import Qwen3TTSTokenizer
    except ImportError as exc:
        raise RuntimeError(_QWEN_TTS_INSTALL_HINT) from exc

    attn_implementation = resolve_qwen3_tts_attn_implementation(
        device, attn_implementation
    )
    checkpoint_dir = _resolve_checkpoint(model_path)
    tokenizer_path = os.path.join(checkpoint_dir, "speech_tokenizer")
    torch_dtype = getattr(torch, dtype) if isinstance(dtype, str) else dtype
    # note(ratish): one copy per process. The vocoder loads it first and the
    # engine attaches the same object, so it is resident before the KV pool is sized.
    key = (tokenizer_path, str(device), str(torch_dtype), attn_implementation)
    with _SPEECH_TOKENIZERS_LOCK:
        tokenizer = _SPEECH_TOKENIZERS.get(key)
        if tokenizer is not None:
            logger.info(
                f"Reusing the Qwen3-TTS speech tokenizer from {tokenizer_path} on {device}"
            )
            # note (ratish): a stage that only decodes may have loaded this copy first, so a caller that encodes still gets the float32 encoder.
            if (
                float32_encoder
                and next(tokenizer.model.encoder.parameters()).dtype != torch.float32
            ):
                logger.info(
                    "Giving the reused Qwen3-TTS speech tokenizer's encoder its "
                    f"float32 weights on {device}"
                )
                load_float32_encoder_weights(tokenizer, checkpoint_dir)
            else:
                pass
            return tokenizer
        else:
            pass
        kwargs: dict[str, str | torch.dtype] = {
            "device_map": device,
            "dtype": torch_dtype,
        }
        if attn_implementation is not None:
            kwargs["attn_implementation"] = attn_implementation
        else:
            pass

        logger.info(
            "Loading Qwen3-TTS speech tokenizer from %s on %s "
            "with attn_implementation=%s",
            tokenizer_path,
            device,
            attn_implementation or "upstream-default",
        )
        tokenizer = Qwen3TTSTokenizer.from_pretrained(tokenizer_path, **kwargs)
        # note (siju-samuel): Transformers re-creates inv_freq only for classes named *RotaryEmbedding; qwen-tts spells it Rotatory, so the load leaves uninitialized memory there.
        rotary = tokenizer.model.decoder.pre_transformer.rotary_emb
        inverse_frequencies, _ = rotary.rope_init_fn(
            rotary.config, rotary.inv_freq.device
        )
        rotary.inv_freq.copy_(inverse_frequencies)
        rotary.original_inv_freq = rotary.inv_freq
        # note (ratish): converted right after the load, so the process's later allocations reuse the bf16 weights it frees; converted later, they sit between the decoder's weights and shrink the KV pool.
        if float32_encoder:
            load_float32_encoder_weights(tokenizer, checkpoint_dir)
        else:
            pass
        pad_convs_by_integers(tokenizer.model.encoder)
        _SPEECH_TOKENIZERS[key] = tokenizer
        return tokenizer


def register_qwen3_tts_hf_config() -> None:
    apply_qwen_tts_transformers_compatibility_patches()
    try:
        from qwen_tts.core.models import Qwen3TTSConfig
        from transformers import AutoConfig
    except ImportError as exc:
        raise RuntimeError(_QWEN_TTS_INSTALL_HINT) from exc
    if not hasattr(Qwen3TTSConfig, "_sglang_omni_patched"):
        original_init = Qwen3TTSConfig.__init__

        def _patched_init(self, *args, **kwargs):
            original_init(self, *args, **kwargs)
            # note (ratish): the talker's three MRoPE position rows are identical, so it
            # rotates as text RoPE; dropping the MRoPE keys before the runtime reads the
            # text config means no MRoPE positions are built or copied for it.
            use_text_rope(self.talker_config)
            self.text_config = self.talker_config

        Qwen3TTSConfig.__init__ = _patched_init
        Qwen3TTSConfig._sglang_omni_patched = True  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
    else:
        pass
    try:
        AutoConfig.register("qwen3_tts", Qwen3TTSConfig)
    except ValueError:
        pass


def load_qwen3_tts_generate_defaults(checkpoint_dir: str) -> dict[str, JsonValue]:
    import json

    path = os.path.join(checkpoint_dir, "generation_config.json")
    if not os.path.exists(path):
        return {}
    else:
        pass
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, dict) else {}


class Qwen3TTSPreprocessingModelInfo(TypedDict):
    reference_encoders: Qwen3TTSReferenceEncoderStats | None


class Qwen3TTSPreprocessingAdminResult(TypedDict):
    success: bool
    message: str
    data: Qwen3TTSPreprocessingModelInfo | UnsupportedAdminData


class Qwen3TTSPreprocessingScheduler(
    ThreadedSimpleScheduler[StagePayload, StagePayload]
):
    """Preprocessing that reports the graph coverage of the reference encoders it runs."""

    def admin(
        self, action: str, payload: dict[str, object] | None = None
    ) -> Qwen3TTSPreprocessingAdminResult:
        """Report the reference encoders for model_info; skip every other action."""
        # note (Haoling Pu): payload is part of the stage admin contract.
        if action == ADMIN_MODEL_INFO:
            return {
                "success": True,
                "message": "ok",
                "data": {"reference_encoders": qwen3_tts_reference_encoder_stats()},
            }
        else:
            return {
                "success": True,
                "message": f"unsupported admin action: {action}",
                "data": {"skipped": True, "unsupported": True},
            }

    def log_reference_encoder_coverage(self) -> None:
        """Log the reference lengths the encoders replay graphs for."""
        encoder_stats = qwen3_tts_reference_encoder_stats()
        if encoder_stats is None:
            return
        else:
            pass
        coverage: list[str] = []
        # note (Haoling Pu): the codec runner is never built without an encode
        # stream, with graphs disabled, or on a platform that cannot capture it;
        # a built runner is off when it has no backend or its capture failed.
        for name, unit, absent, stats in (
            ("codec", "codec frames", "off (not built)", encoder_stats["codec"]),
            ("speaker", "mel frames", "not loaded", encoder_stats["speaker"]),
        ):
            if stats is None:
                coverage.append(f"{name} {absent}")
            elif stats["enabled"]:
                coverage.append(
                    f"{name} {len(stats['captured'])} graphs up to "
                    f"{max(stats['captured'])} {unit}"
                )
            else:
                coverage.append(
                    f"{name} off ({stats['disable_reason'] or 'not captured'})"
                )
        summary = ", ".join(coverage)
        logger.info(
            f"Qwen3-TTS reference encoder CUDA graphs: {summary}; "
            "longer references and encoders without graphs run eagerly"
        )

    def warm_up_serving_thread(self) -> None:
        # note (Haoling Pu): a process builds all of its stages before starting
        # any, so encoders the engine stage loaded already exist here, and the
        # stage reports ready only after this returns.
        super().warm_up_serving_thread()
        self.log_reference_encoder_coverage()


def create_preprocessing_executor(
    model_path: str,
    *,
    max_concurrency: int = 8,
    stream_codec_output: bool = True,
    load_frontend: bool = False,
    device: str | None = None,
    gpu_id: int | None = None,
    dtype: str = "bfloat16",
    attn_implementation: str | None = None,
) -> Qwen3TTSPreprocessingScheduler:
    if load_frontend:
        load_standalone_preprocessing_context(
            model_path,
            device=device,
            gpu_id=gpu_id,
            dtype=dtype,
            attn_implementation=attn_implementation,
        )
    else:
        pass
    # note (luojiaxuan): preprocessing must admit several requests at once. A
    # serial executor keeps at most one reference-code request in flight, so
    # the speech-tokenizer batcher would only ever see batches of one; the
    # default matches the batcher's max_batch_size.
    return Qwen3TTSPreprocessingScheduler(
        functools.partial(
            preprocess_qwen3_tts_payload,
            default_stream_codec_output=stream_codec_output,
        ),
        max_concurrency=max_concurrency,
        abort_callback=cleanup_prepared_qwen3_tts_request,
        thread_initializer=bind_preprocessing_thread_device,
    )


def load_standalone_preprocessing_context(
    model_path: str,
    *,
    device: str | None,
    gpu_id: int | None,
    dtype: str,
    attn_implementation: str | None,
) -> None:
    """Load the prompt frontend for a preprocessing stage outside the engine process."""
    from transformers import AutoProcessor

    from sglang_omni.models.qwen3_tts import request_builders
    from sglang_omni.models.qwen3_tts.prompt_frontend import (
        load_qwen3_tts_prompt_frontend,
    )

    register_qwen3_tts_hf_config()
    try:
        from qwen_tts import Qwen3TTSModel
    except ImportError as exc:
        raise RuntimeError(_QWEN_TTS_INSTALL_HINT) from exc

    checkpoint_dir = _resolve_checkpoint(model_path)
    device = str(resolve_concrete_device(device, gpu_id))
    torch_dtype = getattr(torch, dtype) if isinstance(dtype, str) else dtype
    logger.info(f"Loading Qwen3-TTS prompt frontend from {checkpoint_dir} on {device}")
    frontend = load_qwen3_tts_prompt_frontend(
        checkpoint_dir, device=device, dtype=torch_dtype
    )
    speech_tokenizer = load_qwen3_tts_tokenizer(
        checkpoint_dir,
        device=device,
        dtype=dtype,
        attn_implementation=attn_implementation,
        float32_encoder=frontend.tts_model_type == "base",
    )
    frontend.load_speech_tokenizer(speech_tokenizer)
    if frontend.speaker_encoder_graph_runner is not None:
        frontend.speaker_encoder_graph_runner.capture(
            DEFAULT_QWEN3_TTS_REFERENCE_ENCODER_BUCKET_FRAMES,
            speech_tokenizer.model.encode_downsample_rate,
        )
    else:
        pass
    processor = AutoProcessor.from_pretrained(checkpoint_dir, fix_mistral_regex=True)
    wrapper = Qwen3TTSModel(
        model=frontend,
        processor=processor,
        generate_defaults=load_qwen3_tts_generate_defaults(checkpoint_dir),
    )
    request_builders.set_qwen3_tts_preprocessing_context(
        model=frontend, wrapper=wrapper, standalone=True
    )


def create_sglang_tts_engine_executor(
    model_path: str,
    *,
    device: str | None = None,
    gpu_id: int | None = None,
    dtype: str = "bfloat16",
    attn_implementation: str | None = None,
    prefill_coalesce_requests: int = 0,
    prefill_coalesce_wait_ms: float = 60.0,
    server_args_overrides: Mapping[str, object] | None = None,
    reference_encoder_cuda_graph_bucket_frames: Sequence[int] = (
        DEFAULT_QWEN3_TTS_REFERENCE_ENCODER_BUCKET_FRAMES
    ),
    leading_silence_mask_frames: int = DEFAULT_LEADING_SILENCE_MASK_FRAMES,
    vocoder_stream_chunks: Mapping[str, object] | None = None,
) -> OmniScheduler[Qwen3TTSSGLangRequestData]:
    from sglang_omni.models.qwen3_tts.engine_builder import Qwen3TtsEngineBuilder

    return Qwen3TtsEngineBuilder(
        attn_implementation=attn_implementation,
        prefill_coalesce_requests=prefill_coalesce_requests,
        prefill_coalesce_wait_ms=prefill_coalesce_wait_ms,
        reference_encoder_cuda_graph_bucket_frames=(
            reference_encoder_cuda_graph_bucket_frames
        ),
        leading_silence_mask_frames=leading_silence_mask_frames,
        stream_code_batching=(
            None
            if vocoder_stream_chunks is None
            else stream_code_batching_for(vocoder_stream_chunks)
        ),
    ).build(
        model_path,
        device=device,
        gpu_id=gpu_id,
        dtype=dtype,
        server_args_overrides=server_args_overrides,
    )


def stream_code_batching_for(
    vocoder_stream_chunks: Mapping[str, object],
) -> Qwen3TTSStreamCodeBatching:
    """The engine's batching of code rows for a vocoder in another process, from the
    chunk settings that vocoder was given (create_vocoder_executor defaults for
    the rest)."""
    stream_stride = int(
        vocoder_stream_chunks.get("stream_stride", DEFAULT_QWEN3_TTS_STREAM_STRIDE)
    )
    stream_followup_stride = int(
        vocoder_stream_chunks.get(
            "stream_followup_stride", DEFAULT_QWEN3_TTS_STREAM_FOLLOWUP_STRIDE
        )
    )
    schedule = resolve_stream_chunk_schedule(
        stream_stride=stream_stride,
        stream_followup_stride=stream_followup_stride,
        stream_initial_followup_stride=vocoder_stream_chunks.get(
            "stream_initial_followup_stride"
        ),
        initial_chunk_frames=vocoder_stream_chunks.get("initial_chunk_frames"),
        stream_chunk_ramp=vocoder_stream_chunks.get("stream_chunk_ramp"),
    )
    return Qwen3TTSStreamCodeBatching(
        every_frames=stream_followup_stride,
        first_chunk_frames=schedule.initial_chunk_frames,
        ramp_frames=sum(schedule.followup_stride_ramp),
        max_first_chunk_frames=stream_stride,
        vocoder_suppresses_bootstrap=bool(
            vocoder_stream_chunks.get("suppress_bootstrap_silence", True)
        ),
    )


create_tts_engine_executor = create_sglang_tts_engine_executor


def create_vocoder_executor(
    model_path: str,
    *,
    device: str | None = None,
    gpu_id: int | None = None,
    dtype: str = "bfloat16",
    attn_implementation: str | None = None,
    max_batch_size: int | None = None,
    max_batch_wait_ms: int | None = None,
    stream_stride: int = DEFAULT_QWEN3_TTS_STREAM_STRIDE,
    stream_followup_stride: int = DEFAULT_QWEN3_TTS_STREAM_FOLLOWUP_STRIDE,
    stream_initial_followup_stride: int | None = None,
    initial_chunk_frames: int | None = None,
    stream_chunk_ramp: tuple[int, ...] | list[int] | None = None,
    stream_left_context_frames: int = DEFAULT_QWEN3_TTS_LEFT_CONTEXT_FRAMES,
    initial_max_batch_size: int = 32,
    initial_batch_wait_ms: int = 2,
    followup_max_batch_size: int = 8,
    followup_batch_wait_ms: int = 4,
    followup_worker_count: int = 2,
    initial_cuda_graph: bool = True,
    enable_deterministic_inference: bool = False,
    followup_cuda_graph: bool = True,
    async_decode: bool | None = None,
    fused_snake_activation: bool = True,
    enable_stateful_codec_decoder: bool = True,
    codec_state_slots: int | None,
    incremental_codec_cuda_graph: bool | None = None,
    incremental_codec_compile: bool | None = None,
    incremental_codec_cuda_graph_cold_frames: Sequence[int] | None = None,
    incremental_codec_cuda_graph_window_frames: Sequence[int] | None = None,
    incremental_codec_cuda_graph_min_free_gb: float = 3.0,
    suppress_bootstrap_silence: bool = True,
    suppress_bootstrap_max_streams: int = 24,
    max_in_flight: int | None,
    shares_engine_speech_tokenizer: bool,
) -> Qwen3TTSStreamingVocoderScheduler:
    device = str(resolve_concrete_device(device, gpu_id))
    # note (luojiaxuan): the graph and compile switches follow the decoder
    # they belong to unless set explicitly, so turning the stateful decoder
    # off for a rollback is one flag.
    if incremental_codec_cuda_graph is None:
        incremental_codec_cuda_graph = enable_stateful_codec_decoder
    else:
        pass
    if incremental_codec_compile is None:
        incremental_codec_compile = (
            enable_stateful_codec_decoder and torch.device(device).type != "npu"
        )
    else:
        pass
    has_codec_arena = enable_stateful_codec_decoder and is_async_decode(
        torch.device(device),
        async_decode,
        enable_stateful_codec_decoder=enable_stateful_codec_decoder,
        enable_deterministic_inference=enable_deterministic_inference,
    )
    # note (ratish): checked before the checkpoint loads, so a server that cannot start loads nothing; the count arrives untyped from factory config, and a fraction would pass the arena's own check and size it to zero rows.
    if codec_state_slots is not None and (
        isinstance(codec_state_slots, bool)
        or not isinstance(codec_state_slots, int)
        or codec_state_slots <= 0
    ):
        raise ValueError(
            f"--vocoder.factory.codec_state_slots must be a positive integer, got {codec_state_slots!r}"
        )
    elif codec_state_slots is None and has_codec_arena:
        raise ValueError(
            "Qwen3-TTS has no Codec state slot count for asynchronous decode; set "
            "--vocoder.factory.codec_state_slots to a positive integer, or leave it unset "
            "and bound --tts_engine.engine.max_queued_requests so the in-flight cap sets it"
        )
    else:
        pass
    checkpoint_config = load_qwen3_tts_checkpoint_config(model_path)
    model_type = normalize_qwen3_tts_model_type(checkpoint_config.get("tts_model_type"))
    # note (ratish): the vocoder only decodes, so its tokenizer's encoder takes float32 only on the copy the engine will share and encode with.
    tokenizer = load_qwen3_tts_tokenizer(
        model_path,
        device=device,
        dtype=dtype,
        attn_implementation=attn_implementation,
        float32_encoder=shares_engine_speech_tokenizer and model_type == "base",
    )
    configured_model_size = checkpoint_config.get("tts_model_size")
    tts_model_size: Literal["0b6", "1b7"] | None = None
    if model_type == "base" and configured_model_size in {"0b6", "1b7"}:
        tts_model_size = configured_model_size
    else:
        pass
    uses_small_base_cuda_policy = (
        tts_model_size == "0b6" and torch.device(device).type == "cuda"
    )
    if max_batch_size is None:
        max_batch_size = 2 if uses_small_base_cuda_policy else 8
    else:
        pass
    if max_batch_wait_ms is None:
        max_batch_wait_ms = 0 if uses_small_base_cuda_policy else 2
    else:
        pass

    scheduler = Qwen3TTSStreamingVocoderScheduler(
        tokenizer,
        device=device,
        tts_model_size=tts_model_size,
        stream_stride=stream_stride,
        stream_followup_stride=stream_followup_stride,
        stream_initial_followup_stride=stream_initial_followup_stride,
        initial_chunk_frames=initial_chunk_frames,
        stream_chunk_ramp=stream_chunk_ramp,
        stream_left_context_frames=stream_left_context_frames,
        max_batch_size=max_batch_size,
        max_batch_wait_ms=max_batch_wait_ms,
        initial_max_batch_size=initial_max_batch_size,
        initial_batch_wait_ms=initial_batch_wait_ms,
        followup_max_batch_size=followup_max_batch_size,
        followup_batch_wait_ms=followup_batch_wait_ms,
        followup_worker_count=followup_worker_count,
        initial_cuda_graph=initial_cuda_graph,
        async_decode=async_decode,
        enable_deterministic_inference=enable_deterministic_inference,
        followup_cuda_graph=followup_cuda_graph,
        fused_snake_activation=fused_snake_activation,
        enable_stateful_codec_decoder=enable_stateful_codec_decoder,
        codec_state_slots=codec_state_slots,
        incremental_codec_cuda_graph=incremental_codec_cuda_graph,
        incremental_codec_compile=incremental_codec_compile,
        incremental_codec_cuda_graph_cold_frames=(
            incremental_codec_cuda_graph_cold_frames
        ),
        incremental_codec_cuda_graph_window_frames=(
            incremental_codec_cuda_graph_window_frames
        ),
        incremental_codec_cuda_graph_min_free_gb=(
            incremental_codec_cuda_graph_min_free_gb
        ),
        suppress_bootstrap_silence=suppress_bootstrap_silence,
        suppress_bootstrap_max_streams=suppress_bootstrap_max_streams,
        # note (ratish): only a Base checkpoint clones a reference voice, so only its
        # first chunks carry reference codes.
        has_reference_prefixed_first_chunks=model_type == "base",
    )
    # note (ratish): Factory construction completes before the stage process
    # publishes readiness, so CUDA capture cannot overlap request-time GPU work
    # from colocated stages.
    if torch.device(device).type == "npu":
        # note (cocoa): Internal-format convolutions use aclop, which cannot be captured.
        previous_internal_format = torch_npu._C._npu_getOption(
            "ALLOW_INTERNAL_FORMAT"
        ).decode()  # noqa: leading-underscore  # torch-npu 2.10 has no public getter.
        torch.npu.config.allow_internal_format = False
        try:
            scheduler.warmup_now()
        finally:
            torch.npu.set_option({"ALLOW_INTERNAL_FORMAT": previous_internal_format})
    else:
        scheduler.warmup_now()
    scheduler.log_cuda_graph_coverage(max_in_flight)
    return scheduler
