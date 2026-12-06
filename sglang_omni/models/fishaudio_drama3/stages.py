# SPDX-License-Identifier: Apache-2.0
"""Stage factories for the Fish Audio Drama 3 pipeline."""

from __future__ import annotations

import gc
import logging
import math
import os
import re
from collections.abc import Mapping
from typing import Literal

import torch
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

from sglang_omni.models.fishaudio_drama3.channels_last_decoder import (
    ChannelsLastDecoder,
)
from sglang_omni.models.fishaudio_drama3.config import (
    DEFAULT_ASYNC_DECODE_MIN_BATCH_SIZE,
    DEFAULT_CONTEXT_LENGTH,
    DEFAULT_ENABLE_ASYNC_DECODE,
    DEFAULT_FIRST_FRAME_CUDA_GRAPH_MAX_REQUESTS,
    DEFAULT_FIRST_FRAME_CUDA_GRAPHS,
    DEFAULT_GDN_PREFILL_CUDA_GRAPHS,
    DEFAULT_MAX_NEW_TOKENS_CAP,
    DEFAULT_MAX_PROMPT_ROWS,
    DEFAULT_MAX_RUNNING_REQUESTS,
    DEFAULT_REFERENCE_SAMPLING,
    DEFAULT_REFERENCE_SAMPLING_FALLBACK,
    DEFAULT_STREAM_FOLLOWUP_STRIDE,
    DEFAULT_STREAM_FOLLOWUP_STRIDE_RAMP,
    DEFAULT_STREAM_STRIDE,
    DEFAULT_TOWER_FUSED_LAYERS,
    DEFAULT_TRITON_SAMPLING,
    ReferenceSamplingFallback,
)
from sglang_omni.models.fishaudio_drama3.engine_builder import Drama3EngineBuilder
from sglang_omni.models.fishaudio_drama3.hf_config import FishOmniConfig
from sglang_omni.models.fishaudio_drama3.incremental_decoder import (
    IncrementalDecoder,
    IncrementalWindowDecoder,
    incremental_window_lengths,
)
from sglang_omni.models.fishaudio_drama3.reference_encode import (
    Drama3ReferenceEncodeHook,
)
from sglang_omni.models.fishaudio_drama3.request_builders import Drama3RequestData
from sglang_omni.models.fishaudio_drama3.speech_request import Drama3SpeechPreprocessor
from sglang_omni.models.fishaudio_drama3.stateful_decoder import StatefulDACDecoder
from sglang_omni.models.fishaudio_drama3.stateful_graphs import StatefulGraphDecoder
from sglang_omni.models.fishaudio_drama3.stateful_state import DecoderStateArena
from sglang_omni.models.fishaudio_drama3.stream_windows import (
    crossfade_frames,
    discarded_frames,
    flush_window_shapes,
    stream_window_discards,
    stream_window_lengths,
    utterance_graph_lengths,
)
from sglang_omni.models.fishaudio_drama3.vocoder import (
    Drama3IncrementalVocoderScheduler,
    Drama3VocoderScheduler,
)
from sglang_omni.models.fishaudio_drama3.window_graphs import WindowGraphDecoder
from sglang_omni.models.fishaudio_s2_pro.fish_speech.models.dac.modded_dac import (
    WindowLimitedTransformer,
)
from sglang_omni.models.fishaudio_s2_pro.stages import load_codec
from sglang_omni.scheduling.audio_stream import WindowDecoder
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from sglang_omni.scheduling.reference_encoder import ReferenceEncodeService
from sglang_omni.scheduling.threaded_simple_scheduler import ThreadedSimpleScheduler
from sglang_omni.utils.checkpoint import resolve_checkpoint
from sglang_omni.utils.device import resolve_concrete_device

logger = logging.getLogger(__name__)

CODEC_FILE_NAME = "codec.pth"
REFERENCE_ENCODE_WARMUP_SECONDS = 1.0
# note: >128 frames exercises CodecTransformer's masked path (window_size=128).
MEMORY_PROBE_ROW_COUNT = 1
MEMORY_PROBE_FRAME_COUNT = 192
MEMORY_PROBE_LONG_FRAME_COUNT = 384
# note (Wenyao Gao): spacing of the non-streaming graph lengths, so a request
# pads at most 7 frames.
UTTERANCE_GRAPH_FRAME_STEP = 8
# sglang 0.5.23 FA3 paged-KV kernel: SM 8.x/9.x, CUDA >= 12.3.
FA3_COMPUTE_CAPABILITY_MAJORS = frozenset({8, 9})
MINIMUM_FA3_CUDA_VERSION = (12, 3)
# A hub codec names a full commit, so preprocessing and the vocoder load one file.
HUB_CODEC_PATTERN = re.compile(
    r"(?P<repo_id>[^@\s]+/[^@\s]+)@(?P<revision>[0-9a-f]{40})"
)


def cuda_compute_capability(device: torch.device) -> tuple[int, int] | None:
    try:
        major, minor = torch.cuda.get_device_capability(device)
        return major, minor
    except (AssertionError, AttributeError, RuntimeError, ValueError):
        return None


def cuda_runtime_version() -> tuple[int, ...] | None:
    version = getattr(torch.version, "cuda", None)
    if not version:
        return None
    else:
        pass
    try:
        return tuple(int(part) for part in version.split("."))
    except ValueError:
        return None


def fa3_available(device: torch.device) -> bool:
    """FA3's paged KV attention is available only on SM 8.x/9.x (sglang 0.5.23)."""
    if device.type != "cuda":
        return False
    else:
        pass
    capability = cuda_compute_capability(device)
    if capability is None or capability[0] not in FA3_COMPUTE_CAPABILITY_MAJORS:
        return False
    else:
        pass
    version = cuda_runtime_version()
    return version is not None and version >= MINIMUM_FA3_CUDA_VERSION


def incremental_decode_enabled(
    *,
    stream_decode: str,
    decode_dtype: str,
    device: torch.device,
    fa3_supported: bool,
) -> bool:
    """Incremental decoding needs CUDA fp16 and FA3's paged KV attention."""
    return (
        stream_decode == "incremental"
        and decode_dtype == "float16"
        and device.type == "cuda"
        and fa3_supported
    )


def resolve_codec_directory(codec_path: str) -> str:
    """The local directory holding the codec.pth codec_path names: that file, a
    directory holding it, or <repo_id>@<40-hex commit>, of which only codec.pth
    downloads."""
    hub_codec = HUB_CODEC_PATTERN.fullmatch(codec_path)
    if os.path.isfile(codec_path) and os.path.basename(codec_path) == CODEC_FILE_NAME:
        return os.path.dirname(os.path.abspath(codec_path))
    elif os.path.isfile(os.path.join(codec_path, CODEC_FILE_NAME)):
        return codec_path
    elif hub_codec is not None:
        return os.path.dirname(
            hf_hub_download(
                hub_codec["repo_id"], CODEC_FILE_NAME, revision=hub_codec["revision"]
            )
        )
    else:
        raise ValueError(
            f"codec_path {codec_path!r} names no {CODEC_FILE_NAME} file, no "
            f"directory holding one and no <repo_id>@<40-hex commit> on the Hub"
        )


def create_preprocessing_executor(
    model_path: str,
    *,
    device: str | None = None,
    gpu_id: int | None = None,
    max_concurrency: int,
    max_prompt_rows: int,
    codec_path: str,
    reference_encode_dtype: Literal["float32", "bfloat16"],
    max_reference_audio_seconds: float,
    reference_encode_graph_max_seconds: float,
) -> ThreadedSimpleScheduler:
    """Speech requests to prompt rows; reference audio encodes with the vocoder's codec."""
    resolved_device = str(resolve_concrete_device(device, gpu_id))
    is_on_cpu = torch.device(resolved_device).type == "cpu"
    if is_on_cpu and reference_encode_dtype == "bfloat16":
        raise ValueError(
            "Drama 3 preprocessing encodes references in bfloat16 only on an "
            "accelerator; on the CPU set "
            "stages.preprocessing.factory.reference_encode_dtype to float32"
        )
    else:
        pass
    checkpoint_dir = resolve_checkpoint(model_path)
    codec_directory = resolve_codec_directory(codec_path)
    codec = load_codec(codec_directory, resolved_device)
    codec.fold_weight_norm()
    reference_encode_hook = Drama3ReferenceEncodeHook(
        codec=codec,
        checkpoint_id=os.path.join(codec_directory, CODEC_FILE_NAME),
        device=resolved_device,
        autocast_dtype=torch.bfloat16 if reference_encode_dtype == "bfloat16" else None,
        max_reference_audio_seconds=max_reference_audio_seconds,
        reference_encode_graph_max_seconds=reference_encode_graph_max_seconds,
    )
    if not is_on_cpu:
        warmup_seconds = min(
            REFERENCE_ENCODE_WARMUP_SECONDS, max_reference_audio_seconds
        )
        reference_encode_hook.encode_reference_waveform(
            torch.zeros((1, int(codec.sample_rate * warmup_seconds))),
            int(codec.sample_rate),
        )
    else:
        pass
    preprocessor = Drama3SpeechPreprocessor(
        tokenizer=Tokenizer.from_file(os.path.join(checkpoint_dir, "tokenizer.json")),
        config=FishOmniConfig.from_pretrained(checkpoint_dir),
        max_prompt_rows=max_prompt_rows,
        reference_encoder=ReferenceEncodeService(
            reference_encode_hook, log_prefix="Fish Audio Drama 3"
        ),
    )
    return ThreadedSimpleScheduler(preprocessor, max_concurrency=max_concurrency)


def create_tts_engine_executor(
    model_path: str,
    *,
    device: str | None = None,
    gpu_id: int | None = None,
    total_gpu_memory_fraction: float | None = None,
    process_total_gpu_memory_fraction: float | None = None,
    context_length: int = DEFAULT_CONTEXT_LENGTH,
    max_running_requests: int = DEFAULT_MAX_RUNNING_REQUESTS,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS_CAP,
    max_prompt_rows: int = DEFAULT_MAX_PROMPT_ROWS,
    server_args_overrides: Mapping[str, object] | None = None,
    stream_stride: int = DEFAULT_STREAM_STRIDE,
    stream_followup_stride_ramp: tuple[int, ...] = DEFAULT_STREAM_FOLLOWUP_STRIDE_RAMP,
    stream_followup_stride: int = DEFAULT_STREAM_FOLLOWUP_STRIDE,
    first_frame_cuda_graphs: bool = DEFAULT_FIRST_FRAME_CUDA_GRAPHS,
    first_frame_cuda_graph_max_requests: int = (
        DEFAULT_FIRST_FRAME_CUDA_GRAPH_MAX_REQUESTS
    ),
    gdn_prefill_cuda_graphs: bool = DEFAULT_GDN_PREFILL_CUDA_GRAPHS,
    triton_sampling: bool = DEFAULT_TRITON_SAMPLING,
    reference_sampling: bool = DEFAULT_REFERENCE_SAMPLING,
    reference_sampling_fallback: ReferenceSamplingFallback = (
        DEFAULT_REFERENCE_SAMPLING_FALLBACK
    ),
    tower_fused_layers: bool = DEFAULT_TOWER_FUSED_LAYERS,
    enable_async_decode: bool = DEFAULT_ENABLE_ASYNC_DECODE,
    async_decode_min_batch_size: int = DEFAULT_ASYNC_DECODE_MIN_BATCH_SIZE,
    tp_rank: int = 0,
    tp_size: int = 1,
    nccl_port: int | None = None,
) -> OmniScheduler[Drama3RequestData]:
    overrides = dict(server_args_overrides or {})
    mem_fraction_static = overrides.get("mem_fraction_static")
    if total_gpu_memory_fraction is None:
        pass
    elif mem_fraction_static is None:
        overrides["mem_fraction_static"] = total_gpu_memory_fraction
    elif mem_fraction_static != total_gpu_memory_fraction:
        raise ValueError(
            f"Drama 3 sizes its engine from the tts_engine stage's "
            f"gpu_memory_fraction ({total_gpu_memory_fraction:g}), so "
            f"mem_fraction_static={mem_fraction_static} would be ignored; set "
            f"--tts_engine.gpu_memory_fraction instead of mem_fraction_static"
        )
    else:
        pass
    return Drama3EngineBuilder(
        context_length=context_length,
        max_running_requests=max_running_requests,
        stream_stride=stream_stride,
        stream_followup_stride_ramp=stream_followup_stride_ramp,
        stream_followup_stride=stream_followup_stride,
        max_prompt_rows=max_prompt_rows,
        max_new_tokens_cap=max_new_tokens,
        first_frame_cuda_graphs=first_frame_cuda_graphs,
        first_frame_cuda_graph_max_requests=first_frame_cuda_graph_max_requests,
        gdn_prefill_cuda_graphs=gdn_prefill_cuda_graphs,
        triton_sampling=triton_sampling,
        reference_sampling=reference_sampling,
        reference_sampling_fallback=reference_sampling_fallback,
        tower_fused_layers=tower_fused_layers,
        enable_async_decode=enable_async_decode,
        async_decode_min_batch_size=async_decode_min_batch_size,
        tp_rank=tp_rank,
        tp_size=tp_size,
        nccl_port=nccl_port,
    ).build(
        model_path,
        device=device,
        gpu_id=gpu_id,
        server_args_overrides=overrides or None,
        total_gpu_memory_fraction=(
            process_total_gpu_memory_fraction
            if process_total_gpu_memory_fraction is not None
            else total_gpu_memory_fraction
        ),
    )


def mask_floor_per_frame_sq(decode: WindowDecoder) -> int:
    """Shared (1, 1, L, L) bool mask bytes per frame^2 in quantizer.post_module."""
    target = getattr(decode, "decode", decode)
    codec = getattr(target, "codec", None) or getattr(target, "__self__", None)
    post_module = getattr(getattr(codec, "quantizer", None), "post_module", None)
    if not isinstance(post_module, WindowLimitedTransformer):
        return 0
    else:
        return 3 if post_module.window_size is not None else 1


def measure_max_padded_frames_per_decode(
    decode: WindowDecoder,
    *,
    device: torch.device,
    num_codebooks: int,
    total_gpu_memory_fraction: float | None,
    max_new_tokens: int,
) -> int:
    device_module = torch.get_device_module(device)
    device_module.empty_cache()
    held_bytes = device_module.memory_reserved(device)

    def probe_peak(frame_count: int) -> int:
        probe_codes = torch.zeros(
            (MEMORY_PROBE_ROW_COUNT, num_codebooks, frame_count),
            dtype=torch.long,
            device=device,
        )
        allocated_bytes = device_module.memory_allocated(device)
        device_module.reset_peak_memory_stats(device)
        with torch.no_grad():
            decode(probe_codes)
        peak_bytes = device_module.max_memory_allocated(device) - allocated_bytes
        del probe_codes
        device_module.empty_cache()
        return peak_bytes

    long_frames = min(MEMORY_PROBE_LONG_FRAME_COUNT, max(1, max_new_tokens))
    long_peak = probe_peak(long_frames)
    if long_frames <= 1:
        quad_per_frame_sq = 0.0
        linear_per_frame = max(0.0, long_peak / (MEMORY_PROBE_ROW_COUNT * long_frames))
    else:
        short_frames = min(MEMORY_PROBE_FRAME_COUNT, long_frames // 2)
        short_peak = probe_peak(short_frames)
        scale = long_frames / short_frames
        quad_denom = MEMORY_PROBE_ROW_COUNT * long_frames * (long_frames - short_frames)
        quad_per_frame_sq = max(0.0, (long_peak - scale * short_peak) / quad_denom)
        linear_per_frame = max(
            0.0,
            short_peak / (MEMORY_PROBE_ROW_COUNT * short_frames)
            - quad_per_frame_sq * short_frames,
        )
    bytes_per_padded_frame = max(
        1, math.ceil(linear_per_frame + quad_per_frame_sq * max_new_tokens)
    )
    device_bytes = device_module.get_device_properties(device).total_memory
    if total_gpu_memory_fraction is None:
        share_bytes = device_bytes
    else:
        share_bytes = int(total_gpu_memory_fraction * device_bytes)
    shared_mask_bytes = math.ceil(
        max(0.0, mask_floor_per_frame_sq(decode) - quad_per_frame_sq)
        * max_new_tokens
        * max_new_tokens
    )
    max_padded_frames_per_decode = (
        max(0, share_bytes - held_bytes - shared_mask_bytes) // bytes_per_padded_frame
    )
    if max_padded_frames_per_decode < max_new_tokens:
        raise ValueError(
            f"the vocoder process's GPU memory share of {share_bytes / 2**30:.2f} GiB "
            f"holds {held_bytes / 2**30:.2f} GiB of weights and CUDA graphs and "
            f"leaves room for {max_padded_frames_per_decode} padded frames per "
            f"decode, fewer than one request of max_new_tokens={max_new_tokens} "
            f"frames; raise --vocoder.gpu_memory_fraction or lower "
            f"--tts_engine.factory.max_new_tokens or "
            f"--vocoder.factory.non_streaming_cuda_graph_max_frames"
        )
    else:
        pass
    logger.info(
        f"Drama 3 vocoder: a non-streaming decode takes up to "
        f"{max_padded_frames_per_decode} padded frames of {bytes_per_padded_frame} "
        f"bytes each (mask reserve {shared_mask_bytes / 2**20:.1f} MiB for "
        f"max_new_tokens={max_new_tokens}); share {share_bytes / 2**30:.2f} GiB, "
        f"held {held_bytes / 2**30:.2f} GiB"
    )
    return max_padded_frames_per_decode


def create_vocoder_executor(
    *,
    device: str | None = None,
    gpu_id: int | None = None,
    codec_path: str,
    stream_stride: int,
    stream_followup_stride_ramp: tuple[int, ...],
    stream_followup_stride: int,
    stream_overlap_tokens: int,
    stream_crossfade_samples: int,
    max_batch_size: int,
    max_batch_wait_ms: int,
    window_cuda_graphs: bool,
    non_streaming_cuda_graph_max_frames: int,
    stream_window_batch_size: int,
    stateful_decode: bool,
    stateful_gemm_upsample: bool,
    stateful_folded_codebooks: bool,
    stateful_fuse_snake_history: bool,
    stateful_compile_attention: bool,
    stateful_max_streams: int,
    decode_dtype: Literal["float32", "float16"],
    max_new_tokens: int,
    total_gpu_memory_fraction: float | None = None,
    process_total_gpu_memory_fraction: float | None = None,
    stream_decode: Literal["incremental", "overlap"] = "overlap",
    max_stream_batch_size: int = 16,
    stream_slot_count: int = 256,
    decode_step_message_budget: int = 8,
) -> Drama3VocoderScheduler:
    if (
        stateful_gemm_upsample
        or stateful_folded_codebooks
        or stateful_fuse_snake_history
        or stateful_compile_attention
    ) and not stateful_decode:
        raise ValueError("Codec optimizations require stateful_decode")
    elif stateful_decode and stream_crossfade_samples:
        raise ValueError("stateful_decode requires stream_crossfade_samples=0")
    elif stateful_max_streams <= 0:
        raise ValueError("stateful_max_streams must be > 0")
    else:
        pass
    resolved_device = str(resolve_concrete_device(device, gpu_id))
    torch_device = torch.device(resolved_device)
    logger.info(
        f"Drama 3 codec selection: stateful={stateful_decode}, device={resolved_device}, "
        f"dtype={decode_dtype}, graphs={window_cuda_graphs}, capacity={stateful_max_streams}, "
        f"gemm={stateful_gemm_upsample}, folded={stateful_folded_codebooks}, "
        f"snake_history={stateful_fuse_snake_history}, attention={stateful_compile_attention}"
    )
    codec = load_codec(resolve_codec_directory(codec_path), resolved_device)
    codec.fold_weight_norm()
    num_codebooks = (
        codec.quantizer.semantic_quantizer.n_codebooks
        + codec.quantizer.quantizer.n_codebooks
    )
    if decode_dtype == "float16":
        decode: WindowDecoder = ChannelsLastDecoder(codec, dtype=torch.float16)
    else:
        decode = codec.from_indices
    if stateful_decode:
        state_dtype = torch.float16 if decode_dtype == "float16" else torch.float32
        arena_bytes = DecoderStateArena.required_nbytes(
            codec, stateful_max_streams, state_dtype
        )
        if torch_device.type == "cpu":
            pass
        elif total_gpu_memory_fraction is None:
            raise ValueError("stateful_decode requires a vocoder GPU memory budget")
        else:
            device_module = torch.get_device_module(torch_device)
            budget_bytes = int(
                device_module.get_device_properties(torch_device).total_memory
                * total_gpu_memory_fraction
            )
            held_bytes = device_module.memory_reserved(torch_device)
            if held_bytes + arena_bytes >= budget_bytes:
                raise ValueError(
                    f"stateful_decode arena requires {arena_bytes} bytes plus "
                    f"{held_bytes} held bytes, exceeding vocoder budget "
                    f"{budget_bytes} bytes before graph/workspace allocation"
                )
            else:
                pass
        logger.info(
            f"Drama 3 state arena: requests={stateful_max_streams}, "
            f"physical_slots={stateful_max_streams + 1}, bytes={arena_bytes}; "
            f"graph/workspace memory is additional"
        )
        backend = StatefulDACDecoder(
            codec,
            dtype=torch.float16 if decode_dtype == "float16" else torch.float32,
            capacity=stateful_max_streams,
            gemm_upsample=stateful_gemm_upsample,
            folded_codebooks=stateful_folded_codebooks,
            fuse_snake_history=stateful_fuse_snake_history,
            compile_attention=stateful_compile_attention,
        )
        stateful_decoder: StatefulDACDecoder | StatefulGraphDecoder | None
        if window_cuda_graphs:
            hot_frame_counts = tuple(
                sorted(
                    {
                        min(64, count)
                        for count in (
                            stream_stride,
                            *stream_followup_stride_ramp,
                            stream_followup_stride,
                        )
                    }
                )
            )
            stateful_decoder = StatefulGraphDecoder(
                backend, compiled_frame_counts=hot_frame_counts
            )
            captured_frame_counts = sorted(stateful_decoder.graphs)
        else:
            stateful_decoder = backend
            captured_frame_counts = []
        logger.info(
            f"Drama 3 codec activation: worker_pid={os.getpid()}, "
            f"fuse_snake_history={backend.fuse_snake_history}, "
            f"compile_attention={backend.compile_attention}, "
            f"captured_frame_counts={captured_frame_counts}"
        )
        if torch_device.type != "cpu":
            reserved_bytes = device_module.memory_reserved(torch_device)
            if reserved_bytes > budget_bytes:
                raise ValueError(
                    f"stateful_decode codec, arena and captured graph/workspace "
                    f"reserve {reserved_bytes} bytes, exceeding vocoder budget "
                    f"{budget_bytes} bytes"
                )
            else:
                logger.info(
                    f"Drama 3 stateful capture: reserved_bytes={reserved_bytes}, "
                    f"budget_bytes={budget_bytes}"
                )
        else:
            pass
    else:
        stateful_decoder = None
    # note (SunskyXH): stateful_decode and the batched incremental streams each hold their own stream state, so an explicit stateful_decode replaces the latter.
    is_incremental = not stateful_decode and incremental_decode_enabled(
        stream_decode=stream_decode,
        decode_dtype=decode_dtype,
        device=torch_device,
        fa3_supported=fa3_available(torch_device),
    )
    if (
        stream_decode == "incremental"
        and not is_incremental
        and not stateful_decode
        and torch_device.type == "cuda"
    ):
        logger.warning(
            "Drama 3 vocoder: incremental decoding needs FA3 (SM 8.x/9.x); "
            "falling back to overlap decoding on %s",
            torch_device,
        )
    else:
        pass
    utterance_graph_max_frames = (
        min(non_streaming_cuda_graph_max_frames, max_new_tokens)
        if window_cuda_graphs
        else 0
    )
    # note (Wenyao Gao): memory_reserved counts every stage loaded into this process,
    # so the share it is held against is the process's, not the vocoder's alone.
    memory_share_fraction = (
        process_total_gpu_memory_fraction
        if process_total_gpu_memory_fraction is not None
        else total_gpu_memory_fraction
    )

    def frame_limit() -> int | None:
        """The padded frames one decode may take in the memory left now."""
        if torch_device.type == "cpu":
            return None
        else:
            return measure_max_padded_frames_per_decode(
                decode,
                device=torch_device,
                num_codebooks=num_codebooks,
                total_gpu_memory_fraction=memory_share_fraction,
                max_new_tokens=max_new_tokens,
            )

    def release_unused_memory() -> None:
        gc.collect()
        device_module = torch.get_device_module(torch_device)
        device_module.synchronize(torch_device)
        device_module.empty_cache()

    def overlap_decoders() -> tuple[WindowDecoder, WindowGraphDecoder | None]:
        """decode_window and window_batch_decoder for overlap streams."""
        if window_cuda_graphs and (not stateful_decode or torch_device.type != "cpu"):
            window_schedule = {
                "stream_stride": stream_stride,
                "stream_followup_stride_ramp": stream_followup_stride_ramp,
                "stream_followup_stride": stream_followup_stride,
                "stream_overlap_tokens": stream_overlap_tokens,
            }
            # note (Wenyao Gao): a stateful stream decodes alone, and one left without
            # a state slot decodes whole windows through decode_window, so beside
            # stateful decoding no window batches or skips its discarded frames.
            batches_stream_windows = not stateful_decode
            # note (Wenyao Gao): only the channels-last decoder takes keep_from_frame.
            skips_discarded_frames = batches_stream_windows and isinstance(
                decode, ChannelsLastDecoder
            )
            kept_frames = crossfade_frames(
                stream_crossfade_samples, int(codec.frame_length)
            )
            window_graph_decoder = WindowGraphDecoder(
                decode,
                num_codebooks=num_codebooks,
                frame_length=int(codec.frame_length),
                device=torch_device,
                window_lengths=stream_window_lengths(**window_schedule),
                utterance_lengths=utterance_graph_lengths(
                    utterance_graph_max_frames, frame_step=UTTERANCE_GRAPH_FRAME_STEP
                ),
                max_batch_size=(
                    stream_window_batch_size if batches_stream_windows else 1
                ),
                window_discards=(
                    {
                        window_length: discarded_frames(overlap_frames, kept_frames)
                        for window_length, overlap_frames in stream_window_discards(
                            **window_schedule
                        ).items()
                    }
                    if skips_discarded_frames
                    else None
                ),
                flush_shapes=(
                    {
                        (frame_count, discarded_frames(overlap_frames, kept_frames))
                        for frame_count, overlap_frames in flush_window_shapes(
                            **window_schedule
                        )
                    }
                    if skips_discarded_frames
                    else ()
                ),
            )
            return (
                window_graph_decoder,
                window_graph_decoder if batches_stream_windows else None,
            )
        else:
            return decode, None

    def utterance_decoder_within_budget() -> tuple[WindowDecoder, int | None]:
        """decode_window beside incremental streams, which serves only non-streaming
        requests, and the frame limit with it: utterance graphs up to the largest
        halving of their cap that leaves one longest request its memory, else the
        eager decoder."""
        max_frames = utterance_graph_max_frames
        while max_frames > 0:
            graph_decoder = WindowGraphDecoder(
                decode,
                num_codebooks=num_codebooks,
                frame_length=int(codec.frame_length),
                device=torch_device,
                window_lengths=(),
                utterance_lengths=utterance_graph_lengths(
                    max_frames, frame_step=UTTERANCE_GRAPH_FRAME_STEP
                ),
            )
            try:
                return graph_decoder, frame_limit()
            except ValueError:
                logger.warning(
                    "Drama 3 vocoder: non-streaming CUDA graphs of up to %d frames do "
                    "not fit beside incremental streams in the vocoder's GPU memory "
                    "share; halving the cap. Raise --vocoder.gpu_memory_fraction or "
                    "lower --vocoder.factory.stream_slot_count to keep it.",
                    max_frames,
                )
                del graph_decoder
                release_unused_memory()
                max_frames //= 2
        return decode, frame_limit()

    window_decoder: IncrementalWindowDecoder | None = None
    if is_incremental:
        window_decoder = build_incremental_window_decoder(
            decode,
            num_codebooks=num_codebooks,
            device=torch_device,
            strides=(
                stream_stride,
                *stream_followup_stride_ramp,
                stream_followup_stride,
            ),
            max_stream_batch_size=max_stream_batch_size,
            stream_slot_count=stream_slot_count,
            use_graphs=window_cuda_graphs,
        )
        logger.info(
            f"Drama 3 vocoder: incremental streams in up to {stream_slot_count} slots, "
            f"grouped up to {max_stream_batch_size} windows of "
            f"{window_decoder.window_lengths} frames"
        )
        try:
            frame_limit()
        except ValueError as budget_error:
            logger.warning(
                "Drama 3 vocoder: incremental decoding does not fit the vocoder's "
                "GPU memory share (%s); falling back to overlap decoding. Raise "
                "--vocoder.gpu_memory_fraction or lower "
                "--vocoder.factory.stream_slot_count to keep incremental streams.",
                budget_error,
            )
            del window_decoder
            release_unused_memory()
            window_decoder = None
    else:
        pass
    window_batch_decoder: WindowGraphDecoder | None = None
    if window_decoder is None:
        decode_window, window_batch_decoder = overlap_decoders()
        max_padded_frames_per_decode = frame_limit()
    else:
        decode_window, max_padded_frames_per_decode = utterance_decoder_within_budget()
    scheduler_args = dict(
        device=resolved_device,
        stream_stride=stream_stride,
        stream_followup_stride_ramp=stream_followup_stride_ramp,
        stream_followup_stride=stream_followup_stride,
        stream_overlap_tokens=stream_overlap_tokens,
        stream_crossfade_samples=stream_crossfade_samples,
        max_batch_size=max_batch_size,
        max_batch_wait_ms=max_batch_wait_ms,
        decode_window=decode_window,
        max_padded_frames_per_decode=max_padded_frames_per_decode,
    )
    if window_decoder is None:
        return Drama3VocoderScheduler(
            codec,
            window_batch_decoder=window_batch_decoder,
            stateful_decoder=stateful_decoder,
            stateful_max_streams=stateful_max_streams,
            **scheduler_args,
        )
    else:
        return Drama3IncrementalVocoderScheduler(
            codec,
            window_decoder=window_decoder,
            max_stream_batch_size=max_stream_batch_size,
            stream_slot_count=stream_slot_count,
            max_stream_frames=int(codec.quantizer.post_module.freqs_cis.shape[0]),
            decode_step_message_budget=decode_step_message_budget,
            **scheduler_args,
        )


def build_incremental_window_decoder(
    decode: ChannelsLastDecoder,
    *,
    num_codebooks: int,
    device: torch.device,
    strides: tuple[int, ...],
    max_stream_batch_size: int,
    stream_slot_count: int,
    use_graphs: bool,
) -> IncrementalWindowDecoder:
    batch_sizes = {max_stream_batch_size}
    batch_size = 1
    while batch_size < max_stream_batch_size:
        batch_sizes.add(batch_size)
        batch_size *= 2
    return IncrementalWindowDecoder(
        IncrementalDecoder(
            decode,
            stream_slots=stream_slot_count,
            max_window_frames=max(strides),
            device=device,
        ),
        num_codebooks=num_codebooks,
        frame_length=int(decode.codec.frame_length),
        device=device,
        batch_sizes=tuple(batch_sizes),
        window_lengths=incremental_window_lengths(strides),
        use_graphs=use_graphs,
    )
