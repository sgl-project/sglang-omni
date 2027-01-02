# SPDX-License-Identifier: Apache-2.0
"""Stage executor factories for MiniCPM-o text and speech pipelines."""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Iterator, Mapping
from contextlib import contextmanager, nullcontext
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from sglang.srt.arg_groups.model_override_base import resolved_view
from sglang.srt.mem_cache.allocation_sizing import get_decode_ahead
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from transformers import AutoConfig, AutoTokenizer

from sglang_omni.models.minicpm_o.audio_encoder_batching import (
    batch_audio_encoder_payloads,
)
from sglang_omni.models.minicpm_o.bootstrap import (
    check_engine_dtype,
    create_talker_scheduler,
    create_thinker_scheduler,
)
from sglang_omni.models.minicpm_o.components.audio_encoder import MiniCPMOAudioEncoder
from sglang_omni.models.minicpm_o.components.code2wav import (
    MiniCPMOCode2Wav,
    resolve_token2wav_assets,
)
from sglang_omni.models.minicpm_o.components.image_encoder import MiniCPMOImageEncoder
from sglang_omni.models.minicpm_o.components.preprocessor import MiniCPMOPreprocessor
from sglang_omni.models.minicpm_o.components.token2wav.vocoder import (
    SpeakerReferenceEncoder,
)
from sglang_omni.models.minicpm_o.hf_config import (
    checkpoint_uses_hybrid_backbone,
    is_qwen3_5_moe_backbone,
    load_checkpoint_config,
    register_minicpm_o_hf_config,
)
from sglang_omni.models.minicpm_o.merge import build_decode_result
from sglang_omni.models.minicpm_o.native_config import (
    DUPLEX_PREFILL_CUDA_GRAPH_MAX_TOKENS,
    TALKER_CONTEXT_LENGTH,
)
from sglang_omni.models.minicpm_o.payload_types import MiniCPMOPipelineState
from sglang_omni.models.minicpm_o.request_builders import build_encoder_request
from sglang_omni.models.minicpm_o.routing import (
    IMAGE_STAGE,
    TALKER_STAGE,
    code2wav_reference_audio,
)
from sglang_omni.models.weight_loader import resolve_model_path
from sglang_omni.platforms import current_platform
from sglang_omni.profiler.event_recorder import emit as emit_event
from sglang_omni.proto import StagePayload
from sglang_omni.scheduling.generation_batch_policy import (
    CudaGraphBackend,
    build_default_prefill_cuda_graph_bs,
    build_generation_batch_overrides,
    operator_selected_prefill_backend,
    validate_generation_batch_policy,
)
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from sglang_omni.scheduling.reference_encoder import ReferenceEncodeService
from sglang_omni.scheduling.sglang_backend.request_data import SGLangARRequestData
from sglang_omni.scheduling.sglang_backend.server_args_builder import (
    build_sglang_server_args,
)
from sglang_omni.scheduling.simple_scheduler import SimpleScheduler
from sglang_omni.scheduling.stage_cache import (
    PROCESS_STAGE_CACHES,
    StageOutputCache,
    stage_cache_scope,
)
from sglang_omni.scheduling.stage_kv_budget import peek_stage_kv_cache_bytes
from sglang_omni.scheduling.streaming_detokenizer import StreamingDetokenizeScheduler
from sglang_omni.scheduling.threaded_simple_scheduler import ThreadedSimpleScheduler
from sglang_omni.speculative.draft_checkpoint import resolve_draft_directory
from sglang_omni.utils.audio_payload import audio_waveform_payload
from sglang_omni.utils.cpu import automatic_video_decode_threads
from sglang_omni.utils.device import resolve_concrete_device
from sglang_omni.utils.misc import avail_gpu_mem

logger = logging.getLogger(__name__)


THINKER_MAX_RUNNING_REQUESTS = 64
CPU_THINKER_MAX_RUNNING_REQUESTS = 16
ENCODER_CACHE_MAX_ENTRIES = 64
ENCODER_CACHE_MAX_BYTES = 4 * 1024**3


@lru_cache(maxsize=None)
def encoder_output_cache(
    stage_name: str,
) -> StageOutputCache[dict[str, torch.Tensor]]:
    """Return the process-wide encoder cache, so every stage sees the same entries."""
    with stage_cache_scope(PROCESS_STAGE_CACHES):
        return StageOutputCache(
            max_size=ENCODER_CACHE_MAX_ENTRIES,
            max_bytes=ENCODER_CACHE_MAX_BYTES,
            cache_device="cpu",
            name=f"{stage_name}_outputs",
        )


def create_preprocessing_executor(
    model_path: str,
    *,
    speech_enabled: bool = False,
    device: str | None = None,
    gpu_id: int | None = None,
    max_concurrency: int,
    video_decode_threads: int | None = None,
    downsample_mode: str = "16x",
) -> (
    SimpleScheduler[StagePayload, StagePayload]
    | ThreadedSimpleScheduler[StagePayload, StagePayload]
):
    if video_decode_threads is None:
        video_decode_threads = automatic_video_decode_threads(max_concurrency)
    else:
        pass
    register_minicpm_o_hf_config()
    preprocessor = MiniCPMOPreprocessor(
        model_path,
        speech_enabled=speech_enabled,
        device=resolve_concrete_device(device, gpu_id),
        video_decode_threads=video_decode_threads,
        downsample_mode=downsample_mode,
        image_cache=encoder_output_cache(IMAGE_STAGE),
    )

    async def preprocess_with_events(payload: StagePayload) -> StagePayload:
        emit_event(
            request_id=payload.request_id,
            stage="preprocessing",
            event_name="preprocess_start",
        )
        try:
            return await preprocessor(payload)
        finally:
            emit_event(
                request_id=payload.request_id,
                stage="preprocessing",
                event_name="preprocess_end",
            )

    if max_concurrency == 1:
        return SimpleScheduler(preprocess_with_events)
    else:
        return ThreadedSimpleScheduler(
            preprocess_with_events, max_concurrency=max_concurrency
        )


def create_reference_executor(
    model_path: str, *, max_concurrency: int, cache_entries: int, cache_bytes: int
) -> SimpleScheduler[StagePayload, StagePayload]:
    asset_directory, _ = resolve_token2wav_assets(str(resolve_model_path(model_path)))
    encoder = SpeakerReferenceEncoder(Path(asset_directory))
    service = ReferenceEncodeService(
        encoder, max_items=cache_entries, max_bytes=cache_bytes
    )

    def prepare_reference(payload: StagePayload) -> StagePayload:
        reference = code2wav_reference_audio(payload)
        assert reference is not None
        payload.data = MiniCPMOPipelineState(
            reference_features=service.get_or_encode(reference)
        ).to_dict()
        return payload

    return SimpleScheduler(
        prepare_reference,
        max_concurrency=max_concurrency,
        shutdown_callback=service.close,
    )


def create_encoder_executor(
    encoder: MiniCPMOImageEncoder | MiniCPMOAudioEncoder,
    *,
    stage_name: str,
    max_batch_size: int,
    max_batch_wait_ms: int,
    max_batch_mel_frames: int | None,
) -> SimpleScheduler[StagePayload, StagePayload]:
    device_module = torch.get_device_module(encoder.device)
    if encoder.device.type == "npu":
        # note (guomangmang): encoder sync must not wait on AR graph updates.
        encoder_stream = device_module.Stream(device=encoder.device)
        encoder_stream.wait_stream(device_module.current_stream(encoder.device))
    else:
        encoder_stream = None
    cache = encoder_output_cache(stage_name)

    @contextmanager
    def encoder_context() -> Iterator[None]:
        stream_context = (
            device_module.stream(encoder_stream)
            if encoder_stream is not None
            else nullcontext()
        )
        with stream_context, torch.no_grad():
            yield
            if encoder_stream is not None:
                # note (guomangmang): downstream stages read on other streams.
                encoder_stream.synchronize()
            else:
                pass

    def _encode_stage(payload: StagePayload) -> StagePayload:
        state = MiniCPMOPipelineState.from_dict(payload.data)
        request = build_encoder_request(state, stage_name=stage_name)
        cached = (
            None if request.skip_result is not None else cache.get(request.cache_key)
        )
        if request.skip_result is not None:
            encoder_out = request.skip_result
        elif cached is not None:
            encoder_out = cached
        else:
            with encoder_context():
                encoder_out = encoder(**request.model_inputs)
                cache.put(request.cache_key, encoder_out)
        state.encoder_outs[stage_name] = encoder_out
        payload.data = state.to_dict()
        return payload

    if isinstance(encoder, MiniCPMOAudioEncoder):
        max_chunk_mel_frames = (
            encoder.apm.embed_positions.num_embeddings * encoder.apm.conv2.stride[0]
        )

        def request_mel_frame_cost(payload: StagePayload) -> int:
            state = MiniCPMOPipelineState.from_dict(payload.data)
            request = build_encoder_request(state, stage_name=stage_name)
            if request.skip_result is not None:
                return 0
            else:
                # note (wirybeaver): charging full windows bounds the cost after cross-request padding.
                return (
                    request.model_inputs["audio_features"].shape[0]
                    * max_chunk_mel_frames
                )

        def encode_batch(
            payloads: list[StagePayload],
        ) -> list[StagePayload | ValueError]:
            with encoder_context():
                return batch_audio_encoder_payloads(
                    payloads, encoder=encoder, cache=cache
                )

    else:
        encode_batch = None
        request_mel_frame_cost = None

    return SimpleScheduler(
        _encode_stage,
        batch_compute_fn=encode_batch,
        max_batch_size=max_batch_size,
        max_batch_wait_ms=max_batch_wait_ms,
        request_cost_fn=request_mel_frame_cost,
        max_batch_cost=max_batch_mel_frames,
    )


def create_image_encoder_executor(
    model_path: str,
    *,
    device: str | None = None,
    gpu_id: int | None = None,
    dtype: str | None = None,
    downsample_mode: str = "16x",
) -> SimpleScheduler[StagePayload, StagePayload]:
    encoder = MiniCPMOImageEncoder(
        model_path,
        device=str(resolve_concrete_device(device, gpu_id)),
        dtype=dtype,
        downsample_mode=downsample_mode,
    )
    return create_encoder_executor(
        encoder,
        stage_name="image_encoder",
        max_batch_size=1,
        max_batch_wait_ms=0,
        max_batch_mel_frames=None,
    )


def create_audio_encoder_executor(
    model_path: str,
    *,
    device: str | None = None,
    gpu_id: int | None = None,
    dtype: str | None = None,
    max_batch_size: int,
    max_batch_wait_ms: int,
    max_batch_mel_frames: int,
    enable_encoder_cuda_graph: bool | None = None,
) -> SimpleScheduler[StagePayload, StagePayload]:
    encoder = MiniCPMOAudioEncoder(
        model_path, device=str(resolve_concrete_device(device, gpu_id)), dtype=dtype
    )
    if enable_encoder_cuda_graph is None:
        # note (Jiaxuan Huang): encoder graphs are measured on CUDA only, so other accelerators opt in.
        enable_encoder_cuda_graph = (
            current_platform.is_cuda() and encoder.device.type == "cuda"
        )
    else:
        pass
    if enable_encoder_cuda_graph:
        encoder.enable_cuda_graphs(
            max_batch_size=max_batch_size, max_batch_mel_frames=max_batch_mel_frames
        )
    else:
        pass
    return create_encoder_executor(
        encoder,
        stage_name="audio_encoder",
        max_batch_size=max_batch_size,
        max_batch_wait_ms=max_batch_wait_ms,
        max_batch_mel_frames=max_batch_mel_frames,
    )


# note (0xtoward): the talker prefills unchunked, so no chunk bounds the capture;
# forwards above this many tokens run eager.
TALKER_PREFILL_CUDA_GRAPH_MAX_TOKENS = 2048


def prepare_talker_draft(
    model_path: str, overrides: dict[str, object], *, session_mode: bool
) -> tuple[int, TemporaryDirectory[str]]:
    """Point the talker's server args at a loadable copy of its DSpark draft.

    Returns the KV tokens each request reserves past its own for verify windows, and the
    copy, which the caller removes once the talker has loaded the draft.
    """
    algorithm = SpeculativeAlgorithm.from_string(overrides["speculative_algorithm"])
    draft_model_path = overrides.get("speculative_draft_model_path")
    if not algorithm.is_dspark():
        raise ValueError("MiniCPM-o talker speculative decoding supports DSPARK")
    elif draft_model_path is None:
        raise ValueError(
            "talker speculative decoding needs speculative_draft_model_path"
        )
    elif session_mode:
        raise ValueError("talker speculative decoding does not serve duplex sessions")
    elif overrides.get("sampling_backend", "pytorch") != "pytorch":
        raise ValueError(
            "MiniCPM-o talker speculative decoding requires the pytorch sampling backend"
        )
    else:
        pass
    # note (0xtoward): the draft modules import Triton kernels, which only a speculative
    # deployment needs.
    from sglang_omni.models.minicpm_o.talker_dspark import materialize_draft_checkpoint

    # SGLang reads the draft config while resolving the server args, so the copy must
    # exist before that.
    draft_checkpoint, block_size = materialize_draft_checkpoint(
        str(draft_model_path),
        model_path,
        overrides.get("speculative_draft_model_revision"),
        overrides.get("revision"),
    )
    overrides["speculative_draft_model_path"] = draft_checkpoint.name
    overrides["speculative_draft_model_revision"] = None
    overrides.setdefault("speculative_dspark_block_size", block_size)
    # Two verify windows past each request's tokens, as the scheduler reserves per decode.
    return 2 * (int(overrides["speculative_dspark_block_size"]) + 1), draft_checkpoint


def create_sglang_talker_executor_from_config(
    model_path: str,
    *,
    device: str | None = None,
    gpu_id: int | None = None,
    tp_rank: int = 0,
    tp_size: int = 1,
    nccl_port: int | None = None,
    max_seq_len: int = TALKER_CONTEXT_LENGTH,
    server_args_overrides: Mapping[str, object] | None = None,
    total_gpu_memory_fraction: float | None = None,
    session_mode: bool = False,
    enable_async_decode: bool = True,
) -> OmniScheduler[SGLangARRequestData]:
    """Returns OmniScheduler for the native sglang MiniCPM-o talker."""
    concrete_device = resolve_concrete_device(device, gpu_id)
    gpu_id = concrete_device.index or 0
    register_minicpm_o_hf_config()
    if current_platform.is_cuda() and current_platform.enable_talker_graph():
        prefill_graph_backend = CudaGraphBackend.BREAKABLE
    else:
        prefill_graph_backend = CudaGraphBackend.DISABLED
    if session_mode:
        prefill_graph_max_tokens = DUPLEX_PREFILL_CUDA_GRAPH_MAX_TOKENS
    else:
        prefill_graph_max_tokens = TALKER_PREFILL_CUDA_GRAPH_MAX_TOKENS
    overrides = build_generation_batch_overrides(
        max_running_requests=32,
        server_args_overrides=server_args_overrides,
        disable_cuda_graph=False,
        # note (Chenyang): CI serves MiniCPM-o with SGLang torch compile off.
        enable_torch_compile=False,
        sampling_backend="pytorch",
        cuda_graph_backend_prefill=prefill_graph_backend,
        cuda_graph_bs_prefill=build_default_prefill_cuda_graph_bs(
            prefill_graph_max_tokens
        ),
    )
    check_engine_dtype("talker", overrides.get("dtype"))
    overrides.setdefault("trust_remote_code", False)
    # note (MayDomine): the talker backbone is a plain Llama, but a MiniCPM-o 5.5
    # checkpoint's outer config reports the thinker's hybrid text backbone.
    # SGLang keys its hybrid linear-attention backend on get_text_config(), so
    # the talker engine would route Llama attention to the GDN backend.
    # attention_bias=True makes MiniCPMOConfig.get_text_config() return the
    # outer config, which is not a hybrid backbone class; the talker model
    # builds its own LlamaConfig, so the override does not reach its weights.
    if is_qwen3_5_moe_backbone(load_checkpoint_config(model_path)):
        model_overrides = json.loads(overrides.get("json_model_override_args") or "{}")
        if not isinstance(model_overrides, dict):
            raise ValueError("json_model_override_args must decode to a JSON object")
        else:
            pass
        model_overrides["attention_bias"] = True
        overrides["json_model_override_args"] = json.dumps(model_overrides)
    else:
        pass
    if session_mode:
        overrides.update(
            enable_streaming_session=True,
            disable_overlap_schedule=True,
        )
    else:
        pass
    overrides["tp_size"] = tp_size
    speculative_reserve_tokens = 0
    draft_checkpoint: TemporaryDirectory[str] | None = None
    if overrides.get("speculative_algorithm") is not None:
        speculative_reserve_tokens, draft_checkpoint = prepare_talker_draft(
            model_path, overrides, session_mode=session_mode
        )
    else:
        pass
    # note (MayDomine): cap talker KV allocation so it does not starve the thinker.
    overrides.setdefault(
        "max_total_tokens", 32 * (max_seq_len + speculative_reserve_tokens)
    )
    server_args = build_sglang_server_args(
        model_path,
        context_length=max_seq_len,
        **overrides,
    )
    validate_generation_batch_policy(
        model_name="MiniCPM-o talker",
        server_args=server_args,
    )

    logger.info(
        f"sglang_ar_startup stage=talker gpu_id={gpu_id} "
        f"tp_rank={tp_rank}/{tp_size} context_length={max_seq_len} "
        f"total_gpu_memory_fraction={total_gpu_memory_fraction} "
        f"mem_fraction_static={resolved_view(server_args).mem_fraction_static} "
        f"max_running_requests={resolved_view(server_args).max_running_requests} "
        f"max_total_tokens={resolved_view(server_args).max_total_tokens} "
        f"pre_load_avail_mem={avail_gpu_mem(gpu_id)} pid={os.getpid()}"
    )
    try:
        scheduler = create_talker_scheduler(
            server_args,
            gpu_id,
            tp_rank=tp_rank,
            nccl_port=nccl_port,
            total_gpu_memory_fraction=total_gpu_memory_fraction,
            session_mode=session_mode,
            # Async decode overlaps a device-to-host copy a CPU engine does not have.
            enable_async_decode=enable_async_decode and not current_platform.is_cpu(),
            operator_selected_prefill_backend=operator_selected_prefill_backend(
                server_args_overrides
            ),
        )
    finally:
        if draft_checkpoint is not None:
            draft_checkpoint.cleanup()
        else:
            pass
    logger.info(
        f"sglang_ar_started stage=talker gpu_id={gpu_id} "
        f"post_load_avail_mem={avail_gpu_mem(gpu_id)} pid={os.getpid()}"
    )
    return scheduler


def create_sglang_session_talker_executor_from_config(
    model_path: str,
    *,
    device: str | None = None,
    gpu_id: int | None = None,
    server_args_overrides: Mapping[str, object] | None = None,
    total_gpu_memory_fraction: float | None = None,
) -> OmniScheduler[SGLangARRequestData]:
    """Returns the talker that keeps native KV across the units of a duplex session."""
    return create_sglang_talker_executor_from_config(
        model_path,
        device=device,
        gpu_id=gpu_id,
        server_args_overrides=server_args_overrides,
        total_gpu_memory_fraction=total_gpu_memory_fraction,
        session_mode=True,
    )


def vocode_code2wav_payloads(
    model: MiniCPMOCode2Wav, payloads: list[StagePayload]
) -> list[StagePayload]:
    """Vocode talker payloads in one batch, one speaker reference per row."""
    codec_tokens: list[list[int]] = []
    references: list[bytes | None] = []
    for payload in payloads:
        state = MiniCPMOPipelineState.from_dict(payload.data)
        token_ids = (
            state.engine_outputs[TALKER_STAGE]["codec_tokens"].reshape(-1).tolist()
        )
        codec_tokens.append(token_ids)
        references.append(code2wav_reference_audio(payload))

    logger.info(
        f"minicpm_code2wav_batch size={len(payloads)} "
        f"max_codec_tokens={max(len(token_ids) for token_ids in codec_tokens)}"
    )
    # note (Junnan Li): model.vocode rejects empty rows, which turns without speech produce.
    voiced = [index for index, tokens in enumerate(codec_tokens) if tokens]
    voiced_waveforms = model.vocode(
        [codec_tokens[index] for index in voiced],
        [references[index] for index in voiced],
    )
    waveforms = [np.zeros(0, dtype=np.float32) for _ in codec_tokens]
    for index, waveform in zip(voiced, voiced_waveforms, strict=True):
        waveforms[index] = waveform

    outputs: list[StagePayload] = []
    for payload, waveform in zip(payloads, waveforms, strict=True):
        payload.data = dict(
            audio_waveform_payload(
                waveform,
                sample_rate=model.sample_rate,
                modality="audio",
                source_hint="MiniCPM-o",
            )
        )
        outputs.append(payload)
    return outputs


def create_code2wav_executor(
    model_path: str,
    *,
    max_batch_size: int,
    max_batch_wait_ms: float,
    batch_wait_when_idle: bool,
    enable_flow_variable_length: bool,
    reference_workers: int,
    prompt_cache_capacity: int,
    decode_stream_priority: int,
    enable_flow_block_compile: bool,
    enable_dit_torch_compile: bool,
    enable_hift_torch_compile: bool,
    device: str | None = None,
    gpu_id: int | None = None,
    dtype: str | None = None,
    max_batch_cost: int | None = None,
    enable_flow_cuda_graph: bool,
    flow_cuda_graph_capture_shapes: tuple[tuple[int, int], ...],
    packed_dit_cuda_graph_capture_shapes: tuple[tuple[int, int], ...],
    hift_cuda_graph_capture_shapes: tuple[tuple[int, int], ...] = (),
) -> SimpleScheduler[StagePayload, StagePayload]:
    if current_platform.is_cpu():
        # torch.compile of the vocoder is validated on CUDA only, and CPUs run bfloat16 faster than float16.
        enable_dit_torch_compile = enable_hift_torch_compile = False
        dtype = "bfloat16" if dtype == "float16" else dtype
        logger.info(f"Code2Wav on CPU: dtype={dtype}, torch.compile off")
    else:
        pass
    model = MiniCPMOCode2Wav(
        model_path,
        device=str(resolve_concrete_device(device, gpu_id)),
        dtype=dtype,
        enable_dit_torch_compile=enable_dit_torch_compile,
        enable_hift_torch_compile=enable_hift_torch_compile,
        enable_flow_variable_length=enable_flow_variable_length,
        reference_workers=reference_workers,
        prompt_cache_capacity=prompt_cache_capacity,
        decode_stream_priority=decode_stream_priority,
        enable_flow_block_compile=enable_flow_block_compile,
        enable_flow_cuda_graph=enable_flow_cuda_graph,
        flow_cuda_graph_capture_shapes=flow_cuda_graph_capture_shapes,
        packed_dit_cuda_graph_capture_shapes=packed_dit_cuda_graph_capture_shapes,
        hift_cuda_graph_capture_shapes=hift_cuda_graph_capture_shapes,
    )

    def codec_token_cost(payload: StagePayload) -> int:
        state = MiniCPMOPipelineState.from_dict(payload.data)
        return int(state.engine_outputs[TALKER_STAGE]["codec_tokens"].numel())

    def prefetch_reference(payload: StagePayload) -> None:
        try:
            reference = code2wav_reference_audio(payload)
        except ValueError:
            return
        model.prefetch_reference(
            payload.request_id,
            reference,
            features=MiniCPMOPipelineState.from_dict(payload.data).reference_features,
        )

    def vocode_and_release(payloads: list[StagePayload]) -> list[StagePayload]:
        try:
            return vocode_code2wav_payloads(model, payloads)
        finally:
            for payload in payloads:
                model.release_reference(payload.request_id)

    return SimpleScheduler(
        lambda payload: vocode_and_release([payload])[0],
        batch_compute_fn=vocode_and_release,
        max_batch_size=max_batch_size,
        max_batch_wait_ms=max_batch_wait_ms,
        batch_wait_when_idle=batch_wait_when_idle,
        request_cost_fn=codec_token_cost,
        max_batch_cost=max_batch_cost,
        abort_callback=model.release_reference,
        shutdown_callback=model.close_reference_pool,
        request_arrival_hook=prefetch_reference,
    )


def create_decode_executor(model_path: str) -> StreamingDetokenizeScheduler:
    register_minicpm_o_hf_config()
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    eos_token_id = tokenizer.eos_token_id
    return StreamingDetokenizeScheduler(
        tokenizer,
        eos_token_id,
        build_result=lambda payload, is_streaming: build_decode_result(
            payload,
            tokenizer=tokenizer,
            eos_token_id=eos_token_id,
            is_streaming=is_streaming,
        ),
    )


def speculative_reserve_tokens(server_args: ServerArgs) -> int:
    """KV slots SGLang reserves past a request's tokens at each speculative step, for a chain draft."""
    cfg = resolved_view(server_args)
    # note (wilsonzheng0327): get_decode_ahead needs the published config,
    # which exists only once the worker starts; this is its page-size-1 or top-1 case,
    # and the thinker checks the two agree once its scheduler is built.
    return 2 * max(
        cfg.speculative_num_steps * cfg.speculative_eagle_topk,
        cfg.speculative_num_draft_tokens,
    )


def create_sglang_thinker_executor_from_config(
    model_path: str,
    *,
    device: str | None = None,
    gpu_id: int | None = None,
    tp_rank: int = 0,
    tp_size: int = 1,
    nccl_port: int | None = None,
    max_seq_len: int = 8192,
    server_args_overrides: Mapping[str, object] | None = None,
    total_gpu_memory_fraction: float | None = None,
    enable_async_decode: bool = True,
    async_decode_min_batch_size: int = 1,
    speech_enabled: bool = False,
) -> OmniScheduler[SGLangARRequestData]:
    """Returns OmniScheduler for the MiniCPM-o thinker."""
    concrete_device = resolve_concrete_device(device, gpu_id)
    gpu_id = concrete_device.index or 0
    register_minicpm_o_hf_config()
    on_cpu = current_platform.is_cpu()
    overrides = build_generation_batch_overrides(
        max_running_requests=(
            CPU_THINKER_MAX_RUNNING_REQUESTS if on_cpu else THINKER_MAX_RUNNING_REQUESTS
        ),
        server_args_overrides=server_args_overrides,
        disable_cuda_graph=False,
        # note (Chenyang): CI serves MiniCPM-o with SGLang torch compile off.
        enable_torch_compile=False,
        enable_mixed_chunk=True,
        chunked_prefill_size=8192,
        sampling_backend="pytorch",
        # note (ratish): bf16 scores above 64 lie at least 0.5 apart, so this model's close tokens tie and the lower id wins; other platforms would cast the head's weight in every step.
        enable_fp32_lm_head=current_platform.is_cuda(),
    )
    check_engine_dtype("thinker", overrides.get("dtype"))
    if (
        on_cpu
        and overrides.get("max_total_tokens") is None
        and peek_stage_kv_cache_bytes() is None
    ):
        # The pool is otherwise sized from the host's free memory.
        overrides["max_total_tokens"] = overrides["max_running_requests"] * max_seq_len
    else:
        pass
    overrides.setdefault("trust_remote_code", False)
    if checkpoint_uses_hybrid_backbone(model_path):
        if (server_args_overrides or {}).get("disable_radix_cache") is False:
            raise ValueError(
                "MiniCPM-o hybrid backbone needs disable_radix_cache=True: "
                "SGLang's radix cache restores attention KV but not linear-attention state"
            )
        else:
            pass
        overrides["disable_radix_cache"] = True
        logger.info(
            "MiniCPM-o thinker: hybrid linear-attention backbone detected; "
            "setting disable_radix_cache=True because radix cache cannot restore "
            "linear-attention state"
        )
    else:
        pass
    overrides["tp_size"] = tp_size
    draft_model_path = overrides.get("speculative_draft_model_path")
    speculative_algorithm = SpeculativeAlgorithm.from_string(
        overrides.get("speculative_algorithm")
    )
    if speculative_algorithm.is_none():
        if draft_model_path is not None:
            raise ValueError(
                "speculative_draft_model_path needs a speculative_algorithm"
            )
        else:
            pass
    else:
        if not (
            speculative_algorithm.is_eagle3()
            or speculative_algorithm.is_dflash()
            or speculative_algorithm.is_dspark()
        ):
            raise ValueError(
                "MiniCPM-o speculative thinker decoding supports EAGLE3, DFLASH and "
                f"DSPARK, not {speculative_algorithm.name}"
            )
        elif draft_model_path is None:
            raise ValueError(
                f"speculative_algorithm={speculative_algorithm.name} needs "
                "speculative_draft_model_path"
            )
        elif (server_args_overrides or {}).get("enable_mixed_chunk"):
            raise ValueError(
                "speculative thinker decoding needs enable_mixed_chunk off"
            )
        else:
            pass
        # note (0xtoward): the draft worker verifies whole blocks without mixed-chunk prefill.
        overrides["enable_mixed_chunk"] = False
        if speculative_algorithm.is_dflash():
            # note (wilsonzheng0327): SGLang reads a draft's mask_embedding.pt only from a local directory, so a Hub draft becomes its snapshot first.
            draft_model_path = resolve_draft_directory(
                str(draft_model_path), overrides.get("speculative_draft_model_revision")
            )
            overrides["speculative_draft_model_path"] = draft_model_path
            overrides["speculative_draft_model_revision"] = None
        else:
            pass
    server_args = build_sglang_server_args(
        model_path,
        context_length=max_seq_len,
        **overrides,
    )
    if speculative_algorithm.is_none():
        speculative_reserve = 0
    else:
        # note (wilsonzheng0327): each speculative step reserves KV slots past a request's
        # tokens, so the context grows by that reserve and every request that fits
        # max_seq_len without the draft still fits with it.
        speculative_reserve = speculative_reserve_tokens(server_args)
        # The draft has its own positional capacity; the target serves within it.
        draft_context_length = int(
            AutoConfig.from_pretrained(
                draft_model_path,
                revision=overrides.get("speculative_draft_model_revision"),
            ).max_position_embeddings
        )
        if max_seq_len > draft_context_length:
            raise ValueError(
                f"max_seq_len={max_seq_len} exceeds the draft's "
                f"{draft_context_length}-token context"
            )
        else:
            pass
        # note (wilsonzheng0327): the reserve stays within the draft's positions, so at
        # max_seq_len near that limit admission refuses the requests the reserve leaves no room for.
        engine_context_length = min(
            max_seq_len + speculative_reserve, draft_context_length
        )
        # note (wilsonzheng0327): a capped KV pool holds the same reserve, so a request
        # that fits the cap without a draft still fits with one.
        if "max_total_tokens" in overrides:
            overrides["max_total_tokens"] = (
                int(overrides["max_total_tokens"]) + speculative_reserve
            )
        else:
            pass
        server_args = build_sglang_server_args(
            model_path,
            context_length=engine_context_length,
            **overrides,
        )
    validate_generation_batch_policy(
        model_name="MiniCPM-o thinker",
        server_args=server_args,
    )

    logger.info(
        f"sglang_ar_startup stage=thinker gpu_id={gpu_id} "
        f"tp_rank={tp_rank}/{tp_size} context_length={max_seq_len} "
        f"total_gpu_memory_fraction={total_gpu_memory_fraction} "
        f"mem_fraction_static={resolved_view(server_args).mem_fraction_static} "
        f"pre_load_avail_mem={avail_gpu_mem(gpu_id)} pid={os.getpid()}"
    )
    scheduler = create_thinker_scheduler(
        server_args,
        gpu_id,
        tp_rank=tp_rank,
        nccl_port=nccl_port,
        total_gpu_memory_fraction=total_gpu_memory_fraction,
        # Async decode overlaps a device-to-host copy a CPU engine does not have.
        enable_async_decode=enable_async_decode and not on_cpu,
        async_decode_min_batch_size=async_decode_min_batch_size,
        speech_enabled=speech_enabled,
        operator_selected_prefill_backend=operator_selected_prefill_backend(
            server_args_overrides
        ),
    )
    if speculative_algorithm.is_none():
        pass
    elif get_decode_ahead() != speculative_reserve:
        raise RuntimeError(
            f"MiniCPM-o thinker sized its context for a {speculative_reserve}-token "
            f"speculative reserve, but the scheduler reserves {get_decode_ahead()}"
        )
    else:
        pass
    logger.info(
        f"sglang_ar_started stage=thinker gpu_id={gpu_id} "
        f"post_load_avail_mem={avail_gpu_mem(gpu_id)} pid={os.getpid()}"
    )
    return scheduler
