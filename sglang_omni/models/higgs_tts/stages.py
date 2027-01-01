# SPDX-License-Identifier: Apache-2.0
"""Stage factories for the Higgs TTS pipeline.

Pipeline shape::

    preprocessing → audio_encoder → tts_engine → vocoder

- create_preprocessing_executor: text tokenize + (if raw audio path)
  load waveform; fast path also delay-encodes client-supplied
  reference_codes and builds the prompt. Returns a
  ThreadedSimpleScheduler for CPU-heavy work.
- create_audio_encoder_executor: GPU codec encode for the raw-audio
  path → delayed ref codes + prompt assembly. No-op on the fast path.
- create_sglang_tts_engine_executor: runs HiggsTTSModel under
  sglang's worker; the model runner computes the fused multi-codebook
  embedding inline in prefill from reference_codes_delayed and overlays
  it at -100 placeholder positions. Returns a OmniScheduler.
- create_vocoder_executor: creates the Higgs vocoder scheduler, preserving
  batched non-streaming decode and incremental streaming audio chunks.
"""

from __future__ import annotations

import base64
import logging
import os
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import torch
import torchaudio.functional as F_audio
from tokenizers import Tokenizer
from transformers import PreTrainedTokenizerFast

from sglang_omni.models.higgs_tts.payload_types import HiggsTtsState
from sglang_omni.models.higgs_tts.request_builders import (
    HIGGS_DEFAULT_MAX_NEW_TOKENS,
    HIGGS_TTS_BUDGET_MARGIN,
    calculate_higgs_max_new_tokens,
)
from sglang_omni.models.higgs_tts.text_tokenizer import HiggsTokenizerAdapter
from sglang_omni.models.higgs_tts.utils import (
    apply_delay_pattern,
    get_or_load_codec,
    load_audio_to_24k,
    resolve_checkpoint,
    to_codes_TN,
)
from sglang_omni.models.higgs_tts.vocoder_scheduler import (
    DEFAULT_HIGGS_INITIAL_CHUNK_FRAMES,
    DEFAULT_HIGGS_STREAM_FOLLOWUP_STRIDE,
    DEFAULT_HIGGS_STREAM_STRIDE,
    HiggsStreamingVocoderScheduler,
)

# _REF_PATH_HASH_MEMO is the shared memo object, re-exported so tests can
# reset it; the underscored alias keeps this module's historical API.
from sglang_omni.preprocessing.cache_key import _REF_PATH_HASH_MEMO  # noqa: F401
from sglang_omni.preprocessing.cache_key import hash_bytes, hash_media_item
from sglang_omni.preprocessing.cache_key import (
    reference_path_cache_key as _reference_path_cache_key,
)
from sglang_omni.proto import StagePayload
from sglang_omni.scheduling.reference_encoder import (
    ReferenceEncodeService,
    TensorReferenceEncodeHook,
)
from sglang_omni.scheduling.simple_scheduler import SimpleScheduler
from sglang_omni.scheduling.speaker_cache import (
    SpeakerCacheKey,
    get_speaker_artifact_cache,
)
from sglang_omni.scheduling.stage_cache import StageOutputCache
from sglang_omni.scheduling.threaded_simple_scheduler import ThreadedSimpleScheduler

if TYPE_CHECKING:
    from sglang_omni.models.higgs_tts.request_builders import HiggsSGLangRequestData
    from sglang_omni.scheduling.omni_scheduler import OmniScheduler
else:
    pass

logger = logging.getLogger(__name__)


# Codec runs at 75 Hz; chunked prefill of the multi-codebook prompt is unsafe
# (sampler state machine has no rollback) so reject inputs past chunked_prefill_size.
_MAX_REF_AUDIO_SEC = 100
_REF_CODE_CACHE_MAX_ITEMS = 256
_REF_CODE_CACHE_MAX_BYTES = 256 * 1024 * 1024
_REF_WAVEFORM_CACHE_MAX_ITEMS = 256
_REF_WAVEFORM_CACHE_MAX_BYTES = 512 * 1024 * 1024
_VOCODER_COMPILE_WARMUP_FRAME_COUNTS = (1, 8)

# note (kaige li): preprocessing folds these into HiggsTtsState and nothing
# downstream reads request.inputs again. Leaving them on the request re-pickles
# the raw reference audio into the payload header on every cross-process hop
# (audio_encoder -> tts_engine, tts_engine -> vocoder).
_CONSUMED_REFERENCE_INPUT_KEYS = frozenset(
    {"reference_audio", "references", "reference_codes"}
)

# note (ratish): measured on SeedTTS EN, top_k 50 without top_p raises WER,
# and top_k 50 with top_p 0.8 matches these values.
SPEECH_SAMPLING_DEFAULTS: dict[str, float | int] = {
    "temperature": 0.8,
    "top_p": 0.8,
    "top_k": 30,
}
# note (ratish): rollouts sample the full vocabulary, the distribution their logprobs report.
OTHER_SAMPLING_DEFAULTS: dict[str, float | int] = {
    "temperature": 1.0,
    "top_p": 1.0,
    "top_k": -1,
}


def reference_audio_cache_key(reference_audio: object) -> str | None:
    """Safe source key for preprocessing waveform-cache lookup."""
    if isinstance(reference_audio, (str, Path)):
        return _reference_path_cache_key(reference_audio)
    else:
        pass
    if not isinstance(reference_audio, dict):
        return None
    else:
        pass
    path = reference_audio.get("audio_path") or reference_audio.get("path")
    if path:
        return _reference_path_cache_key(path)
    else:
        pass
    if "bytes" in reference_audio:
        data = reference_audio["bytes"]
        if isinstance(data, str):
            data = data.encode()
        else:
            pass
        return hash_media_item(data)
    else:
        pass
    encoded = reference_audio.get("base64") or reference_audio.get("data")
    if encoded is None:
        return None
    else:
        pass
    raw = base64.b64decode(encoded) if isinstance(encoded, str) else bytes(encoded)
    return hash_media_item(raw)


def without_consumed_reference_media(inputs: object) -> object:
    """Return inputs with the reference media preprocessing already consumed."""
    if not isinstance(inputs, dict):
        return inputs
    else:
        pass
    return {
        key: value
        for key, value in inputs.items()
        if key not in _CONSUMED_REFERENCE_INPUT_KEYS
    }


def reference_code_cache_key_from_waveform(
    waveform: torch.Tensor, sample_rate: int
) -> str:
    """Content key for the reference-code cache after audio decode/resample.

    Hashing the waveform consumed by the codec keeps cache reuse tied to actual
    audio content across local files, bytes/base64 payloads, and URL refs.
    """
    wav = waveform.detach().cpu().contiguous().float()
    meta = f"sr:{int(sample_rate)}|shape:{tuple(wav.shape)}"
    return f"waveform:{meta}:{hash_bytes(wav.numpy().tobytes())}"


def uploaded_voice_cache_key(
    reference_audio: object,
    *,
    artifact_kind: str,
) -> SpeakerCacheKey | None:
    if not isinstance(reference_audio, dict):
        return None
    else:
        pass
    voice_name = reference_audio.get("uploaded_voice_name")
    created_at = reference_audio.get("uploaded_voice_created_at")
    if voice_name is None or created_at is None:
        return None
    else:
        pass
    return SpeakerCacheKey(
        model_type="higgs_tts",
        voice_name=str(voice_name),
        voice_version=int(created_at),
        artifact_kind=artifact_kind,
    )


def state_uploaded_voice_cache_key(
    state: HiggsTtsState,
    *,
    artifact_kind: str,
) -> SpeakerCacheKey | None:
    if state.uploaded_voice_name is None or state.uploaded_voice_created_at is None:
        return None
    else:
        pass
    return SpeakerCacheKey(
        model_type="higgs_tts",
        voice_name=state.uploaded_voice_name,
        voice_version=int(state.uploaded_voice_created_at),
        artifact_kind=artifact_kind,
    )


class HiggsReferenceInput:
    """Waveform plus its content key computed at preprocessing time."""

    __slots__ = ("waveform", "content_key")

    def __init__(self, waveform: torch.Tensor, content_key: str | None) -> None:
        self.waveform = waveform
        self.content_key = content_key


class ReferenceAudioCodec(Protocol):
    def encode_reference(
        self, waveform: torch.Tensor, /, *, sample_rate: int
    ) -> torch.Tensor: ...


class HiggsReferenceEncodeHook(
    TensorReferenceEncodeHook[HiggsReferenceInput, HiggsReferenceInput]
):
    """Encode delayed 24 kHz reference codes keyed by waveform content."""

    model_revision = ""
    encoder_id = "higgs_codec_delayed"
    artifact_kind = "reference_codes"
    storage_dtype = torch.int32
    output_dtype = torch.long

    def __init__(
        self, codec: ReferenceAudioCodec, *, num_codebooks: int, model_identity: str
    ) -> None:
        self.codec = codec
        self.num_codebooks = int(num_codebooks)
        self.model_id = str(model_identity)
        self.encoder_config_hash = f"nq{self.num_codebooks}"

    def input_key(self, item: HiggsReferenceInput) -> str | None:
        return item.content_key

    def encode_one(self, item: HiggsReferenceInput) -> torch.Tensor:
        ref_codes_TN = self.codec.encode_reference(item.waveform, sample_rate=24000).to(
            torch.long
        )
        if ref_codes_TN.ndim != 2 or ref_codes_TN.shape[1] != self.num_codebooks:
            raise ValueError(
                f"codec output must be [T, {self.num_codebooks}], got "
                f"{tuple(ref_codes_TN.shape)}"
            )
        else:
            pass
        return apply_delay_pattern(ref_codes_TN)


def create_preprocessing_executor(
    model_path: str,
    *,
    num_codebooks: int = 8,
    codebook_size: int = 1026,
    max_concurrency: int = 16,
    max_new_tokens: int | None = HIGGS_DEFAULT_MAX_NEW_TOKENS,
    max_new_tokens_safety_factor: float = HIGGS_TTS_BUDGET_MARGIN,
) -> ThreadedSimpleScheduler[StagePayload, StagePayload]:
    """CPU stage: text tokenize + optional ref-audio file IO.

    Builds the full prompt + delays the codes when the client supplied
    pre-encoded reference_codes. When raw audio is supplied, defers
    codec encoding (and prompt assembly) to the audio_encoder stage —
    only the loaded waveform is shipped forward.

    Reference media is dropped from request.inputs once folded into the
    state, so downstream cross-process hops stop re-pickling the raw audio
    into the payload header.
    """
    checkpoint_dir = resolve_checkpoint(model_path)

    # Note:(Chenchen Hong) Load tokenizer.json directly to avoid checkpoint metadata drift.
    raw = Tokenizer.from_file(os.path.join(checkpoint_dir, "tokenizer.json"))
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw)
    adapter = HiggsTokenizerAdapter(tokenizer)
    # Runs on a ThreadedSimpleScheduler pool for preprocessing;
    reference_waveform_cache = StageOutputCache(
        max_size=_REF_WAVEFORM_CACHE_MAX_ITEMS,
        max_bytes=_REF_WAVEFORM_CACHE_MAX_BYTES,
        name="reference_waveform",
    )
    reference_waveform_cache_lock = threading.Lock()
    speaker_cache = get_speaker_artifact_cache()

    def _preprocess(payload: StagePayload) -> StagePayload:
        inputs = payload.request.inputs or {}
        params = payload.request.params or {}
        sampling_defaults = (
            SPEECH_SAMPLING_DEFAULTS
            if (payload.request.metadata or {}).get("task") == "tts"
            else OTHER_SAMPLING_DEFAULTS
        )
        if isinstance(inputs, str):
            inputs = {"text": inputs}
        else:
            pass

        raw_refs = inputs.get("references")
        if raw_refs and isinstance(raw_refs, list):
            first = raw_refs[0]
            if isinstance(first, dict):
                inputs = dict(inputs)
                if first.get("text") and not inputs.get("reference_text"):
                    inputs["reference_text"] = first["text"]
                else:
                    pass
                if inputs.get("reference_audio") is None:
                    if "bytes" in first or "base64" in first or "data" in first:
                        inputs["reference_audio"] = first
                    else:
                        inputs["reference_audio"] = first.get(
                            "audio_path"
                        ) or first.get("path")
                else:
                    pass
            else:
                pass
        else:
            pass

        text = inputs.get("input") or inputs.get("text") or ""
        reference_text = inputs.get("reference_text") or None
        ref_codes_TN = to_codes_TN(inputs.get("reference_codes"), num_codebooks)
        if ref_codes_TN is not None and ref_codes_TN.shape[0] > _MAX_REF_AUDIO_SEC * 75:
            raise ValueError(
                f"reference_codes is too long ({ref_codes_TN.shape[0]} frames); "
                f"cap at {_MAX_REF_AUDIO_SEC}s of audio "
                f"(~{_MAX_REF_AUDIO_SEC * 75} frames at 75 Hz)."
            )
        else:
            pass

        waveform_tensor = None
        reference_code_cache_key = None
        uploaded_voice_name = None
        uploaded_voice_created_at = None
        if ref_codes_TN is None and inputs.get("reference_audio") is not None:
            reference_audio = inputs["reference_audio"]
            speaker_waveform_cache_key = uploaded_voice_cache_key(
                reference_audio,
                artifact_kind="reference_waveform",
            )
            if speaker_waveform_cache_key is not None:
                uploaded_voice_name = speaker_waveform_cache_key.voice_name
                uploaded_voice_created_at = speaker_waveform_cache_key.voice_version
                cached_reference = speaker_cache.get(speaker_waveform_cache_key)
                if cached_reference is not None:
                    waveform_tensor, reference_code_cache_key = cached_reference
                    waveform_tensor = waveform_tensor.clone()
                else:
                    pass
            else:
                reference_source_key = reference_audio_cache_key(reference_audio)
                with reference_waveform_cache_lock:
                    cached_reference = reference_waveform_cache.get(
                        reference_source_key
                    )
                if cached_reference is not None:
                    cached_waveform, reference_code_cache_key = cached_reference
                    waveform_tensor = cached_waveform.clone()
                else:
                    pass
            if waveform_tensor is None:
                waveform_np, sample_rate = load_audio_to_24k(reference_audio)
                wav = torch.from_numpy(waveform_np)
                if sample_rate != 24000:
                    wav = F_audio.resample(wav, sample_rate, 24000)
                else:
                    pass
                if wav.shape[-1] > _MAX_REF_AUDIO_SEC * 24000:
                    raise ValueError(
                        f"reference_audio is too long "
                        f"({wav.shape[-1] / 24000:.1f}s); cap at {_MAX_REF_AUDIO_SEC}s."
                    )
                else:
                    pass
                waveform_tensor = wav.view(1, 1, -1).contiguous().float()
                reference_code_cache_key = reference_code_cache_key_from_waveform(
                    waveform_tensor, 24000
                )
                if speaker_waveform_cache_key is not None:
                    speaker_cache.put(
                        speaker_waveform_cache_key,
                        (waveform_tensor.clone(), reference_code_cache_key),
                    )
                elif reference_source_key is not None:
                    with reference_waveform_cache_lock:
                        reference_waveform_cache.put(
                            reference_source_key,
                            (waveform_tensor.clone(), reference_code_cache_key),
                        )
                else:
                    pass
            else:
                pass
        else:
            pass

        if ref_codes_TN is not None:
            delayed = apply_delay_pattern(ref_codes_TN)
            prompt_ids = adapter.build_prompt(
                text,
                num_ref_tokens=delayed.shape[0],
                reference_text=reference_text,
            )
            ref_codes_delayed: list[list[int]] | None = delayed.tolist()
            target_text_for_encoder = None
            reference_text_for_encoder = None
        elif waveform_tensor is None:
            prompt_ids = adapter.build_prompt(
                text, num_ref_tokens=0, reference_text=reference_text
            )
            ref_codes_delayed = None
            target_text_for_encoder = None
            reference_text_for_encoder = None
        else:
            prompt_ids = []
            ref_codes_delayed = None
            target_text_for_encoder = text
            reference_text_for_encoder = reference_text

        raw_max_new_tokens = params.get("max_new_tokens")
        if raw_max_new_tokens is not None:
            effective_max_new_tokens = int(raw_max_new_tokens)
        else:
            safety = params.get("max_new_tokens_safety_factor") or params.get(
                "safety_factor"
            )
            sf = float(safety) if safety is not None else max_new_tokens_safety_factor
            tok_obj = getattr(adapter, "tok", getattr(adapter, "tokenizer", None))
            effective_max_new_tokens = calculate_higgs_max_new_tokens(
                text,
                tokenizer=tok_obj,
                safety_factor=sf,
                max_cap=max_new_tokens or HIGGS_DEFAULT_MAX_NEW_TOKENS,
            )

        if bool(params.get("auto_max_new_tokens")):
            safety = params.get("max_new_tokens_safety_factor") or params.get(
                "safety_factor"
            )
            sf = float(safety) if safety is not None else max_new_tokens_safety_factor
            tok_obj = getattr(adapter, "tok", getattr(adapter, "tokenizer", None))
            dynamic_budget = calculate_higgs_max_new_tokens(
                text,
                tokenizer=tok_obj,
                safety_factor=sf,
                max_cap=max_new_tokens or HIGGS_DEFAULT_MAX_NEW_TOKENS,
            )
            effective_max_new_tokens = min(effective_max_new_tokens, dynamic_budget)

        state = HiggsTtsState(
            prompt_token_ids=prompt_ids,
            reference_codes_delayed=ref_codes_delayed,
            reference_waveform=waveform_tensor,
            reference_code_cache_key=reference_code_cache_key,
            target_text=target_text_for_encoder,
            reference_text=reference_text_for_encoder,
            uploaded_voice_name=uploaded_voice_name,
            uploaded_voice_created_at=uploaded_voice_created_at,
            num_codebooks=num_codebooks,
            codebook_size=codebook_size,
            max_new_tokens=effective_max_new_tokens,
            temperature=float(
                params.get("temperature", sampling_defaults["temperature"])
            ),
            top_p=params.get("top_p", sampling_defaults["top_p"]),
            top_k=params.get("top_k", sampling_defaults["top_k"]),
            seed=params.get("seed"),
            return_logprob=bool(params.get("return_logprob", False)),
            return_omni_rollout=bool(params.get("return_omni_rollout", False)),
        )
        payload.data = state.to_dict()
        payload.request.inputs = without_consumed_reference_media(
            payload.request.inputs
        )
        return payload

    return ThreadedSimpleScheduler(_preprocess, max_concurrency=max_concurrency)


def create_audio_encoder_executor(
    model_path: str,
    *,
    device: str | None = None,
    gpu_id: int | None = None,
    dtype: str = "bfloat16",
    num_codebooks: int = 8,
) -> SimpleScheduler[StagePayload, StagePayload]:
    """GPU stage: codec-encode raw ref audio → delayed codes + prompt assembly.

    No-op when preprocessing already produced reference_codes_delayed (the
    client-supplied pre-encoded fast path). Codec weights are extracted from
    the TTS checkpoint itself (bundled at tied.embedding.modality_embeddings).
    """
    from sglang_omni.platforms import current_platform
    from sglang_omni.utils.device import resolve_concrete_device

    device = str(resolve_concrete_device(device, gpu_id))
    checkpoint_dir = resolve_checkpoint(model_path)
    raw = Tokenizer.from_file(os.path.join(checkpoint_dir, "tokenizer.json"))
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw)
    adapter = HiggsTokenizerAdapter(tokenizer)

    codec = get_or_load_codec(checkpoint_dir, device, dtype)
    if not current_platform.is_npu():
        # NPU's torch.compile backend cannot compile this codec model
        # (crashes on dynamic shapes, verified on Atlas 910B).
        codec.model.acoustic_encoder = torch.compile(
            codec.model.acoustic_encoder, mode="default", dynamic=True
        )
    else:
        pass
    codec.encode_reference(
        torch.zeros(codec.SAMPLE_RATE), sample_rate=codec.SAMPLE_RATE
    )
    reference_service = ReferenceEncodeService(
        HiggsReferenceEncodeHook(
            codec,
            num_codebooks=num_codebooks,
            model_identity=checkpoint_dir,
        ),
        max_items=_REF_CODE_CACHE_MAX_ITEMS,
        max_bytes=_REF_CODE_CACHE_MAX_BYTES,
        log_prefix="Higgs ref cache",
    )
    speaker_cache = get_speaker_artifact_cache()

    def _encode(payload: StagePayload) -> StagePayload:
        state = HiggsTtsState.from_dict(payload.data)
        waveform = state.reference_waveform
        if waveform is None:
            return payload
        else:
            pass

        # note (luojiaxuan): Uploaded voices stay on the versioned speaker cache
        # invalidated by voice re-upload; everything else rides the shared service.
        speaker_code_cache_key = state_uploaded_voice_cache_key(
            state,
            artifact_kind="reference_codes",
        )
        cached_delayed = (
            speaker_cache.get(speaker_code_cache_key)
            if speaker_code_cache_key is not None
            else None
        )
        if cached_delayed is not None:
            delayed_rows = cached_delayed.tolist()
        else:
            delayed = reference_service.get_or_encode(
                HiggsReferenceInput(waveform, state.reference_code_cache_key),
                desc=state.uploaded_voice_name or "ad-hoc reference",
            )
            delayed_rows = delayed.tolist()
            if speaker_code_cache_key is not None:
                speaker_cache.put(
                    speaker_code_cache_key, delayed.detach().to("cpu", torch.int32)
                )
            else:
                pass
        state.reference_codes_delayed = delayed_rows
        state.prompt_token_ids = adapter.build_prompt(
            state.target_text or "",
            num_ref_tokens=len(delayed_rows),
            reference_text=state.reference_text,
        )
        state.reference_waveform = None
        state.reference_code_cache_key = None
        state.target_text = None
        state.reference_text = None
        payload.data = state.to_dict()
        return payload

    return SimpleScheduler(_encode)


def create_sglang_tts_engine_executor(
    model_path: str,
    *,
    device: str | None = None,
    gpu_id: int | None = None,
    max_new_tokens: int | None = 2048,
    max_running_requests: int = 64,
    cuda_graph_max_bs: int = 64,
    server_args_overrides: Mapping[str, object] | None = None,
    enable_async_decode: bool = False,
    async_decode_min_batch_size: int = 1,
    stream_stride: int = DEFAULT_HIGGS_STREAM_STRIDE,
    stream_followup_stride: int = DEFAULT_HIGGS_STREAM_FOLLOWUP_STRIDE,
    initial_chunk_frames: int = DEFAULT_HIGGS_INITIAL_CHUNK_FRAMES,
    prefill_coalesce_requests: int = 0,
    prefill_coalesce_wait_ms: float = 60.0,
    enable_fp8_decoder: bool = True,
    total_gpu_memory_fraction: float | None = None,
) -> OmniScheduler[HiggsSGLangRequestData]:
    """sglang-backed AR engine for Higgs TTS."""
    from sglang_omni.models.higgs_tts.engine_builder import HiggsTtsEngineBuilder

    return HiggsTtsEngineBuilder(
        max_new_tokens=max_new_tokens,
        max_running_requests=max_running_requests,
        cuda_graph_max_bs=cuda_graph_max_bs,
        enable_async_decode=enable_async_decode,
        async_decode_min_batch_size=async_decode_min_batch_size,
        stream_stride=stream_stride,
        stream_followup_stride=stream_followup_stride,
        initial_chunk_frames=initial_chunk_frames,
        prefill_coalesce_requests=prefill_coalesce_requests,
        prefill_coalesce_wait_ms=prefill_coalesce_wait_ms,
        enable_fp8_decoder=enable_fp8_decoder,
        total_gpu_memory_fraction=total_gpu_memory_fraction,
    ).build(
        model_path,
        device=device,
        gpu_id=gpu_id,
        server_args_overrides=server_args_overrides,
    )


def create_vocoder_executor(
    model_path: str,
    *,
    device: str | None = None,
    gpu_id: int | None = None,
    dtype: str = "bfloat16",
    vocoder_decode_batch_size: int = 16,
    max_batch_wait_ms: int = 2,
    stream_stride: int = DEFAULT_HIGGS_STREAM_STRIDE,
    stream_followup_stride: int = DEFAULT_HIGGS_STREAM_FOLLOWUP_STRIDE,
    initial_chunk_frames: int = DEFAULT_HIGGS_INITIAL_CHUNK_FRAMES,
    stream_overlap_tokens: int = 8,
    stream_holdback_tokens: int = 4,
    compile_decode: bool = False,
    decode_cuda_graph_frame_counts: tuple[int, ...] = (),
) -> HiggsStreamingVocoderScheduler:
    """Decode Higgs delayed codes to a mono 24 kHz waveform.

    Codec weights are extracted from the TTS checkpoint itself.
    """
    from sglang_omni.platforms import current_platform

    if compile_decode and decode_cuda_graph_frame_counts:
        raise ValueError(
            "compile_decode and decode_cuda_graph_frame_counts are mutually exclusive"
        )
    else:
        pass
    # decode_cuda_graph_frame_counts must cover every window size the streaming
    # scheduler can submit, or those windows fall back to eager decode (warned
    # only once per distinct missed frame count, so easy to miss in serving
    # logs). The reachable set is a joint function of
    # stream_stride/stream_followup_stride/stream_overlap_tokens/
    # stream_holdback_tokens, the codec's codebook count, and the engine
    # stage's flush cadence (HiggsTTSModelRunner._initial/_next_stream_flush
    # rows) — no sound closed form exists from this stage's arguments alone,
    # so there is deliberately no startup validation here. The default
    # tuple(range(1, 151)) in config.py covers the default 75+75 strides with
    # margin; when overriding strides, re-derive the domain empirically.
    from sglang_omni.utils.device import resolve_concrete_device

    device = str(resolve_concrete_device(device, gpu_id))
    checkpoint_dir = resolve_checkpoint(model_path)
    codec = get_or_load_codec(checkpoint_dir, device, dtype)
    if compile_decode:
        if current_platform.is_npu():
            logger.warning(
                "compile_decode=True was requested but torch.compile on %s "
                "cannot compile this codec's dynamic-shape graph; falling "
                "back to the eager vocoder decode",
                current_platform.device_type,
            )
            compile_decode = False
        else:
            pass
    else:
        pass
    if compile_decode:
        eager_decode = codec.model.decode
        try:
            codec.model.decode = torch.compile(eager_decode, dynamic=True)
            warm_codes_TN = torch.zeros(
                (
                    max(_VOCODER_COMPILE_WARMUP_FRAME_COUNTS),
                    int(codec.model.config.num_quantizers),
                ),
                dtype=torch.long,
                device="cpu",
            )
            # Note: (stephenkgli) match serving's contiguous [T, N] layout and
            # warm the zero-one-specialized batch and frame-count classes.
            for frame_count in _VOCODER_COMPILE_WARMUP_FRAME_COUNTS:
                frame_codes_TN = warm_codes_TN[:frame_count]
                codec.decode(frame_codes_TN)
                codec.decode_batch([frame_codes_TN, frame_codes_TN])
        except Exception:
            logger.warning(
                "torch.compile of the codec decode failed; falling back to the "
                "eager vocoder decode",
                exc_info=True,
            )
            codec.model.decode = eager_decode
    elif decode_cuda_graph_frame_counts:
        if not current_platform.enable_codec_decode_graph():
            logger.warning(
                f"decode_cuda_graph_frame_counts was requested but the current "
                f"platform ({current_platform.device_type}) does not opt into "
                f"Higgs codec decode graphs; falling back to eager vocoder decode"
            )
        else:
            codec.capture_decode_cuda_graphs(
                tuple(int(value) for value in decode_cuda_graph_frame_counts)
            )
    else:
        pass

    return HiggsStreamingVocoderScheduler(
        codec,
        max_batch_size=vocoder_decode_batch_size,
        max_batch_wait_ms=max_batch_wait_ms,
        stream_stride=stream_stride,
        stream_followup_stride=stream_followup_stride,
        initial_chunk_frames=initial_chunk_frames,
        stream_overlap_tokens=stream_overlap_tokens,
        stream_holdback_tokens=stream_holdback_tokens,
    )


__all__ = [
    "create_audio_encoder_executor",
    "create_preprocessing_executor",
    "create_sglang_tts_engine_executor",
    "create_vocoder_executor",
]
