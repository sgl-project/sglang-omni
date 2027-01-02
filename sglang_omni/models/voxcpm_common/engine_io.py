# SPDX-License-Identifier: Apache-2.0
"""Prompt construction and SGLang scheduler adapters for VoxCPM."""

from __future__ import annotations

import base64
import hashlib
import io
import logging
import os
import threading
import time
from array import array
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Literal, Protocol

import httpx
import librosa
import numpy as np
import soundfile
import torch
import torchaudio
from sglang.srt.managers.req import Req
from sglang.srt.sampling.sampling_params import SamplingParams
from transformers import LlamaTokenizerFast, PretrainedConfig, PreTrainedTokenizerBase

from sglang_omni.models.voxcpm_common.audio_vae import AudioVAE, AudioVAEV2
from sglang_omni.models.voxcpm_common.model import VoxCPMModelBase
from sglang_omni.models.voxcpm_common.payload_types import (
    DEFAULT_V1_PREFIX_PATCHES,
    DEFAULT_V2_PREFIX_PATCHES,
    VoxCPMState,
)
from sglang_omni.proto import StagePayload
from sglang_omni.scheduling.pipeline_state import build_usage
from sglang_omni.scheduling.sglang_backend.request_data import SGLangARRequestData
from sglang_omni.utils.audio import (
    AudioDecodeError,
    audio_request_timeout,
    decode_audio_data_uri,
    load_with_torchaudio,
)
from sglang_omni.utils.audio_payload import audio_waveform_payload
from sglang_omni.utils.json import JsonValue

MAX_AUDIO_TEXT_RATIO = 6
MAX_AUDIO_TEXT_SLACK = 10
REFERENCE_LATENT_CACHE_LOG_EVERY_LOOKUPS = 100
XPU_DECODE_BUCKET_FRAMES = 64  # 2.56 s of audio

ReferenceCacheKey = tuple[str, str, str, int, int]

logger = logging.getLogger(__name__)


@dataclass(frozen=True, kw_only=True)
class ReferenceLatentCacheStats:
    hits: int
    misses: int
    evictions: int
    entries: int
    resident_bytes: int


class ReferenceLatentCache:
    """Thread-safe LRU cache for encoded reference latents, keyed by audio digest and bounded in bytes."""

    def __init__(self, max_bytes: int) -> None:
        self.max_bytes = max_bytes
        self.resident_bytes = 0
        self.lock = threading.Lock()
        self.entries: OrderedDict[ReferenceCacheKey, torch.Tensor] = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def get(self, reference_key: ReferenceCacheKey) -> torch.Tensor | None:
        """Return a copy of the cached flat latents that the caller owns."""
        with self.lock:
            cached = self.entries.get(reference_key)
            if cached is None:
                self.misses += 1
            else:
                self.hits += 1
                self.entries.move_to_end(reference_key)
            lookup_count = self.hits + self.misses
        if lookup_count % REFERENCE_LATENT_CACHE_LOG_EVERY_LOOKUPS == 0:
            logger.info(f"VoxCPM reference latent cache: {self.stats()}")
        else:
            pass
        if cached is None:
            return None
        else:
            return cached.clone()

    def stats(self) -> ReferenceLatentCacheStats:
        with self.lock:
            return ReferenceLatentCacheStats(
                hits=self.hits,
                misses=self.misses,
                evictions=self.evictions,
                entries=len(self.entries),
                resident_bytes=self.resident_bytes,
            )

    def put(self, reference_key: ReferenceCacheKey, flat_latents: torch.Tensor) -> None:
        """Store a copy of host latents, so later writes by the caller cannot reach the entry.

        Latents larger than the whole budget are not stored.
        """
        if flat_latents.nbytes > self.max_bytes:
            return
        else:
            pass
        cached = flat_latents.clone()
        with self.lock:
            replaced = self.entries.pop(reference_key, None)
            if replaced is not None:
                self.resident_bytes -= replaced.nbytes
            else:
                pass
            self.entries[reference_key] = cached
            self.resident_bytes += cached.nbytes
            while self.resident_bytes > self.max_bytes:
                _, evicted = self.entries.popitem(last=False)
                self.resident_bytes -= evicted.nbytes
                self.evictions += 1


def config_value(
    config: PretrainedConfig | dict[str, JsonValue] | None,
    name: str,
    default: JsonValue = None,
) -> JsonValue | PretrainedConfig:
    if config is None:
        return default
    else:
        pass
    value = (
        config.get(name, default)
        if isinstance(config, dict)
        else getattr(config, name, default)
    )
    return default if value is None else value


class CJKSplitTokenizer:
    """Tokenizer adapter that splits pure multi-CJK vocabulary entries."""

    def __init__(self, tokenizer: PreTrainedTokenizerBase) -> None:
        self.tokenizer = tokenizer
        vocabulary = tokenizer.get_vocab()
        self.multichar_cjk = {
            token
            for token in vocabulary
            if len(token) >= 2 and all("一" <= char <= "鿿" for char in token)
        }

    def encode(self, text: str) -> list[int]:
        tokens = self.tokenizer.tokenize(text)
        split: list[str] = []
        for token in tokens:
            clean = token.replace("▁", "")
            if clean in self.multichar_cjk:
                split.extend(list(clean))
            else:
                split.append(token)
        ids = self.tokenizer.convert_tokens_to_ids(split)
        return [int(item) for item in ids]

    def __len__(self) -> int:
        return len(self.tokenizer)

    @property
    def eos_token_id(self) -> int | None:
        return self.tokenizer.eos_token_id


def load_voxcpm_tokenizer(checkpoint_dir: str) -> CJKSplitTokenizer:
    # note (koppx): VoxCPM2 advertises a custom tokenizer, but we already split CJK tokens locally.
    return CJKSplitTokenizer(
        LlamaTokenizerFast.from_pretrained(checkpoint_dir, local_files_only=True)
    )


@dataclass
class VoxCPMSGLangRequestData(SGLangARRequestData):
    enforce_request_limits: bool = True
    state: VoxCPMState | None = None
    feat: torch.Tensor | None = None
    feat_mask: torch.Tensor | None = None
    initial_decode_context: torch.Tensor | None = None
    row_id: int | None = None
    continue_token_id: int = 0
    stop_token_id: int = 0
    engine_start_s: float = 0.0
    generated_latents: list[torch.Tensor] = field(default_factory=list)
    generated_audio: list[torch.Tensor] = field(default_factory=list)
    generated_pcm16: list[bytes] = field(default_factory=list)
    audio_error: str | None = None
    noise_generator: torch.Generator | None = None
    decoder_history: list[torch.Tensor] = field(default_factory=list)
    step_count_done: int = 0
    stop_step: int | None = None
    finish_kind: str | None = None
    is_streaming: bool = False
    decode_whole_utterance: bool = False


def audio_source(reference: object) -> str | bytes:
    if isinstance(reference, (str, bytes)):
        return reference
    elif isinstance(reference, dict):
        path = reference.get("audio_path")
        content = reference.get("bytes")
        encoded = reference.get("data")
        if isinstance(path, str):
            return path
        elif isinstance(content, (bytes, bytearray)):
            return bytes(content)
        elif isinstance(content, list) and all(
            isinstance(value, int) for value in content
        ):
            return bytes(content)
        elif isinstance(encoded, (str, bytes)):
            return base64.b64decode(encoded, validate=True)
        else:
            raise ValueError("VoxCPM reference audio is empty")
    else:
        raise ValueError("VoxCPM reference must be an audio path or encoded bytes")


def encode_reference(
    reference: object,
    *,
    vae: AudioVAE | AudioVAEV2,
    device: torch.device,
    patch_size: int,
    feat_dim: int,
    max_reference_audio_seconds: float,
    reference_cache: ReferenceLatentCache | None = None,
    padding_mode: Literal["left", "right"] = "left",
    variant: Literal["voxcpm", "voxcpm2"] = "voxcpm2",
) -> tuple[torch.Tensor, torch.Tensor]:
    decode_error = "Could not decode VoxCPM reference audio input"
    try:
        source = audio_source(reference)
        decoded = decode_audio_data_uri(source) if isinstance(source, str) else None
    except ValueError as error:
        raise AudioDecodeError(decode_error) from error
    if decoded is not None:
        source = decoded
    else:
        pass
    if isinstance(source, str) and source.startswith(("http://", "https://")):
        response = httpx.get(
            source, timeout=audio_request_timeout(), follow_redirects=True
        )
        response.raise_for_status()
        source = response.content
    elif isinstance(source, str) and os.path.isfile(source):
        with open(source, "rb") as audio_file:
            source = audio_file.read()
    else:
        pass
    reference_key: ReferenceCacheKey | None = None
    if reference_cache is not None and isinstance(source, bytes):
        digest = hashlib.sha256(source).hexdigest()
        reference_key = (
            digest,
            padding_mode,
            variant,
            int(patch_size),
            int(feat_dim),
        )
        cached = reference_cache.get(reference_key)
        if cached is not None:
            return cached.reshape(-1, patch_size, feat_dim), cached
        else:
            pass
    else:
        pass
    if variant == "voxcpm2":
        decoder_source = io.BytesIO(source) if isinstance(source, bytes) else source
        try:
            with soundfile.SoundFile(decoder_source) as audio:
                # Decoding stops one second past the limit, so a small file that holds hours of audio costs no more.
                samples, sample_rate = librosa.load(
                    audio,
                    sr=None,
                    mono=True,
                    duration=max_reference_audio_seconds + 1,
                )
        except librosa.util.exceptions.ParameterError as error:
            raise AudioDecodeError(decode_error) from error
        except soundfile.LibsndfileError:
            waveform, sample_rate = load_with_torchaudio(
                source, source_name="VoxCPM reference"
            )
            samples = waveform.float().numpy().mean(axis=0)
    else:
        waveform, sample_rate = load_with_torchaudio(
            source, source_name="VoxCPM reference"
        )
        samples = waveform.float().mean(dim=0).numpy()
    if samples.size > max_reference_audio_seconds * sample_rate:
        raise ValueError(
            f"VoxCPM reference audio is longer than the {max_reference_audio_seconds:g} s limit; "
            "shorten it or raise max_reference_audio_seconds"
        )
    elif not samples.size or not np.isfinite(samples).all():
        raise AudioDecodeError(decode_error)
    elif sample_rate != int(vae.sample_rate):
        if variant == "voxcpm":
            samples = torchaudio.functional.resample(
                torch.from_numpy(samples), sample_rate, int(vae.sample_rate)
            ).numpy()
        else:
            samples = librosa.resample(
                samples, orig_sr=sample_rate, target_sr=int(vae.sample_rate)
            )
        if not np.isfinite(samples).all():
            raise AudioDecodeError(decode_error)
        else:
            pass
    else:
        pass
    wav = torch.as_tensor(samples, dtype=torch.float32, device=device).reshape(1, -1)
    align = int(patch_size) * int(vae.encoder_chunk_size)
    left_pad = (-int(wav.shape[-1])) % align
    if left_pad:
        padding = (left_pad, 0) if padding_mode == "left" else (0, left_pad)
        wav = torch.nn.functional.pad(wav, padding)
    else:
        pass
    with torch.inference_mode():
        flat = (
            vae.encode(wav, int(vae.sample_rate))
            .transpose(1, 2)
            .reshape(-1, feat_dim)
            .float()
            .cpu()
        )
    if reference_cache is not None and reference_key is not None:
        reference_cache.put(reference_key, flat)
    else:
        pass
    return flat.reshape(-1, patch_size, feat_dim), flat


def build_prompt_tensors(
    *,
    variant: str,
    tokenizer: CJKSplitTokenizer,
    target_text: str,
    reference_text: str | None,
    reference_mode: str,
    reference_latents: torch.Tensor | None,
    patch_size: int,
    feat_dim: int,
    audio_start_token_id: int = 101,
    ref_audio_start_token_id: int = 103,
    ref_audio_end_token_id: int = 104,
    streaming_prefix_len: int | None = None,
    isolated_latents: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Return exact text ids, aligned feature rows, masks and decoder context."""
    continuation = (
        reference_mode in ("continuation", "ref_continuation")
        and reference_latents is not None
    )
    text = (reference_text or "") + target_text if continuation else target_text
    text_ids = tokenizer.encode(text) + [int(audio_start_token_id)]
    zeros = torch.zeros(len(text_ids), patch_size, feat_dim, dtype=torch.float32)
    mask = torch.zeros(len(text_ids), dtype=torch.bool)
    decode_context = None

    if reference_mode == "ref_continuation" and (
        variant != "voxcpm2" or isolated_latents is None or not continuation
    ):
        raise ValueError("VoxCPM2 dual conditioning requires both reference encodings")
    elif reference_mode == "isolated":
        isolated_latents = reference_latents
    else:
        pass
    ids = text_ids
    feat = zeros
    if isolated_latents is not None:
        count = int(isolated_latents.shape[0])
        ids = (
            [int(ref_audio_start_token_id)]
            + [0] * count
            + [int(ref_audio_end_token_id)]
            + ids
        )
        padding = torch.zeros(1, patch_size, feat_dim, dtype=torch.float32)
        feat = torch.cat((padding, isolated_latents.cpu(), padding, feat), 0)
        mask = torch.cat(
            (
                torch.tensor([False]),
                torch.ones(count, dtype=torch.bool),
                torch.tensor([False]),
                mask,
            )
        )
    else:
        pass
    if continuation:
        assert reference_latents is not None
        count = int(reference_latents.shape[0])
        ids = ids + [0] * count
        feat = torch.cat((feat, reference_latents.cpu()), 0)
        mask = torch.cat((mask, torch.ones(count, dtype=torch.bool)))
        prefix_patches = (
            streaming_prefix_len
            if streaming_prefix_len is not None
            else (
                DEFAULT_V1_PREFIX_PATCHES
                if variant == "voxcpm"
                else DEFAULT_V2_PREFIX_PATCHES
            )
        )
        context_patches = min(max(prefix_patches - 1, 0), count)
        if context_patches > 0:
            decode_context = (
                reference_latents[-context_patches:].reshape(-1, feat_dim).contiguous()
            )
        else:
            decode_context = None
    else:
        pass

    if not (len(ids) == feat.shape[0] == mask.shape[0]):
        raise RuntimeError("VoxCPM prompt ids/features/mask length mismatch")
    else:
        pass
    return torch.tensor(ids, dtype=torch.long), feat, mask, decode_context


def validate_prompt_length(
    prompt_len: int, max_new_tokens: int, max_model_len: int
) -> None:
    if prompt_len > max_model_len:
        raise ValueError(f"VoxCPM prompt is too long: {prompt_len} > {max_model_len}")
    else:
        pass
    if prompt_len + max_new_tokens > max_model_len:
        raise ValueError(
            "VoxCPM prompt plus max_new_tokens exceeds model context: "
            f"{prompt_len} + {max_new_tokens} > {max_model_len}"
        )
    else:
        pass


def cap_generation_length(target_token_count: int, max_new_tokens: int) -> int:
    """Apply the official VoxCPM text-relative generation safety bound."""
    if target_token_count < 1:
        raise ValueError("VoxCPM target_token_count must be positive")
    else:
        pass
    return min(
        int(max_new_tokens),
        target_token_count * MAX_AUDIO_TEXT_RATIO + MAX_AUDIO_TEXT_SLACK,
    )


class ResetRequest(Protocol):
    def __call__(self, request_id: str) -> None: ...


class FlushAudioQueue(Protocol):
    def __call__(self) -> None: ...


class RequestBuilder(Protocol):
    def __call__(self, payload: StagePayload) -> VoxCPMSGLangRequestData: ...


class ResultAdapter(Protocol):
    def __call__(self, data: VoxCPMSGLangRequestData) -> StagePayload: ...


def make_voxcpm_scheduler_adapters(
    *,
    model: VoxCPMModelBase,
    tokenizer: CJKSplitTokenizer,
    vae: AudioVAE | AudioVAEV2,
    variant: Literal["voxcpm", "voxcpm2"],
    reset_request: ResetRequest,
    reference_cache_max_bytes: int,
    max_reference_audio_seconds: float,
    decode_whole_utterance: bool = False,
    flush_audio: FlushAudioQueue | None = None,
) -> tuple[RequestBuilder, ResultAdapter]:
    reference_cache = ReferenceLatentCache(reference_cache_max_bytes)

    def request_builder(payload: StagePayload) -> VoxCPMSGLangRequestData:
        state = VoxCPMState.from_dict(payload.data)
        kwargs = state.generation_kwargs
        patch_size = int(model.model.patch_size)
        feat_dim = int(model.model.feat_dim)
        device = next(model.parameters()).device
        reference_latents = None
        isolated_latents = None
        if state.reference_audio is not None:
            if state.reference_mode == "ref_continuation":
                isolated_latents, _ = encode_reference(
                    state.reference_audio,
                    reference_cache=reference_cache,
                    vae=vae,
                    device=device,
                    patch_size=patch_size,
                    feat_dim=feat_dim,
                    max_reference_audio_seconds=max_reference_audio_seconds,
                    padding_mode="right",
                    variant=variant,
                )
            else:
                pass
            reference_latents, _ = encode_reference(
                state.reference_audio,
                reference_cache=reference_cache,
                vae=vae,
                device=device,
                patch_size=patch_size,
                feat_dim=feat_dim,
                max_reference_audio_seconds=max_reference_audio_seconds,
                padding_mode="right" if state.reference_mode == "isolated" else "left",
                variant=variant,
            )
        else:
            pass
        config = getattr(model, "config", None)
        input_ids, feat, feat_mask, decode_context = build_prompt_tensors(
            variant=variant,
            tokenizer=tokenizer,
            target_text=state.target_text,
            reference_text=state.reference_text,
            reference_mode=state.reference_mode,
            reference_latents=reference_latents,
            patch_size=patch_size,
            feat_dim=feat_dim,
            audio_start_token_id=int(config_value(config, "audio_start_token", 101)),
            ref_audio_start_token_id=int(
                config_value(config, "ref_audio_start_token", 103)
            ),
            ref_audio_end_token_id=int(
                config_value(config, "ref_audio_end_token", 104)
            ),
            streaming_prefix_len=int(kwargs["streaming_prefix_len"]),
            isolated_latents=isolated_latents,
        )
        if decode_context is not None and variant == "voxcpm":
            # Decoder history must start with the same rounded patches as LM prefill.
            decode_context = decode_context.to(
                model.get_input_embeddings().weight.dtype
            )
        else:
            pass

        stop_id = int(getattr(tokenizer, "eos_token_id", None) or 2)
        continue_id = int(config_value(config, "audio_start_token", 101))
        max_new_tokens = cap_generation_length(
            len(tokenizer.encode(state.target_text)),
            int(kwargs["max_new_tokens"]),
        )
        kwargs["max_new_tokens"] = max_new_tokens
        max_model_len = int(config_value(config, "max_position_embeddings", 32768))
        validate_prompt_length(int(input_ids.shape[0]), max_new_tokens, max_model_len)
        sampling = SamplingParams(
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            stop_token_ids=[stop_id],
        )
        sampling.normalize(None)
        vocab_size = int(
            config_value(
                config_value(config, "lm_config", None), "vocab_size", len(tokenizer)
            )
        )
        sampling.verify(vocab_size)
        req = Req(
            rid=payload.request_id,
            origin_input_text="",
            origin_input_ids=array("q", input_ids.tolist()),
            sampling_params=sampling,
            eos_token_ids={stop_id},
            vocab_size=vocab_size,
            extra_key=f"voxcpm-continuous:{payload.request_id}",
        )
        req.tokenizer = None
        data = VoxCPMSGLangRequestData(
            input_ids=input_ids,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            output_ids=req.output_ids,
            req=req,
            state=state,
            feat=feat,
            feat_mask=feat_mask,
            initial_decode_context=decode_context,
            continue_token_id=continue_id,
            stop_token_id=stop_id,
            engine_start_s=time.perf_counter(),
            input_embeds_are_projected=True,
            is_streaming=bool((payload.request.params or {}).get("stream", False)),
        )
        data.decode_whole_utterance = decode_whole_utterance and not data.is_streaming
        data.stage_payload = payload
        return data

    def result_adapter(data: VoxCPMSGLangRequestData) -> StagePayload:
        request_id = data.stage_payload.request_id
        try:
            if flush_audio is not None:
                flush_audio()
            else:
                pass
            if data.audio_error is not None:
                raise RuntimeError(data.audio_error)
            else:
                pass
            payload = data.stage_payload
            state = data.state
            assert state is not None
            if data.decode_whole_utterance and data.generated_latents:
                latents = torch.cat(data.generated_latents, dim=0)
                context = data.initial_decode_context
                if context is not None:
                    prompt_dtype = model.get_input_embeddings().weight.dtype
                    history = context.to(dtype=prompt_dtype).to(latents)
                    latents = torch.cat((history, latents), dim=0)
                    prefix_frames = history.size(0)
                    if variant == "voxcpm":
                        # V1 trims the configured window unless that would erase the entire preview.
                        history_patches = (
                            int(state.generation_kwargs["streaming_prefix_len"]) - 1
                        )
                        window_frames = history_patches * int(model.model.patch_size)
                        if window_frames < latents.size(0):
                            prefix_frames = window_frames
                        else:
                            pass
                    else:
                        pass
                    prefix_samples = prefix_frames * vae.decoder_chunk_size
                else:
                    prefix_samples = 0
                device = next(vae.parameters()).device
                # note (siju-samuel): XPU builds conv kernels per decode width; the causal decoder keeps the padding out of earlier samples.
                padding_frames = (
                    -latents.size(0) % XPU_DECODE_BUCKET_FRAMES
                    if device.type == "xpu"
                    else 0
                )
                if padding_frames > 0:
                    latents = torch.nn.functional.pad(
                        latents, (0, 0, 0, padding_frames)
                    )
                else:
                    pass
                decoded = vae.decode(latents.to(device).transpose(0, 1).unsqueeze(0))
                kept_samples = decoded.numel() - padding_frames * vae.decoder_chunk_size
                waveform = decoded.flatten()[prefix_samples:kept_samples].cpu()
            elif data.generated_pcm16:
                pcm_bytes = b"".join(data.generated_pcm16)
                sample_rate = int(vae.out_sample_rate)
                state.sample_rate = sample_rate
                state.prompt_tokens = int(data.input_ids.shape[0])
                state.completion_tokens = data.step_count_done or len(
                    data.generated_pcm16
                )
                state.engine_time_s = time.perf_counter() - data.engine_start_s
                payload.data = state.to_dict()
                payload.data.update(
                    {
                        "audio_data": pcm_bytes,
                        "sample_rate": sample_rate,
                        "modality": "audio",
                    }
                )
                usage = build_usage(state)
                if usage is not None:
                    payload.data["usage"] = usage
                else:
                    pass
                payload.data["finish_reason"] = data.finish_kind or "stop"
                return payload
            elif data.generated_audio:
                waveform = torch.cat(data.generated_audio, dim=-1)
            else:
                waveform = torch.empty(0, dtype=torch.float32)
            sample_rate = int(vae.out_sample_rate)
            state.audio_waveform = waveform
            state.sample_rate = sample_rate
            state.prompt_tokens = int(data.input_ids.shape[0])
            state.completion_tokens = len(data.generated_latents)
            state.engine_time_s = time.perf_counter() - data.engine_start_s
            payload.data = state.to_dict()
            payload.data.update(
                audio_waveform_payload(
                    waveform,
                    sample_rate=sample_rate,
                    modality="audio",
                    source_hint="VoxCPM",
                )
            )
            usage = build_usage(state)
            if usage is not None:
                payload.data["usage"] = usage
            else:
                pass
            payload.data["finish_reason"] = data.finish_kind or "stop"
            return payload
        finally:
            reset_request(request_id)

    return request_builder, result_adapter


__all__ = [
    "CJKSplitTokenizer",
    "VoxCPMSGLangRequestData",
    "build_prompt_tensors",
    "load_voxcpm_tokenizer",
    "make_voxcpm_scheduler_adapters",
    "validate_prompt_length",
]
