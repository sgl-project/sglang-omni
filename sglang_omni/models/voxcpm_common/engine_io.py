# SPDX-License-Identifier: Apache-2.0
"""Prompt construction and SGLang scheduler adapters for VoxCPM."""

from __future__ import annotations

import base64
import time
from array import array
from dataclasses import dataclass, field
from typing import Literal, Protocol

import httpx
import librosa
import torch
import torchaudio
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.sampling.sampling_params import SamplingParams
from transformers import AutoTokenizer, PretrainedConfig, PreTrainedTokenizerBase

from sglang_omni.models.voxcpm2.sglang_model import VoxCPM2SGLangModel
from sglang_omni.models.voxcpm.sglang_model import VoxCPMSGLangModel
from sglang_omni.models.voxcpm_common.audio_vae import AudioVAE, AudioVAEV2
from sglang_omni.models.voxcpm_common.payload_types import VoxCPMState
from sglang_omni.proto import StagePayload
from sglang_omni.scheduling.pipeline_state import build_usage
from sglang_omni.scheduling.sglang_backend.request_data import SGLangARRequestData
from sglang_omni.utils.audio import (
    audio_request_timeout,
    decode_audio_data_uri,
    load_with_torchaudio,
)
from sglang_omni.utils.audio_payload import audio_waveform_payload
from sglang_omni.utils.json import JsonValue

MAX_AUDIO_TEXT_RATIO = 6
MAX_AUDIO_TEXT_SLACK = 10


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
    """AutoTokenizer adapter that splits pure multi-CJK vocabulary entries."""

    def __init__(self, tokenizer: PreTrainedTokenizerBase) -> None:
        self.tokenizer = tokenizer
        vocabulary = tokenizer.get_vocab()
        self.multichar_cjk = {
            token
            for token in vocabulary
            if len(token.replace("▁", "")) >= 2
            and all(is_cjk(char) for char in token.replace("▁", ""))
        }

    def encode(self, text: str) -> list[int]:
        tokens = self.tokenizer.tokenize(text)
        split: list[str] = []
        for token in tokens:
            clean = token.replace("▁", "")
            if token in self.multichar_cjk or clean in self.multichar_cjk:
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


def is_cjk(char: str) -> bool:
    value = ord(char)
    return (
        0x3400 <= value <= 0x4DBF
        or 0x4E00 <= value <= 0x9FFF
        or 0xF900 <= value <= 0xFAFF
        or 0x3040 <= value <= 0x30FF
        or 0xAC00 <= value <= 0xD7AF
    )


def load_voxcpm_tokenizer(checkpoint_dir: str) -> CJKSplitTokenizer:
    return CJKSplitTokenizer(
        AutoTokenizer.from_pretrained(checkpoint_dir, trust_remote_code=True)
    )


class VoxCPMRequest(Req):
    """Native request with an explicit, optional KV restoration input boundary."""

    full_untruncated_fill_ids: array[int]
    replay_input_end: int | None = None
    replay_patch_cursor: int | None = None
    replay_patch_count: int = 0

    def begin_kv_replay(self, retained_patch_count: int) -> None:
        if retained_patch_count < 1 or retained_patch_count != len(self.output_ids):
            raise ValueError("KV replay requires matching committed acoustic history")
        else:
            pass
        self.replay_patch_count = retained_patch_count
        self.replay_patch_cursor = 0
        self.replay_input_end = len(self.origin_input_ids)

    def advance_kv_replay(self) -> None:
        if self.replay_patch_cursor is None:
            raise ValueError("KV replay is not active")
        elif self.replay_patch_cursor >= self.replay_patch_count - 1:
            raise ValueError("the final retained patch must resume generation")
        else:
            self.replay_patch_cursor += 1

    def finish_kv_replay(self) -> None:
        if self.replay_patch_cursor != self.replay_patch_count - 1:
            raise ValueError("KV replay has not reached the final retained patch")
        else:
            pass
        self.replay_input_end = None
        self.replay_patch_cursor = None
        self.replay_patch_count = 0

    def refresh_fill_ids(self) -> None:
        super().refresh_fill_ids()
        if self.replay_input_end is None:
            pass
        elif (
            not len(self.origin_input_ids)
            <= self.replay_input_end
            <= len(self.full_untruncated_fill_ids)
        ):
            raise ValueError(
                "replay input boundary must cover the prompt within history"
            )
        else:
            self.full_untruncated_fill_ids = self.full_untruncated_fill_ids[
                : self.replay_input_end
            ]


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
    stop_step: int | None = None
    finish_kind: str | None = None
    is_streaming: bool = False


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
    padding_mode: Literal["left", "right"] = "left",
    variant: Literal["voxcpm", "voxcpm2"] = "voxcpm2",
) -> tuple[torch.Tensor, torch.Tensor]:
    source = audio_source(reference)
    decoded = decode_audio_data_uri(source) if isinstance(source, str) else None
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
    else:
        pass
    waveform, sample_rate = load_with_torchaudio(source, source_name="VoxCPM reference")
    samples = waveform.float().mean(dim=0).numpy()
    if sample_rate != int(vae.sample_rate):
        if variant == "voxcpm":
            samples = torchaudio.functional.resample(
                torch.from_numpy(samples), sample_rate, int(vae.sample_rate)
            ).numpy()
        else:
            samples = librosa.resample(
                samples, orig_sr=sample_rate, target_sr=int(vae.sample_rate)
            )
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
        )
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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Return exact text ids, aligned feature rows, masks and decoder context."""
    continuation = reference_mode == "continuation" and reference_latents is not None
    text = (reference_text or "") + target_text if continuation else target_text
    text_ids = tokenizer.encode(text) + [int(audio_start_token_id)]
    zeros = torch.zeros(len(text_ids), patch_size, feat_dim, dtype=torch.float32)
    mask = torch.zeros(len(text_ids), dtype=torch.bool)
    decode_context = None

    if reference_latents is None:
        ids = text_ids
        feat = zeros
    elif variant == "voxcpm2" and reference_mode == "isolated":
        count = int(reference_latents.shape[0])
        ids = (
            [int(ref_audio_start_token_id)]
            + [0] * count
            + [int(ref_audio_end_token_id)]
            + text_ids
        )
        padding = torch.zeros(1, patch_size, feat_dim, dtype=torch.float32)
        feat = torch.cat((padding, reference_latents.cpu(), padding, zeros), 0)
        mask = torch.cat(
            (
                torch.zeros(1, dtype=torch.bool),
                torch.ones(count, dtype=torch.bool),
                torch.zeros(1 + len(text_ids), dtype=torch.bool),
            )
        )
    else:
        count = int(reference_latents.shape[0])
        ids = text_ids + [0] * count
        feat = torch.cat((zeros, reference_latents.cpu()), 0)
        mask = torch.cat(
            (
                torch.zeros(len(text_ids), dtype=torch.bool),
                torch.ones(count, dtype=torch.bool),
            )
        )
        prefix_patches = (
            streaming_prefix_len
            if streaming_prefix_len is not None
            else (3 if variant == "voxcpm" else 4)
        )
        context_patches = min(max(prefix_patches - 1, 0), count)
        if context_patches > 0:
            decode_context = (
                reference_latents[-context_patches:].reshape(-1, feat_dim).contiguous()
            )
        else:
            decode_context = None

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


class RequestBuilder(Protocol):
    def __call__(self, payload: StagePayload) -> VoxCPMSGLangRequestData: ...


class ResultAdapter(Protocol):
    def __call__(self, data: VoxCPMSGLangRequestData) -> StagePayload: ...


def make_voxcpm_scheduler_adapters(
    *,
    model: VoxCPMSGLangModel | VoxCPM2SGLangModel,
    tokenizer: CJKSplitTokenizer,
    vae: AudioVAE | AudioVAEV2,
    variant: Literal["voxcpm", "voxcpm2"],
    reset_request: ResetRequest,
    context_capacity: int | None = None,
) -> tuple[RequestBuilder, ResultAdapter]:
    def request_builder(payload: StagePayload) -> VoxCPMSGLangRequestData:
        state = VoxCPMState.from_dict(payload.data)
        kwargs = state.generation_kwargs
        patch_size = int(model.model.patch_size)
        feat_dim = int(model.model.feat_dim)
        device = next(model.parameters()).device
        reference_latents = None
        flat_reference = None
        if state.reference_audio is not None:
            reference_latents, flat_reference = encode_reference(
                state.reference_audio,
                vae=vae,
                device=device,
                patch_size=patch_size,
                feat_dim=feat_dim,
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
        )
        del flat_reference

        stop_id = int(getattr(tokenizer, "eos_token_id", None) or 2)
        continue_id = int(config_value(config, "audio_start_token", 101))
        max_new_tokens = cap_generation_length(
            len(tokenizer.encode(state.target_text)),
            int(kwargs["max_new_tokens"]),
        )
        kwargs["max_new_tokens"] = max_new_tokens
        max_model_len = (
            int(config_value(config, "max_position_embeddings", 32768))
            if context_capacity is None
            else context_capacity
        )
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
        req = VoxCPMRequest(
            rid=payload.request_id,
            origin_input_text="",
            origin_input_ids=input_ids.tolist(),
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
        data.stage_payload = payload
        return data

    def result_adapter(data: VoxCPMSGLangRequestData) -> StagePayload:
        request_id = data.stage_payload.request_id
        try:
            payload = data.stage_payload
            state = data.state
            assert state is not None
            waveform = (
                torch.cat(data.generated_audio, dim=-1)
                if data.generated_audio
                else torch.empty(0, dtype=torch.float32)
            )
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
