# SPDX-License-Identifier: Apache-2.0
"""Stage 2 streaming Talker with native batched dots TTS and pluggable Flash TTS."""

from __future__ import annotations

import logging
import re
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Protocol

import httpx
import numpy as np
import torch
from transformers import AddedToken, AutoTokenizer, PreTrainedTokenizerBase

from sglang_omni.models.amphionlive.dots_native.config import (
    DEFAULT_EOS_THRESHOLD,
    DEFAULT_GUIDANCE_SCALE,
    DEFAULT_INITIAL_SILENCE_PATCHES,
    DEFAULT_ODE_STEPS,
    DEFAULT_SPEECH_DELAY_FRAMES,
    DOTS_SAMPLE_RATE_HZ,
    FRAMES_PER_PATCH,
    TEXT_COND_END_TOKEN,
    TTS_INTERLEAVE_PREFIX,
    load_dots_model_config,
    load_latent_stats,
    load_talker_manifest_flags,
    resolve_dots_bundle_paths,
)
from sglang_omni.models.amphionlive.dots_native.dit import (
    BatchedDiT,
    BatchedPatchEncoder,
    DiTDecodeRequest,
    DiTModel,
    PatchEncodeRequest,
    PatchEncoderModel,
    load_dots_core_weights,
)
from sglang_omni.models.amphionlive.dots_native.llm import (
    BatchedDotsLlm,
    DotsCoreProjections,
    DotsQwen2Model,
)
from sglang_omni.models.amphionlive.dots_native.speaker import (
    LeadSilenceTrimmer,
    VoiceConditioningCache,
    high_quality_resample,
    load_speaker_encoder,
    spoken_number_words,
    stable_text_length,
)
from sglang_omni.models.amphionlive.dots_native.vocoder import (
    BatchVocoder,
    StreamingVocoder,
    compute_initial_silence_patches,
    load_audio_vae,
)
from sglang_omni.models.amphionlive.spec import (
    AMPHIONLIVE_OUTPUT_FORMAT,
    FRAME_DURATION_MS,
)
from sglang_omni.models.weight_loader import resolve_dtype
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import ResourceUsage, SessionIdentity, TimedChunk
from sglang_omni.proto.streams import INTERRUPT, control_type
from sglang_omni.scheduling.session import (
    BatchedSessionHooks,
    SessionAppend,
    SessionContext,
    SessionScheduler,
)
from sglang_omni.utils.device import resolve_concrete_device

logger = logging.getLogger(__name__)

PCM16_OUTPUT_SCALE = 32767.0
PCM16_SAMPLE_BYTES = 2
PATCH_DURATION_MS = 160
DEFAULT_MAX_PATCHES = 500
DEFAULT_MAX_DIT_PATCHES = 128
DEFAULT_REPLY_GAP_MS = 200
DEFAULT_RUN_AHEAD_MS = 1000
DEFAULT_EOS_DRAIN_TIMEOUT_SECONDS = 15.0
DEFAULT_MAX_STATE_BYTES_PER_SESSION = 4 << 30
FLASH_CLAUSE_BOUNDARY = re.compile(r"[.!?,;:\u3002\uff01\uff1f\uff0c\uff1b\uff1a\n]")


def is_cjk_char(char: str) -> bool:
    return ("\u4e00" <= char <= "\u9fff") or ("\u3400" <= char <= "\u4dbf")


def is_word_boundary_after(text: str, end_offset: int) -> bool:
    """Return whether the token ending at end_offset is stable to feed into dots TTS."""
    remaining = text[end_offset:]
    if any(not char.isalnum() for char in remaining):
        return True
    else:
        pass
    if (
        end_offset > 0
        and not (text[end_offset - 1].isascii() and text[end_offset - 1].isalnum())
        and len(remaining) >= 2
        and is_cjk_char(remaining[0])
        and is_cjk_char(remaining[1])
    ):
        return True
    else:
        return False


def waveform_to_pcm16_bytes(
    waveform: torch.Tensor,
    *,
    source_sample_rate_hz: int,
    target_sample_rate_hz: int,
) -> bytes:
    mono = waveform.reshape(-1).detach().float().cpu()
    if mono.numel() == 0:
        return b""
    else:
        pass
    if source_sample_rate_hz != target_sample_rate_hz:
        mono = high_quality_resample(
            mono.unsqueeze(0), source_sample_rate_hz, target_sample_rate_hz
        )[0]
    else:
        pass
    clipped = mono.clamp(-1.0, 1.0).numpy()
    return (clipped * PCM16_OUTPUT_SCALE).astype("<i2").tobytes()


@dataclass(kw_only=True)
class TalkerFrameInput:
    """Per-frame payload arriving from Stage 1 Thinker."""

    frame_index: int
    eos: bool = False
    reply_id: int | None = None
    reply_started: bool = False
    reply_forced: bool = False
    speech_delay_frames: int = DEFAULT_SPEECH_DELAY_FRAMES
    reply_token_id: int | None = None
    reply_text_delta: str = ""
    reply_text: str = ""
    reply_finished: bool = False
    reply_done_reason: str | None = None
    previous_reply_finished: bool = False
    previous_reply_id: int | None = None
    previous_reply_text: str = ""
    previous_reply_done_reason: str | None = None
    yield_fired: bool = False
    yield_prob: float = 0.0
    tool_calls: list[dict[str, object]] = field(default_factory=list)
    upstream_micro_timings: dict[str, float] = field(default_factory=dict)


@dataclass(kw_only=True)
class TalkerStepOutput:
    """Audio patches, reply lifecycle status, and micro timings emitted by TalkerBackend."""

    pcm_patches: list[bytes] = field(default_factory=list)
    reply_done_reason: str | None = None
    reply_done_reply_id: int | None = None
    talker_speaking: bool = False
    playout_end_frame: int | None = None
    micro_timings: dict[str, float] = field(default_factory=dict)


class AsyncSteppableTalkerBackend(Protocol):
    """Inner backend contract driven by AsyncTalkerBackend on its dedicated worker thread."""

    output_sample_rate_hz: int

    def open_session(
        self,
        session_key: str,
        voice: str,
        voice_sample_pcm16: bytes | str | None,
    ) -> None: ...

    def abort_session(self, session_key: str) -> None: ...

    def close_session(self, session_key: str) -> None: ...

    def usage_bytes(self, session_key: str) -> int: ...

    def ingest_session_frame(
        self, session_key: str, frame_input: TalkerFrameInput
    ) -> str | None: ...

    def step_ready_sessions(
        self,
        session_horizons: list[tuple[str, int, int]],
        *,
        force_drain_sessions: set[str] | None = None,
    ) -> dict[str, TalkerStepOutput]: ...

    def has_active_turn(self, session_key: str) -> bool: ...

    def warmup(self) -> None: ...


class TalkerBackend(Protocol):
    """Backend contract for Stage 2 text-driven streaming TTS engines."""

    output_sample_rate_hz: int

    def open_session(
        self,
        session_key: str,
        voice: str,
        voice_sample_pcm16: bytes | str | None,
    ) -> None: ...

    def step_sessions(
        self, batch: list[tuple[str, TalkerFrameInput]]
    ) -> list[TalkerStepOutput]: ...

    def abort_session(self, session_key: str) -> None: ...

    def close_session(self, session_key: str) -> None: ...

    def usage_bytes(self, session_key: str) -> int: ...


class FlashTtsSynthesizer(Protocol):
    """Pluggable synthesizer hook for fast TTS backends such as Qwen3-TTS or CosyVoice3."""

    sample_rate_hz: int

    def synthesize(
        self,
        text: str,
        voice: str,
        voice_sample_pcm16: bytes | str | None,
    ) -> torch.Tensor: ...


class HttpFlashTtsSynthesizer:
    """OpenAI-compatible /v1/audio/speech adapter for colocated Flash TTS servers."""

    def __init__(
        self,
        base_url: str,
        *,
        model_name: str = "flash-tts",
        sample_rate_hz: int = 24000,
        timeout_seconds: float = 15.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.sample_rate_hz = int(sample_rate_hz)
        self.client = httpx.Client(timeout=timeout_seconds)

    def synthesize(
        self,
        text: str,
        voice: str,
        voice_sample_pcm16: bytes | str | None,
    ) -> torch.Tensor:
        body: dict[str, object] = {
            "model": self.model_name,
            "input": text,
            "voice": voice,
            "response_format": "pcm",
        }
        if voice_sample_pcm16 is not None and isinstance(voice_sample_pcm16, str):
            body["reference_audio_base64"] = voice_sample_pcm16
        else:
            pass
        response = self.client.post(f"{self.base_url}/v1/audio/speech", json=body)
        response.raise_for_status()
        pcm_bytes = response.content
        if len(pcm_bytes) == 0:
            return torch.zeros(0, dtype=torch.float32)
        else:
            usable_bytes = len(pcm_bytes) - (len(pcm_bytes) % PCM16_SAMPLE_BYTES)
            samples = (
                np.frombuffer(pcm_bytes[:usable_bytes], dtype="<i2").astype(np.float32)
                / 32768.0
            )
            return torch.from_numpy(samples.copy())


@dataclass(kw_only=True)
class DotsReplyTurn:
    """Per-reply state owned by NativeDotsTalkerBackend across 80 ms frames."""

    reply_id: int
    llm_row: int
    dit_row: int | None
    encoder_row: int | None
    fm_sequence: torch.Tensor
    fm_cfg_sequence: torch.Tensor
    speaker_conditioning: torch.Tensor
    vocoder_stream: StreamingVocoder
    lead_trimmer: LeadSilenceTrimmer
    next_patch_frame: int
    max_patches: int
    fm_sequence_length: int = 0
    llm_hidden: torch.Tensor | None = None
    is_started: bool = False
    tce_pushed: bool = False
    is_done: bool = False
    patch_count: int = 0
    text: str = ""
    text_finished: bool = False
    pushed_tokens: int = 0
    cached_token_ids: list[int] = field(default_factory=list)
    cached_token_ends: list[int] = field(default_factory=list)
    cached_spoken_text: str = ""
    cached_is_whole: bool = True
    is_token_cache_dirty: bool = True
    needs_reply_gap: bool = False
    used_eager_dit: bool = False


@dataclass(kw_only=True)
class QueuedReplyText:
    reply_id: int
    next_patch_frame: int
    text: str = ""
    text_finished: bool = False


@dataclass(kw_only=True)
class DotsSessionState:
    session_key: str
    speaker_conditioning: torch.Tensor
    active_turn: DotsReplyTurn | None = None
    waiting_replies: list[QueuedReplyText] = field(default_factory=list)


@dataclass(kw_only=True)
class PlannedDotsStep:
    session_index: int
    session_state: DotsSessionState
    turn: DotsReplyTurn
    frame_index: int
    action: Literal["push", "repeat"]
    token_id: int | None
    is_final_token: bool
    is_preroll: bool


class NativeDotsTalkerBackend:
    """Self-contained batched native dots TTS talker backend with zero external repo dependency."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        device: str | torch.device,
        dtype: torch.dtype = torch.bfloat16,
        max_open_sessions: int = 8,
        ode_steps: int = DEFAULT_ODE_STEPS,
        output_sample_rate_hz: int = DOTS_SAMPLE_RATE_HZ,
        default_voice: str = "serena",
        enable_cuda_graph: bool = True,
        lead_trim_ms: int = PATCH_DURATION_MS,
        eos_threshold: float = DEFAULT_EOS_THRESHOLD,
        guidance_scale: float = DEFAULT_GUIDANCE_SCALE,
        initial_silence_patches: int = DEFAULT_INITIAL_SILENCE_PATCHES,
        reply_overlap: Literal["queue", "cut"] = "queue",
        reply_gap_ms: int = DEFAULT_REPLY_GAP_MS,
        max_patches: int = DEFAULT_MAX_PATCHES,
        max_dit_patches: int = DEFAULT_MAX_DIT_PATCHES,
    ) -> None:
        self.device = torch.device(device)
        self.dtype = dtype if self.device.type == "cuda" else torch.float32
        self.output_sample_rate_hz = int(output_sample_rate_hz)
        self.default_voice = default_voice
        self.ode_steps = int(ode_steps)
        self.enable_cuda_graph = bool(enable_cuda_graph)
        self.lead_trim_samples = max(
            0, int(DOTS_SAMPLE_RATE_HZ * int(lead_trim_ms) / 1000)
        )
        self.eos_threshold = float(eos_threshold)
        self.guidance_scale = float(guidance_scale)
        self.reply_overlap = reply_overlap
        self.reply_gap_samples = max(
            0, int(DOTS_SAMPLE_RATE_HZ * int(reply_gap_ms) / 1000)
        )
        self.max_patches = int(max_patches)
        self.max_dit_patches = int(max_dit_patches)

        bundle = resolve_dots_bundle_paths(model_path)
        self.bundle = bundle
        self.config = load_dots_model_config(bundle.dots_base_dir)
        (
            self.use_number_words,
            self.default_speech_delay_frames,
            self.yield_token_text,
        ) = load_talker_manifest_flags(bundle.amphionlive_manifest_path)

        self.tokenizer: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(
            str(bundle.dots_base_dir), local_files_only=True
        )
        if self.yield_token_text not in self.tokenizer.get_vocab():
            self.tokenizer.add_tokens(
                [AddedToken(self.yield_token_text, special=True, normalized=False)],
                special_tokens=True,
            )
        else:
            pass
        self.prefix_token_ids: list[int] = list(
            self.tokenizer.encode(TTS_INTERLEAVE_PREFIX, add_special_tokens=False)
        )
        text_cond_end_id = self.tokenizer.convert_tokens_to_ids(TEXT_COND_END_TOKEN)
        yield_token_id = self.tokenizer.convert_tokens_to_ids(self.yield_token_text)
        if not isinstance(text_cond_end_id, int) or text_cond_end_id < 0:
            raise ValueError(f"Missing required token {TEXT_COND_END_TOKEN}")
        else:
            self.text_cond_end_id = text_cond_end_id
        if not isinstance(yield_token_id, int) or yield_token_id < 0:
            raise ValueError(f"Missing required token {self.yield_token_text}")
        else:
            self.yield_token_id = yield_token_id

        vocab_size = max(len(self.tokenizer), self.config.llm.vocab_size)
        with torch.device("meta"):
            self.llm_model = DotsQwen2Model(self.config.llm, vocab_size=vocab_size)
            self.projections = DotsCoreProjections(self.config)
            self.patch_encoder_model = PatchEncoderModel(self.config)
            self.dit_model = DiTModel(self.config)
        load_dots_core_weights(
            bundle.core_weights_path,
            llm_model=self.llm_model,
            projections=self.projections,
            patch_encoder=self.patch_encoder_model,
            dit_model=self.dit_model,
            device=self.device,
            dtype=self.dtype,
        )

        self.global_mean, self.global_std = load_latent_stats(
            bundle.latent_stats_path, device=self.device
        )
        self.vocoder_model = load_audio_vae(
            self.config.vocoder, bundle.vocoder_weights_path, device=self.device
        )
        self.speaker_encoder = load_speaker_encoder(
            bundle.speaker_weights_path,
            sample_rate=self.config.vocoder.sample_rate,
            embedding_size=self.config.campplus_embedding_size,
            max_audio_seconds=self.config.xvec_max_audio_seconds,
            device=self.device,
        )

        max_rows = max(1, int(max_open_sessions))
        self.batched_llm = BatchedDotsLlm(
            self.llm_model,
            max_rows=max_rows,
            enable_cuda_graph=enable_cuda_graph,
        )
        self.batched_dit = BatchedDiT(
            self.dit_model,
            self.projections.coordinate_proj,
            latent_patch_size=self.config.patch_size,
            max_rows=max_rows,
            max_patches=self.max_dit_patches,
            ode_steps=self.ode_steps,
            guidance_scale=self.guidance_scale,
            enable_cuda_graph=enable_cuda_graph,
        )
        self.batched_patch_encoder = BatchedPatchEncoder(
            self.patch_encoder_model,
            max_rows=max_rows,
            max_patches=self.max_patches,
            enable_cuda_graph=enable_cuda_graph,
        )
        self.batch_vocoder = BatchVocoder(
            self.vocoder_model, enable_cuda_graph=enable_cuda_graph
        )
        self.voice_cache = VoiceConditioningCache(
            self.speaker_encoder,
            self.projections.xvec_proj,
            voices_dir=bundle.voices_dir,
            device=self.device,
            dtype=self.dtype,
        )
        self.initial_silence_patches = compute_initial_silence_patches(
            self.vocoder_model,
            self.global_mean,
            self.global_std,
            self.config.patch_size,
            initial_silence_patches,
        )
        self.sessions: dict[str, DotsSessionState] = {}
        self.noise_generator: torch.Generator | None = None
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        else:
            pass
        logger.info(
            f"Loaded NativeDotsTalkerBackend weights={bundle.core_weights_path.name} "
            f"ode_steps={self.ode_steps} max_rows={max_rows} device={self.device}"
        )

    def normalize_latents(self, latents: torch.Tensor) -> torch.Tensor:
        return (
            latents.float() - self.global_mean.to(latents.device)
        ) / self.global_std.to(latents.device)

    def denormalize_latents(self, latents: torch.Tensor) -> torch.Tensor:
        return latents.float() * self.global_std.to(
            latents.device
        ) + self.global_mean.to(latents.device)

    def open_session(
        self,
        session_key: str,
        voice: str,
        voice_sample_pcm16: bytes | str | None,
    ) -> None:
        resolved_voice = voice if voice else self.default_voice
        speaker_conditioning = self.voice_cache.get_voice_conditioning(
            resolved_voice, voice_sample_pcm16=voice_sample_pcm16
        )
        self.sessions[session_key] = DotsSessionState(
            session_key=session_key,
            speaker_conditioning=speaker_conditioning,
        )

    def allocate_turn(
        self,
        reply_id: int,
        next_patch_frame: int,
        speaker_conditioning: torch.Tensor,
        *,
        needs_reply_gap: bool = False,
    ) -> DotsReplyTurn:
        llm_row = self.batched_llm.alloc_row()
        unit_length = 1 + self.config.patch_size
        fm_capacity = (self.max_patches + 4) * unit_length
        fm_sequence = torch.zeros(
            1,
            fm_capacity,
            self.config.dit.hidden_size,
            dtype=self.dtype,
            device=self.device,
        )
        fm_cfg_sequence = torch.zeros_like(fm_sequence)
        return DotsReplyTurn(
            reply_id=reply_id,
            llm_row=llm_row,
            dit_row=None,
            encoder_row=None,
            fm_sequence=fm_sequence,
            fm_cfg_sequence=fm_cfg_sequence,
            speaker_conditioning=speaker_conditioning,
            vocoder_stream=self.batch_vocoder.create_stream(),
            lead_trimmer=LeadSilenceTrimmer(
                budget_samples=self.lead_trim_samples,
                sample_rate_hz=DOTS_SAMPLE_RATE_HZ,
            ),
            next_patch_frame=next_patch_frame,
            max_patches=self.max_patches,
            needs_reply_gap=needs_reply_gap,
        )

    def release_turn(self, turn: DotsReplyTurn | None) -> None:
        if turn is None:
            return
        else:
            pass
        turn.is_done = True
        self.batched_llm.release_row(turn.llm_row)
        turn.llm_row = -1
        if turn.dit_row is not None:
            self.batched_dit.release_row(turn.dit_row)
            turn.dit_row = None
        else:
            pass
        if turn.encoder_row is not None:
            self.batched_patch_encoder.release_row(turn.encoder_row)
            turn.encoder_row = None
        else:
            pass

    def abort_session(self, session_key: str) -> None:
        session = self.sessions.get(session_key)
        if session is None:
            return
        else:
            pass
        session.waiting_replies.clear()
        if session.active_turn is not None:
            self.release_turn(session.active_turn)
            session.active_turn = None
        else:
            pass

    def close_session(self, session_key: str) -> None:
        self.abort_session(session_key)
        self.sessions.pop(session_key, None)

    def usage_bytes(self, session_key: str) -> int:
        session = self.sessions.get(session_key)
        if session is None or session.active_turn is None:
            return 0
        else:
            turn = session.active_turn
            fm_bytes = (
                turn.fm_sequence.numel() * turn.fm_sequence.element_size()
                + turn.fm_cfg_sequence.numel() * turn.fm_cfg_sequence.element_size()
            )
            return (
                fm_bytes
                + self.batched_llm.row_cache_bytes()
                + self.batched_dit.row_cache_bytes()
                + self.batched_patch_encoder.row_cache_bytes()
                + turn.vocoder_stream.state_bytes()
            )

    def refresh_turn_tokens(self, turn: DotsReplyTurn) -> None:
        if not turn.is_token_cache_dirty:
            return
        else:
            pass
        raw_text = turn.text
        if self.use_number_words:
            stable_len = stable_text_length(raw_text, finished=turn.text_finished)
            spoken_text, _ = spoken_number_words(raw_text[:stable_len])
            is_whole = stable_len == len(raw_text)
        else:
            spoken_text = raw_text
            is_whole = True
        encoded = self.tokenizer(
            spoken_text, add_special_tokens=False, return_offsets_mapping=True
        )
        turn.cached_token_ids = [int(token_id) for token_id in encoded["input_ids"]]
        turn.cached_token_ends = [int(end) for _, end in encoded["offset_mapping"]]
        turn.cached_spoken_text = spoken_text
        turn.cached_is_whole = is_whole
        turn.is_token_cache_dirty = False

    def build_token_embedding(self, turn: DotsReplyTurn, token_id: int) -> torch.Tensor:
        if not turn.is_started:
            token_ids = self.prefix_token_ids + [token_id]
            turn.is_started = True
        else:
            token_ids = [token_id]
        id_tensor = torch.tensor([token_ids], dtype=torch.long, device=self.device)
        return self.batched_llm.embed_tokens(id_tensor)

    @torch.inference_mode()
    def append_hidden_to_fm(
        self, turn: DotsReplyTurn, hidden_states: torch.Tensor
    ) -> None:
        last_hidden = hidden_states[:, -1:, :].to(self.dtype)
        projected = self.projections.hidden_proj(last_hidden)
        null_projected = self.projections.hidden_proj(torch.zeros_like(last_hidden))
        start = turn.fm_sequence_length
        end = start + 1
        turn.fm_sequence[:, start:end].copy_(projected)
        turn.fm_cfg_sequence[:, start:end].copy_(null_projected)
        turn.fm_sequence_length = end

    @torch.inference_mode()
    def append_latent_to_fm(
        self, turn: DotsReplyTurn, normalized_patch: torch.Tensor
    ) -> None:
        projected = self.projections.latent_proj(normalized_patch.to(self.dtype))
        start = turn.fm_sequence_length
        end = start + int(projected.shape[1])
        turn.fm_sequence[:, start:end].copy_(projected)
        turn.fm_cfg_sequence[:, start:end].copy_(projected)
        turn.fm_sequence_length = end

    def promote_waiting_reply(
        self, session: DotsSessionState, frame_index: int
    ) -> None:
        if session.active_turn is not None or not session.waiting_replies:
            return
        else:
            pass
        queued = session.waiting_replies.pop(0)
        next_frame = min(queued.next_patch_frame, frame_index + 1)
        turn = self.allocate_turn(
            reply_id=queued.reply_id,
            next_patch_frame=next_frame,
            speaker_conditioning=session.speaker_conditioning,
            needs_reply_gap=self.reply_gap_samples > 0,
        )
        turn.text = queued.text
        turn.text_finished = queued.text_finished
        turn.is_token_cache_dirty = True
        session.active_turn = turn

    def ingest_frame_event(
        self, session: DotsSessionState, frame_input: TalkerFrameInput
    ) -> str | None:
        """Apply stage-1 frame events to session state and return immediate reply_done_reason if aborted."""
        if frame_input.yield_fired:
            session.waiting_replies.clear()
            if session.active_turn is not None:
                self.release_turn(session.active_turn)
                session.active_turn = None
            else:
                pass
            return "yield"
        else:
            pass

        if frame_input.previous_reply_finished and session.active_turn is not None:
            if (
                frame_input.previous_reply_id is None
                or session.active_turn.reply_id == frame_input.previous_reply_id
            ):
                if frame_input.previous_reply_text:
                    session.active_turn.text = frame_input.previous_reply_text
                else:
                    pass
                session.active_turn.text_finished = True
                session.active_turn.is_token_cache_dirty = True
            else:
                pass
        else:
            pass

        if frame_input.reply_started and frame_input.reply_id is not None:
            delay_frames = max(0, int(frame_input.speech_delay_frames))
            first_patch_frame = frame_input.frame_index + delay_frames
            is_active_speaking = (
                session.active_turn is not None
                and not session.active_turn.is_done
                and bool(
                    session.active_turn.text or session.active_turn.patch_count > 0
                )
            )
            if self.reply_overlap == "queue" and (
                is_active_speaking or bool(session.waiting_replies)
            ):
                session.waiting_replies.append(
                    QueuedReplyText(
                        reply_id=frame_input.reply_id,
                        next_patch_frame=first_patch_frame,
                    )
                )
            else:
                if session.active_turn is not None:
                    self.release_turn(session.active_turn)
                    session.active_turn = None
                else:
                    pass
                session.active_turn = self.allocate_turn(
                    reply_id=frame_input.reply_id,
                    next_patch_frame=first_patch_frame,
                    speaker_conditioning=session.speaker_conditioning,
                )
        else:
            pass

        if frame_input.reply_id is not None:
            target_turn = (
                session.active_turn
                if session.active_turn is not None
                and session.active_turn.reply_id == frame_input.reply_id
                else None
            )
            if target_turn is not None:
                if frame_input.reply_text:
                    if frame_input.reply_text != target_turn.text:
                        target_turn.text = frame_input.reply_text
                        target_turn.is_token_cache_dirty = True
                    else:
                        pass
                elif frame_input.reply_text_delta:
                    target_turn.text += frame_input.reply_text_delta
                    target_turn.is_token_cache_dirty = True
                else:
                    pass
                if frame_input.reply_finished:
                    target_turn.text_finished = True
                    target_turn.is_token_cache_dirty = True
                    if target_turn.pushed_tokens == 0 and not target_turn.text.strip():
                        self.release_turn(target_turn)
                        session.active_turn = None
                        if session.waiting_replies:
                            self.promote_waiting_reply(session, frame_input.frame_index)
                        else:
                            pass
                    else:
                        pass
                else:
                    pass
            else:
                for queued in session.waiting_replies:
                    if queued.reply_id == frame_input.reply_id:
                        if frame_input.reply_text:
                            queued.text = frame_input.reply_text
                        elif frame_input.reply_text_delta:
                            queued.text += frame_input.reply_text_delta
                        else:
                            pass
                        if frame_input.reply_finished:
                            queued.text_finished = True
                        else:
                            pass
                        break
                    else:
                        pass
        else:
            pass

        if frame_input.eos:
            session.waiting_replies.clear()
            if session.active_turn is not None:
                self.release_turn(session.active_turn)
                session.active_turn = None
            else:
                pass
            return "session_end"
        else:
            return None

    def plan_due_step(
        self,
        session_index: int,
        session: DotsSessionState,
        frame_index: int,
        *,
        frame_horizon: int | None = None,
    ) -> PlannedDotsStep | None:
        effective_horizon = (
            frame_index if frame_horizon is None else max(frame_index, frame_horizon)
        )
        if session.active_turn is None and session.waiting_replies:
            self.promote_waiting_reply(session, frame_index)
        else:
            pass
        turn = session.active_turn
        if turn is None or turn.is_done or effective_horizon < turn.next_patch_frame:
            return None
        else:
            pass
        is_run_ahead = turn.next_patch_frame > frame_index
        step_frame = turn.next_patch_frame if is_run_ahead else frame_index
        self.refresh_turn_tokens(turn)
        token_index = turn.pushed_tokens
        has_final_token = token_index < len(turn.cached_token_ends) and (
            (turn.text_finished and turn.cached_is_whole)
            or is_word_boundary_after(
                turn.cached_spoken_text, turn.cached_token_ends[token_index]
            )
        )
        if has_final_token:
            token_id: int | None = turn.cached_token_ids[token_index]
            is_preroll = not turn.tce_pushed and turn.patch_count < len(
                self.initial_silence_patches
            )
            return PlannedDotsStep(
                session_index=session_index,
                session_state=session,
                turn=turn,
                frame_index=step_frame,
                action="push",
                token_id=token_id,
                is_final_token=True,
                is_preroll=is_preroll,
            )
        elif turn.text_finished and token_index >= len(turn.cached_token_ends):
            if not turn.tce_pushed:
                turn.tce_pushed = True
                return PlannedDotsStep(
                    session_index=session_index,
                    session_state=session,
                    turn=turn,
                    frame_index=step_frame,
                    action="push",
                    token_id=self.text_cond_end_id,
                    is_final_token=False,
                    is_preroll=False,
                )
            else:
                return PlannedDotsStep(
                    session_index=session_index,
                    session_state=session,
                    turn=turn,
                    frame_index=step_frame,
                    action="repeat",
                    token_id=None,
                    is_final_token=False,
                    is_preroll=False,
                )
        else:
            if not is_run_ahead:
                turn.next_patch_frame = frame_index + 1
            else:
                pass
            return None

    def run_llm_batch(
        self, turns: list[DotsReplyTurn], embeddings: list[torch.Tensor]
    ) -> list[torch.Tensor]:
        outputs: list[torch.Tensor | None] = [None] * len(turns)
        single_token_indices: list[int] = []
        for index, (turn, embedding) in enumerate(zip(turns, embeddings, strict=True)):
            if embedding.shape[1] > 1:
                outputs[index] = self.batched_llm.prefill(turn.llm_row, embedding)
            else:
                single_token_indices.append(index)
        if single_token_indices:
            rows = [turns[index].llm_row for index in single_token_indices]
            stacked = torch.cat(
                [embeddings[index] for index in single_token_indices], dim=0
            )
            batched_hidden = self.batched_llm.step(rows, stacked)
            for position, index in enumerate(single_token_indices):
                outputs[index] = batched_hidden[position : position + 1]
        else:
            pass
        resolved: list[torch.Tensor] = []
        for hidden in outputs:
            assert hidden is not None
            resolved.append(hidden)
        return resolved

    def sample_noise_patch(self) -> torch.Tensor:
        return torch.randn(
            (1, self.config.patch_size, self.config.latent_dim),
            generator=self.noise_generator,
            dtype=self.dtype,
            device=self.device,
        )

    def execute_planned_batch(
        self,
        plans: list[PlannedDotsStep],
        outputs: list[TalkerStepOutput],
    ) -> list[PlannedDotsStep]:
        """Execute one batched Talker cycle across all due sessions and return any preroll follow-ups."""
        if not plans:
            return []
        else:
            pass

        llm_start = time.perf_counter()
        push_plans = [plan for plan in plans if plan.action == "push"]
        if push_plans:
            push_turns = [plan.turn for plan in push_plans]
            push_embeddings: list[torch.Tensor] = []
            for plan in push_plans:
                assert plan.token_id is not None
                push_embeddings.append(
                    self.build_token_embedding(plan.turn, plan.token_id)
                )
            push_hiddens = self.run_llm_batch(push_turns, push_embeddings)
            for plan, hidden in zip(push_plans, push_hiddens, strict=True):
                plan.turn.llm_hidden = hidden
        else:
            pass
        stop_flags: list[bool] = []
        for plan in plans:
            assert plan.turn.llm_hidden is not None
            self.append_hidden_to_fm(plan.turn, plan.turn.llm_hidden)
            if plan.turn.tce_pushed:
                eos_prob = float(
                    self.projections.eos_probability(plan.turn.llm_hidden)[0].item()
                )
                stop_flags.append(eos_prob > self.eos_threshold)
            else:
                stop_flags.append(False)
        dots_llm_ms = (time.perf_counter() - llm_start) * 1000.0

        dit_start = time.perf_counter()
        patches: list[torch.Tensor | None] = [None] * len(plans)
        batched_dit_requests: list[DiTDecodeRequest] = []
        batched_dit_positions: list[int] = []
        for position, plan in enumerate(plans):
            turn = plan.turn
            noise_patch = self.sample_noise_patch()
            if (
                not turn.used_eager_dit
                and turn.dit_row is None
                and turn.patch_count == 0
            ):
                turn.dit_row = self.batched_dit.alloc_row(turn.speaker_conditioning)
            else:
                pass
            if (
                turn.dit_row is not None
                and not turn.used_eager_dit
                and turn.patch_count <= self.batched_dit.max_patches
            ):
                batched_dit_requests.append(
                    DiTDecodeRequest(
                        row_index=turn.dit_row,
                        fm_sequence=turn.fm_sequence,
                        fm_cfg_sequence=turn.fm_cfg_sequence,
                        fm_sequence_length=turn.fm_sequence_length,
                        noise_patch=noise_patch,
                    )
                )
                batched_dit_positions.append(position)
            else:
                if turn.dit_row is not None:
                    self.batched_dit.release_row(turn.dit_row)
                    turn.dit_row = None
                else:
                    pass
                turn.used_eager_dit = True
                patches[position] = self.batched_dit.decode_eager_single(
                    turn.fm_sequence,
                    turn.fm_cfg_sequence,
                    turn.fm_sequence_length,
                    noise_patch,
                    turn.speaker_conditioning,
                )
        if batched_dit_requests:
            batched_patches = self.batched_dit.decode(batched_dit_requests)
            for idx, position in enumerate(batched_dit_positions):
                patches[position] = batched_patches[idx : idx + 1]
        else:
            pass
        dit_ode_ms = (time.perf_counter() - dit_start) * 1000.0

        enc_start = time.perf_counter()
        encoder_requests: list[PatchEncodeRequest] = []
        vocoder_items: list[tuple[StreamingVocoder, torch.Tensor]] = []
        for position, plan in enumerate(plans):
            turn = plan.turn
            patch = patches[position]
            assert patch is not None
            if (
                turn.patch_count < len(self.initial_silence_patches)
                and not turn.tce_pushed
            ):
                patch = self.initial_silence_patches[turn.patch_count].to(patch)
            else:
                pass
            self.append_latent_to_fm(turn, patch)
            denormalized = self.denormalize_latents(patch)
            decoder_frames = turn.vocoder_stream.front(denormalized)
            vocoder_items.append((turn.vocoder_stream, decoder_frames))
            if turn.encoder_row is None:
                turn.encoder_row = self.batched_patch_encoder.alloc_row()
                if turn.encoder_row is None:
                    raise RuntimeError("BatchedPatchEncoder rows exhausted")
                else:
                    pass
            else:
                pass
            encoder_requests.append(
                PatchEncodeRequest(
                    row_index=turn.encoder_row, latent_patch=denormalized
                )
            )
        patch_embeddings = self.batched_patch_encoder.decode(encoder_requests)
        patch_encoder_ms = (time.perf_counter() - enc_start) * 1000.0

        llm_consume_start = time.perf_counter()
        consume_hiddens = self.run_llm_batch(
            [plan.turn for plan in plans],
            [patch_embeddings[index : index + 1] for index in range(len(plans))],
        )
        for plan, hidden in zip(plans, consume_hiddens, strict=True):
            plan.turn.llm_hidden = hidden
            plan.turn.patch_count += 1
        dots_llm_ms += (time.perf_counter() - llm_consume_start) * 1000.0

        voc_start = time.perf_counter()
        waveforms = self.batch_vocoder.run(vocoder_items)
        vocoder_ms = (time.perf_counter() - voc_start) * 1000.0

        preroll_followups: list[PlannedDotsStep] = []
        for position, (plan, waveform, should_stop) in enumerate(
            zip(plans, waveforms, stop_flags, strict=True)
        ):
            turn = plan.turn
            step_output = outputs[plan.session_index]
            step_output.micro_timings["dots_llm_ms"] = (
                step_output.micro_timings.get("dots_llm_ms", 0.0) + dots_llm_ms
            )
            step_output.micro_timings["dit_ode_ms"] = (
                step_output.micro_timings.get("dit_ode_ms", 0.0) + dit_ode_ms
            )
            step_output.micro_timings["patch_encoder_ms"] = (
                step_output.micro_timings.get("patch_encoder_ms", 0.0)
                + patch_encoder_ms
            )
            step_output.micro_timings["vocoder_ms"] = (
                step_output.micro_timings.get("vocoder_ms", 0.0) + vocoder_ms
            )
            if not plan.is_preroll and waveform.numel() > 0:
                trimmed = turn.lead_trimmer.trim(waveform.reshape(-1))
                if trimmed is not None and trimmed.numel() > 0:
                    if turn.needs_reply_gap:
                        gap_wave = torch.zeros(
                            self.reply_gap_samples,
                            dtype=trimmed.dtype,
                            device=trimmed.device,
                        )
                        trimmed = torch.cat([gap_wave, trimmed], dim=0)
                        turn.needs_reply_gap = False
                    else:
                        pass
                    pcm_bytes = waveform_to_pcm16_bytes(
                        trimmed,
                        source_sample_rate_hz=DOTS_SAMPLE_RATE_HZ,
                        target_sample_rate_hz=self.output_sample_rate_hz,
                    )
                    if pcm_bytes:
                        step_output.pcm_patches.append(pcm_bytes)
                        candidate_end = plan.frame_index + FRAMES_PER_PATCH
                        if (
                            step_output.playout_end_frame is None
                            or candidate_end > step_output.playout_end_frame
                        ):
                            step_output.playout_end_frame = candidate_end
                        else:
                            pass
                    else:
                        pass
                else:
                    pass
            else:
                pass

            if plan.is_final_token:
                turn.pushed_tokens += 1
            else:
                pass
            if should_stop or turn.patch_count >= turn.max_patches:
                # Matches the AmphionLive reference StreamingDecoder (stream_vocoder.py)
                # and original windowed dots stream_step: intentionally release without
                # flushing the trailing 2 * num_decoder_lookahead (~80 ms) frames so
                # emitted audio stays frame-aligned with the reference implementation.
                self.release_turn(turn)
                if plan.session_state.active_turn is turn:
                    plan.session_state.active_turn = None
                    if plan.session_state.waiting_replies:
                        self.promote_waiting_reply(plan.session_state, plan.frame_index)
                    else:
                        pass
                else:
                    pass
                step_output.reply_done_reason = "eos"
                step_output.reply_done_reply_id = turn.reply_id
                if step_output.playout_end_frame is None:
                    step_output.playout_end_frame = plan.frame_index
                else:
                    pass
            elif plan.is_preroll:
                turn.next_patch_frame = plan.frame_index
                followup = self.plan_due_step(
                    plan.session_index, plan.session_state, plan.frame_index
                )
                if followup is not None:
                    preroll_followups.append(followup)
                else:
                    pass
            else:
                turn.next_patch_frame = plan.frame_index + FRAMES_PER_PATCH

        return preroll_followups

    @torch.no_grad()
    def step_sessions(
        self, batch: list[tuple[str, TalkerFrameInput]]
    ) -> list[TalkerStepOutput]:
        step_start = time.perf_counter()
        outputs = [TalkerStepOutput() for _ in batch]
        planned: list[PlannedDotsStep] = []
        for session_index, (session_key, frame_input) in enumerate(batch):
            session = self.sessions[session_key]
            immediate_reason = self.ingest_frame_event(session, frame_input)
            if immediate_reason is not None:
                outputs[session_index].reply_done_reason = immediate_reason
            else:
                plan = self.plan_due_step(
                    session_index, session, frame_input.frame_index
                )
                if plan is not None:
                    planned.append(plan)
                else:
                    pass
        while planned:
            planned = self.execute_planned_batch(planned, outputs)
        total_ms = (time.perf_counter() - step_start) * 1000.0
        for (session_key, _), output in zip(batch, outputs, strict=True):
            output.talker_speaking = self.has_active_turn(session_key)
            output.micro_timings.setdefault("dots_llm_ms", 0.0)
            output.micro_timings.setdefault("dit_ode_ms", 0.0)
            output.micro_timings.setdefault("patch_encoder_ms", 0.0)
            output.micro_timings.setdefault("vocoder_ms", 0.0)
            output.micro_timings["talker_step_ms"] = total_ms
        return outputs

    def ingest_session_frame(
        self, session_key: str, frame_input: TalkerFrameInput
    ) -> str | None:
        session = self.sessions.get(session_key)
        if session is None:
            return None
        else:
            return self.ingest_frame_event(session, frame_input)

    def has_active_turn(self, session_key: str) -> bool:
        session = self.sessions.get(session_key)
        if session is None:
            return False
        else:
            return session.active_turn is not None or bool(session.waiting_replies)

    @torch.no_grad()
    def warmup(self) -> None:
        """Pre-warm default speaker conditioning and all CUDA graphs before serving."""
        warmup_start = time.perf_counter()
        warmed_voice: str = self.default_voice
        try:
            self.voice_cache.get_voice_conditioning(self.default_voice)
        except FileNotFoundError:
            warmed_voice = "none"
            logger.warning(
                f"Default voice {self.default_voice!r} not found in voices_dir; "
                "skipping default speaker warmup (supply per-session reference_audio "
                "or export with --voices-dir)"
            )
        if not self.enable_cuda_graph or self.device.type != "cuda":
            return
        else:
            pass
        llm_graphs = self.batched_llm.capture_all()
        dit_graphs = self.batched_dit.capture_all()
        enc_graphs = self.batched_patch_encoder.capture_all()
        if self.initial_silence_patches:
            sample_latent = self.denormalize_latents(self.initial_silence_patches[0])
        else:
            sample_latent = torch.zeros(
                (1, self.config.patch_size, self.config.latent_dim),
                dtype=torch.float32,
                device=self.device,
            )
        vocoder_batch_sizes = [
            size for size in (1, 2, 4, 8) if size <= self.batched_llm.max_rows
        ]
        if not vocoder_batch_sizes:
            vocoder_batch_sizes = [1]
        else:
            pass
        for batch_size in vocoder_batch_sizes:
            streams = [self.batch_vocoder.create_stream() for _ in range(batch_size)]
            for _ in range(3):
                vocoder_items = [
                    (stream, stream.front(sample_latent)) for stream in streams
                ]
                self.batch_vocoder.run(vocoder_items)
        elapsed_s = time.perf_counter() - warmup_start
        logger.info(
            f"Warmed NativeDotsTalkerBackend in {elapsed_s:.2f}s "
            f"(voice={warmed_voice}, llm_graphs={llm_graphs}, "
            f"dit_graphs={dit_graphs}, enc_graphs={enc_graphs}, "
            f"vocoder_batches={vocoder_batch_sizes})"
        )

    @torch.no_grad()
    def step_ready_sessions(
        self,
        session_horizons: list[tuple[str, int, int]],
        *,
        force_drain_sessions: set[str] | None = None,
    ) -> dict[str, TalkerStepOutput]:
        if not session_horizons:
            return {}
        else:
            pass
        step_start = time.perf_counter()
        drain_keys = force_drain_sessions if force_drain_sessions is not None else set()
        outputs = [TalkerStepOutput() for _ in session_horizons]
        planned: list[PlannedDotsStep] = []
        planned_keys: set[int] = set()
        for session_index, (session_key, frame_index, frame_horizon) in enumerate(
            session_horizons
        ):
            session = self.sessions.get(session_key)
            if session is None:
                continue
            else:
                pass
            effective_horizon = frame_horizon
            if session_key in drain_keys:
                if session.active_turn is None and session.waiting_replies:
                    self.promote_waiting_reply(session, frame_index)
                else:
                    pass
                turn = session.active_turn
                if turn is not None:
                    if not turn.text_finished:
                        turn.text_finished = True
                        turn.is_token_cache_dirty = True
                    else:
                        pass
                    if turn.pushed_tokens == 0 and not turn.text.strip():
                        self.release_turn(turn)
                        session.active_turn = None
                        continue
                    else:
                        effective_horizon = max(frame_horizon, turn.next_patch_frame)
                else:
                    pass
            else:
                pass
            plan = self.plan_due_step(
                session_index, session, frame_index, frame_horizon=effective_horizon
            )
            if plan is not None:
                planned.append(plan)
                planned_keys.add(session_index)
            else:
                pass
        if not planned:
            return {}
        else:
            pass
        while planned:
            planned = self.execute_planned_batch(planned, outputs)
        total_ms = (time.perf_counter() - step_start) * 1000.0
        results: dict[str, TalkerStepOutput] = {}
        for session_index in planned_keys:
            session_key = session_horizons[session_index][0]
            output = outputs[session_index]
            output.talker_speaking = self.has_active_turn(session_key)
            output.micro_timings.setdefault("dots_llm_ms", 0.0)
            output.micro_timings.setdefault("dit_ode_ms", 0.0)
            output.micro_timings.setdefault("patch_encoder_ms", 0.0)
            output.micro_timings.setdefault("vocoder_ms", 0.0)
            output.micro_timings["talker_step_ms"] = total_ms
            results[session_key] = output
        return results


@dataclass(kw_only=True)
class AsyncControlCommand:
    """Synchronous lifecycle command dispatched to the AsyncTalkerBackend worker thread."""

    kind: Literal["open", "close", "warmup", "shutdown"]
    session_key: str = ""
    voice: str = ""
    voice_sample_pcm16: bytes | str | None = None
    done_event: threading.Event = field(default_factory=threading.Event)
    error: BaseException | None = None


@dataclass(kw_only=True)
class AsyncSessionMailbox:
    """Thread-safe per-session event queue and synthesized audio buffer."""

    session_key: str
    latest_frame_index: int = -1
    active_reply_id: int | None = None
    playout_until_frame: int = -1
    abort_generation: int = 0
    needs_abort: bool = False
    pending_events: list[TalkerFrameInput] = field(default_factory=list)
    ready_patches: list[bytes] = field(default_factory=list)
    ready_done_reason: str | None = None
    ready_done_reply_id: int | None = None
    ready_micro_timings: dict[str, float] = field(default_factory=dict)
    eos_drain_requested: bool = False
    eos_drain_done: threading.Event = field(default_factory=threading.Event)
    cached_usage_bytes: int = 0


class AsyncTalkerBackend:
    """Decoupled background-thread TalkerBackend keeping Stage 2 append_batch non-blocking."""

    def __init__(
        self,
        inner: AsyncSteppableTalkerBackend,
        *,
        run_ahead_ms: int = DEFAULT_RUN_AHEAD_MS,
        eos_drain_timeout_seconds: float = DEFAULT_EOS_DRAIN_TIMEOUT_SECONDS,
        cuda_device: torch.device | None = None,
    ) -> None:
        self.inner = inner
        self.output_sample_rate_hz = int(inner.output_sample_rate_hz)
        self.run_ahead_ms = max(0, int(run_ahead_ms))
        self.run_ahead_frames = max(0, round(self.run_ahead_ms / FRAME_DURATION_MS))
        self.eos_drain_timeout_seconds = max(0.1, float(eos_drain_timeout_seconds))
        if cuda_device is not None and cuda_device.type == "cuda":
            device_index = (
                cuda_device.index
                if cuda_device.index is not None
                else torch.cuda.current_device()
            )
            self.cuda_device: torch.device | None = torch.device("cuda", device_index)
        else:
            self.cuda_device = cuda_device
        self.worker_stream: torch.cuda.Stream | None = None

        self.lock = threading.Lock()
        self.wakeup = threading.Condition(self.lock)
        self.mailboxes: dict[str, AsyncSessionMailbox] = {}
        self.control_commands: list[AsyncControlCommand] = []
        self.worker_error: BaseException | None = None
        self.is_stopped = False

        self.worker_thread = threading.Thread(
            target=self.worker_loop,
            name="amphionlive-talker-worker",
            daemon=True,
        )
        self.worker_thread.start()

    def raise_if_worker_failed_locked(self) -> None:
        if self.worker_error is not None:
            raise RuntimeError(
                "AsyncTalkerBackend worker thread failed"
            ) from self.worker_error
        else:
            pass

    def warmup(self) -> None:
        """Run inner backend warmup on the dedicated worker thread and CUDA stream."""
        command = AsyncControlCommand(kind="warmup")
        with self.lock:
            self.raise_if_worker_failed_locked()
            self.control_commands.append(command)
            self.wakeup.notify_all()
        command.done_event.wait()
        if command.error is not None:
            raise command.error
        else:
            pass

    def open_session(
        self,
        session_key: str,
        voice: str,
        voice_sample_pcm16: bytes | str | None,
    ) -> None:
        command = AsyncControlCommand(
            kind="open",
            session_key=session_key,
            voice=voice,
            voice_sample_pcm16=voice_sample_pcm16,
        )
        with self.lock:
            self.raise_if_worker_failed_locked()
            self.mailboxes[session_key] = AsyncSessionMailbox(session_key=session_key)
            self.control_commands.append(command)
            self.wakeup.notify_all()
        command.done_event.wait()
        if command.error is not None:
            with self.lock:
                self.mailboxes.pop(session_key, None)
            raise command.error
        else:
            pass

    def abort_session(self, session_key: str) -> None:
        with self.lock:
            mailbox = self.mailboxes.get(session_key)
            if mailbox is None:
                return
            else:
                pass
            mailbox.abort_generation += 1
            mailbox.pending_events.clear()
            mailbox.ready_patches.clear()
            mailbox.ready_done_reason = None
            mailbox.ready_done_reply_id = None
            mailbox.ready_micro_timings.clear()
            mailbox.active_reply_id = None
            mailbox.playout_until_frame = -1
            mailbox.needs_abort = True
            mailbox.eos_drain_requested = False
            mailbox.eos_drain_done.set()
            self.wakeup.notify_all()

    def close_session(self, session_key: str) -> None:
        command = AsyncControlCommand(kind="close", session_key=session_key)
        with self.lock:
            mailbox = self.mailboxes.get(session_key)
            if mailbox is not None:
                mailbox.abort_generation += 1
                mailbox.pending_events.clear()
                mailbox.ready_patches.clear()
                mailbox.ready_done_reason = None
                mailbox.ready_done_reply_id = None
                mailbox.ready_micro_timings.clear()
                mailbox.active_reply_id = None
                mailbox.playout_until_frame = -1
                mailbox.needs_abort = True
                mailbox.eos_drain_requested = False
                mailbox.eos_drain_done.set()
            else:
                pass
            if self.is_stopped or self.worker_error is not None:
                self.mailboxes.pop(session_key, None)
                return
            else:
                pass
            self.control_commands.append(command)
            self.wakeup.notify_all()
        command.done_event.wait(timeout=self.eos_drain_timeout_seconds)
        with self.lock:
            self.mailboxes.pop(session_key, None)

    def usage_bytes(self, session_key: str) -> int:
        with self.lock:
            mailbox = self.mailboxes.get(session_key)
            if mailbox is None:
                return 0
            else:
                return mailbox.cached_usage_bytes

    def shutdown(self, timeout_seconds: float = 5.0) -> None:
        command = AsyncControlCommand(kind="shutdown")
        with self.lock:
            if self.is_stopped:
                return
            else:
                pass
            self.control_commands.append(command)
            self.wakeup.notify_all()
        command.done_event.wait(timeout=max(0.1, float(timeout_seconds)))
        self.worker_thread.join(timeout=max(0.1, float(timeout_seconds)))

    def drain_mailbox_locked(
        self, mailbox: AsyncSessionMailbox, output: TalkerStepOutput
    ) -> None:
        if mailbox.ready_patches:
            output.pcm_patches.extend(mailbox.ready_patches)
            mailbox.ready_patches.clear()
        else:
            pass
        if mailbox.ready_done_reason is not None:
            output.reply_done_reason = mailbox.ready_done_reason
            output.reply_done_reply_id = mailbox.ready_done_reply_id
            if (
                mailbox.ready_done_reply_id is None
                or mailbox.active_reply_id == mailbox.ready_done_reply_id
            ):
                mailbox.active_reply_id = None
            else:
                pass
            mailbox.ready_done_reason = None
            mailbox.ready_done_reply_id = None
        else:
            pass
        if mailbox.ready_micro_timings:
            for key, value in mailbox.ready_micro_timings.items():
                output.micro_timings[key] = output.micro_timings.get(key, 0.0) + value
            mailbox.ready_micro_timings.clear()
        else:
            pass

    def step_sessions(
        self, batch: list[tuple[str, TalkerFrameInput]]
    ) -> list[TalkerStepOutput]:
        step_start = time.perf_counter()
        outputs = [TalkerStepOutput() for _ in batch]
        eos_wait_mailboxes: list[tuple[int, AsyncSessionMailbox]] = []

        with self.lock:
            self.raise_if_worker_failed_locked()
            for session_index, (session_key, frame_input) in enumerate(batch):
                mailbox = self.mailboxes[session_key]
                mailbox.latest_frame_index = max(
                    mailbox.latest_frame_index, frame_input.frame_index
                )
                if frame_input.yield_fired:
                    mailbox.abort_generation += 1
                    mailbox.pending_events.clear()
                    mailbox.ready_patches.clear()
                    mailbox.ready_done_reason = None
                    mailbox.ready_done_reply_id = None
                    mailbox.ready_micro_timings.clear()
                    mailbox.active_reply_id = None
                    mailbox.playout_until_frame = -1
                    mailbox.needs_abort = True
                    mailbox.eos_drain_requested = False
                    mailbox.eos_drain_done.set()
                    outputs[session_index].reply_done_reason = "yield"
                    outputs[session_index].talker_speaking = False
                    continue
                else:
                    pass

                if (
                    frame_input.reply_started
                    and frame_input.reply_id is not None
                    and mailbox.active_reply_id is not None
                    and mailbox.active_reply_id != frame_input.reply_id
                ):
                    mailbox.abort_generation += 1
                    mailbox.pending_events.clear()
                    mailbox.ready_patches.clear()
                    mailbox.ready_done_reason = None
                    mailbox.ready_done_reply_id = None
                    mailbox.ready_micro_timings.clear()
                    mailbox.playout_until_frame = -1
                    mailbox.needs_abort = True
                else:
                    pass

                is_immediate_empty_reply = (
                    frame_input.reply_started
                    and frame_input.reply_finished
                    and not frame_input.reply_text.strip()
                    and not frame_input.reply_text_delta.strip()
                )
                if (
                    frame_input.reply_started
                    and frame_input.reply_id is not None
                    and not is_immediate_empty_reply
                ):
                    mailbox.active_reply_id = frame_input.reply_id
                    mailbox.playout_until_frame = -1
                else:
                    pass

                if frame_input.eos:
                    drain_frame = TalkerFrameInput(
                        frame_index=frame_input.frame_index,
                        eos=False,
                        reply_id=frame_input.reply_id,
                        reply_started=frame_input.reply_started,
                        reply_forced=frame_input.reply_forced,
                        speech_delay_frames=frame_input.speech_delay_frames,
                        reply_token_id=frame_input.reply_token_id,
                        reply_text_delta=frame_input.reply_text_delta,
                        reply_text=frame_input.reply_text,
                        reply_finished=frame_input.reply_finished,
                        reply_done_reason=frame_input.reply_done_reason,
                        previous_reply_finished=frame_input.previous_reply_finished,
                        previous_reply_id=frame_input.previous_reply_id,
                        previous_reply_text=frame_input.previous_reply_text,
                        previous_reply_done_reason=frame_input.previous_reply_done_reason,
                        yield_fired=False,
                        yield_prob=frame_input.yield_prob,
                        tool_calls=frame_input.tool_calls,
                        upstream_micro_timings=frame_input.upstream_micro_timings,
                    )
                    mailbox.pending_events.append(drain_frame)
                    mailbox.eos_drain_requested = True
                    mailbox.eos_drain_done.clear()
                    eos_wait_mailboxes.append((session_index, mailbox))
                else:
                    mailbox.pending_events.append(frame_input)
                    self.drain_mailbox_locked(mailbox, outputs[session_index])
                    is_in_playout = (
                        mailbox.playout_until_frame >= 0
                        and mailbox.latest_frame_index < mailbox.playout_until_frame
                    )
                    if not is_in_playout and mailbox.active_reply_id is None:
                        mailbox.playout_until_frame = -1
                    else:
                        pass
                    outputs[session_index].talker_speaking = (
                        mailbox.active_reply_id is not None
                        or bool(mailbox.ready_patches)
                        or is_in_playout
                    )
            self.wakeup.notify_all()

        if eos_wait_mailboxes:
            deadline = time.perf_counter() + self.eos_drain_timeout_seconds
            for _, mailbox in eos_wait_mailboxes:
                remaining = max(0.0, deadline - time.perf_counter())
                mailbox.eos_drain_done.wait(timeout=remaining)
            with self.lock:
                self.raise_if_worker_failed_locked()
                for session_index, mailbox in eos_wait_mailboxes:
                    self.drain_mailbox_locked(mailbox, outputs[session_index])
                    if (
                        outputs[session_index].reply_done_reason is None
                        and mailbox.active_reply_id is not None
                    ):
                        outputs[session_index].reply_done_reason = "session_end"
                        outputs[session_index].reply_done_reply_id = (
                            mailbox.active_reply_id
                        )
                    else:
                        pass
                    mailbox.active_reply_id = None
                    mailbox.playout_until_frame = -1
                    outputs[session_index].talker_speaking = False
        else:
            pass

        enqueue_ms = (time.perf_counter() - step_start) * 1000.0
        for output in outputs:
            output.micro_timings.setdefault("dots_llm_ms", 0.0)
            output.micro_timings.setdefault("dit_ode_ms", 0.0)
            output.micro_timings.setdefault("patch_encoder_ms", 0.0)
            output.micro_timings.setdefault("vocoder_ms", 0.0)
            output.micro_timings.setdefault("talker_step_ms", enqueue_ms)
            output.micro_timings["talker_enqueue_ms"] = enqueue_ms
        return outputs

    def has_pending_work_locked(self) -> bool:
        if self.control_commands:
            return True
        else:
            pass
        for mailbox in self.mailboxes.values():
            if (
                mailbox.needs_abort
                or mailbox.pending_events
                or mailbox.eos_drain_requested
            ):
                return True
            else:
                pass
        return False

    def worker_loop(self) -> None:
        try:
            if self.cuda_device is not None and self.cuda_device.type == "cuda":
                torch.cuda.set_device(self.cuda_device)
                self.worker_stream = torch.cuda.Stream(
                    device=self.cuda_device, priority=0
                )
            else:
                self.worker_stream = None
            if self.worker_stream is not None:
                with torch.cuda.stream(self.worker_stream):
                    self.run_worker_iterations()
            else:
                self.run_worker_iterations()
        except BaseException as exc:
            logger.exception("AsyncTalkerBackend worker thread crashed")
            with self.lock:
                self.worker_error = exc
                self.is_stopped = True
                for command in self.control_commands:
                    command.error = exc
                    command.done_event.set()
                self.control_commands.clear()
                for mailbox in self.mailboxes.values():
                    mailbox.eos_drain_requested = False
                    mailbox.eos_drain_done.set()
                self.wakeup.notify_all()

    def process_control_commands(self, commands: list[AsyncControlCommand]) -> bool:
        for command in commands:
            if command.kind == "shutdown":
                with self.lock:
                    self.is_stopped = True
                command.done_event.set()
                return True
            elif command.kind == "open":
                try:
                    self.inner.open_session(
                        command.session_key,
                        command.voice,
                        command.voice_sample_pcm16,
                    )
                    usage = self.inner.usage_bytes(command.session_key)
                    with self.lock:
                        mailbox = self.mailboxes.get(command.session_key)
                        if mailbox is not None:
                            mailbox.cached_usage_bytes = usage
                        else:
                            pass
                except BaseException as exc:
                    command.error = exc
                finally:
                    command.done_event.set()
            elif command.kind == "close":
                try:
                    self.inner.close_session(command.session_key)
                except BaseException as exc:
                    command.error = exc
                finally:
                    command.done_event.set()
            elif command.kind == "warmup":
                try:
                    self.inner.warmup()
                except BaseException as exc:
                    command.error = exc
                finally:
                    command.done_event.set()
            else:
                command.done_event.set()
        return False

    def run_worker_iterations(self) -> None:
        while True:
            with self.lock:
                commands = list(self.control_commands)
                self.control_commands.clear()
                aborts: list[str] = []
                ingests: list[tuple[str, list[TalkerFrameInput]]] = []
                horizons: list[tuple[str, int, int]] = []
                generation_snapshot: dict[str, int] = {}
                force_drain_sessions: set[str] = set()

                for session_key, mailbox in self.mailboxes.items():
                    if mailbox.needs_abort:
                        aborts.append(session_key)
                        mailbox.needs_abort = False
                    else:
                        pass
                    if mailbox.pending_events:
                        ingests.append((session_key, list(mailbox.pending_events)))
                        mailbox.pending_events.clear()
                    else:
                        pass
                    if mailbox.latest_frame_index >= 0:
                        horizon = mailbox.latest_frame_index + self.run_ahead_frames
                        horizons.append(
                            (session_key, mailbox.latest_frame_index, horizon)
                        )
                        generation_snapshot[session_key] = mailbox.abort_generation
                    else:
                        pass
                    if mailbox.eos_drain_requested:
                        force_drain_sessions.add(session_key)
                        if session_key not in generation_snapshot:
                            horizons.append((session_key, 0, 0))
                            generation_snapshot[session_key] = mailbox.abort_generation
                        else:
                            pass
                    else:
                        pass

            if commands:
                should_stop = self.process_control_commands(commands)
                if should_stop:
                    return
                else:
                    pass
            else:
                pass

            for session_key in aborts:
                self.inner.abort_session(session_key)

            for session_key, events in ingests:
                for event in events:
                    self.inner.ingest_session_frame(session_key, event)

            active_horizons = [
                entry
                for entry in horizons
                if self.inner.has_active_turn(entry[0])
                or entry[0] in force_drain_sessions
            ]
            stepped_outputs = self.inner.step_ready_sessions(
                active_horizons,
                force_drain_sessions=(
                    force_drain_sessions if force_drain_sessions else None
                ),
            )

            usage_snapshot: dict[str, int] = {}
            for session_key in generation_snapshot:
                usage_snapshot[session_key] = self.inner.usage_bytes(session_key)

            completed_drains: list[str] = []
            for session_key in force_drain_sessions:
                if (
                    not self.inner.has_active_turn(session_key)
                    or session_key not in stepped_outputs
                ):
                    self.inner.abort_session(session_key)
                    usage_snapshot[session_key] = self.inner.usage_bytes(session_key)
                    completed_drains.append(session_key)
                else:
                    pass

            with self.lock:
                for session_key, step_output in stepped_outputs.items():
                    mailbox = self.mailboxes.get(session_key)
                    if mailbox is None:
                        continue
                    else:
                        pass
                    if mailbox.abort_generation != generation_snapshot.get(session_key):
                        continue
                    else:
                        pass
                    if step_output.pcm_patches:
                        mailbox.ready_patches.extend(step_output.pcm_patches)
                    else:
                        pass
                    if step_output.playout_end_frame is not None:
                        if step_output.playout_end_frame > mailbox.playout_until_frame:
                            mailbox.playout_until_frame = step_output.playout_end_frame
                        else:
                            pass
                    else:
                        pass
                    if step_output.reply_done_reason is not None:
                        mailbox.ready_done_reason = step_output.reply_done_reason
                        mailbox.ready_done_reply_id = step_output.reply_done_reply_id
                    else:
                        pass
                    for timing_key, timing_value in step_output.micro_timings.items():
                        mailbox.ready_micro_timings[timing_key] = (
                            mailbox.ready_micro_timings.get(timing_key, 0.0)
                            + timing_value
                        )

                for session_key, usage_value in usage_snapshot.items():
                    mailbox = self.mailboxes.get(session_key)
                    if mailbox is not None:
                        mailbox.cached_usage_bytes = usage_value
                    else:
                        pass

                for session_key in completed_drains:
                    mailbox = self.mailboxes.get(session_key)
                    if mailbox is not None and not mailbox.pending_events:
                        mailbox.eos_drain_requested = False
                        mailbox.eos_drain_done.set()
                    else:
                        pass

                made_progress = bool(stepped_outputs) or bool(commands) or bool(aborts)
                if not made_progress and not self.has_pending_work_locked():
                    self.wakeup.wait()
                else:
                    pass


@dataclass(kw_only=True)
class FlashSessionState:
    session_key: str
    voice: str
    voice_sample_pcm16: bytes | str | None
    active_reply_id: int | None = None
    buffered_text: str = ""
    pending_pcm_bytes: bytearray = field(default_factory=bytearray)
    text_finished: bool = False


class PluggableFlashTalkerBackend:
    """Text-driven Flash TTS adapter for plugging native Qwen3-TTS or CosyVoice3 synthesizers."""

    def __init__(
        self,
        *,
        synthesizer: FlashTtsSynthesizer | None = None,
        flash_tts_model_path: str | None = None,
        output_sample_rate_hz: int = DOTS_SAMPLE_RATE_HZ,
        default_voice: str = "serena",
        use_number_words: bool = True,
    ) -> None:
        if synthesizer is not None:
            self.synthesizer: FlashTtsSynthesizer = synthesizer
        elif flash_tts_model_path is not None and flash_tts_model_path.startswith(
            ("http://", "https://")
        ):
            self.synthesizer = HttpFlashTtsSynthesizer(flash_tts_model_path)
        else:
            raise ValueError(
                "PluggableFlashTalkerBackend requires a FlashTtsSynthesizer instance "
                "or an HTTP flash_tts_model_path endpoint"
            )
        self.output_sample_rate_hz = int(output_sample_rate_hz)
        self.default_voice = default_voice
        self.use_number_words = use_number_words
        self.patch_bytes = (
            self.output_sample_rate_hz * PATCH_DURATION_MS // 1000 * PCM16_SAMPLE_BYTES
        )
        self.sessions: dict[str, FlashSessionState] = {}

    def open_session(
        self,
        session_key: str,
        voice: str,
        voice_sample_pcm16: bytes | str | None,
    ) -> None:
        resolved_voice = voice if voice else self.default_voice
        self.sessions[session_key] = FlashSessionState(
            session_key=session_key,
            voice=resolved_voice,
            voice_sample_pcm16=voice_sample_pcm16,
        )

    def abort_session(self, session_key: str) -> None:
        session = self.sessions.get(session_key)
        if session is None:
            return
        else:
            session.active_reply_id = None
            session.buffered_text = ""
            session.pending_pcm_bytes.clear()
            session.text_finished = False

    def close_session(self, session_key: str) -> None:
        self.sessions.pop(session_key, None)

    def usage_bytes(self, session_key: str) -> int:
        session = self.sessions.get(session_key)
        if session is None:
            return 0
        else:
            return len(session.pending_pcm_bytes)

    def synthesize_segment(
        self, session: FlashSessionState, segment_text: str
    ) -> bytes:
        cleaned = segment_text.strip()
        if not cleaned:
            return b""
        else:
            pass
        if self.use_number_words:
            spoken_text, _ = spoken_number_words(cleaned)
        else:
            spoken_text = cleaned
        waveform = self.synthesizer.synthesize(
            spoken_text, session.voice, session.voice_sample_pcm16
        )
        return waveform_to_pcm16_bytes(
            waveform,
            source_sample_rate_hz=self.synthesizer.sample_rate_hz,
            target_sample_rate_hz=self.output_sample_rate_hz,
        )

    def pop_due_patches(
        self, session: FlashSessionState, *, flush_all: bool
    ) -> list[bytes]:
        patches: list[bytes] = []
        if flush_all:
            while len(session.pending_pcm_bytes) >= self.patch_bytes:
                patches.append(bytes(session.pending_pcm_bytes[: self.patch_bytes]))
                session.pending_pcm_bytes = session.pending_pcm_bytes[
                    self.patch_bytes :
                ]
            if session.pending_pcm_bytes:
                patches.append(bytes(session.pending_pcm_bytes))
                session.pending_pcm_bytes.clear()
            else:
                pass
        else:
            if len(session.pending_pcm_bytes) >= self.patch_bytes:
                patches.append(bytes(session.pending_pcm_bytes[: self.patch_bytes]))
                session.pending_pcm_bytes = session.pending_pcm_bytes[
                    self.patch_bytes :
                ]
            else:
                pass
        return patches

    def step_sessions(
        self, batch: list[tuple[str, TalkerFrameInput]]
    ) -> list[TalkerStepOutput]:
        outputs: list[TalkerStepOutput] = []
        for session_key, frame_input in batch:
            start_time = time.perf_counter()
            session = self.sessions[session_key]
            if frame_input.yield_fired:
                done_reply_id = session.active_reply_id
                self.abort_session(session_key)
                elapsed_ms = (time.perf_counter() - start_time) * 1000.0
                outputs.append(
                    TalkerStepOutput(
                        reply_done_reason="yield",
                        reply_done_reply_id=done_reply_id,
                        micro_timings={
                            "dots_llm_ms": 0.0,
                            "dit_ode_ms": 0.0,
                            "patch_encoder_ms": 0.0,
                            "vocoder_ms": 0.0,
                            "talker_step_ms": elapsed_ms,
                        },
                    )
                )
                continue
            else:
                pass

            if frame_input.reply_started and frame_input.reply_id is not None:
                session.active_reply_id = frame_input.reply_id
                session.buffered_text = ""
                session.pending_pcm_bytes.clear()
                session.text_finished = False
            else:
                pass
            if frame_input.reply_text_delta:
                session.buffered_text += frame_input.reply_text_delta
            else:
                pass
            if frame_input.reply_finished:
                session.text_finished = True
            else:
                pass

            vocoder_ms = 0.0
            synth_start = time.perf_counter()
            boundary_match = FLASH_CLAUSE_BOUNDARY.search(session.buffered_text)
            if session.text_finished and session.buffered_text:
                pcm = self.synthesize_segment(session, session.buffered_text)
                session.pending_pcm_bytes.extend(pcm)
                session.buffered_text = ""
                vocoder_ms = (time.perf_counter() - synth_start) * 1000.0
            elif boundary_match is not None:
                split_at = boundary_match.end()
                segment = session.buffered_text[:split_at]
                session.buffered_text = session.buffered_text[split_at:]
                pcm = self.synthesize_segment(session, segment)
                session.pending_pcm_bytes.extend(pcm)
                vocoder_ms = (time.perf_counter() - synth_start) * 1000.0
            else:
                pass

            done_reason: str | None = None
            done_reply_id: int | None = None
            if frame_input.eos:
                done_reply_id = session.active_reply_id
                patches = self.pop_due_patches(session, flush_all=True)
                self.abort_session(session_key)
                done_reason = "session_end"
            elif session.text_finished and not session.buffered_text:
                done_reply_id = session.active_reply_id
                patches = self.pop_due_patches(session, flush_all=True)
                session.active_reply_id = None
                session.text_finished = False
                done_reason = "eos"
            else:
                patches = self.pop_due_patches(session, flush_all=False)
            elapsed_ms = (time.perf_counter() - start_time) * 1000.0
            outputs.append(
                TalkerStepOutput(
                    pcm_patches=patches,
                    reply_done_reason=done_reason,
                    reply_done_reply_id=done_reply_id,
                    talker_speaking=(
                        session.active_reply_id is not None
                        or bool(session.pending_pcm_bytes)
                    ),
                    micro_timings={
                        "dots_llm_ms": 0.0,
                        "dit_ode_ms": 0.0,
                        "patch_encoder_ms": 0.0,
                        "vocoder_ms": vocoder_ms,
                        "talker_step_ms": elapsed_ms,
                    },
                )
            )
        return outputs


def session_key_for(session_identity: SessionIdentity) -> str:
    return f"{session_identity.id}:{session_identity.open_index}"


def parse_talker_frame_input(raw_data: object, fallback_eos: bool) -> TalkerFrameInput:
    """Narrow Stage 1 payload dictionary into a concrete TalkerFrameInput."""
    if not isinstance(raw_data, Mapping):
        return TalkerFrameInput(frame_index=0, eos=fallback_eos)
    else:
        pass
    frame_index_val = raw_data.get("frame_index", 0)
    frame_index = (
        frame_index_val
        if isinstance(frame_index_val, int) and not isinstance(frame_index_val, bool)
        else 0
    )
    eos_val = raw_data.get("eos", fallback_eos)
    eos = eos_val if isinstance(eos_val, bool) else fallback_eos
    reply_id_val = raw_data.get("reply_id")
    reply_id = (
        reply_id_val
        if isinstance(reply_id_val, int) and not isinstance(reply_id_val, bool)
        else None
    )
    reply_started_val = raw_data.get("reply_started", False)
    reply_started = reply_started_val if isinstance(reply_started_val, bool) else False
    reply_forced_val = raw_data.get("reply_forced", False)
    reply_forced = reply_forced_val if isinstance(reply_forced_val, bool) else False
    delay_val = raw_data.get("speech_delay_frames", DEFAULT_SPEECH_DELAY_FRAMES)
    speech_delay_frames = (
        delay_val
        if isinstance(delay_val, int) and not isinstance(delay_val, bool)
        else DEFAULT_SPEECH_DELAY_FRAMES
    )
    token_id_val = raw_data.get("reply_token_id")
    reply_token_id = (
        token_id_val
        if isinstance(token_id_val, int) and not isinstance(token_id_val, bool)
        else None
    )
    delta_raw = raw_data.get("reply_text_delta")
    if not isinstance(delta_raw, str):
        alt_delta = raw_data.get("text_delta", "")
        reply_text_delta = alt_delta if isinstance(alt_delta, str) else ""
    else:
        reply_text_delta = delta_raw
    reply_text_val = raw_data.get("reply_text", "")
    reply_text = reply_text_val if isinstance(reply_text_val, str) else ""
    reply_finished_val = raw_data.get("reply_finished", False)
    reply_finished = (
        reply_finished_val if isinstance(reply_finished_val, bool) else False
    )
    done_reason_val = raw_data.get("reply_done_reason")
    reply_done_reason = done_reason_val if isinstance(done_reason_val, str) else None
    prev_finished_val = raw_data.get("previous_reply_finished", False)
    previous_reply_finished = (
        prev_finished_val if isinstance(prev_finished_val, bool) else False
    )
    prev_id_val = raw_data.get("previous_reply_id")
    previous_reply_id = (
        prev_id_val
        if isinstance(prev_id_val, int) and not isinstance(prev_id_val, bool)
        else None
    )
    prev_text_val = raw_data.get("previous_reply_text", "")
    previous_reply_text = prev_text_val if isinstance(prev_text_val, str) else ""
    prev_reason_val = raw_data.get("previous_reply_done_reason")
    previous_reply_done_reason = (
        prev_reason_val if isinstance(prev_reason_val, str) else None
    )
    yield_fired_val = raw_data.get("yield_fired", False)
    yield_fired = yield_fired_val if isinstance(yield_fired_val, bool) else False
    yield_prob_val = raw_data.get("yield_prob", 0.0)
    yield_prob = (
        float(yield_prob_val)
        if isinstance(yield_prob_val, (int, float))
        and not isinstance(yield_prob_val, bool)
        else 0.0
    )

    tool_calls_raw = raw_data.get("tool_calls")
    tool_calls: list[dict[str, object]] = []
    if isinstance(tool_calls_raw, list):
        for entry in tool_calls_raw:
            if isinstance(entry, Mapping):
                tool_calls.append(dict(entry))
            else:
                pass
    else:
        single_call = raw_data.get("tool_call")
        if isinstance(single_call, Mapping):
            tool_calls.append(dict(single_call))
        else:
            pass

    timings_raw = raw_data.get("micro_timings")
    upstream_timings: dict[str, float] = {}
    if isinstance(timings_raw, Mapping):
        for key, value in timings_raw.items():
            if (
                isinstance(key, str)
                and isinstance(value, (int, float))
                and not isinstance(value, bool)
            ):
                upstream_timings[key] = float(value)
            else:
                pass
    else:
        pass

    return TalkerFrameInput(
        frame_index=frame_index,
        eos=eos,
        reply_id=reply_id,
        reply_started=reply_started,
        reply_forced=reply_forced,
        speech_delay_frames=speech_delay_frames,
        reply_token_id=reply_token_id,
        reply_text_delta=reply_text_delta,
        reply_text=reply_text,
        reply_finished=reply_finished,
        reply_done_reason=reply_done_reason,
        previous_reply_finished=previous_reply_finished,
        previous_reply_id=previous_reply_id,
        previous_reply_text=previous_reply_text,
        previous_reply_done_reason=previous_reply_done_reason,
        yield_fired=yield_fired,
        yield_prob=yield_prob,
        tool_calls=tool_calls,
        upstream_micro_timings=upstream_timings,
    )


@dataclass(kw_only=True)
class TalkerReplyLifecycle:
    """Tracks active reply text and tail drain status across 80 ms frames."""

    active_reply_id: int | None = None
    active_reply_text: str = ""
    active_reply_has_text: bool = False
    pending_finish_reason: str | None = None

    def reset(self) -> None:
        self.active_reply_id = None
        self.active_reply_text = ""
        self.active_reply_has_text = False
        self.pending_finish_reason = None


class TalkerHooks(BatchedSessionHooks):
    """Batched SGLang-Omni SessionHooks driving Stage 2 Talker across active sessions."""

    gather_window_ms: float = 0.0

    def __init__(
        self, backend: TalkerBackend, *, default_voice: str = "serena"
    ) -> None:
        self.backend = backend
        self.default_voice = default_voice
        self.lifecycles: dict[str, TalkerReplyLifecycle] = {}

    def open(self, session_identity: SessionIdentity, request: OmniRequest) -> None:
        params = request.params
        voice_param = params.get("voice")
        voice = (
            voice_param
            if isinstance(voice_param, str) and voice_param
            else self.default_voice
        )
        sample_param = params.get("voice_sample_pcm16")
        if isinstance(sample_param, (bytes, str)):
            voice_sample: bytes | str | None = sample_param
        else:
            voice_sample = None
        session_key = session_key_for(session_identity)
        self.lifecycles[session_key] = TalkerReplyLifecycle()
        self.backend.open_session(session_key, voice, voice_sample)

    def append(
        self,
        chunk: TimedChunk,
        payload: StagePayload,
        context: SessionContext,
    ) -> StagePayload:
        return self.append_batch(
            [SessionAppend(chunk=chunk, payload=payload, context=context)]
        )[0]

    def build_output_dict(
        self,
        session_key: str,
        frame_input: TalkerFrameInput,
        step_output: TalkerStepOutput,
    ) -> dict[str, object]:
        lifecycle = self.lifecycles.setdefault(session_key, TalkerReplyLifecycle())
        merged_timings = dict(frame_input.upstream_micro_timings)
        merged_timings.update(step_output.micro_timings)

        prev_finished = frame_input.previous_reply_finished
        prev_reply_id = frame_input.previous_reply_id
        prev_reply_text = frame_input.previous_reply_text
        prev_done_reason = frame_input.previous_reply_done_reason
        out_pcm_patches = step_output.pcm_patches

        if frame_input.yield_fired:
            out_reply_id = (
                frame_input.reply_id
                if frame_input.reply_id is not None
                else lifecycle.active_reply_id
            )
            out_reply_text = (
                frame_input.reply_text
                if frame_input.reply_text
                else lifecycle.active_reply_text
            )
            out_reply_finished = True
            out_done_reason: str | None = "yield"
            out_pcm_patches = []
            out_talker_speaking = False
            lifecycle.reset()
        else:
            if frame_input.reply_started and frame_input.reply_id is not None:
                if (
                    lifecycle.active_reply_id is not None
                    and lifecycle.active_reply_id != frame_input.reply_id
                ):
                    prev_finished = True
                    prev_reply_id = lifecycle.active_reply_id
                    prev_reply_text = (
                        frame_input.previous_reply_text
                        if frame_input.previous_reply_text
                        else lifecycle.active_reply_text
                    )
                    prev_done_reason = (
                        frame_input.previous_reply_done_reason
                        or lifecycle.pending_finish_reason
                        or "cut"
                    )
                else:
                    pass
                lifecycle.active_reply_id = frame_input.reply_id
                initial_text = (
                    frame_input.reply_text
                    if frame_input.reply_text
                    else frame_input.reply_text_delta
                )
                lifecycle.active_reply_text = initial_text
                lifecycle.active_reply_has_text = bool(initial_text.strip())
                lifecycle.pending_finish_reason = None
            elif frame_input.reply_id is not None:
                if lifecycle.active_reply_id is None:
                    lifecycle.active_reply_id = frame_input.reply_id
                else:
                    pass
                if lifecycle.active_reply_id == frame_input.reply_id:
                    if frame_input.reply_text:
                        lifecycle.active_reply_text = frame_input.reply_text
                    elif frame_input.reply_text_delta:
                        lifecycle.active_reply_text += frame_input.reply_text_delta
                    else:
                        pass
                    if lifecycle.active_reply_text.strip():
                        lifecycle.active_reply_has_text = True
                    else:
                        pass
                else:
                    pass
            else:
                pass

            if frame_input.reply_finished:
                lifecycle.pending_finish_reason = frame_input.reply_done_reason or "eos"
            else:
                pass

            backend_finished_active = (
                step_output.reply_done_reason is not None
                and lifecycle.active_reply_id is not None
                and (
                    step_output.reply_done_reply_id is None
                    or step_output.reply_done_reply_id == lifecycle.active_reply_id
                )
            )
            if backend_finished_active:
                out_reply_id = lifecycle.active_reply_id
                out_reply_text = (
                    lifecycle.active_reply_text
                    if lifecycle.active_reply_text
                    else frame_input.reply_text
                )
                out_reply_finished = True
                out_done_reason = step_output.reply_done_reason
                out_talker_speaking = (
                    False if frame_input.eos else bool(step_output.talker_speaking)
                )
                lifecycle.reset()
            elif frame_input.reply_finished and not lifecycle.active_reply_has_text:
                out_reply_id = (
                    lifecycle.active_reply_id
                    if lifecycle.active_reply_id is not None
                    else frame_input.reply_id
                )
                out_reply_text = (
                    lifecycle.active_reply_text
                    if lifecycle.active_reply_text
                    else frame_input.reply_text
                )
                out_reply_finished = True
                out_done_reason = frame_input.reply_done_reason or "eos"
                out_talker_speaking = False
                lifecycle.reset()
            elif frame_input.eos and lifecycle.active_reply_id is not None:
                out_reply_id = lifecycle.active_reply_id
                out_reply_text = (
                    lifecycle.active_reply_text
                    if lifecycle.active_reply_text
                    else frame_input.reply_text
                )
                out_reply_finished = True
                out_done_reason = (
                    step_output.reply_done_reason
                    or lifecycle.pending_finish_reason
                    or "session_end"
                )
                out_talker_speaking = False
                lifecycle.reset()
            else:
                out_reply_id = (
                    frame_input.reply_id
                    if frame_input.reply_id is not None
                    else lifecycle.active_reply_id
                )
                out_reply_text = (
                    frame_input.reply_text
                    if frame_input.reply_text
                    else lifecycle.active_reply_text
                )
                out_reply_finished = False
                out_done_reason = None
                out_talker_speaking = (
                    False
                    if frame_input.eos
                    else bool(
                        lifecycle.active_reply_id is not None
                        or step_output.talker_speaking
                    )
                )

        return {
            "frame_index": frame_input.frame_index,
            "reply_id": out_reply_id,
            "reply_started": frame_input.reply_started,
            "reply_forced": frame_input.reply_forced,
            "text_delta": frame_input.reply_text_delta,
            "reply_text": out_reply_text,
            "reply_finished": out_reply_finished,
            "reply_done_reason": out_done_reason,
            "previous_reply_finished": prev_finished,
            "previous_reply_id": prev_reply_id,
            "previous_reply_text": prev_reply_text,
            "previous_reply_done_reason": prev_done_reason,
            "yield_fired": frame_input.yield_fired,
            "yield_prob": frame_input.yield_prob,
            "tool_calls": frame_input.tool_calls,
            "talker_speaking": out_talker_speaking,
            "pcm_patches": out_pcm_patches,
            "output_sample_rate_hz": self.backend.output_sample_rate_hz,
            "micro_timings": merged_timings,
        }

    def append_batch(self, appends: list[SessionAppend]) -> list[StagePayload]:
        parsed_inputs: list[tuple[str, TalkerFrameInput]] = []
        for session_append in appends:
            session_key = session_key_for(session_append.context.session_identity)
            frame_input = parse_talker_frame_input(
                session_append.payload.data, session_append.chunk.eos
            )
            parsed_inputs.append((session_key, frame_input))

        step_outputs = self.backend.step_sessions(parsed_inputs)
        updated_payloads: list[StagePayload] = []
        for session_append, (session_key, frame_input), step_output in zip(
            appends, parsed_inputs, step_outputs, strict=True
        ):
            output_dict = self.build_output_dict(session_key, frame_input, step_output)
            session_append.payload.data = output_dict
            out_patches = output_dict["pcm_patches"]
            total_pcm_bytes = (
                sum(len(patch) for patch in out_patches)
                if isinstance(out_patches, list)
                else 0
            )
            if total_pcm_bytes > 0:
                duration_ms = (
                    total_pcm_bytes
                    * 1000.0
                    / (PCM16_SAMPLE_BYTES * self.backend.output_sample_rate_hz)
                )
            else:
                duration_ms = float(FRAME_DURATION_MS)
            session_append.context.emit(
                TimedChunk(
                    "audio",
                    session_append.chunk.t_start_ms,
                    duration_ms,
                    session_append.chunk.seq,
                    output_dict,
                    format=AMPHIONLIVE_OUTPUT_FORMAT,
                    eos=frame_input.eos,
                    turn=session_append.chunk.turn,
                )
            )
            updated_payloads.append(session_append.payload)
        return updated_payloads

    def control(self, session_identity: SessionIdentity, event: TimedChunk) -> None:
        if control_type(event) == INTERRUPT:
            session_key = session_key_for(session_identity)
            self.backend.abort_session(session_key)
            self.lifecycles.pop(session_key, None)
        else:
            pass

    def close(self, session_identity: SessionIdentity) -> None:
        session_key = session_key_for(session_identity)
        self.lifecycles.pop(session_key, None)
        self.backend.close_session(session_key)

    def usage(self, session_identity: SessionIdentity) -> ResourceUsage:
        return ResourceUsage(
            bytes=self.backend.usage_bytes(session_key_for(session_identity))
        )


def create_talker_scheduler(
    model_path: str,
    *,
    dtype: str = "bfloat16",
    device: str | None = None,
    gpu_id: int | None = None,
    max_open_sessions: int = 8,
    talker_backend: Literal["native_dots", "flash_tts"] = "native_dots",
    flash_tts_model_path: str | None = None,
    ode_steps: int = DEFAULT_ODE_STEPS,
    output_sample_rate_hz: int = DOTS_SAMPLE_RATE_HZ,
    default_voice: str = "serena",
    enable_cuda_graph: bool = True,
    lead_trim_ms: int = PATCH_DURATION_MS,
    max_state_bytes_per_session: int = DEFAULT_MAX_STATE_BYTES_PER_SESSION,
    async_synthesis: bool = True,
    run_ahead_ms: int = DEFAULT_RUN_AHEAD_MS,
    reply_overlap: Literal["queue", "cut"] = "cut",
    warmup_on_start: bool = True,
) -> SessionScheduler:
    """Create the Stage 2 SessionScheduler for AmphionLive Talker."""
    concrete_device = resolve_concrete_device(device, gpu_id)
    resolved_dtype = resolve_dtype(dtype)
    if resolved_dtype is None:
        resolved_dtype = torch.bfloat16
    else:
        pass
    if talker_backend == "native_dots":
        native_backend = NativeDotsTalkerBackend(
            model_path=model_path,
            device=concrete_device,
            dtype=resolved_dtype,
            max_open_sessions=max_open_sessions,
            ode_steps=ode_steps,
            output_sample_rate_hz=output_sample_rate_hz,
            default_voice=default_voice,
            enable_cuda_graph=enable_cuda_graph,
            lead_trim_ms=lead_trim_ms,
            reply_overlap=reply_overlap,
        )
        if async_synthesis:
            async_backend = AsyncTalkerBackend(
                native_backend,
                run_ahead_ms=run_ahead_ms,
                cuda_device=native_backend.device,
            )
            if warmup_on_start:
                async_backend.warmup()
            else:
                pass
            backend: TalkerBackend = async_backend
        else:
            if warmup_on_start:
                native_backend.warmup()
            else:
                pass
            backend = native_backend
    elif talker_backend == "flash_tts":
        backend = PluggableFlashTalkerBackend(
            flash_tts_model_path=flash_tts_model_path,
            output_sample_rate_hz=output_sample_rate_hz,
            default_voice=default_voice,
        )
    else:
        raise ValueError(f"Unsupported talker_backend: {talker_backend!r}")
    hooks = TalkerHooks(backend, default_voice=default_voice)
    return SessionScheduler(
        hooks,
        max_open_sessions=max_open_sessions,
        max_concurrency=1,
        max_state_bytes_per_session=max_state_bytes_per_session,
    )
