# SPDX-License-Identifier: Apache-2.0
"""Stage 2 streaming Talker on the shared dots.tts engine, with a pluggable Flash TTS backend."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Protocol, TypedDict

import torch
from transformers import AddedToken, AutoTokenizer, PreTrainedTokenizerBase

from sglang_omni.admission import REQUEST_TO_TOKEN_SLOTS_RESERVED_FOR_RETAINED_KV
from sglang_omni.models.amphionlive.config import TALKER_STAGE
from sglang_omni.models.amphionlive.flash_talker import (
    FLASH_CLAUSE_BOUNDARY,
    FlashSessionState,
    FlashTtsSynthesizer,
    HttpFlashTtsSynthesizer,
    PluggableFlashTalkerBackend,
)
from sglang_omni.models.amphionlive.spec import (
    AMPHIONLIVE_OUTPUT_FORMAT,
    FRAME_DURATION_MS,
    JsonObject,
    require_float,
    require_int,
)
from sglang_omni.models.amphionlive.talker_async import (
    DEFAULT_EOS_DRAIN_TIMEOUT_SECONDS,
    DEFAULT_RUN_AHEAD_MS,
    EOS_DRAIN_CANCEL_POLL_SECONDS,
    AsyncControlCommand,
    AsyncSessionMailbox,
    AsyncSteppableTalkerBackend,
    AsyncTalkerBackend,
)
from sglang_omni.models.amphionlive.talker_utils import (
    AUDIO_GEN_START_TOKEN,
    DEFAULT_EOS_THRESHOLD,
    DEFAULT_GUIDANCE_SCALE,
    DEFAULT_INITIAL_SILENCE_PATCHES,
    DEFAULT_ODE_STEPS,
    DEFAULT_SPEAKER_SCALE,
    DEFAULT_SPEECH_DELAY_FRAMES,
    DOTS_SAMPLE_RATE_HZ,
    FRAMES_PER_PATCH,
    PATCH_DURATION_MS,
    PCM16_OUTPUT_SCALE,
    PCM16_SAMPLE_BYTES,
    SPEAKER_SAMPLE_RATE_HZ,
    TEXT_COND_END_TOKEN,
    TTS_INTERLEAVE_PREFIX,
    LeadSilenceTrimmer,
    TalkerFrameInput,
    TalkerStepOutput,
    decode_voice_clone_pcm16,
    load_reference_waveform_16k,
    load_talker_manifest_flags,
    resolve_amphionlive_talker_assets,
    resolve_voice_path,
    spoken_number_words,
    stable_text_length,
    waveform_to_pcm16_bytes,
)
from sglang_omni.models.dots_tts.codec import (
    DotsReferenceEncoder,
    load_dots_audio_codec,
)
from sglang_omni.models.dots_tts.engine_builder import DotsTTSEngineBuilder
from sglang_omni.models.dots_tts.model_runner import DotsTTSModelRunner
from sglang_omni.models.dots_tts.payload_types import DotsTTSState
from sglang_omni.models.dots_tts.request_builders import (
    DotsTTSSGLangRequestData,
    build_incremental_dots_tts_request,
)
from sglang_omni.models.dots_tts.sglang_model import DotsTTSSGLangModel
from sglang_omni.models.dots_tts.vocoder_cuda_graph import DotsVocoderGraphRunner
from sglang_omni.models.dots_tts.vocoder_slot_pool import DotsVocoderSlotPool
from sglang_omni.models.weight_loader import resolve_dtype
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import (
    SESSION_METADATA_KEY,
    ResourceUsage,
    SessionIdentity,
    SessionOperation,
    TimedChunk,
)
from sglang_omni.proto.streams import INTERRUPT, control_type
from sglang_omni.scheduling.omni_scheduler import (  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
    _FAILED_BATCH_RESULT,
)
from sglang_omni.scheduling.session import (
    BatchedSessionHooks,
    SessionAppend,
    SessionContext,
    SessionHooks,
    SessionScheduler,
)
from sglang_omni.scheduling.sglang_backend.ar_session import ARSessionAdapter
from sglang_omni.scheduling.sglang_backend.request_data import SGLangARRequestData
from sglang_omni.utils.device import resolve_concrete_device

__all__ = [
    "AmphionLiveDotsSessionAdapter",
    "AmphionLiveVoiceCache",
    "AsyncControlCommand",
    "AsyncSessionMailbox",
    "AsyncSteppableTalkerBackend",
    "AsyncTalkerBackend",
    "BatchedTalkerHooks",
    "DotsReplyTurn",
    "DotsSessionState",
    "DotsUnitRequest",
    "DotsUnitResult",
    "FlashSessionState",
    "FlashTtsSynthesizer",
    "HttpFlashTtsSynthesizer",
    "NativeDotsTalkerBackend",
    "PlannedDotsStep",
    "PluggableFlashTalkerBackend",
    "QueuedReplyText",
    "TalkerBackend",
    "TalkerFrameInput",
    "TalkerHooks",
    "TalkerReplyLifecycle",
    "TalkerSessionScheduler",
    "TalkerStepOutput",
    "TalkerStepPayload",
    "create_talker_scheduler",
    "is_cjk_char",
    "is_word_boundary_after",
    "parse_talker_frame_input",
    "session_key_for",
    "waveform_to_pcm16_bytes",
    "DEFAULT_RUN_AHEAD_MS",
    "DEFAULT_EOS_DRAIN_TIMEOUT_SECONDS",
    "EOS_DRAIN_CANCEL_POLL_SECONDS",
    "FLASH_CLAUSE_BOUNDARY",
    "PCM16_OUTPUT_SCALE",
    "PCM16_SAMPLE_BYTES",
    "PATCH_DURATION_MS",
]

logger = logging.getLogger(__name__)

DEFAULT_MAX_PATCHES = 500
DEFAULT_MAX_DIT_PATCHES = 128
DEFAULT_REPLY_GAP_MS = 200
DEFAULT_MAX_STATE_BYTES_PER_SESSION = 4 << 30
MIN_ASYNC_TALKER_CONCURRENCY = 4
MIN_ENGINE_TOTAL_TOKENS = 4096
STANDALONE_ENGINE_MEM_FRACTION = 0.30
ENGINE_TOKENS_PER_PATCH = 2
ENGINE_TOKEN_HEADROOM = 128
VOCODER_CUDA_GRAPH_BATCH_SIZES = (1, 2, 3, 4, 8)
ENGINE_UNIT_TIMEOUT_SECONDS = 120.0
ENGINE_IDLE_SLEEP_SECONDS = 0.001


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


class TalkerBackend(Protocol):
    """Backend contract for Stage 2 text-driven streaming TTS engines."""

    output_sample_rate_hz: int

    def open_session(
        self,
        session_key: str,
        voice: str,
        voice_sample_pcm16: bytes | str | None,
        *,
        eos_threshold: float | None = None,
        seed: int | None = None,
    ) -> None: ...

    def step_sessions(
        self, batch: list[tuple[str, TalkerFrameInput]]
    ) -> list[TalkerStepOutput]: ...

    def abort_session(self, session_key: str) -> None: ...

    def close_session(self, session_key: str) -> None: ...

    def usage_bytes(self, session_key: str) -> int: ...

    def shutdown(self) -> None: ...


@dataclass(kw_only=True)
class DotsUnitRequest:
    """One Talker patch step that the shared dots.tts engine runs as a session append."""

    input_ids: list[int]
    speaker_embedding: torch.Tensor
    speaker_scale: float
    num_steps: int
    guidance_scale: float
    eos_threshold: float
    seed: int | None
    control_token_id: int
    vocab_size: int
    max_audio_patches: int
    check_eos: bool
    preroll_patches: tuple[torch.Tensor, ...]


@dataclass(kw_only=True)
class DotsUnitResult:
    """Denormalized latent patches and EOS status of one finished session append."""

    latent_patches: list[torch.Tensor]
    is_preroll: bool
    eos_reached: bool


class AmphionLiveDotsSessionAdapter(ARSessionAdapter):
    """Maps Talker patch steps onto incremental dots.tts session units and keeps their results."""

    def __init__(self, model_runner: DotsTTSModelRunner) -> None:
        self.model_runner = model_runner
        self.completed_results: dict[str, DotsUnitResult] = {}

    def build(
        self,
        session_identity: SessionIdentity,
        chunk: TimedChunk,
        payload: StagePayload,
    ) -> DotsTTSSGLangRequestData:
        unit_request = payload.data
        assert isinstance(
            unit_request, DotsUnitRequest
        ), f"Talker unit {payload.request_id} carries no DotsUnitRequest"
        return build_incremental_dots_tts_request(
            payload,
            session_id=session_identity.id,
            input_ids=unit_request.input_ids,
            vocab_size=unit_request.vocab_size,
            control_token_id=unit_request.control_token_id,
            max_new_tokens=1,
            state=DotsTTSState(
                speaker_embedding=unit_request.speaker_embedding,
                speaker_scale=unit_request.speaker_scale,
                num_steps=unit_request.num_steps,
                guidance_scale=unit_request.guidance_scale,
                eos_threshold=unit_request.eos_threshold,
                seed=unit_request.seed,
            ),
            max_audio_patches=unit_request.max_audio_patches,
            check_eos=unit_request.check_eos,
            preroll_patches=unit_request.preroll_patches,
        )

    def result(
        self, session_identity: SessionIdentity, request_data: SGLangARRequestData
    ) -> StagePayload:
        assert isinstance(request_data, DotsTTSSGLangRequestData)
        self.completed_results[request_data.stage_payload.request_id] = DotsUnitResult(
            latent_patches=[patch.detach() for patch in request_data.latent_patches],
            is_preroll=not request_data.check_eos
            and request_data.session_patch_index <= len(request_data.preroll_patches),
            eos_reached=bool(request_data.eos_reached),
        )
        return request_data.stage_payload

    def close(self, session_identity: SessionIdentity) -> None:
        self.model_runner.release_session(session_identity.id)


class AmphionLiveVoiceCache:
    """Speaker embeddings of named voices, WAV paths, and PCM16 clones through the bounded shared reference cache."""

    def __init__(
        self, reference_encoder: DotsReferenceEncoder, *, voices_dir: Path | None
    ) -> None:
        self.reference_encoder = reference_encoder
        self.voices_dir = voices_dir

    def get_speaker_embedding(
        self, voice: str, voice_sample_pcm16: bytes | str | None = None
    ) -> torch.Tensor:
        if voice_sample_pcm16 is not None:
            waveform_16k, digest = decode_voice_clone_pcm16(voice_sample_pcm16)
            return self.reference_encoder.encode_speaker(
                waveform_16k, SPEAKER_SAMPLE_RATE_HZ, cache_key=f"clone:{digest}"
            )
        else:
            resolved_path = resolve_voice_path(voice, self.voices_dir)
            reference_key = f"file:{resolved_path.resolve()}"

            def load_waveform() -> tuple[torch.Tensor, int]:
                return (
                    load_reference_waveform_16k(resolved_path),
                    SPEAKER_SAMPLE_RATE_HZ,
                )

            return self.reference_encoder.encode_speaker_from_loader(
                reference_key, load_waveform
            )


@dataclass(kw_only=True)
class DotsReplyTurn:
    """Per-reply state owned by NativeDotsTalkerBackend across 80 ms frames."""

    reply_id: int
    reply_session_id: str
    session_identity: SessionIdentity
    speaker_embedding: torch.Tensor
    lead_trimmer: LeadSilenceTrimmer
    next_patch_frame: int
    max_patches: int
    engine_session_open: bool = False
    vocoder_slot: int | None = None
    engine_token_count: int = 0
    unit_sequence: int = 0
    is_started: bool = False
    text_condition_end_token_pushed: bool = False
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


@dataclass(kw_only=True)
class QueuedReplyText:
    reply_id: int
    next_patch_frame: int
    text: str = ""
    text_finished: bool = False


@dataclass(kw_only=True)
class DotsSessionState:
    session_key: str
    eos_threshold: float
    seed: int | None
    speaker_embedding: torch.Tensor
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


class NativeDotsTalkerBackend:
    """Batched dots TTS talker backend that runs every reply as a streaming session of the shared dots.tts engine."""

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
        seed: int | None = None,
        guidance_scale: float = DEFAULT_GUIDANCE_SCALE,
        initial_silence_patches: int = DEFAULT_INITIAL_SILENCE_PATCHES,
        reply_overlap: Literal["queue", "cut"] = "queue",
        reply_gap_ms: int = DEFAULT_REPLY_GAP_MS,
        max_patches: int = DEFAULT_MAX_PATCHES,
        max_dit_patches: int = DEFAULT_MAX_DIT_PATCHES,
        speaker_scale: float = DEFAULT_SPEAKER_SCALE,
        total_gpu_memory_fraction: float | None = None,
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
        self.seed = seed
        self.guidance_scale = float(guidance_scale)
        self.speaker_scale = float(speaker_scale)
        self.reply_overlap = reply_overlap
        self.reply_gap_samples = max(
            0, int(DOTS_SAMPLE_RATE_HZ * int(reply_gap_ms) / 1000)
        )
        self.max_patches = int(max_patches)
        self.max_dit_patches = int(max_dit_patches)

        talker_dir, voices_dir, manifest_path, paths = (
            resolve_amphionlive_talker_assets(model_path)
        )
        (
            self.use_number_words,
            self.default_speech_delay_frames,
            self.yield_token_text,
        ) = load_talker_manifest_flags(manifest_path)

        self.codec = load_dots_audio_codec(str(paths.base_dir), device=str(self.device))
        self.reference_encoder = DotsReferenceEncoder(
            self.codec, model_id=str(paths.base_dir)
        )
        self.voice_cache = AmphionLiveVoiceCache(
            self.reference_encoder, voices_dir=voices_dir
        )
        self.initial_silence_patches = self.codec.compute_initial_silence_patches(
            initial_silence_patches
        )

        self.tokenizer: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(
            str(paths.base_dir), local_files_only=True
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

        # note (yutong): ARSessionBridge keeps request slots free for sessions that already hold KV.
        self.max_running_requests = (
            max(1, int(max_open_sessions))
            + REQUEST_TO_TOKEN_SLOTS_RESERVED_FOR_RETAINED_KV
        )
        max_total_tokens = max(
            MIN_ENGINE_TOTAL_TOKENS,
            self.max_running_requests
            * (self.max_patches * ENGINE_TOKENS_PER_PATCH + ENGINE_TOKEN_HEADROOM),
        )
        self.vocoder_pool = DotsVocoderSlotPool(
            self.codec.inference,
            num_slots=self.max_running_requests,
            chunk_size=self.codec.patch_size,
            latent_dim=self.codec.latent_dim,
        )

        use_engine_cuda_graph = self.enable_cuda_graph and self.device.type == "cuda"
        server_args_overrides: dict[str, str | float | int | bool] = {
            "disable_cuda_graph": not use_engine_cuda_graph,
            "page_size": 1,
            "sampling_backend": "pytorch",
        }
        if total_gpu_memory_fraction is None:
            server_args_overrides["mem_fraction_static"] = (
                STANDALONE_ENGINE_MEM_FRACTION
            )
        else:
            pass
        if self.device.type == "cuda":
            server_args_overrides["attention_backend"] = "triton"
        else:
            pass
        self.session_adapter: AmphionLiveDotsSessionAdapter | None = None
        builder = DotsTTSEngineBuilder(
            optimize=use_engine_cuda_graph,
            num_steps=self.ode_steps,
            max_audio_patches=self.max_patches,
            max_running_requests=self.max_running_requests,
            guidance_scale=self.guidance_scale,
            dit_patch_capacity=self.max_dit_patches,
            max_total_tokens=max_total_tokens,
            enable_streaming_session=True,
            session_adapter_factory=self.create_session_adapter,
            checkpoint_paths=paths,
        )
        self.scheduler = builder.build(
            str(talker_dir),
            device=self.device.type,
            dtype=str(self.dtype).removeprefix("torch."),
            gpu_id=self.device.index,
            server_args_overrides=server_args_overrides,
            total_gpu_memory_fraction=total_gpu_memory_fraction,
        )
        assert self.session_adapter is not None
        assert self.scheduler.session_bridge is not None
        self.session_bridge = self.scheduler.session_bridge
        self.model_vocab_size = int(self.scheduler.model_config.vocab_size)
        audio_gen_start_id = self.tokenizer.convert_tokens_to_ids(AUDIO_GEN_START_TOKEN)
        if (
            isinstance(audio_gen_start_id, int)
            and 0 <= audio_gen_start_id < self.model_vocab_size
        ):
            self.control_token_id = audio_gen_start_id
        else:
            self.control_token_id = self.text_cond_end_id
        key_bytes, value_bytes = (
            self.scheduler.tp_worker.model_runner.token_to_kv_pool.get_kv_size_bytes()
        )
        self.kv_bytes_per_token = (int(key_bytes) + int(value_bytes)) // max(
            1, int(self.scheduler.max_total_num_tokens)
        )

        self.sessions: dict[str, DotsSessionState] = {}
        self.next_turn_index = 0
        self.is_shut_down = False
        logger.info(
            f"Loaded NativeDotsTalkerBackend on the shared dots.tts engine "
            f"checkpoint={talker_dir} ode_steps={self.ode_steps} "
            f"max_running_requests={self.max_running_requests} "
            f"control_token_id={self.control_token_id} device={self.device}"
        )

    def create_session_adapter(
        self, model: DotsTTSSGLangModel, model_runner: DotsTTSModelRunner
    ) -> AmphionLiveDotsSessionAdapter:
        self.engine_model = model
        self.session_adapter = AmphionLiveDotsSessionAdapter(model_runner)
        return self.session_adapter

    def open_session(
        self,
        session_key: str,
        voice: str,
        voice_sample_pcm16: bytes | str | None,
        *,
        eos_threshold: float | None = None,
        seed: int | None = None,
    ) -> None:
        resolved_voice = voice if voice else self.default_voice
        speaker_embedding = self.voice_cache.get_speaker_embedding(
            resolved_voice, voice_sample_pcm16=voice_sample_pcm16
        )
        self.sessions[session_key] = DotsSessionState(
            eos_threshold=(
                self.eos_threshold if eos_threshold is None else eos_threshold
            ),
            seed=self.seed if seed is None else seed,
            session_key=session_key,
            speaker_embedding=speaker_embedding,
        )

    def allocate_turn(
        self,
        reply_id: int,
        next_patch_frame: int,
        speaker_embedding: torch.Tensor,
        *,
        needs_reply_gap: bool = False,
    ) -> DotsReplyTurn:
        reply_session_id = f"amphionlive-talker-turn-{self.next_turn_index}"
        self.next_turn_index += 1
        return DotsReplyTurn(
            reply_id=reply_id,
            reply_session_id=reply_session_id,
            session_identity=SessionIdentity(id=reply_session_id),
            speaker_embedding=speaker_embedding,
            lead_trimmer=LeadSilenceTrimmer(
                budget_samples=self.lead_trim_samples,
                sample_rate_hz=DOTS_SAMPLE_RATE_HZ,
            ),
            next_patch_frame=next_patch_frame,
            max_patches=self.max_patches,
            needs_reply_gap=needs_reply_gap,
        )

    def release_turn(self, turn: DotsReplyTurn) -> None:
        turn.is_done = True
        # note (yutong): the vocoder tail is not flushed so emitted audio stays frame-aligned with the reference decoder.
        if turn.vocoder_slot is not None:
            self.vocoder_pool.release(turn.vocoder_slot)
            turn.vocoder_slot = None
        else:
            pass
        if turn.engine_session_open:
            self.session_bridge.close_session(
                self.session_bridge.sessions[turn.reply_session_id]
            )
            turn.engine_session_open = False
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
            return (
                self.vocoder_pool.slot_bytes()
                + session.active_turn.engine_token_count * self.kv_bytes_per_token
            )

    def shutdown(self) -> None:
        if self.is_shut_down:
            return
        else:
            pass
        self.is_shut_down = True
        for session_key in list(self.sessions):
            self.close_session(session_key)
        self.session_bridge.close_open_sessions()
        self.scheduler.stop()
        self.reference_encoder.close()

    def refresh_turn_tokens(self, turn: DotsReplyTurn) -> None:
        if not turn.is_token_cache_dirty:
            return
        else:
            pass
        raw_text = turn.text
        if self.use_number_words:
            stable_char_count = stable_text_length(
                raw_text, finished=turn.text_finished
            )
            spoken_text, _ = spoken_number_words(raw_text[:stable_char_count])
            is_whole = stable_char_count == len(raw_text)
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
            speaker_embedding=session.speaker_embedding,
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
                    speaker_embedding=session.speaker_embedding,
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
            return PlannedDotsStep(
                session_index=session_index,
                session_state=session,
                turn=turn,
                frame_index=step_frame,
                action="push",
                token_id=token_id,
                is_final_token=True,
            )
        elif turn.text_finished and token_index >= len(turn.cached_token_ends):
            if not turn.text_condition_end_token_pushed:
                turn.text_condition_end_token_pushed = True
                return PlannedDotsStep(
                    session_index=session_index,
                    session_state=session,
                    turn=turn,
                    frame_index=step_frame,
                    action="push",
                    token_id=self.text_cond_end_id,
                    is_final_token=False,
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
                )
        else:
            if not is_run_ahead:
                turn.next_patch_frame = frame_index + 1
            else:
                pass
            return None

    def tick_engine(self) -> bool:
        """Run one engine batch if one is ready; returns whether a batch ran."""
        scheduler = self.scheduler
        scheduler.process_input_requests([])
        batch = scheduler.get_next_batch_to_run()
        scheduler.cur_batch = batch
        if batch is not None:
            batch_result = scheduler.run_batch(batch)
            if batch_result is not _FAILED_BATCH_RESULT:
                scheduler.process_batch_result(batch, batch_result)
            else:
                pass
        else:
            pass
        scheduler.last_batch = batch
        while not scheduler.outbox.empty():
            message = scheduler.outbox.get_nowait()
            if message.type == "error":
                raise RuntimeError(
                    f"Talker engine unit {message.request_id} failed: {message.data}"
                )
            else:
                pass
        return batch is not None

    def run_engine_units(
        self, payloads: list[StagePayload]
    ) -> dict[str, DotsUnitResult]:
        """Submit session appends together and tick the engine until each one finished."""
        assert self.session_adapter is not None
        completed_results = self.session_adapter.completed_results
        self.scheduler.process_input_requests(payloads)
        deadline = time.monotonic() + ENGINE_UNIT_TIMEOUT_SECONDS
        while any(payload.request_id not in completed_results for payload in payloads):
            if time.monotonic() > deadline:
                raise RuntimeError(
                    f"Talker engine units did not finish within "
                    f"{ENGINE_UNIT_TIMEOUT_SECONDS}s"
                )
            elif not self.tick_engine():
                time.sleep(ENGINE_IDLE_SLEEP_SECONDS)
            else:
                pass
        if self.tick_engine():
            raise RuntimeError("Talker engine is not idle after its units")
        else:
            pass
        return {
            payload.request_id: completed_results.pop(payload.request_id)
            for payload in payloads
        }

    def build_unit_payload(self, plan: PlannedDotsStep) -> StagePayload:
        turn = plan.turn
        if not turn.engine_session_open:
            self.session_bridge.apply_operation(
                StagePayload(
                    request_id=f"{turn.reply_session_id}:open",
                    request=OmniRequest(inputs=None),
                    data={},
                ),
                SessionOperation("open", turn.session_identity, (TALKER_STAGE,)),
            )
            turn.engine_session_open = True
        else:
            pass
        if plan.action == "push" and turn.is_started:
            assert plan.token_id is not None
            input_ids = [plan.token_id]
        elif plan.action == "push":
            assert plan.token_id is not None
            input_ids = self.prefix_token_ids + [plan.token_id]
            turn.is_started = True
        else:
            assert turn.is_started, "a repeat step follows the reply's first push"
            input_ids = []
        turn.engine_token_count += len(input_ids) + 1
        operation = SessionOperation(
            "append",
            turn.session_identity,
            (TALKER_STAGE,),
            TimedChunk("text", 0.0, 0.0, turn.unit_sequence, {}, format="text_delta"),
        )
        request_id = f"{turn.reply_session_id}:{turn.unit_sequence}"
        turn.unit_sequence += 1
        return StagePayload(
            request_id=request_id,
            request=OmniRequest(
                inputs=None, metadata={SESSION_METADATA_KEY: operation.to_dict()}
            ),
            data=DotsUnitRequest(
                input_ids=input_ids,
                speaker_embedding=turn.speaker_embedding,
                speaker_scale=self.speaker_scale,
                num_steps=self.ode_steps,
                guidance_scale=self.guidance_scale,
                eos_threshold=plan.session_state.eos_threshold,
                seed=plan.session_state.seed,
                control_token_id=self.control_token_id,
                vocab_size=self.model_vocab_size,
                max_audio_patches=self.max_patches,
                check_eos=turn.text_condition_end_token_pushed,
                preroll_patches=self.initial_silence_patches,
            ),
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

        engine_start = time.perf_counter()
        payloads = [self.build_unit_payload(plan) for plan in plans]
        unit_results = self.run_engine_units(payloads)
        dots_engine_ms = (time.perf_counter() - engine_start) * 1000.0

        vocoder_start = time.perf_counter()
        slot_latents: dict[int, torch.Tensor] = {}
        for plan, payload in zip(plans, payloads, strict=True):
            turn = plan.turn
            unit_result = unit_results[payload.request_id]
            assert len(unit_result.latent_patches) == 1
            if turn.vocoder_slot is None:
                turn.vocoder_slot = self.vocoder_pool.acquire()
            else:
                pass
            # note (yutong): preroll patches also enter the vocoder so its causal state stays aligned.
            slot_latents[turn.vocoder_slot] = unit_result.latent_patches[0].to(
                device=self.vocoder_pool.device, dtype=torch.float32
            )
            turn.patch_count += 1
        assert len(slot_latents) == len(plans), "one Talker step per reply per cycle"
        waveforms = self.vocoder_pool.step(slot_latents)
        vocoder_ms = (time.perf_counter() - vocoder_start) * 1000.0

        preroll_followups: list[PlannedDotsStep] = []
        for plan, payload in zip(plans, payloads, strict=True):
            unit_result = unit_results[payload.request_id]
            should_stop = unit_result.eos_reached
            turn = plan.turn
            assert turn.vocoder_slot is not None
            waveform = waveforms[turn.vocoder_slot]
            step_output = outputs[plan.session_index]
            step_output.micro_timings["dots_engine_ms"] = (
                step_output.micro_timings.get("dots_engine_ms", 0.0) + dots_engine_ms
            )
            step_output.micro_timings["vocoder_ms"] = (
                step_output.micro_timings.get("vocoder_ms", 0.0) + vocoder_ms
            )
            if not unit_result.is_preroll and waveform.numel() > 0:
                trimmed = turn.lead_trimmer.trim(waveform.reshape(-1).cpu())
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
                self.release_turn(turn)
                if plan.session_state.active_turn is turn:
                    plan.session_state.active_turn = None
                    if plan.session_state.waiting_replies:
                        self.promote_waiting_reply(plan.session_state, plan.frame_index)
                    else:
                        pass
                else:
                    pass
                step_output.reply_done_reason = "eos" if should_stop else "max_patches"
                step_output.reply_done_reply_id = turn.reply_id
                if step_output.playout_end_frame is None:
                    step_output.playout_end_frame = plan.frame_index
                else:
                    pass
            elif unit_result.is_preroll:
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
            output.micro_timings.setdefault("dots_engine_ms", 0.0)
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
        """Pre-warm default speaker embedding and the vocoder CUDA graphs before serving."""
        warmup_start = time.perf_counter()
        warmed_voice: str = self.default_voice
        try:
            self.voice_cache.get_speaker_embedding(self.default_voice)
        except FileNotFoundError:
            warmed_voice = "none"
            logger.warning(
                f"Default voice {self.default_voice!r} not found in voices_dir; "
                "skipping default speaker warmup (supply per-session reference_audio "
                "or export with --voices-dir)"
            )
        if (
            self.enable_cuda_graph
            and self.device.type == "cuda"
            and self.vocoder_pool.graph_runner is None
        ):
            vocoder_batch_sizes = [
                batch_size
                for batch_size in VOCODER_CUDA_GRAPH_BATCH_SIZES
                if batch_size <= self.max_running_requests
            ] or [1]
            graph_runner = DotsVocoderGraphRunner(
                forward=self.vocoder_pool.forward,
                new_inputs=self.vocoder_pool.new_step_inputs,
                device=self.vocoder_pool.device,
            )
            graph_runner.capture(
                [
                    (batch_size, self.codec.patch_size)
                    for batch_size in vocoder_batch_sizes
                ]
            )
            self.vocoder_pool.graph_runner = graph_runner
        else:
            pass
        elapsed_seconds = time.perf_counter() - warmup_start
        captured_keys = (
            []
            if self.vocoder_pool.graph_runner is None
            else self.vocoder_pool.graph_runner.captured_keys
        )
        logger.info(
            f"Warmed NativeDotsTalkerBackend in {elapsed_seconds:.2f}s "
            f"(voice={warmed_voice}, vocoder_graphs={captured_keys})"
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
            output.micro_timings.setdefault("dots_engine_ms", 0.0)
            output.micro_timings.setdefault("vocoder_ms", 0.0)
            output.micro_timings["talker_step_ms"] = total_ms
            results[session_key] = output
        return results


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
    tool_calls: list[JsonObject] = []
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


class TalkerStepPayload(TypedDict):
    frame_index: int
    reply_id: int | None
    reply_started: bool
    reply_forced: bool
    text_delta: str
    reply_text: str
    reply_finished: bool
    reply_done_reason: str | None
    previous_reply_finished: bool
    previous_reply_id: int | None
    previous_reply_text: str
    previous_reply_done_reason: str | None
    yield_fired: bool
    yield_prob: float
    tool_calls: list[JsonObject]
    talker_speaking: bool
    pcm_patches: list[bytes]
    output_sample_rate_hz: int
    micro_timings: dict[str, float]


class TalkerHooks(SessionHooks):
    """SGLang-Omni SessionHooks driving Stage 2 Talker; appends of different sessions may run concurrently."""

    def __init__(
        self, backend: TalkerBackend, *, default_voice: str = "serena"
    ) -> None:
        self.backend = backend
        self.default_voice = default_voice
        self.lifecycles: dict[str, TalkerReplyLifecycle] = {}
        self.lifecycles_lock = threading.Lock()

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
        self.backend.open_session(
            session_key,
            voice,
            voice_sample,
            eos_threshold=(
                require_float(params, "eos_threshold")
                if params.get("eos_threshold") is not None
                else None
            ),
            seed=(
                require_int(params, "seed") if params.get("seed") is not None else None
            ),
        )
        with self.lifecycles_lock:
            self.lifecycles[session_key] = TalkerReplyLifecycle()

    def append(
        self,
        chunk: TimedChunk,
        payload: StagePayload,
        context: SessionContext,
    ) -> StagePayload:
        session_append = SessionAppend(chunk=chunk, payload=payload, context=context)
        if isinstance(self.backend, AsyncTalkerBackend):
            session_key = session_key_for(context.session_identity)
            frame_input = parse_talker_frame_input(payload.data, chunk.eos)
            step_output = self.backend.step_session(
                session_key, frame_input, cancel_event=context.cancelled
            )
            return self.emit_step_output(
                session_append, session_key, frame_input, step_output
            )
        else:
            return self.append_batch([session_append])[0]

    def build_output_dict(
        self,
        session_key: str,
        frame_input: TalkerFrameInput,
        step_output: TalkerStepOutput,
    ) -> TalkerStepPayload:
        with self.lifecycles_lock:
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

    def emit_step_output(
        self,
        session_append: SessionAppend,
        session_key: str,
        frame_input: TalkerFrameInput,
        step_output: TalkerStepOutput,
    ) -> StagePayload:
        output_dict = self.build_output_dict(session_key, frame_input, step_output)
        session_append.payload.data = output_dict
        total_pcm_bytes = sum(len(patch) for patch in output_dict["pcm_patches"])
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
        return session_append.payload

    def append_batch(self, appends: list[SessionAppend]) -> list[StagePayload]:
        parsed_inputs: list[tuple[str, TalkerFrameInput]] = []
        for session_append in appends:
            session_key = session_key_for(session_append.context.session_identity)
            frame_input = parse_talker_frame_input(
                session_append.payload.data, session_append.chunk.eos
            )
            parsed_inputs.append((session_key, frame_input))

        step_outputs = self.backend.step_sessions(parsed_inputs)
        return [
            self.emit_step_output(session_append, session_key, frame_input, step_output)
            for session_append, (session_key, frame_input), step_output in zip(
                appends, parsed_inputs, step_outputs, strict=True
            )
        ]

    def control(self, session_identity: SessionIdentity, event: TimedChunk) -> None:
        if control_type(event) == INTERRUPT:
            session_key = session_key_for(session_identity)
            self.backend.abort_session(session_key)
            with self.lifecycles_lock:
                self.lifecycles.pop(session_key, None)
        else:
            pass

    def close(self, session_identity: SessionIdentity) -> None:
        session_key = session_key_for(session_identity)
        with self.lifecycles_lock:
            self.lifecycles.pop(session_key, None)
        self.backend.close_session(session_key)

    def usage(self, session_identity: SessionIdentity) -> ResourceUsage:
        return ResourceUsage(
            bytes=self.backend.usage_bytes(session_key_for(session_identity))
        )


class BatchedTalkerHooks(TalkerHooks, BatchedSessionHooks):
    """TalkerHooks that step every ready session in one backend call."""

    gather_window_ms: float = 0.0


class TalkerSessionScheduler(SessionScheduler):
    def __init__(
        self,
        session_hooks: TalkerHooks,
        *,
        max_open_sessions: int,
        max_concurrency: int,
        max_state_bytes_per_session: int,
    ) -> None:
        self.talker_backend: TalkerBackend = session_hooks.backend
        super().__init__(
            session_hooks,
            max_open_sessions=max_open_sessions,
            max_concurrency=max_concurrency,
            max_state_bytes_per_session=max_state_bytes_per_session,
        )

    def release_sessions_on_scheduler_stop(self) -> None:
        release_failed = False
        try:
            super().release_sessions_on_scheduler_stop()
        except BaseException:
            release_failed = True
            raise
        finally:
            try:
                self.talker_backend.shutdown()
            except BaseException:
                if release_failed:
                    logger.exception(
                        "Talker backend shutdown also failed after session cleanup"
                    )
                else:
                    raise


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
    eos_threshold: float = DEFAULT_EOS_THRESHOLD,
    seed: int | None = None,
    async_synthesis: bool = True,
    run_ahead_ms: int = DEFAULT_RUN_AHEAD_MS,
    reply_overlap: Literal["queue", "cut"] = "cut",
    warmup_on_start: bool = True,
    total_gpu_memory_fraction: float | None = None,
) -> TalkerSessionScheduler:
    """Create the Stage 2 SessionScheduler for AmphionLive Talker."""
    if async_synthesis and reply_overlap == "queue":
        raise ValueError(
            "reply_overlap='queue' is not supported with async_synthesis=True"
        )
    else:
        pass
    concrete_device = resolve_concrete_device(device, gpu_id)
    resolved_dtype = resolve_dtype(dtype)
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
            seed=seed,
            eos_threshold=eos_threshold,
            total_gpu_memory_fraction=total_gpu_memory_fraction,
        )
        if async_synthesis:
            native_synthesis: AsyncTalkerBackend | NativeDotsTalkerBackend = (
                AsyncTalkerBackend(
                    native_backend,
                    run_ahead_ms=run_ahead_ms,
                    cuda_device=native_backend.device,
                )
            )
        else:
            native_synthesis = native_backend
        if warmup_on_start:
            try:
                native_synthesis.warmup()
            except BaseException:
                try:
                    native_synthesis.shutdown()
                except BaseException:
                    logger.exception("Talker backend shutdown also failed after warmup")
                raise
        else:
            pass
        backend: TalkerBackend = native_synthesis
    elif talker_backend == "flash_tts":
        backend = PluggableFlashTalkerBackend(
            flash_tts_model_path=flash_tts_model_path,
            output_sample_rate_hz=output_sample_rate_hz,
            default_voice=default_voice,
        )
    else:
        raise ValueError(f"Unsupported talker_backend: {talker_backend!r}")
    if isinstance(backend, AsyncTalkerBackend):
        hooks = TalkerHooks(backend, default_voice=default_voice)
        max_concurrency = max(MIN_ASYNC_TALKER_CONCURRENCY, max_open_sessions)
    else:
        hooks = BatchedTalkerHooks(backend, default_voice=default_voice)
        max_concurrency = 1
    return TalkerSessionScheduler(
        hooks,
        max_open_sessions=max_open_sessions,
        max_concurrency=max_concurrency,
        max_state_bytes_per_session=max_state_bytes_per_session,
    )
