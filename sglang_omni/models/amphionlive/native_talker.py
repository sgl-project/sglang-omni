# SPDX-License-Identifier: Apache-2.0
"""Native streaming Talker on the shared dots.tts engine."""

from __future__ import annotations

import base64
import binascii
import logging
import time
from bisect import bisect_right
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import torch
from transformers import AddedToken, AutoTokenizer, PreTrainedTokenizerBase

from sglang_omni.admission import (
    REQUEST_TO_TOKEN_SLOTS_RESERVED_FOR_RETAINED_KV,
    QueueFullError,
)
from sglang_omni.models.amphionlive.config import DEFAULT_MAX_SESSIONS, TALKER_STAGE
from sglang_omni.models.amphionlive.spec import DEFAULT_MAX_PATCHES
from sglang_omni.models.amphionlive.talker_utils import (
    AUDIO_GEN_START_TOKEN,
    DEFAULT_EOS_THRESHOLD,
    DEFAULT_GUIDANCE_SCALE,
    DEFAULT_INITIAL_SILENCE_PATCHES,
    DEFAULT_ODE_STEPS,
    DEFAULT_SPEAKER_SCALE,
    DOTS_SAMPLE_RATE_HZ,
    FRAMES_PER_PATCH,
    PATCH_DURATION_MS,
    SPEAKER_SAMPLE_RATE_HZ,
    TEXT_COND_END_TOKEN,
    TTS_INTERLEAVE_PREFIX,
    LeadSilenceTrimmer,
    TalkerFrameInput,
    TalkerRequestError,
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
from sglang_omni.models.dots_tts.sglang_model import DotsTTSSGLangModel
from sglang_omni.models.dots_tts.streaming import (
    DotsSessionAdapter,
    DotsUnitRequest,
    DotsUnitResult,
)
from sglang_omni.models.dots_tts.vocoder_cuda_graph import DotsVocoderGraphRunner
from sglang_omni.models.dots_tts.vocoder_slot_pool import DotsVocoderSlotPool
from sglang_omni.preprocessing.cache_key import hash_bytes, reference_path_cache_key
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import (
    SESSION_METADATA_KEY,
    SessionIdentity,
    SessionOperation,
    TimedChunk,
)

logger = logging.getLogger(__name__)

DEFAULT_MAX_DIT_PATCHES = 128
MIN_ENGINE_TOTAL_TOKENS = 4096
STANDALONE_ENGINE_MEM_FRACTION = 0.30
ENGINE_TOKENS_PER_PATCH = 2
ENGINE_TOKEN_HEADROOM = 128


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
        reference_audio: Path | bytes
        if voice_sample_pcm16 is None:
            reference_audio = resolve_voice_path(voice, self.voices_dir)
            reference_key = reference_path_cache_key(reference_audio)
        else:
            if isinstance(voice_sample_pcm16, str):
                try:
                    reference_audio = base64.b64decode(
                        voice_sample_pcm16, validate=True
                    )
                except (binascii.Error, ValueError) as exc:
                    raise ValueError("voice_sample is not valid base64") from exc
            else:
                reference_audio = voice_sample_pcm16
            reference_key = f"clone:{hash_bytes(reference_audio)}"

        def load_waveform() -> tuple[torch.Tensor, int]:
            waveform = (
                load_reference_waveform_16k(reference_audio)
                if isinstance(reference_audio, Path)
                else decode_voice_clone_pcm16(reference_audio)
            )
            return waveform, SPEAKER_SAMPLE_RATE_HZ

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
    committed_source_end: int = 0
    cached_is_whole: bool = True
    is_token_cache_dirty: bool = True


@dataclass(kw_only=True)
class DotsSessionState:
    session_key: str
    eos_threshold: float
    seed: int | None
    speaker_embedding: torch.Tensor
    active_turn: DotsReplyTurn | None = None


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
        max_open_sessions: int = DEFAULT_MAX_SESSIONS,
        ode_steps: int = DEFAULT_ODE_STEPS,
        output_sample_rate_hz: int = DOTS_SAMPLE_RATE_HZ,
        default_voice: str = "serena",
        enable_cuda_graph: bool = True,
        enable_incremental_audio_vae: bool = True,
        lead_trim_ms: int = PATCH_DURATION_MS,
        eos_threshold: float = DEFAULT_EOS_THRESHOLD,
        seed: int | None = None,
        guidance_scale: float = DEFAULT_GUIDANCE_SCALE,
        initial_silence_patches: int = DEFAULT_INITIAL_SILENCE_PATCHES,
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
        self.enable_incremental_audio_vae = enable_incremental_audio_vae
        self.lead_trim_samples = max(
            0, int(DOTS_SAMPLE_RATE_HZ * int(lead_trim_ms) / 1000)
        )
        self.eos_threshold = float(eos_threshold)
        self.seed = seed
        self.guidance_scale = float(guidance_scale)
        self.speaker_scale = float(speaker_scale)
        self.max_patches = int(max_patches)
        self.max_dit_patches = int(max_dit_patches)

        talker_dir, voices_dir, manifest_path, paths = (
            resolve_amphionlive_talker_assets(model_path)
        )
        self.use_number_words, _, self.yield_token_text = load_talker_manifest_flags(
            manifest_path
        )

        self.codec = load_dots_audio_codec(str(paths.base_dir), device=str(self.device))
        self.reference_encoder = DotsReferenceEncoder(
            self.codec, model_id=str(paths.base_dir)
        )
        self.voice_cache = AmphionLiveVoiceCache(
            self.reference_encoder, voices_dir=voices_dir
        )
        self.initial_silence_patches = self.codec.compute_initial_silence_patches(
            initial_silence_patches, paths.latent_stats_path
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
        max_open_sessions = max(1, int(max_open_sessions))
        self.max_running_requests = (
            max_open_sessions + REQUEST_TO_TOKEN_SLOTS_RESERVED_FOR_RETAINED_KV
        )
        max_total_tokens = max(
            MIN_ENGINE_TOTAL_TOKENS,
            self.max_running_requests
            * (self.max_patches * ENGINE_TOKENS_PER_PATCH + ENGINE_TOKEN_HEADROOM),
        )
        self.vocoder_pool = DotsVocoderSlotPool(
            self.codec.inference,
            num_slots=max_open_sessions,
            chunk_size=self.codec.patch_size,
            latent_dim=self.codec.latent_dim,
        )

        use_engine_cuda_graph = self.enable_cuda_graph and self.device.type == "cuda"
        server_args_overrides: dict[str, str | float | int | bool] = {
            "disable_cuda_graph": not use_engine_cuda_graph,
            "page_size": 1,
            "max_total_tokens": max_total_tokens,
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
        self.session_adapter: DotsSessionAdapter
        builder = DotsTTSEngineBuilder(
            optimize=use_engine_cuda_graph,
            num_steps=self.ode_steps,
            max_audio_patches=self.max_patches,
            max_running_requests=self.max_running_requests,
            dit_patch_capacity=self.max_dit_patches,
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
    ) -> DotsSessionAdapter:
        self.engine_model = model
        self.session_adapter = DotsSessionAdapter(model_runner)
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
            self.session_adapter.close_session(
                self.session_bridge, turn.session_identity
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
            suffix, source_ends = spoken_number_words(
                raw_text[:stable_char_count], source_start=turn.committed_source_end
            )
            spoken_text = turn.cached_spoken_text + suffix
            if source_ends:
                turn.committed_source_end = source_ends[-1]
            else:
                pass
            is_whole = turn.committed_source_end == len(raw_text)
        else:
            spoken_text = raw_text
            is_whole = True
        token_count = turn.pushed_tokens
        if token_count:
            # note (yutong): Multiple byte tokens can share one character offset.
            prefix_end = turn.cached_token_ends[token_count - 1]
            token_count = bisect_right(
                turn.cached_token_ends, prefix_end, lo=token_count
            )
        else:
            prefix_end = 0
        encoded = self.tokenizer(
            spoken_text[prefix_end:],
            add_special_tokens=False,
            return_offsets_mapping=True,
        )
        turn.cached_token_ids[token_count:] = [
            int(token_id) for token_id in encoded["input_ids"]
        ]
        turn.cached_token_ends[token_count:] = [
            prefix_end + int(end) for _, end in encoded["offset_mapping"]
        ]
        turn.cached_spoken_text = spoken_text
        turn.cached_is_whole = is_whole
        turn.is_token_cache_dirty = False

    def ingest_session_frame(
        self, session_key: str, frame_input: TalkerFrameInput
    ) -> None:
        session = self.sessions.get(session_key)
        if session is None:
            return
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

        turn = session.active_turn
        if turn is None or turn.reply_id != frame_input.reply_id:
            return
        else:
            pass
        if frame_input.reply_text:
            if frame_input.reply_text != turn.text:
                turn.text = frame_input.reply_text
                turn.is_token_cache_dirty = True
            else:
                pass
        elif frame_input.reply_text_delta:
            turn.text += frame_input.reply_text_delta
            turn.is_token_cache_dirty = True
        else:
            pass
        if frame_input.reply_finished:
            turn.text_finished = True
            turn.is_token_cache_dirty = True
            if turn.pushed_tokens == 0 and not turn.text.strip():
                self.release_turn(turn)
                session.active_turn = None
            else:
                pass
        else:
            pass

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

    def build_unit_payload(self, plan: PlannedDotsStep) -> StagePayload:
        turn = plan.turn
        if not turn.engine_session_open:
            self.session_adapter.open_session(
                self.session_bridge, turn.session_identity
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
        results: dict[str, TalkerStepOutput | TalkerRequestError],
    ) -> list[PlannedDotsStep]:
        """Execute one batched Talker cycle across all due sessions and return any preroll follow-ups."""
        if not plans:
            return []
        else:
            pass

        engine_start = time.perf_counter()
        submitted: list[PlannedDotsStep] = []
        payloads: list[StagePayload] = []
        for plan in plans:
            try:
                payloads.append(self.build_unit_payload(plan))
                submitted.append(plan)
            except (ValueError, QueueFullError) as error:
                results[plan.session_state.session_key] = error
        if not submitted:
            return []
        else:
            pass
        unit_results = self.session_adapter.run_units(self.scheduler, payloads)
        dots_engine_ms = (time.perf_counter() - engine_start) * 1000.0

        vocoder_start = time.perf_counter()
        slot_latents: dict[int, torch.Tensor] = {}
        output_slots: list[int] = []
        successful: list[tuple[PlannedDotsStep, DotsUnitResult]] = []
        for plan, payload in zip(submitted, payloads, strict=True):
            turn = plan.turn
            unit_result = unit_results[payload.request_id]
            if isinstance(unit_result, TalkerRequestError):
                results[plan.session_state.session_key] = unit_result
                continue
            else:
                successful.append((plan, unit_result))
            assert len(unit_result.latent_patches) == 1
            if turn.vocoder_slot is None:
                turn.vocoder_slot = self.vocoder_pool.acquire()
            else:
                pass
            # note (yutong): preroll patches also enter the vocoder so its causal state stays aligned.
            slot_latents[turn.vocoder_slot] = unit_result.latent_patches[0].to(
                device=self.vocoder_pool.device, dtype=torch.float32
            )
            if not unit_result.is_preroll:
                output_slots.append(turn.vocoder_slot)
            else:
                pass
            turn.patch_count += 1
        if not successful:
            return []
        else:
            pass
        assert len(slot_latents) == len(
            successful
        ), "one Talker step per reply per cycle"
        waveforms = self.vocoder_pool.step(slot_latents)
        ready_slots = [slot for slot in output_slots if waveforms[slot].numel()]
        if ready_slots:
            patches = [waveforms[slot].reshape(-1) for slot in ready_slots]
            samples = torch.cat(patches) if len(patches) > 1 else patches[0]
            lengths = [patch.numel() for patch in patches]
            waveforms.update(
                zip(ready_slots, samples.cpu().split(lengths), strict=True)
            )
        else:
            pass
        vocoder_ms = (time.perf_counter() - vocoder_start) * 1000.0

        preroll_followups: list[PlannedDotsStep] = []
        for plan, unit_result in successful:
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
                trimmed = turn.lead_trimmer.trim(waveform)
                if trimmed is not None and trimmed.numel() > 0:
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

    def has_active_turn(self, session_key: str) -> bool:
        session = self.sessions.get(session_key)
        if session is None:
            return False
        else:
            return session.active_turn is not None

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
        pool = self.vocoder_pool
        if (
            self.enable_cuda_graph
            and self.device.type == "cuda"
            and pool.graph_runner is None
            and pool.incremental is None
        ):
            if self.enable_incremental_audio_vae:
                pool.enable_incremental(pool.num_slots, self.codec.patch_size)
            else:
                pass
            if pool.incremental is None:
                runner = DotsVocoderGraphRunner(
                    forward=pool.forward,
                    new_inputs=pool.new_step_inputs,
                    device=pool.device,
                )
                runner.capture(
                    [
                        (batch, self.codec.patch_size)
                        for batch in range(1, pool.num_slots + 1)
                    ]
                )
                pool.graph_runner = runner
            else:
                pass
        else:
            pass
        elapsed_seconds = time.perf_counter() - warmup_start
        if pool.incremental is not None:
            graph_count = pool.incremental.graph_count
        elif pool.graph_runner is not None:
            graph_count = len(pool.graph_runner.captured_keys)
        else:
            graph_count = 0
        logger.info(
            f"Warmed NativeDotsTalkerBackend in {elapsed_seconds:.2f}s "
            f"(voice={warmed_voice}, vocoder_graphs={graph_count}, incremental={pool.incremental is not None})"
        )

    @torch.no_grad()
    def step_ready_sessions(
        self,
        session_horizons: list[tuple[str, int, int]],
        *,
        force_drain_sessions: set[str] | None = None,
    ) -> dict[str, TalkerStepOutput | TalkerRequestError]:
        if not session_horizons:
            return {}
        else:
            pass
        step_start = time.perf_counter()
        drain_keys = force_drain_sessions if force_drain_sessions is not None else set()
        outputs = [TalkerStepOutput() for _ in session_horizons]
        planned: list[PlannedDotsStep] = []
        results: dict[str, TalkerStepOutput | TalkerRequestError] = {}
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
            try:
                plan = self.plan_due_step(
                    session_index, session, frame_index, frame_horizon=effective_horizon
                )
            except ValueError as error:
                results[session_key] = error
                continue
            if plan is not None:
                planned.append(plan)
                planned_keys.add(session_index)
            else:
                pass
        while planned:
            planned = self.execute_planned_batch(planned, outputs, results)
        total_ms = (time.perf_counter() - step_start) * 1000.0
        for session_index in planned_keys:
            session_key = session_horizons[session_index][0]
            if session_key in results:
                continue
            else:
                pass
            output = outputs[session_index]
            output.talker_speaking = self.has_active_turn(session_key)
            output.micro_timings.setdefault("dots_engine_ms", 0.0)
            output.micro_timings.setdefault("vocoder_ms", 0.0)
            output.micro_timings["talker_step_ms"] = total_ms
            results[session_key] = output
        return results
