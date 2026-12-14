# SPDX-License-Identifier: Apache-2.0
"""Unit, voice-cloning, yield-abort, async lifecycle, and batch-scaling tests for AmphionLive Talker."""

from __future__ import annotations

import base64
import logging
import math
import multiprocessing
import os
import threading
from collections.abc import Mapping
from contextlib import closing
from pathlib import Path
from queue import Queue
from typing import Protocol
from unittest.mock import MagicMock, Mock, patch

import pytest
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from tokenizers.models import BPE
from transformers import PreTrainedTokenizerFast

from sglang_omni.admission import QueueFullError
from sglang_omni.models.amphionlive import native_talker
from sglang_omni.models.amphionlive.config import (
    TALKER_STAGE,
    THINKER_STAGE,
    AmphionLiveDecodeConfig,
    AmphionLivePipelineConfig,
)
from sglang_omni.models.amphionlive.native_talker import (
    AmphionLiveVoiceCache,
    NativeDotsTalkerBackend,
)
from sglang_omni.models.amphionlive.spec import AMPHIONLIVE_OUTPUT_FORMAT, JsonObject
from sglang_omni.models.amphionlive.talker import (
    TalkerHooks,
    TalkerSessionScheduler,
    create_talker_scheduler,
    session_key_for,
)
from sglang_omni.models.amphionlive.talker_async import AsyncTalkerBackend
from sglang_omni.models.amphionlive.talker_utils import (
    DOTS_SAMPLE_RATE_HZ,
    PCM16_OUTPUT_SCALE,
    LeadSilenceTrimmer,
    TalkerFrameInput,
    TalkerStepOutput,
    spoken_number_words,
    stable_text_length,
)
from sglang_omni.models.dots_tts.codec import DotsAudioCodec, DotsReferenceEncoder
from sglang_omni.models.dots_tts.engine_builder import DotsTTSEngineBuilder
from sglang_omni.models.dots_tts.flow_head import DotsTTSFlowHead
from sglang_omni.models.dots_tts.request_builders import DotsTTSSGLangRequestData
from sglang_omni.models.dots_tts.streaming import (
    DotsSessionAdapter,
    DotsUnitRequest,
    DotsUnitResult,
)
from sglang_omni.models.dots_tts.vocoder_slot_pool import DotsVocoderSlotPool
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import (
    SESSION_METADATA_KEY,
    SessionIdentity,
    SessionOperation,
    TimedChunk,
)
from sglang_omni.scheduling.message import IncomingMessage, OutgoingMessage
from sglang_omni.scheduling.omni_scheduler import (
    _FAILED_BATCH_RESULT as FAILED_BATCH_RESULT,
)
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from sglang_omni.scheduling.session import SessionContext
from tests.unit_test.fixtures.accelerator import require_cuda

logger = logging.getLogger(__name__)


def test_thinker_default_prefill_coalesce_wait() -> None:
    config = AmphionLivePipelineConfig(model_path="AmphionLive/AmphionLive-1.0-9B")
    assert (
        config.stage_factory_kwargs(THINKER_STAGE)["prefill_coalesce_wait_ms"] == 10.0
    )


def cosine_similarity_flat(first: torch.Tensor, second: torch.Tensor) -> float:
    return float(
        F.cosine_similarity(
            first.reshape(1, -1).float(), second.reshape(1, -1).float(), dim=-1
        ).item()
    )


@pytest.mark.parametrize(
    ("raw_text", "expected_substring"),
    [
        ("There are 195 countries.", "one hundred ninety-five"),
        ("It costs $87 million.", "eighty-seven million dollars"),
        ("Meet at 9:05 on the 21st.", "nine oh five on the twenty-first"),
        (
            "In 1984 it was 25°C.",
            "nineteen eighty-four it was twenty-five degrees Celsius",
        ),
        ("Range 1-2 or 50%.", "one to two or fifty percent"),
        (
            "2020\u5e74\u67092\u4e2a\u4eba",
            "\u4e8c\u96f6\u4e8c\u96f6\u5e74\u6709\u4e24\u4e2a\u4eba",
        ),
    ],
)
def test_spoken_number_words_normalization(
    raw_text: str, expected_substring: str
) -> None:
    spoken_text, end_offsets = spoken_number_words(raw_text)
    assert expected_substring in spoken_text
    assert len(spoken_text) == len(end_offsets)


def test_stable_text_length_holds_back_incomplete_numbers() -> None:
    streaming_digits = "There are 1,9"
    assert stable_text_length(streaming_digits, finished=False) == len("There are ")
    assert stable_text_length(streaming_digits, finished=True) == len(streaming_digits)
    streaming_scale = "Costs $87 mil"
    assert stable_text_length(streaming_scale, finished=False) == len("Costs ")
    assert stable_text_length("Hello world!", finished=False) == len("Hello world!")


def test_lead_silence_trimmer_respects_160ms_budget_and_20ms_preroll() -> None:
    budget_samples = int(DOTS_SAMPLE_RATE_HZ * 160 / 1000)
    trimmer = LeadSilenceTrimmer(
        budget_samples=budget_samples, sample_rate_hz=DOTS_SAMPLE_RATE_HZ
    )
    silent_patch = torch.zeros(int(DOTS_SAMPLE_RATE_HZ * 0.16), dtype=torch.float32)
    assert trimmer.trim(silent_patch) is None
    assert trimmer.trimmed_samples == silent_patch.numel()
    voiced_patch = torch.zeros(int(DOTS_SAMPLE_RATE_HZ * 0.16), dtype=torch.float32)
    voiced_patch[2400:] = 0.2
    out = trimmer.trim(voiced_patch)
    assert out is not None
    assert out.numel() == voiced_patch.numel()
    assert trimmer.is_voiced

    trimmer_partial = LeadSilenceTrimmer(
        budget_samples=budget_samples, sample_rate_hz=DOTS_SAMPLE_RATE_HZ
    )
    onset_patch = torch.zeros(int(DOTS_SAMPLE_RATE_HZ * 0.16), dtype=torch.float32)
    onset_patch[3000:] = 0.2
    trimmed = trimmer_partial.trim(onset_patch)
    assert trimmed is not None
    expected_cut = 3000 - DOTS_SAMPLE_RATE_HZ // 50
    assert trimmed.numel() == onset_patch.numel() - expected_cut


def test_silent_patch_crosses_remaining_trim_budget() -> None:
    trimmer = LeadSilenceTrimmer(budget_samples=120)
    silent_patch = torch.zeros(80)
    assert trimmer.trim(silent_patch) is None
    assert torch.equal(trimmer.trim(silent_patch), torch.zeros(40))
    assert trimmer.trimmed_samples == 120 and not trimmer.is_voiced
    assert torch.equal(trimmer.trim(silent_patch), silent_patch)
    assert not trimmer.is_voiced
    assert torch.equal(trimmer.trim(torch.ones(80)), torch.ones(80))
    assert trimmer.is_voiced


def test_decode_config_bounds_speech_grace_frames() -> None:
    config = AmphionLiveDecodeConfig(yield_speech_grace_frames=20)
    assert config.to_override_dict()["yield_speech_grace_frames"] == 20
    with pytest.raises(ValueError, match="yield_speech_grace_frames"):
        AmphionLiveDecodeConfig(yield_speech_grace_frames=21)


def require_model_dir(env_name: str) -> Path:
    raw = os.environ.get(env_name, "")
    if not raw or not Path(raw).is_dir():
        pytest.skip(
            f"Set {env_name} to an existing model directory to run GPU parity tests"
        )
    else:
        return Path(raw)


def engine_pool_counts(backend: NativeDotsTalkerBackend) -> tuple[int, int, int, int]:
    """Free KV tokens, request slots, flow tail slots, and vocoder slots of the shared engine."""
    scheduler = backend.scheduler
    return (
        int(scheduler.token_to_kv_pool_allocator.available_size()),
        len(scheduler.req_to_token_pool.free_slots),
        len(backend.engine_model.flow.batched_tail.free_slots),
        len(backend.vocoder_pool.free_slots),
    )


class SpawnTarget(Protocol):
    def __call__(self, model_path_raw: str) -> None:
        pass


def run_in_spawned_process(
    target: SpawnTarget,
    model_path_raw: str,
    *,
    timeout_seconds: int = 300,
) -> None:
    """Run one SGLang engine test body in its own spawned OS process."""
    process = multiprocessing.get_context("spawn").Process(
        target=target, args=(model_path_raw,)
    )
    process.start()
    try:
        process.join(timeout_seconds)
    finally:
        if process.is_alive():
            process.kill()
            process.join()
        else:
            pass
    assert process.exitcode == 0


@torch.inference_mode()
def run_released_base_smoke_check(base_dir_raw: str) -> None:
    """Verify released standalone dots.tts base weights load via the shared engine."""
    logging.basicConfig(level=logging.INFO)
    released_backend = NativeDotsTalkerBackend(
        base_dir_raw,
        device="cuda",
        dtype=torch.bfloat16,
        max_open_sessions=2,
        ode_steps=10,
        enable_cuda_graph=False,
    )
    try:
        assert released_backend.model_vocab_size >= 151672
    finally:
        released_backend.shutdown()


def check_seeded_acoustic_parity(
    backend: NativeDotsTalkerBackend, worker: AsyncTalkerBackend
) -> None:
    """Replay the native reply's hidden rows on an independently seeded flow slot."""
    seed = 1234
    flow: DotsTTSFlowHead = backend.engine_model.flow
    codec: DotsAudioCodec = backend.codec
    hidden_rows: list[torch.Tensor] = []
    sample_patches = flow.sample_patches

    def record_hidden_rows(
        slots: list[int],
        *,
        hidden_states: torch.Tensor,
        guidance_scales: list[float] | None = None,
        preroll_patches: dict[int, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        hidden_rows.append(hidden_states.detach().clone())
        return sample_patches(
            slots,
            hidden_states=hidden_states,
            guidance_scales=guidance_scales,
            preroll_patches=preroll_patches,
        )

    worker.open_session("parity", "serena", None, seed=seed)
    pcm_patches: list[bytes] = []
    native_latents: list[torch.Tensor] = []
    vocoder_step = backend.vocoder_pool.step

    def record_vocoder_inputs(
        slot_latents: dict[int, torch.Tensor],
    ) -> dict[int, torch.Tensor]:
        [latent_patch] = slot_latents.values()
        native_latents.append(latent_patch.detach().clone())
        return vocoder_step(slot_latents)

    try:
        with (
            patch.object(backend, "initial_silence_patches", ()),
            patch.object(backend, "lead_trim_samples", 0),
            patch.object(flow, "sample_patches", record_hidden_rows),
            patch.object(backend.vocoder_pool, "step", record_vocoder_inputs),
        ):
            for frame_index in range(12):
                frame_input = TalkerFrameInput(
                    frame_index=frame_index,
                    reply_id=1,
                    reply_started=frame_index == 0,
                    reply_text="Good morning, here are three quick updates.",
                    speech_delay_frames=0,
                )
                step_output = worker.step_session("parity", frame_input)
                pcm_patches.extend(step_output.pcm_patches)
            terminal = worker.step_session(
                "parity", TalkerFrameInput(frame_index=12, eos=True)
            )
            assert terminal.reply_done_reason == "eos"
            pcm_patches.extend(terminal.pcm_patches)
    finally:
        worker.close_session("parity")
    torch.cuda.synchronize()

    assert len(native_latents) == len(hidden_rows) > 1
    reference_state, prompt_embeddings = flow.new_batched_request(
        prompt_latents=None,
        speaker_embedding=backend.voice_cache.get_speaker_embedding("serena"),
        speaker_scale=backend.speaker_scale,
        rng=seed,
    )
    assert prompt_embeddings is None
    reference_latents: list[torch.Tensor] = []
    try:
        for hidden_states, native_latent in zip(
            hidden_rows, native_latents, strict=True
        ):
            [reference_step] = flow.decode_batch(
                [reference_state],
                hidden_states=hidden_states,
                num_steps=[backend.ode_steps],
                ode_methods=["euler"],
                guidance_scales=[backend.guidance_scale],
                eos_thresholds=[backend.eos_threshold],
                append_hidden=True,
            )
            flow.resolve_batched_eos()
            reference_latent = reference_step.latent_patch.float().clone()
            torch.testing.assert_close(native_latent, reference_latent)
            reference_latents.append(reference_latent)
    finally:
        flow.release_request(reference_state)

    latents = torch.cat(reference_latents, dim=1)
    reference_waveform = codec.inference.decode_latents(latents).reshape(-1).cpu()
    stable_frames = latents.shape[1] - backend.vocoder_pool.lookahead
    stable_samples = stable_frames * codec.hop_size
    assert stable_samples > 0
    reference_pcm = (
        reference_waveform[:stable_samples].clamp(-1, 1) * PCM16_OUTPUT_SCALE
    ).to(torch.int16)
    native_pcm = torch.frombuffer(bytearray(b"".join(pcm_patches)), dtype=torch.int16)
    assert native_pcm.shape == reference_pcm.shape
    reference_power = reference_pcm.float().square().mean()
    error_power = (native_pcm.float() - reference_pcm.float()).square().mean()
    assert reference_power > 0 and error_power <= reference_power * 1e-6


@torch.inference_mode()
def run_native_dots_gpu_suite(model_dir_raw: str) -> None:
    """Verify seeded acoustic parity, cloning, yield recovery, and N=1..8 batched replies."""
    logging.basicConfig(level=logging.INFO)
    backend = NativeDotsTalkerBackend(
        model_dir_raw,
        device="cuda",
        dtype=torch.bfloat16,
        max_open_sessions=8,
        ode_steps=10,
        enable_cuda_graph=True,
    )
    worker = AsyncTalkerBackend(
        backend, cuda_device=backend.device, eos_drain_timeout_seconds=120
    )
    try:
        worker.warmup()
        check_seeded_acoustic_parity(backend, worker)

        # 2. Zero-shot voice cloning: named voices + arbitrary 5s PCM16 sample.
        speaker_embeddings: dict[str, torch.Tensor] = {}
        for voice_name in ("serena", "vivian", "sohee", "ono_anna", "ryan"):
            speaker_embedding = backend.voice_cache.get_speaker_embedding(voice_name)
            assert speaker_embedding.shape == (1, 512)
            speaker_embeddings[voice_name] = speaker_embedding
        assert (
            cosine_similarity_flat(
                speaker_embeddings["serena"], speaker_embeddings["ryan"]
            )
            < 0.99
        )

        sample_rate_16k = 16000
        t_axis = (
            torch.arange(sample_rate_16k * 5, dtype=torch.float32) / sample_rate_16k
        )
        synthetic_voice = 0.15 * torch.sin(
            2.0 * math.pi * 190.0 * t_axis
        ) + 0.08 * torch.sin(2.0 * math.pi * 380.0 * t_axis)
        clone_pcm16 = (synthetic_voice.numpy() * 32767.0).astype("<i2").tobytes()
        with patch.object(
            backend.codec,
            "encode_speaker_waveform",
            wraps=backend.codec.encode_speaker_waveform,
        ) as encode_speaker:
            clone_first = backend.voice_cache.get_speaker_embedding(
                "custom", voice_sample_pcm16=clone_pcm16
            )
            clone_cached = backend.voice_cache.get_speaker_embedding(
                "custom", voice_sample_pcm16=clone_pcm16
            )
            encode_speaker.assert_called_once()
        assert torch.equal(clone_first, clone_cached)
        assert clone_first.shape == (1, 512)

        # 3. Instant yield abort returns every engine and vocoder resource.
        baseline_counts = engine_pool_counts(backend)
        worker.open_session("yield-s", "serena", None)
        long_text = "This is a long sentence that should be interrupted immediately when the user speaks."
        synthesized = threading.Event()
        aborted = threading.Event()
        step = backend.vocoder_pool.step
        abort = backend.abort_session

        def signal_step(
            slot_latents: dict[int, torch.Tensor]
        ) -> dict[int, torch.Tensor]:
            audio = step(slot_latents)
            synthesized.set()
            return audio

        def signal_abort(session_key: str) -> None:
            abort(session_key)
            aborted.set()

        with (
            patch.object(backend.vocoder_pool, "step", signal_step),
            patch.object(backend, "abort_session", signal_abort),
        ):
            worker.step_session(
                "yield-s",
                TalkerFrameInput(
                    frame_index=0,
                    reply_id=1,
                    reply_started=True,
                    reply_text=long_text,
                ),
            )
            assert synthesized.wait(timeout=30)
            assert engine_pool_counts(backend) != baseline_counts
            yield_out = worker.step_session(
                "yield-s",
                TalkerFrameInput(
                    frame_index=10,
                    reply_id=1,
                    yield_fired=True,
                    yield_prob=0.95,
                ),
            )
            assert yield_out.reply_done_reason == "yield"
            assert yield_out.pcm_patches == []
            assert aborted.wait(timeout=30)
            assert engine_pool_counts(backend) == baseline_counts
        worker.close_session("yield-s")

        # 4. Multi-session batches (N=1, 2, 4, 8) finish on EOS and return every resource.
        sample_text = "Good morning, here are three quick updates."
        for concurrency in (1, 2, 4, 8):
            session_keys = [
                f"scale-{concurrency}-{index}" for index in range(concurrency)
            ]
            for session_key in session_keys:
                worker.open_session(session_key, "serena", None)
            outputs = worker.enqueue_frames(
                [
                    (
                        key,
                        TalkerFrameInput(
                            frame_index=0,
                            reply_id=1,
                            reply_started=True,
                            reply_text=sample_text,
                            reply_finished=True,
                            eos=True,
                        ),
                    )
                    for key in session_keys
                ],
                cancel_event=None,
            )
            for session_key in session_keys:
                worker.close_session(session_key)
            assert [output.reply_done_reason for output in outputs] == [
                "eos"
            ] * concurrency
            assert engine_pool_counts(backend) == baseline_counts
            assert backend.output_sample_rate_hz == DOTS_SAMPLE_RATE_HZ
            for output in outputs:
                pcm_bytes = b"".join(output.pcm_patches)
                waveform = (
                    torch.frombuffer(bytearray(pcm_bytes), dtype=torch.int16).float()
                    / 32768.0
                )
                assert waveform.numel() > DOTS_SAMPLE_RATE_HZ // 2
                assert float(waveform.square().mean().sqrt()) > 0.01
    finally:
        worker.shutdown()


@pytest.mark.accelerator
@pytest.mark.benchmark
@pytest.mark.serial
def test_native_dots_gpu_parity_cloning_yield_and_scaling() -> None:
    """Verify engine loading, voice cloning, instant yield resource recovery, and N=1..8 batched replies on the shared dots.tts engine."""
    require_cuda()
    model_dir = require_model_dir("AMPHIONLIVE_TALKER_MODEL_DIR")

    # 1. Released dots.tts base weights also load through the shared engine if provided.
    base_dir_raw = os.environ.get("DOTS_TTS_BASE_DIR", "")
    if base_dir_raw and Path(base_dir_raw).is_dir():
        run_in_spawned_process(run_released_base_smoke_check, base_dir_raw)
    else:
        pass
    run_in_spawned_process(run_native_dots_gpu_suite, str(model_dir))


class SlowFakeTurn:
    def __init__(self, reply_id: int, total_patches: int) -> None:
        self.reply_id: int = reply_id
        self.total_patches: int = total_patches
        self.emitted_patches: int = 0
        self.text: str = ""
        self.text_finished: bool = False


class SlowFakeSteppableBackend:
    """Deterministic fake backend for testing AsyncTalkerBackend concurrency and lifecycle."""

    def __init__(
        self,
        *,
        patches_per_reply: int = 3,
        step_gate: threading.Event | None = None,
        step_started: threading.Event | None = None,
        playout_end_frame_override: int | None = None,
    ) -> None:
        self.device: torch.device = torch.device("cpu")
        self.reply_synthesized: threading.Event = threading.Event()
        self.turn_aborted: threading.Event = threading.Event()
        self.empty_reply_ingested: threading.Event = threading.Event()
        self.output_sample_rate_hz: int = DOTS_SAMPLE_RATE_HZ
        self.patches_per_reply: int = patches_per_reply
        self.step_gate: threading.Event | None = step_gate
        self.step_started: threading.Event | None = step_started
        self.playout_end_frame_override: int | None = playout_end_frame_override
        self.sessions: dict[str, SlowFakeTurn | None] = {}
        self.abort_count: int = 0
        self.step_count: int = 0
        self.warmup_thread_ident: int | None = None
        self.is_shut_down: bool = False

    def open_session(
        self,
        session_key: str,
        voice: str,
        voice_sample_pcm16: bytes | str | None,
        *,
        eos_threshold: float | None = None,
        seed: int | None = None,
    ) -> None:
        self.sessions[session_key] = None

    def abort_session(self, session_key: str) -> None:
        self.abort_count += 1
        self.turn_aborted.set()
        if session_key in self.sessions:
            self.sessions[session_key] = None
        else:
            pass

    def close_session(self, session_key: str) -> None:
        self.sessions.pop(session_key, None)

    def usage_bytes(self, session_key: str) -> int:
        turn = self.sessions.get(session_key)
        return 1024 if turn is not None else 0

    def has_active_turn(self, session_key: str) -> bool:
        return self.sessions.get(session_key) is not None

    def warmup(self) -> None:
        self.warmup_thread_ident = threading.get_ident()

    def shutdown(self) -> None:
        self.is_shut_down = True

    def ingest_session_frame(
        self, session_key: str, frame_input: TalkerFrameInput
    ) -> None:
        if session_key not in self.sessions:
            return
        else:
            pass
        if frame_input.reply_started and frame_input.reply_id is not None:
            self.sessions[session_key] = SlowFakeTurn(
                reply_id=frame_input.reply_id,
                total_patches=self.patches_per_reply,
            )
        else:
            pass
        turn = self.sessions.get(session_key)
        if turn is not None and (
            frame_input.reply_id is None or frame_input.reply_id == turn.reply_id
        ):
            if frame_input.reply_text:
                turn.text = frame_input.reply_text
            elif frame_input.reply_text_delta:
                turn.text += frame_input.reply_text_delta
            else:
                pass
            if frame_input.reply_finished:
                turn.text_finished = True
                if turn.emitted_patches == 0 and not turn.text.strip():
                    self.sessions[session_key] = None
                    self.empty_reply_ingested.set()
                else:
                    pass
            else:
                pass
        else:
            pass
        return None

    def step_ready_sessions(
        self,
        session_horizons: list[tuple[str, int, int]],
        *,
        force_drain_sessions: set[str] | None = None,
    ) -> dict[str, TalkerStepOutput]:
        drain_keys = force_drain_sessions if force_drain_sessions is not None else set()
        results: dict[str, TalkerStepOutput] = {}
        for session_key, _, _ in session_horizons:
            turn = self.sessions.get(session_key)
            if turn is None:
                continue
            else:
                pass
            if session_key in drain_keys:
                turn.text_finished = True
            else:
                pass
            if not turn.text.strip():
                if turn.text_finished:
                    self.sessions[session_key] = None
                else:
                    pass
                continue
            else:
                pass
            if self.step_started is not None:
                self.step_started.set()
            else:
                pass
            if self.step_gate is not None:
                assert self.step_gate.wait(timeout=10)
            else:
                pass
            self.step_count += 1
            turn.emitted_patches += 1
            patch_bytes = bytes(
                [(turn.reply_id * 16 + turn.emitted_patches) & 0xFF] * 320
            )
            done_reason: str | None = None
            done_reply_id: int | None = None
            if turn.text_finished and turn.emitted_patches >= turn.total_patches:
                done_reason = "eos"
                done_reply_id = turn.reply_id
                self.sessions[session_key] = None
                self.reply_synthesized.set()
            else:
                pass
            results[session_key] = TalkerStepOutput(
                pcm_patches=[patch_bytes],
                reply_done_reason=done_reason,
                reply_done_reply_id=done_reply_id,
                playout_end_frame=self.playout_end_frame_override,
                micro_timings={
                    "dots_engine_ms": 3.5,
                    "vocoder_ms": 0.5,
                    "talker_step_ms": 4.0,
                },
            )
        return results


def wait_for_synthesized_reply(
    inner: SlowFakeSteppableBackend, backend: AsyncTalkerBackend
) -> None:
    assert inner.reply_synthesized.wait(timeout=5)
    # note (yutong): the synchronous warmup runs after the worker publishes the patch.
    backend.warmup()
    inner.reply_synthesized.clear()


def make_talker_append(
    identity: SessionIdentity,
    frame_index: int,
    data: JsonObject,
    *,
    eos: bool = False,
) -> tuple[TimedChunk, StagePayload, SessionContext, list[TimedChunk]]:
    emitted: list[TimedChunk] = []
    chunk = TimedChunk(
        "text",
        float(frame_index * 80),
        80.0,
        frame_index,
        dict(data),
        format=AMPHIONLIVE_OUTPUT_FORMAT,
        eos=eos,
        turn=0,
    )
    payload = StagePayload(
        request_id=f"{identity.id}-{frame_index}",
        request=OmniRequest(inputs=None, params={}),
        data=data,
    )
    context = SessionContext(
        session_identity=identity,
        cancelled=threading.Event(),
        emit=emitted.append,
    )
    return chunk, payload, context, emitted


def test_async_talker_nonblocking_and_tail_drain_lifecycle() -> None:
    step_gate = threading.Event()
    step_started = threading.Event()
    inner = SlowFakeSteppableBackend(
        patches_per_reply=3, step_gate=step_gate, step_started=step_started
    )
    backend = AsyncTalkerBackend(inner, run_ahead_ms=1000)
    hooks = TalkerHooks(backend)
    identity = SessionIdentity(id="async-tail-session")
    try:
        backend.warmup()
        assert inner.warmup_thread_ident == backend.worker_thread.ident
        assert inner.warmup_thread_ident != threading.get_ident()
        hooks.open(identity, OmniRequest(inputs=None, params={"voice": "serena"}))

        c0, p0, ctx0, e0 = make_talker_append(
            identity,
            0,
            {
                "frame_index": 0,
                "reply_id": 1,
                "reply_started": True,
                "reply_text_delta": "Hello ",
                "reply_text": "Hello ",
                "reply_finished": False,
            },
        )
        hooks.append(c0, p0, ctx0)
        assert step_started.wait(timeout=2.0)
        assert e0[0].payload["reply_finished"] is False

        c1, p1, ctx1, e1 = make_talker_append(
            identity,
            1,
            {
                "frame_index": 1,
                "reply_id": 1,
                "reply_started": False,
                "reply_text_delta": "world.",
                "reply_text": "Hello world.",
                "reply_finished": True,
                "reply_done_reason": "eos",
            },
        )
        hooks.append(c1, p1, ctx1)
        assert e1[0].payload["reply_finished"] is False
        assert e1[0].payload["reply_done_reason"] is None

        step_gate.set()
        wait_for_synthesized_reply(inner, backend)
        chunk, payload, context, emitted = make_talker_append(
            identity, 2, {"frame_index": 2}
        )
        hooks.append(chunk, payload, context)
        finish_payload = emitted[0].payload
        assert isinstance(finish_payload, dict)
        assert finish_payload["reply_finished"] is True
        assert finish_payload["talker_speaking"] is True
        assert len(finish_payload["pcm_patches"]) == 3
        assert finish_payload["reply_id"] == 1
        assert finish_payload["reply_text"] == "Hello world."
        assert finish_payload["reply_done_reason"] == "eos"
    finally:
        step_gate.set()
        hooks.close(identity)
        backend.shutdown()


def test_async_talker_yield_drops_inflight_patches() -> None:
    step_gate = threading.Event()
    step_started = threading.Event()
    inner = SlowFakeSteppableBackend(
        patches_per_reply=3, step_gate=step_gate, step_started=step_started
    )
    backend = AsyncTalkerBackend(inner, run_ahead_ms=1000)
    hooks = TalkerHooks(backend)
    identity = SessionIdentity(id="async-yield-session")
    try:
        hooks.open(identity, OmniRequest(inputs=None, params={"voice": "serena"}))
        c0, p0, ctx0, _ = make_talker_append(
            identity,
            0,
            {
                "frame_index": 0,
                "reply_id": 1,
                "reply_started": True,
                "reply_text_delta": "Interrupt me ",
                "reply_text": "Interrupt me ",
                "reply_finished": False,
            },
        )
        hooks.append(c0, p0, ctx0)
        assert step_started.wait(timeout=2.0)

        c1, p1, ctx1, e1 = make_talker_append(
            identity,
            1,
            {
                "frame_index": 1,
                "reply_id": 1,
                "reply_started": False,
                "reply_text_delta": "",
                "reply_text": "Interrupt me ",
                "reply_finished": True,
                "yield_fired": True,
                "yield_prob": 0.95,
            },
        )
        hooks.append(c1, p1, ctx1)
        assert e1[0].payload["yield_fired"] is True
        assert e1[0].payload["reply_finished"] is True
        assert e1[0].payload["reply_done_reason"] == "yield"
        assert e1[0].payload["pcm_patches"] == []

        step_gate.set()
        assert inner.turn_aborted.wait(timeout=5)
        c2, p2, ctx2, e2 = make_talker_append(
            identity,
            2,
            {
                "frame_index": 2,
                "reply_id": None,
                "reply_started": False,
                "reply_text_delta": "",
                "reply_text": "",
                "reply_finished": False,
            },
        )
        hooks.append(c2, p2, ctx2)
        assert e2[0].payload["pcm_patches"] == []
        assert e2[0].payload["reply_finished"] is False
    finally:
        step_gate.set()
        hooks.close(identity)
        backend.shutdown()


def test_async_talker_new_reply_preempts_previous_tail() -> None:
    step_gate = threading.Event()
    step_started = threading.Event()
    inner = SlowFakeSteppableBackend(
        patches_per_reply=2, step_gate=step_gate, step_started=step_started
    )
    backend = AsyncTalkerBackend(inner, run_ahead_ms=1000)
    hooks = TalkerHooks(backend)
    identity = SessionIdentity(id="async-preempt-session")
    try:
        hooks.open(identity, OmniRequest(inputs=None, params={"voice": "serena"}))
        c0, p0, ctx0, _ = make_talker_append(
            identity,
            0,
            {
                "frame_index": 0,
                "reply_id": 1,
                "reply_started": True,
                "reply_text": "First reply.",
                "reply_finished": True,
                "reply_done_reason": "eos",
            },
        )
        hooks.append(c0, p0, ctx0)
        assert step_started.wait(timeout=2.0)

        c1, p1, ctx1, e1 = make_talker_append(
            identity,
            1,
            {
                "frame_index": 1,
                "reply_id": 2,
                "reply_started": True,
                "reply_text": "Second reply.",
                "reply_finished": True,
                "reply_done_reason": "eos",
            },
        )
        hooks.append(c1, p1, ctx1)
        assert e1[0].payload["previous_reply_finished"] is True
        assert e1[0].payload["previous_reply_id"] == 1
        assert e1[0].payload["previous_reply_text"] == "First reply."
        assert e1[0].payload["previous_reply_done_reason"] == "eos"
        assert e1[0].payload["reply_started"] is True
        assert e1[0].payload["reply_id"] == 2
        assert e1[0].payload["pcm_patches"] == []

        step_gate.set()
        wait_for_synthesized_reply(inner, backend)
        chunk, payload, context, emitted = make_talker_append(
            identity, 2, {"frame_index": 2}
        )
        hooks.append(chunk, payload, context)
        reply2_done = emitted[0].payload
        assert isinstance(reply2_done, dict)
        assert reply2_done["reply_finished"] is True
        reply2_patches = reply2_done["pcm_patches"]
        assert reply2_done["reply_id"] == 2
        assert reply2_done["reply_text"] == "Second reply."
        assert len(reply2_patches) == 2
        for patch in reply2_patches:
            assert (patch[0] >> 4) == 2
    finally:
        step_gate.set()
        hooks.close(identity)
        backend.shutdown()


@pytest.mark.parametrize("during_playout", [False, True])
def test_async_talker_empty_replacement_stops_speaking(during_playout: bool) -> None:
    """An empty replacement left the previous reply speaking on subsequent idle frames."""
    step_gate = threading.Event()
    step_started = threading.Event()
    inner = SlowFakeSteppableBackend(
        patches_per_reply=1,
        step_gate=step_gate,
        step_started=step_started,
        playout_end_frame_override=8,
    )
    backend = AsyncTalkerBackend(inner)
    session_key = "empty-replacement"
    try:
        backend.open_session(session_key, "serena", None)
        first = backend.step_session(
            session_key,
            TalkerFrameInput(
                frame_index=0,
                reply_id=1,
                reply_started=True,
                reply_text="First reply.",
                reply_finished=True,
            ),
        )
        assert first.talker_speaking
        assert step_started.wait(timeout=5)
        if during_playout:
            step_gate.set()
            wait_for_synthesized_reply(inner, backend)
            playing = backend.step_session(session_key, TalkerFrameInput(frame_index=1))
            assert playing.pcm_patches and playing.talker_speaking
        else:
            pass
        replacement = backend.step_session(
            session_key,
            TalkerFrameInput(
                frame_index=2, reply_id=2, reply_started=True, reply_finished=True
            ),
        )
        assert not replacement.talker_speaking and not replacement.pcm_patches
        step_gate.set()
        assert inner.empty_reply_ingested.wait(timeout=5)
        idle = backend.step_session(session_key, TalkerFrameInput(frame_index=3))
        assert not idle.talker_speaking and not idle.pcm_patches
        assert idle.reply_done_reason is None
        assert idle.micro_timings["dots_engine_ms"] == 0.0
    finally:
        step_gate.set()
        backend.shutdown()


def test_async_talker_replacement_preserves_its_own_eos_drain() -> None:
    """A superseded EOS waiter must not consume the replacement reply's audio."""
    backend = AsyncTalkerBackend(SlowFakeSteppableBackend(patches_per_reply=1))
    session_key = "replaced-drain"
    try:
        backend.open_session(session_key, "serena", None)
        previous, replacement = backend.enqueue_frames(
            [
                (
                    session_key,
                    TalkerFrameInput(
                        frame_index=frame_index,
                        reply_id=reply_id,
                        reply_started=True,
                        reply_text="Hello.",
                        eos=True,
                    ),
                )
                for frame_index, reply_id in enumerate((1, 2))
            ],
            cancel_event=None,
        )
        assert not previous.pcm_patches and previous.reply_done_reason is None
        assert replacement.reply_done_reply_id == 2
        assert replacement.reply_done_reason == "eos"
        assert len(replacement.pcm_patches) == 1
    finally:
        backend.shutdown()


@pytest.mark.parametrize("eos", [False, True])
def test_async_talker_isolates_invalid_frame(eos: bool) -> None:
    inner = SlowFakeSteppableBackend(patches_per_reply=1)
    backend = AsyncTalkerBackend(inner, eos_drain_timeout_seconds=2)
    ingest = inner.ingest_session_frame
    frame = TalkerFrameInput(
        frame_index=0, reply_started=True, reply_id=1, reply_text="Hello.", eos=True
    )

    def ingest_frame(session_key: str, frame_input: TalkerFrameInput) -> None:
        ingest(session_key, frame_input)
        if session_key == "bad":
            raise ValueError("invalid frame")

    try:
        backend.open_session("bad", "serena", None)
        backend.open_session("good", "serena", None)
        with patch.object(inner, "ingest_session_frame", ingest_frame):
            if not eos:
                backend.step_session("bad", TalkerFrameInput(frame_index=0))
                assert inner.turn_aborted.wait(timeout=2)
                backend.warmup()
            with pytest.raises(ValueError, match="invalid frame"):
                backend.step_session("bad", frame)
            assert not inner.has_active_turn("bad")
            assert backend.usage_bytes("bad") == 0
            assert backend.step_session("good", frame).pcm_patches
        backend.close_session("bad")
        backend.open_session("bad", "serena", None)
        assert backend.step_session("bad", frame).pcm_patches
    finally:
        backend.shutdown()


def test_async_talker_discards_superseded_ingest_error() -> None:
    inner = SlowFakeSteppableBackend(patches_per_reply=1)
    backend = AsyncTalkerBackend(inner)
    started = threading.Event()
    release = threading.Event()
    ingest = inner.ingest_session_frame

    def ingest_frame(session_key: str, frame_input: TalkerFrameInput) -> None:
        if frame_input.reply_id == 1:
            started.set()
            assert release.wait(timeout=5)
            raise ValueError("superseded frame")
        ingest(session_key, frame_input)

    try:
        backend.open_session("session", "serena", None)
        with patch.object(inner, "ingest_session_frame", ingest_frame):
            backend.step_session(
                "session",
                TalkerFrameInput(frame_index=0, reply_started=True, reply_id=1),
            )
            assert started.wait(timeout=2)
            backend.abort_session("session")
            release.set()
            output = backend.step_session(
                "session",
                TalkerFrameInput(
                    frame_index=1,
                    reply_started=True,
                    reply_id=2,
                    reply_text="Hello.",
                    eos=True,
                ),
            )
            assert output.reply_done_reply_id == 2 and output.pcm_patches
    finally:
        release.set()
        backend.shutdown()


def test_native_talker_excludes_invalid_text_from_shared_batch() -> None:
    backend = object.__new__(NativeDotsTalkerBackend)
    backend.next_turn_index = 0
    backend.lead_trim_samples = 0
    backend.max_patches = 2
    backend.use_number_words = False
    backend.sessions = {}
    failure = ValueError("invalid text")
    backend.tokenizer = Mock(
        side_effect=[failure, {"input_ids": [5], "offset_mapping": [(0, 4)]}]
    )
    embedding = torch.ones(1, 8)
    for key in ("bad", "good"):
        turn = backend.allocate_turn(1, 0, embedding)
        turn.text = key
        turn.text_finished = True
        backend.sessions[key] = native_talker.DotsSessionState(
            session_key=key,
            eos_threshold=0.5,
            seed=None,
            speaker_embedding=embedding,
            active_turn=turn,
        )
    with patch.object(backend, "execute_planned_batch", return_value=[]) as execute:
        results = backend.step_ready_sessions([("bad", 0, 0), ("good", 0, 0)])
    assert results["bad"] is failure
    assert isinstance(results["good"], TalkerStepOutput)
    execute.assert_called_once()
    [plan] = execute.call_args.args[0]
    assert plan.session_state.session_key == "good"


@pytest.mark.parametrize("cleanup_fails", [False, True])
def test_async_talker_shared_batch_failure_is_fatal(cleanup_fails: bool) -> None:
    released_sessions: list[str] = []

    class FailingBatchBackend(SlowFakeSteppableBackend):
        shutdown_count = 0

        def shutdown(self) -> None:
            self.shutdown_count += 1
            super().shutdown()
            for session_key in list(self.sessions):
                assert self.has_active_turn(session_key)
                self.close_session(session_key)
                released_sessions.append(session_key)
            if cleanup_fails:
                raise RuntimeError("cleanup failed")
            else:
                pass

    inner = FailingBatchBackend()
    backend = AsyncTalkerBackend(inner, eos_drain_timeout_seconds=2)
    frame = TalkerFrameInput(
        frame_index=0, eos=True, reply_started=True, reply_id=1, reply_text="hello"
    )
    failure = ValueError("shared batch failed")
    batches: list[list[tuple[str, int, int]]] = []

    def fail_batch(
        session_horizons: list[tuple[str, int, int]],
        *,
        force_drain_sessions: set[str] | None = None,
    ) -> dict[str, TalkerStepOutput]:
        if session_horizons:
            batches.append(session_horizons)
            raise failure
        else:
            return {}

    try:
        backend.open_session("first", "serena", None)
        backend.open_session("second", "serena", None)
        with patch.object(inner, "step_ready_sessions", fail_batch):
            with pytest.raises(RuntimeError, match="worker thread failed") as caught:
                backend.enqueue_frames(
                    [("first", frame), ("second", frame)], cancel_event=None
                )
        assert caught.value.__cause__ is failure
        assert len(batches) == 1 and len(batches[0]) == 2
        with pytest.raises(RuntimeError, match="worker thread failed"):
            backend.warmup()
    finally:
        backend.shutdown()
    backend.shutdown()
    assert not backend.worker_thread.is_alive()
    assert backend.worker_error is failure
    assert inner.shutdown_count == 1
    assert released_sessions == ["first", "second"]


def test_async_talker_eos_drain_and_empty_reply() -> None:
    inner = SlowFakeSteppableBackend(patches_per_reply=2)
    backend = AsyncTalkerBackend(inner, run_ahead_ms=1000)
    hooks = TalkerHooks(backend)
    identity = SessionIdentity(id="async-eos-empty-session")
    try:
        hooks.open(identity, OmniRequest(inputs=None, params={"voice": "serena"}))

        c0, p0, ctx0, e0 = make_talker_append(
            identity,
            0,
            {
                "frame_index": 0,
                "reply_id": 1,
                "reply_started": True,
                "reply_text": "",
                "reply_finished": True,
                "reply_done_reason": "tool_call",
                "tool_calls": [{"name": "lookup", "arguments": {}}],
            },
        )
        hooks.append(c0, p0, ctx0)
        assert e0[0].payload["reply_finished"] is True
        assert e0[0].payload["reply_done_reason"] == "tool_call"
        assert e0[0].payload["pcm_patches"] == []

        assert inner.empty_reply_ingested.wait(timeout=5)
        c1, p1, ctx1, e1 = make_talker_append(
            identity,
            1,
            {
                "frame_index": 1,
                "reply_id": None,
                "reply_started": False,
                "reply_finished": False,
            },
        )
        hooks.append(c1, p1, ctx1)
        assert e1[0].payload["reply_finished"] is False

        c2, p2, ctx2, _ = make_talker_append(
            identity,
            2,
            {
                "frame_index": 2,
                "reply_id": 2,
                "reply_started": True,
                "reply_text": "Final answer.",
                "reply_finished": True,
                "reply_done_reason": "eos",
            },
        )
        hooks.append(c2, p2, ctx2)

        c3, p3, ctx3, e3 = make_talker_append(
            identity,
            3,
            {
                "frame_index": 3,
                "reply_id": None,
                "reply_started": False,
                "reply_finished": False,
            },
            eos=True,
        )
        hooks.append(c3, p3, ctx3)
        assert e3[-1].payload["reply_finished"] is True
        assert e3[-1].payload["reply_id"] == 2
        assert e3[-1].payload["reply_text"] == "Final answer."
        assert sum(len(packet.payload["pcm_patches"]) for packet in e3) == 2

        idle_id = SessionIdentity(id="async-idle-eos")
        hooks.open(idle_id, OmniRequest(inputs=None, params={"voice": "serena"}))
        ci, pi, ctxi, ei = make_talker_append(
            idle_id,
            0,
            {
                "frame_index": 0,
                "reply_id": None,
                "reply_started": False,
                "reply_finished": False,
            },
            eos=True,
        )
        hooks.append(ci, pi, ctxi)
        assert ei[0].payload["reply_finished"] is False
        hooks.close(idle_id)
    finally:
        hooks.close(identity)
        backend.shutdown()


def run_async_native_dots_gpu_check(model_path_raw: str) -> None:
    """Verify AsyncTalkerBackend worker-thread graph execution and EOS drain on GPU."""
    logging.basicConfig(level=logging.INFO)
    native_backend = NativeDotsTalkerBackend(
        model_path=model_path_raw,
        device="cuda",
        dtype=torch.bfloat16,
        max_open_sessions=2,
        ode_steps=10,
        enable_cuda_graph=True,
    )
    async_backend = AsyncTalkerBackend(
        native_backend,
        run_ahead_ms=1000,
        cuda_device=native_backend.device,
    )
    hooks = TalkerHooks(async_backend)
    identity = SessionIdentity(id="gpu-async-e2e")
    baseline_counts = engine_pool_counts(native_backend)
    try:
        hooks.open(identity, OmniRequest(inputs=None, params={"voice": "serena"}))
        words = ["Hello ", "there, ", "this ", "runs ", "asynchronously."]
        step_started = threading.Event()
        step_gate = threading.Event()
        native_step = native_backend.step_ready_sessions

        def gated_step(
            session_horizons: list[tuple[str, int, int]],
            *,
            force_drain_sessions: set[str] | None = None,
        ) -> dict[str, TalkerStepOutput | ValueError]:
            if session_horizons:
                step_started.set()
                assert step_gate.wait(timeout=10)
            else:
                pass
            return native_step(
                session_horizons, force_drain_sessions=force_drain_sessions
            )

        with patch.object(native_backend, "step_ready_sessions", gated_step):
            try:
                for frame_index, word in enumerate(words):
                    text_finished = frame_index == len(words) - 1
                    chunk, payload, context, emitted = make_talker_append(
                        identity,
                        frame_index,
                        {
                            "frame_index": frame_index,
                            "reply_id": 1,
                            "reply_started": frame_index == 0,
                            "reply_text_delta": word,
                            "reply_text": "".join(words[: frame_index + 1]),
                            "reply_finished": text_finished,
                            "reply_done_reason": "eos" if text_finished else None,
                        },
                    )
                    hooks.append(chunk, payload, context)
                    assert emitted[0].payload["reply_finished"] is False
                    assert emitted[0].payload["pcm_patches"] == []
                    assert step_started.wait(timeout=5)
            finally:
                step_gate.set()
            chunk, payload, context, emitted = make_talker_append(
                identity, len(words), {"frame_index": len(words)}, eos=True
            )
            hooks.append(chunk, payload, context)
            output = emitted[-1].payload
            assert isinstance(output, dict) and output["reply_finished"] is True
            assert output["reply_text"] == "".join(words)
            assert output["reply_done_reason"] == "eos"
            assert (
                sum(
                    len(patch)
                    for packet in emitted
                    for patch in packet.payload["pcm_patches"]
                )
                > 0
            )
        hooks.close(identity)
        assert engine_pool_counts(native_backend) == baseline_counts
    finally:
        hooks.close(identity)
        async_backend.shutdown()
    assert native_backend.is_shut_down


@pytest.mark.accelerator
@pytest.mark.benchmark
@pytest.mark.serial
def test_async_native_dots_gpu_nonblocking_and_eos_drain() -> None:
    require_cuda()
    model_path = require_model_dir("AMPHIONLIVE_TALKER_MODEL_DIR")
    run_in_spawned_process(run_async_native_dots_gpu_check, str(model_path))


def test_async_talker_speaking_tracks_post_im_end_and_run_ahead_playout() -> None:
    """Verify talker_speaking stays True through post-im_end synthesis and run-ahead playout, and drops on yield."""
    inner = SlowFakeSteppableBackend(patches_per_reply=2, playout_end_frame_override=8)
    backend = AsyncTalkerBackend(inner, run_ahead_ms=1000)
    hooks = TalkerHooks(backend)
    identity = SessionIdentity(id="async-speaking-window")
    try:
        hooks.open(identity, OmniRequest(inputs=None, params={"voice": "serena"}))

        # Frame 0: Thinker starts and finishes text immediately; Talker synthesizes in background.
        c0, p0, ctx0, e0 = make_talker_append(
            identity,
            0,
            {
                "frame_index": 0,
                "reply_id": 1,
                "reply_started": True,
                "reply_text": "Short reply.",
                "reply_finished": True,
                "reply_done_reason": "eos",
            },
        )
        hooks.append(c0, p0, ctx0)
        assert e0[0].payload["talker_speaking"] is True

        wait_for_synthesized_reply(inner, backend)

        # Frames 1..7: synthesis finished early (reply_finished=True drains), yet playout runs until frame 8.
        saw_reply_finished = False
        for frame_idx in range(1, 8):
            cf, pf, ctxf, ef = make_talker_append(
                identity,
                frame_idx,
                {
                    "frame_index": frame_idx,
                    "reply_id": None,
                    "reply_started": False,
                    "reply_finished": False,
                },
            )
            hooks.append(cf, pf, ctxf)
            if ef[0].payload["reply_finished"]:
                saw_reply_finished = True
            else:
                pass
            assert ef[0].payload["talker_speaking"] is True
        assert saw_reply_finished is True

        # Frame 8: playout window ends -> talker_speaking flips to False.
        c8, p8, ctx8, e8 = make_talker_append(
            identity,
            8,
            {
                "frame_index": 8,
                "reply_id": None,
                "reply_started": False,
                "reply_finished": False,
            },
        )
        hooks.append(c8, p8, ctx8)
        assert e8[0].payload["talker_speaking"] is False

        # Start reply 2 with playout through frame 20, then barge-in yield at frame 12 -> talker_speaking drops immediately.
        inner.playout_end_frame_override = 20
        c10, p10, ctx10, e10 = make_talker_append(
            identity,
            10,
            {
                "frame_index": 10,
                "reply_id": 2,
                "reply_started": True,
                "reply_text": "Second reply.",
                "reply_finished": True,
                "reply_done_reason": "eos",
            },
        )
        hooks.append(c10, p10, ctx10)
        assert e10[0].payload["talker_speaking"] is True
        wait_for_synthesized_reply(inner, backend)

        c11, p11, ctx11, e11 = make_talker_append(
            identity,
            11,
            {
                "frame_index": 11,
                "reply_id": None,
                "reply_started": False,
                "reply_finished": False,
            },
        )
        hooks.append(c11, p11, ctx11)
        assert e11[0].payload["talker_speaking"] is True

        c12, p12, ctx12, e12 = make_talker_append(
            identity,
            12,
            {
                "frame_index": 12,
                "reply_id": 2,
                "reply_started": False,
                "reply_finished": True,
                "yield_fired": True,
                "yield_prob": 0.9,
            },
        )
        hooks.append(c12, p12, ctx12)
        assert e12[0].payload["talker_speaking"] is False
        assert e12[0].payload["reply_done_reason"] == "yield"

        c13, p13, ctx13, e13 = make_talker_append(
            identity,
            13,
            {
                "frame_index": 13,
                "reply_id": None,
                "reply_started": False,
                "reply_finished": False,
            },
        )
        hooks.append(c13, p13, ctx13)
        assert e13[0].payload["talker_speaking"] is False
    finally:
        hooks.close(identity)
        backend.shutdown()


def test_async_talker_eos_drain_nonblocking_across_sessions() -> None:
    """One session's EOS tail drain blocked every other session's appends behind it."""
    step_gate = threading.Event()
    step_started = threading.Event()
    inner = SlowFakeSteppableBackend(
        patches_per_reply=1, step_gate=step_gate, step_started=step_started
    )
    with patch.object(native_talker, "NativeDotsTalkerBackend", return_value=inner):
        scheduler = create_talker_scheduler("unused", device="cpu", max_open_sessions=4)
    backend = scheduler.talker_backend
    assert isinstance(backend, AsyncTalkerBackend)
    worker = threading.Thread(target=scheduler.start)
    worker.start()
    draining_id = SessionIdentity(id="eos-draining-session")
    streaming_id = SessionIdentity(id="eos-streaming-session")
    cancelled_id = SessionIdentity(id="eos-cancelled-session")

    def submit_operation(
        identity: SessionIdentity,
        request_id: str,
        frame_index: int,
        frame: JsonObject | None = None,
        *,
        eos: bool = False,
    ) -> None:
        if frame is None:
            operation = SessionOperation("open", identity, (TALKER_STAGE,))
        else:
            chunk = TimedChunk(
                "text", frame_index * 80.0, 80.0, frame_index, dict(frame), eos=eos
            )
            operation = SessionOperation("append", identity, (TALKER_STAGE,), chunk)
        request = OmniRequest(
            None, metadata={SESSION_METADATA_KEY: operation.to_dict()}
        )
        payload = StagePayload(request_id, request, frame)
        scheduler.inbox.put(IncomingMessage(request_id, "new_request", payload))

    def receive_result(request_id: str) -> StagePayload:
        while True:
            message = scheduler.outbox.get(timeout=5)
            assert message.request_id == request_id
            if message.type == "stream":
                continue
            else:
                assert message.type == "result", message.data
                assert isinstance(message.data, StagePayload)
                return message.data

    def wait_for_drain(identity: SessionIdentity) -> None:
        with backend.wakeup:
            mailbox = backend.mailboxes[session_key_for(identity)]
            assert backend.wakeup.wait_for(
                lambda: mailbox.eos_drain_requested, timeout=5
            )

    try:
        assert scheduler.max_concurrency > 1
        for identity in (draining_id, streaming_id, cancelled_id):
            submit_operation(identity, identity.id, 0)
            assert receive_result(identity.id).data == {"opened": True}
        submit_operation(
            draining_id,
            "start",
            0,
            {
                "frame_index": 0,
                "reply_id": 1,
                "reply_started": True,
                "reply_text": "Hello.",
                "reply_finished": True,
            },
        )
        receive_result("start")
        assert step_started.wait(timeout=5)
        submit_operation(draining_id, "drain", 1, {"frame_index": 1}, eos=True)
        wait_for_drain(draining_id)
        for frame_index in range(3):
            request_id = f"stream-{frame_index}"
            submit_operation(
                streaming_id,
                request_id,
                frame_index,
                {
                    "frame_index": frame_index,
                    "reply_id": 7,
                    "reply_started": frame_index == 0,
                    "reply_text_delta": "Still here. " if frame_index == 0 else "",
                },
            )
            result = receive_result(request_id).data
            assert isinstance(result, dict) and result["reply_finished"] is False
        submit_operation(cancelled_id, "cancel", 0, {"frame_index": 0}, eos=True)
        wait_for_drain(cancelled_id)
        scheduler.cancel_operation("cancel")
        cancelled = receive_result("cancel").data
        assert isinstance(cancelled, dict) and cancelled["talker_speaking"] is False
        step_gate.set()
        drained = receive_result("drain").data
        assert isinstance(drained, dict) and drained["reply_finished"] is True
        assert drained["reply_id"] == 1 and drained["reply_done_reason"] == "eos"
        assert drained["pcm_patches"]
    finally:
        step_gate.set()
        scheduler.stop()
        worker.join(timeout=5)
    assert not worker.is_alive() and inner.is_shut_down


class MissingVoicesReferenceEncoder(DotsReferenceEncoder):
    """Minimal typed DotsReferenceEncoder stub for empty-voices warmup test."""

    def __init__(self) -> None:
        pass


class EmptyVocoderSlotPool(DotsVocoderSlotPool):
    """Minimal typed vocoder pool stub for empty-voices warmup test."""

    def __init__(self) -> None:
        self.graph_runner = None
        self.incremental = None


def test_native_dots_warmup_skips_missing_default_voice(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Warmup must not crash when voices/ is empty (e.g. HF export without --voices-dir)."""
    empty_voices_dir = tmp_path / "voices"
    empty_voices_dir.mkdir()
    backend = object.__new__(NativeDotsTalkerBackend)
    backend.default_voice = "serena"
    backend.enable_cuda_graph = False
    backend.device = torch.device("cpu")
    backend.voice_cache = AmphionLiveVoiceCache(
        MissingVoicesReferenceEncoder(),
        voices_dir=empty_voices_dir,
    )
    backend.vocoder_pool = EmptyVocoderSlotPool()
    with caplog.at_level(logging.WARNING):
        backend.warmup()
    assert "skipping default speaker warmup" in caplog.text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("共10001", "共一万零一"),
        ("共10010", "共一万零一十"),
        ("共10100", "共一万零一百"),
        ("共100000001", "共一亿零一"),
        ("共2", "共二"),
        ("共2个", "共两个"),
    ],
)
def test_chinese_spoken_numbers(text: str, expected: str) -> None:
    spoken_text, source_offsets = spoken_number_words(text)
    assert spoken_text == expected
    assert source_offsets[-1] == len(text)


def test_failed_engine_batch_skips_result_processing() -> None:
    scheduler = Mock()
    scheduler.run_batch.return_value = FAILED_BATCH_RESULT
    assert OmniScheduler.run_normal_batch(scheduler)
    scheduler.run_batch.assert_called_once_with(
        scheduler.get_next_batch_to_run.return_value
    )
    scheduler.process_batch_result.assert_not_called()


def test_engine_must_be_idle_after_unit_completion() -> None:
    adapter = DotsSessionAdapter(Mock())
    scheduler = Mock()
    scheduler.outbox.empty.return_value = True
    scheduler.run_normal_batch.return_value = True
    payload = StagePayload("completed", OmniRequest(None), {})
    adapter.completed_results[payload.request_id] = DotsUnitResult(
        latent_patches=[], is_preroll=False, eos_reached=True
    )
    with pytest.raises(RuntimeError, match="not idle"):
        adapter.run_units(scheduler, [payload])
    assert not adapter.completed_results


def test_unit_error_releases_unfinished_appends() -> None:
    adapter = DotsSessionAdapter(Mock())
    scheduler = Mock()
    scheduler.outbox.empty.side_effect = [False, True]
    scheduler.outbox.get_nowait.return_value = OutgoingMessage(
        type="error", request_id="failed", data="bad input"
    )
    payload = StagePayload("failed", OmniRequest(None), {})
    with pytest.raises(RuntimeError, match="failed: bad input"):
        adapter.run_units(scheduler, [payload])
    scheduler.abort.assert_called_once_with("failed")


def test_scheduler_stop_closes_open_sessions_and_shuts_down_worker() -> None:
    inner = SlowFakeSteppableBackend()
    backend = AsyncTalkerBackend(inner)
    scheduler = TalkerSessionScheduler(
        TalkerHooks(backend),
        max_open_sessions=1,
        max_concurrency=2,
        max_state_bytes_per_session=4096,
    )
    try:
        scheduler.open_session(SessionIdentity("live"), OmniRequest(None))
        assert inner.sessions
    finally:
        scheduler.stop()
    assert not inner.sessions
    assert inner.is_shut_down
    assert not backend.worker_thread.is_alive()


def test_shutdown_rejects_open_and_warmup_while_worker_is_stopping() -> None:
    """Commands submitted after shutdown began used to wait for a stopped worker."""
    inner = SlowFakeSteppableBackend()
    backend = AsyncTalkerBackend(inner)
    release_shutdown = threading.Event()
    errors: list[RuntimeError] = []

    def submit_commands() -> None:
        try:
            backend.open_session("late", "default", None)
        except RuntimeError as error:
            errors.append(error)
        try:
            backend.warmup()
        except RuntimeError as error:
            errors.append(error)

    with patch.object(inner, "shutdown", side_effect=release_shutdown.wait):
        try:
            with pytest.raises(TimeoutError):
                backend.shutdown(timeout_seconds=0)
            caller = threading.Thread(target=submit_commands, daemon=True)
            caller.start()
            caller.join(timeout=2)
            assert not caller.is_alive()
            assert len(errors) == 2
            assert all("shutdown" in str(error) for error in errors)
        finally:
            release_shutdown.set()
            backend.worker_thread.join(timeout=2)
    backend.shutdown()


def test_worker_shutdown_propagates_inner_error() -> None:
    inner = SlowFakeSteppableBackend()
    backend = AsyncTalkerBackend(inner)
    failure = RuntimeError("failed to release synthesis resources")
    with patch.object(inner, "shutdown", side_effect=failure):
        with pytest.raises(RuntimeError) as raised:
            backend.shutdown()
    assert raised.value is failure
    assert not backend.worker_thread.is_alive()


def test_warmup_failure_shuts_down_backend() -> None:
    inner = SlowFakeSteppableBackend()
    with (
        patch.object(native_talker, "NativeDotsTalkerBackend", return_value=inner),
        patch.object(
            inner, "warmup", side_effect=RuntimeError("speaker warmup failed")
        ),
        pytest.raises(RuntimeError, match="speaker warmup failed"),
    ):
        create_talker_scheduler("unused", device="cpu")
    assert inner.is_shut_down


def test_failed_open_leaves_no_reply_lifecycle() -> None:
    inner = SlowFakeSteppableBackend()
    backend = AsyncTalkerBackend(inner)
    hooks = TalkerHooks(backend)
    identity = SessionIdentity("unavailable-voice")
    try:
        with patch.object(
            inner, "open_session", side_effect=FileNotFoundError("voice not found")
        ):
            with pytest.raises(FileNotFoundError, match="voice not found"):
                hooks.open(identity, OmniRequest(None))
        assert not hooks.lifecycles
        assert not backend.mailboxes
    finally:
        backend.shutdown()


def test_eos_drain_timeout_aborts_inflight_turn() -> None:
    step_started = threading.Event()
    release_step = threading.Event()
    inner = SlowFakeSteppableBackend(step_gate=release_step, step_started=step_started)
    backend = AsyncTalkerBackend(inner, eos_drain_timeout_seconds=0.1)
    hooks = TalkerHooks(backend)
    identity = SessionIdentity("blocked-synthesis")
    try:
        hooks.open(identity, OmniRequest(None))
        hooks.append(
            *make_talker_append(
                identity,
                0,
                {"reply_id": 7, "reply_started": True, "reply_text": "Hello."},
            )[:3]
        )
        assert step_started.wait(timeout=5)
        result = hooks.append(
            *make_talker_append(identity, 1, {"frame_index": 1}, eos=True)[:3]
        )
        assert isinstance(result.data, dict)
        assert result.data["reply_finished"] and result.data["reply_id"] == 7
        assert result.data["reply_done_reason"] == "eos_drain_timeout"
        assert not result.data["pcm_patches"]
        release_step.set()
        assert inner.turn_aborted.wait(timeout=5)
        output = hooks.append(*make_talker_append(identity, 2, {"frame_index": 2})[:3])
        assert isinstance(output.data, dict)
        assert not output.data["pcm_patches"] and not output.data["talker_speaking"]
    finally:
        release_step.set()
        backend.shutdown()


def test_named_voice_cache_tracks_content_and_isolates_models(tmp_path: Path) -> None:
    """Replacing a named WAV must not reuse the previous speaker embedding."""
    reference_path = tmp_path / "speaker_ref.wav"
    reference_path.write_bytes(b"first")
    alias = tmp_path / "alias.wav"
    alias.write_bytes(reference_path.read_bytes())
    codec = Mock(spec=DotsAudioCodec, sample_rate=48000, latent_dim=4, patch_size=4)
    codec.encode_speaker_waveform.side_effect = [torch.ones(1, 8), torch.zeros(1, 8)]
    with (
        closing(DotsReferenceEncoder(codec, model_id="speaker")) as encoder,
        patch.object(
            native_talker, "load_reference_waveform_16k", return_value=torch.zeros(16)
        ) as load_waveform,
    ):
        cache = AmphionLiveVoiceCache(encoder, voices_dir=tmp_path)
        cache.get_speaker_embedding("speaker").zero_()
        cached = cache.get_speaker_embedding(str(alias))
        torch.testing.assert_close(cached, torch.ones(1, 8))
        cached.zero_()
        torch.testing.assert_close(
            cache.get_speaker_embedding("speaker"), torch.ones(1, 8)
        )
        load_waveform.assert_called_once_with(reference_path)
        codec.encode_speaker_waveform.assert_called_once()

        reference_path.write_bytes(b"other")
        torch.testing.assert_close(
            cache.get_speaker_embedding("speaker"), torch.zeros(1, 8)
        )
        other_codec = Mock(
            spec=DotsAudioCodec, sample_rate=48000, latent_dim=4, patch_size=4
        )
        other_codec.encode_speaker_waveform.return_value = torch.ones(1, 8)
        with closing(
            DotsReferenceEncoder(other_codec, model_id="other")
        ) as other_encoder:
            other_cache = AmphionLiveVoiceCache(other_encoder, voices_dir=tmp_path)
            torch.testing.assert_close(
                other_cache.get_speaker_embedding("speaker"), torch.ones(1, 8)
            )


def test_voice_cache_skips_unkeyed_files(tmp_path: Path) -> None:
    (tmp_path / "speaker.wav").touch()
    codec = Mock(spec=DotsAudioCodec, sample_rate=48000, latent_dim=4, patch_size=4)
    codec.encode_speaker_waveform.side_effect = [torch.ones(1, 8), torch.zeros(1, 8)]
    with (
        closing(DotsReferenceEncoder(codec, model_id="speaker")) as encoder,
        patch.object(native_talker, "reference_path_cache_key", return_value=None),
        patch.object(
            native_talker, "load_reference_waveform_16k", return_value=torch.zeros(16)
        ),
    ):
        cache = AmphionLiveVoiceCache(encoder, voices_dir=tmp_path)
        torch.testing.assert_close(
            cache.get_speaker_embedding("speaker"), torch.ones(1, 8)
        )
        torch.testing.assert_close(
            cache.get_speaker_embedding("speaker"), torch.zeros(1, 8)
        )


def test_pcm16_cache_hit_skips_waveform_decoding() -> None:
    codec = Mock(spec=DotsAudioCodec, sample_rate=48000, latent_dim=4, patch_size=4)
    codec.encode_speaker_waveform.return_value = torch.ones(1, 8)
    samples = b"\x00\x10" * 32000
    with (
        closing(DotsReferenceEncoder(codec, model_id="speaker")) as encoder,
        patch.object(
            native_talker,
            "decode_voice_clone_pcm16",
            wraps=native_talker.decode_voice_clone_pcm16,
        ) as decode_sample,
    ):
        cache = AmphionLiveVoiceCache(encoder, voices_dir=None)
        cache.get_speaker_embedding("custom", samples).zero_()
        cached = cache.get_speaker_embedding(
            "custom", base64.b64encode(samples).decode()
        )
        torch.testing.assert_close(cached, torch.ones(1, 8))
        decode_sample.assert_called_once()
        codec.encode_speaker_waveform.assert_called_once()


def create_cpu_talker_scheduler(
    config: AmphionLivePipelineConfig,
) -> TalkerSessionScheduler:
    tmp_path = Path(config.model_path)
    for filename in (
        "model.safetensors",
        "vocoder.safetensors",
        "speaker_encoder.safetensors",
        "latent_stats.pt",
    ):
        (tmp_path / filename).touch()
    tokenizer = Mock(return_value={"input_ids": [5], "offset_mapping": [(0, 5)]})
    tokenizer.get_vocab.return_value = {}
    tokenizer.encode.return_value = [1]
    tokenizer.convert_tokens_to_ids.return_value = 2
    codec = Mock(sample_rate=48000, latent_dim=4, patch_size=4)
    codec.compute_initial_silence_patches.return_value = ()
    vocoder_pool = Mock(device=torch.device("cpu"))
    vocoder_pool.acquire.return_value = 0
    vocoder_pool.slot_bytes.return_value = 1024
    vocoder_pool.step.return_value = {0: torch.ones(8)}
    engine = MagicMock()
    engine.max_total_num_tokens = 128
    engine.model_config.vocab_size = 128
    engine.tp_worker.model_runner.token_to_kv_pool.get_kv_size_bytes.return_value = (
        512,
        512,
    )

    def build_cpu_engine(
        builder: DotsTTSEngineBuilder,
        model_path: str,
        *,
        device: str,
        dtype: str,
        gpu_id: int | None,
        server_args_overrides: Mapping[str, str | int | float | bool],
        total_gpu_memory_fraction: float | None,
    ) -> OmniScheduler[DotsTTSSGLangRequestData]:
        assert builder.max_running_requests == config.max_sessions + 1
        assert server_args_overrides["page_size"] == 1
        assert server_args_overrides["max_total_tokens"] == (
            4096 if config.max_sessions == 1 else 10152
        )
        assert builder.session_adapter_factory is not None
        builder.session_adapter_factory(Mock(), Mock())
        return engine

    with (
        patch.object(native_talker, "load_dots_audio_codec", return_value=codec),
        patch.object(
            native_talker.AutoTokenizer, "from_pretrained", return_value=tokenizer
        ),
        patch.object(native_talker, "DotsVocoderSlotPool", return_value=vocoder_pool),
        patch.object(DotsTTSEngineBuilder, "build", build_cpu_engine),
    ):
        return create_talker_scheduler(
            config.model_path,
            device="cpu",
            warmup_on_start=False,
            **config.stage_factory_kwargs("talker"),
        )


@pytest.mark.parametrize(
    "failure",
    [
        ValueError("bad append"),
        QueueFullError(),
        torch.cuda.OutOfMemoryError("CUDA out of memory"),
    ],
)
def test_dots_batch_failure_isolation(tmp_path: Path, failure: Exception) -> None:
    scheduler = create_cpu_talker_scheduler(
        AmphionLivePipelineConfig(model_path=str(tmp_path), max_sessions=8)
    )
    worker = scheduler.talker_backend
    assert isinstance(worker, AsyncTalkerBackend)
    backend = worker.inner
    assert isinstance(backend, NativeDotsTalkerBackend)
    engine = backend.scheduler
    engine.outbox = Queue()
    engine.run_normal_batch.return_value = False
    pool = backend.vocoder_pool
    slots = [0, 1]
    pool.acquire.side_effect = lambda: slots.pop(0)
    pool.release.side_effect = slots.append
    pool.step.side_effect = lambda patches: {slot: torch.ones(8) for slot in patches}
    batches: list[list[str]] = []

    def complete_units(payloads: list[StagePayload]) -> None:
        if not payloads:
            return
        else:
            batches.append([payload.request_id for payload in payloads])
        for payload in payloads:
            request_id = payload.request_id
            if len(batches) == 2 and payload is payloads[0]:
                engine.outbox.put(
                    OutgoingMessage(type="error", request_id=request_id, data=failure)
                )
            else:
                backend.session_adapter.completed_results[request_id] = DotsUnitResult(
                    latent_patches=[torch.ones(1, 4, 4)],
                    is_preroll=len(batches) == 1,
                    eos_reached=len(batches) >= 3,
                )
                engine.outbox.put(
                    OutgoingMessage(type="result", request_id=request_id, data=payload)
                )

    engine.process_input_requests.side_effect = complete_units
    first = TalkerFrameInput(
        frame_index=0,
        speech_delay_frames=0,
        reply_id=1,
        reply_started=True,
        reply_finished=True,
        reply_text="Hello",
        eos=True,
    )
    try:
        with patch.object(
            backend.voice_cache, "get_speaker_embedding", return_value=torch.ones(1, 8)
        ):
            worker.open_session("bad", "serena", None)
            worker.open_session("good", "serena", None)
            if isinstance(failure, torch.cuda.OutOfMemoryError):
                with pytest.raises(
                    RuntimeError, match="worker thread failed"
                ) as caught:
                    worker.enqueue_frames(
                        [("bad", first), ("good", first)], cancel_event=None
                    )
                assert caught.value.__cause__ is failure
                worker.shutdown()
                assert not worker.worker_thread.is_alive()
                engine.stop.assert_called_once_with()
                assert sorted(slots) == [0, 1]
                return
            else:
                with pytest.raises(type(failure)) as caught:
                    worker.enqueue_frames(
                        [("bad", first), ("good", first)], cancel_event=None
                    )
                assert caught.value is failure
            assert [len(batch) for batch in batches] == [2, 2, 1]
            assert batches[2][0].split(":")[0] == batches[1][1].split(":")[0]
            assert pool.step.call_args_list[1].args[0].keys() == {1}
            assert slots == [0, 1]
            output = worker.step_session("good", TalkerFrameInput(frame_index=1))
            assert len(output.pcm_patches) == 2
            worker.close_session("bad")
            worker.open_session("bad", "serena", None)
            assert worker.step_session("bad", first).pcm_patches
            assert pool.step.call_args.args[0].keys() == {0}
            assert worker.worker_thread.is_alive() and worker.worker_error is None
    finally:
        worker.shutdown()
    engine.stop.assert_called_once_with()


@pytest.mark.parametrize(
    ("threshold", "eos_reached", "expected_reason"),
    [(0.0, True, "eos"), (0.42, False, "max_patches")],
)
def test_native_talker_request_threshold_and_patch_limit(
    tmp_path: Path, threshold: float, eos_reached: bool, expected_reason: str
) -> None:
    """Deployment thresholds reach the flow request; exhausting the patch budget is not EOS."""
    config = AmphionLivePipelineConfig(
        model_path=str(tmp_path),
        decode=AmphionLiveDecodeConfig(eos_threshold=threshold),
    )
    scheduler = create_cpu_talker_scheduler(config)
    assert isinstance(scheduler.talker_backend, AsyncTalkerBackend)
    backend = scheduler.talker_backend.inner
    assert isinstance(backend, NativeDotsTalkerBackend)
    backend.max_patches = 2
    identity = SessionIdentity("limited-reply")
    requests: list[DotsTTSSGLangRequestData] = []

    def synthesize_units(
        engine_scheduler: OmniScheduler[DotsTTSSGLangRequestData],
        payloads: list[StagePayload],
    ) -> dict[str, DotsUnitResult]:
        [payload] = payloads
        operation = SessionOperation.from_dict(
            payload.request.metadata[SESSION_METADATA_KEY]
        )
        assert operation.chunk is not None and backend.session_adapter is not None
        requests.append(
            backend.session_adapter.build(
                operation.session_identity, operation.chunk, payload
            )
        )
        return {
            payload.request_id: DotsUnitResult(
                latent_patches=[torch.ones(1, 4, 4)],
                is_preroll=False,
                eos_reached=requests[-1].check_eos and eos_reached,
            )
        }

    try:
        with patch.object(
            backend.voice_cache, "get_speaker_embedding", return_value=torch.ones(1, 8)
        ):
            scheduler.open_session(identity, OmniRequest(None))
        with patch.object(backend.session_adapter, "run_units", synthesize_units):
            start_chunk, start_payload, start_context, start_emissions = (
                make_talker_append(
                    identity,
                    0,
                    {
                        "frame_index": 0,
                        "reply_started": True,
                        "reply_id": 9,
                        "speech_delay_frames": 0,
                        "reply_text": "Hello!",
                        "reply_finished": True,
                    },
                )
            )
            scheduler.session_hooks.append(start_chunk, start_payload, start_context)
            [started] = start_emissions
            assert (
                isinstance(started.payload, dict)
                and not started.payload["reply_finished"]
            )
            chunk, payload, context, emitted = make_talker_append(
                identity, 2, {"frame_index": 2}, eos=True
            )
            scheduler.session_hooks.append(chunk, payload, context)
        assert [request.state.eos_threshold for request in requests] == [
            threshold,
            threshold,
        ]
        assert [request.check_eos for request in requests] == [False, True]
        [terminal] = [packet for packet in emitted if packet.eos]
        assert terminal is emitted[-1]
        assert isinstance(terminal.payload, dict)
        assert terminal.payload["reply_finished"] and terminal.payload["reply_id"] == 9
        assert terminal.payload["reply_done_reason"] == expected_reason
        assert not backend.has_active_turn(session_key_for(identity))
    finally:
        scheduler.stop()


def test_session_eos_threshold_reaches_dots_units(tmp_path: Path) -> None:
    """Distinct session thresholds must override the deployment value."""
    config = AmphionLivePipelineConfig(
        model_path=str(tmp_path),
        max_sessions=8,
        decode=AmphionLiveDecodeConfig(eos_threshold=0.6),
    )
    requests = [
        OmniRequest(None, params={"decode": {"eos_threshold": threshold}})
        for threshold in (0.0, 1.0)
    ]
    requests[0].params["eos_threshold"] = 0.4
    requests.append(OmniRequest(None, params={"eos_threshold": 0.25}))
    sessions = [SessionIdentity(f"session-{i}") for i in range(len(requests))]
    scheduler = create_cpu_talker_scheduler(config)
    assert isinstance(scheduler.talker_backend, AsyncTalkerBackend)
    backend = scheduler.talker_backend.inner
    assert isinstance(backend, NativeDotsTalkerBackend)
    units: list[DotsUnitRequest] = []

    def synthesize_units(
        engine_scheduler: OmniScheduler[DotsTTSSGLangRequestData],
        payloads: list[StagePayload],
    ) -> dict[str, DotsUnitResult]:
        [payload] = payloads
        assert isinstance(payload.data, DotsUnitRequest)
        units.append(payload.data)
        return {
            payload.request_id: DotsUnitResult(
                latent_patches=[torch.ones(1, 4, 4)],
                is_preroll=False,
                eos_reached=payload.data.check_eos,
            )
        }

    try:
        with patch.object(
            backend.voice_cache, "get_speaker_embedding", return_value=torch.ones(1, 8)
        ):
            for identity, request in zip(sessions, requests, strict=True):
                scheduler.open_session(identity, request)
        with patch.object(backend.session_adapter, "run_units", synthesize_units):
            for identity in sessions:
                scheduler.talker_backend.step_session(
                    session_key_for(identity),
                    TalkerFrameInput(
                        frame_index=0,
                        reply_id=1,
                        reply_started=True,
                        reply_text="Hello!",
                        reply_finished=True,
                        speech_delay_frames=0,
                        eos=True,
                    ),
                )
        assert [unit.eos_threshold for unit in units if unit.check_eos] == [
            0.0,
            1.0,
            0.25,
        ]
    finally:
        scheduler.stop()


@pytest.mark.parametrize(
    "params",
    [
        {"decode": {"eos_threshold": -0.01}},
        {"eos_threshold": 1.01},
        {"decode": {"eos_threshold": float("nan")}},
        {"decode": {"eos_threshold": True}},
        {"decode": "invalid"},
    ],
)
def test_invalid_threshold_rejected_before_session_open(params: JsonObject) -> None:
    backend = Mock(spec=AsyncTalkerBackend)
    with pytest.raises(ValueError, match="eos_threshold|decode"):
        TalkerHooks(backend).open(
            SessionIdentity("invalid"), OmniRequest(None, params=params)
        )
    backend.open_session.assert_not_called()


def test_native_talker_freezes_pushed_tokens_across_language_and_bpe_changes() -> None:
    """Trailing CJK rewrote numbers and invalidated the pushed token cursor."""
    backend = object.__new__(NativeDotsTalkerBackend)
    backend.next_turn_index = 0
    backend.lead_trim_samples = 0
    backend.max_patches = 100
    backend.use_number_words = True
    prefix = "I have twelve apples."
    suffix = "! 中文两个"
    vocabulary = {
        char: index for index, char in enumerate(sorted(set(prefix + suffix)))
    }
    vocabulary[".!"] = len(vocabulary)
    backend.tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(BPE(vocabulary, [(".", "!")]))
    )
    turn = backend.allocate_turn(1, 0, torch.ones(1, 8))
    turn.text = "I have 12 apples."
    backend.refresh_turn_tokens(turn)
    assert turn.cached_spoken_text == prefix
    turn.pushed_tokens = len(turn.cached_token_ids)
    pushed = list(turn.cached_token_ids)
    for chunk in ("! 中文", "2", "个"):
        turn.text += chunk
        turn.is_token_cache_dirty = True
        backend.refresh_turn_tokens(turn)
        assert turn.cached_token_ids[: turn.pushed_tokens] == pushed
    assert turn.cached_spoken_text == prefix + suffix
    assert turn.cached_token_ids == [vocabulary[char] for char in prefix + suffix]
    assert turn.cached_token_ends[-1] == len(prefix + suffix)


@pytest.mark.parametrize("abort", [False, True])
def test_eos_publishes_before_next_patch_and_never_replays_opening(abort: bool) -> None:
    """The first playable patch was held until the entire EOS tail finished."""
    inner = SlowFakeSteppableBackend(patches_per_reply=3)
    backend = AsyncTalkerBackend(inner, eos_drain_timeout_seconds=5)
    hooks = TalkerHooks(backend)
    identity = SessionIdentity("incremental")
    chunk, payload, context, emitted = make_talker_append(
        identity,
        1,
        {
            "reply_id": 1,
            "reply_started": True,
            "reply_finished": True,
            "reply_text_delta": "Hi",
            "tool_calls": [{"name": "lookup"}],
        },
        eos=True,
    )
    delivered = [threading.Event(), threading.Event()]
    step = inner.step_ready_sessions

    def gated_step(
        session_horizons: list[tuple[str, int, int]],
        *,
        force_drain_sessions: set[str] | None = None,
    ) -> dict[str, TalkerStepOutput]:
        if session_horizons and 0 < inner.step_count < 3:
            assert delivered[inner.step_count - 1].wait(timeout=3)
        else:
            pass
        return step(session_horizons, force_drain_sessions=force_drain_sessions)

    def emit(packet: TimedChunk) -> None:
        emitted.append(packet)
        if not packet.eos:
            assert not inner.reply_synthesized.is_set()
            if abort:
                backend.abort_session(session_key_for(identity))
            else:
                pass
            delivered[len(emitted) - 1].set()
        else:
            pass

    context.emit = emit
    try:
        hooks.open(identity, OmniRequest(None))
        with patch.object(inner, "step_ready_sessions", gated_step):
            hooks.append(chunk, payload, context)
        if abort:
            assert len(emitted) == 1 and not emitted[0].eos
            hooks.close(identity)
            hooks.open(identity, OmniRequest(None))
            idle = hooks.append(*make_talker_append(identity, 2, {}, eos=True)[:3])
            assert not idle.data["pcm_patches"] and not idle.data["reply_finished"]
        else:
            assert [packet.eos for packet in emitted] == [False, False, True]
            assert [packet.payload["reply_finished"] for packet in emitted] == [
                False,
                False,
                True,
            ]
            assert [packet.payload["reply_started"] for packet in emitted] == [
                True,
                False,
                False,
            ]
            assert [packet.payload["text_delta"] for packet in emitted] == [
                "Hi",
                "",
                "",
            ]
            assert [packet.payload["tool_calls"] for packet in emitted] == [
                [{"name": "lookup"}],
                [],
                [],
            ]
            assert [packet.payload["pcm_patches"][0][0] for packet in emitted] == [
                17,
                18,
                19,
            ]
            assert [packet.t_start_ms for packet in emitted] == pytest.approx(
                [80, 80 + 10 / 3, 80 + 20 / 3]
            )
            assert emitted[-1].payload["reply_done_reason"] == "eos"
    finally:
        for event in delivered:
            event.set()
        backend.shutdown()


@pytest.mark.parametrize(("frames", "max_bytes"), [(1, 100), (10, 3)])
def test_pending_frames_are_bounded_without_blocking_controls(
    frames: int, max_bytes: int
) -> None:
    gate = threading.Event()
    started = threading.Event()
    inner = SlowFakeSteppableBackend(
        step_gate=gate, step_started=started, patches_per_reply=1
    )
    backend = AsyncTalkerBackend(
        inner, max_pending_frames=frames, max_pending_bytes=max_bytes
    )
    try:
        for session_key in ("blocked", "full", "other"):
            backend.open_session(session_key, "serena", None)
        backend.step_session(
            "blocked",
            TalkerFrameInput(
                frame_index=0,
                reply_started=True,
                reply_id=1,
                reply_text="A",
                reply_finished=True,
            ),
        )
        assert started.wait(timeout=3)
        frame = TalkerFrameInput(frame_index=1, reply_text_delta="中")
        backend.step_session("full", frame)
        with pytest.raises(QueueFullError):
            backend.step_session("full", frame)
        assert backend.usage_bytes("full") == 3
        backend.step_session("other", frame)
        backend.step_session("full", TalkerFrameInput(frame_index=2, yield_fired=True))
        assert backend.usage_bytes("full") == 0
        backend.step_session("full", frame)
        gate.set()
        backend.step_session("full", TalkerFrameInput(frame_index=3, eos=True))
        assert backend.usage_bytes("blocked") == 320
        assert backend.step_session(
            "blocked", TalkerFrameInput(frame_index=4)
        ).pcm_patches
        assert backend.usage_bytes("blocked") == 0
    finally:
        gate.set()
        backend.shutdown()


def test_open_timeout_closes_late_generation_before_reopen() -> None:
    inner = SlowFakeSteppableBackend()
    backend = AsyncTalkerBackend(inner, open_timeout_seconds=0.2)
    gate = threading.Event()
    started = threading.Event()

    def blocked_open(
        session_key: str,
        voice: str,
        voice_sample_pcm16: bytes | str | None,
        *,
        eos_threshold: float | None,
        seed: int | None,
    ) -> None:
        started.set()
        assert gate.wait(timeout=3)
        inner.sessions[session_key] = None

    try:
        with (
            patch.object(inner, "open_session", blocked_open),
            pytest.raises(TimeoutError, match="Opening talker"),
        ):
            backend.open_session("late", "serena", None)
        assert started.is_set()
        gate.set()
        backend.warmup()
        assert "late" not in inner.sessions
        backend.open_session("late", "serena", None)
        assert "late" in inner.sessions
    finally:
        gate.set()
        backend.shutdown()
