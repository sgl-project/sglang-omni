# SPDX-License-Identifier: Apache-2.0
"""Unit, voice-cloning, yield-abort, async lifecycle, and batch-scaling tests for AmphionLive Talker."""

from __future__ import annotations

import base64
import json
import logging
import math
import multiprocessing
import os
import threading
import time
from pathlib import Path
from typing import Protocol

import httpx
import pytest
import torch
import torch.nn.functional as F

from sglang_omni.models.amphionlive.spec import AMPHIONLIVE_OUTPUT_FORMAT
from sglang_omni.models.amphionlive.talker import (
    AmphionLiveVoiceCache,
    AsyncTalkerBackend,
    HttpFlashTtsSynthesizer,
    NativeDotsTalkerBackend,
    PluggableFlashTalkerBackend,
    TalkerFrameInput,
    TalkerHooks,
    TalkerStepOutput,
)
from sglang_omni.models.amphionlive.talker_utils import (
    DOTS_SAMPLE_RATE_HZ,
    LeadSilenceTrimmer,
    spoken_number_words,
    stable_text_length,
)
from sglang_omni.models.dots_tts.codec import DotsReferenceEncoder
from sglang_omni.models.dots_tts.vocoder_slot_pool import DotsVocoderSlotPool
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import SessionIdentity, TimedChunk
from sglang_omni.proto.streams import CONTROL, INTERRUPT
from sglang_omni.scheduling.session import SessionContext, SessionScheduler
from tests.unit_test.fixtures.accelerator import require_cuda

logger = logging.getLogger(__name__)


def cosine_similarity_flat(first: torch.Tensor, second: torch.Tensor) -> float:
    return float(
        F.cosine_similarity(
            first.reshape(1, -1).float(), second.reshape(1, -1).float(), dim=-1
        ).item()
    )


class DeterministicFlashSynthesizer:
    """Deterministic tone synthesizer used to test PluggableFlashTalkerBackend and TalkerHooks."""

    sample_rate_hz: int = 24000

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def synthesize(
        self,
        text: str,
        voice: str,
        voice_sample_pcm16: bytes | str | None,
    ) -> torch.Tensor:
        self.calls.append((text, voice))
        sample_count = int(self.sample_rate_hz * 0.32)
        t = torch.arange(sample_count, dtype=torch.float32) / self.sample_rate_hz
        return 0.25 * torch.sin(2.0 * math.pi * 440.0 * t)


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


def test_flash_talker_hooks_contract_and_instant_yield_abort() -> None:
    synth = DeterministicFlashSynthesizer()
    backend = PluggableFlashTalkerBackend(
        synthesizer=synth,
        output_sample_rate_hz=48000,
        default_voice="serena",
    )
    hooks = TalkerHooks(backend, default_voice="serena")
    session_id = SessionIdentity(id="flash-s1", open_index=0)
    hooks.open(session_id, OmniRequest(inputs=None, params={"voice": "vivian"}))

    emitted: list[TimedChunk] = []

    def collect_chunk(chunk: TimedChunk) -> None:
        emitted.append(chunk)

    context = SessionContext(
        session_identity=session_id,
        cancelled=threading.Event(),
        emit=collect_chunk,
    )

    first_payload = StagePayload(
        request_id="req-1",
        request=OmniRequest(inputs=None, params={}),
        data={
            "frame_index": 0,
            "eos": False,
            "reply_id": 1,
            "reply_started": True,
            "reply_forced": False,
            "reply_text_delta": "Hello 2025! ",
            "reply_text": "Hello 2025! ",
            "reply_finished": False,
            "yield_fired": False,
            "yield_prob": 0.01,
            "tool_calls": [],
            "micro_timings": {"thinker_step_ms": 12.0},
        },
    )
    result_one = hooks.append(
        TimedChunk("audio", 0.0, 80.0, 0, b"", format="pcm16", eos=False, turn=1),
        first_payload,
        context,
    )
    assert len(emitted) == 1
    assert emitted[0].format == AMPHIONLIVE_OUTPUT_FORMAT
    assert isinstance(result_one.data, dict)
    assert result_one.data["output_sample_rate_hz"] == 48000
    assert len(result_one.data["pcm_patches"]) == 1
    assert synth.calls == [("Hello twenty twenty-five!", "vivian")]
    assert "vocoder_ms" in result_one.data["micro_timings"]
    assert result_one.data["micro_timings"]["thinker_step_ms"] == 12.0

    yield_payload = StagePayload(
        request_id="req-2",
        request=OmniRequest(inputs=None, params={}),
        data={
            "frame_index": 1,
            "eos": False,
            "reply_id": 1,
            "reply_started": False,
            "reply_text_delta": "",
            "reply_text": "Hello 2025! ",
            "reply_finished": True,
            "yield_fired": True,
            "yield_prob": 0.91,
            "tool_calls": [],
            "micro_timings": {},
        },
    )
    result_two = hooks.append(
        TimedChunk("audio", 80.0, 80.0, 1, b"", format="pcm16", eos=False, turn=1),
        yield_payload,
        context,
    )
    assert isinstance(result_two.data, dict)
    assert result_two.data["reply_done_reason"] == "yield"
    assert result_two.data["pcm_patches"] == []
    assert hooks.usage(session_id).bytes == 0

    hooks.control(
        session_id,
        TimedChunk(
            CONTROL, 160.0, 0.0, 2, {"type": INTERRUPT}, format=INTERRUPT, turn=1
        ),
    )
    hooks.close(session_id)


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


@torch.inference_mode()
def run_native_dots_gpu_suite(model_dir_raw: str) -> None:
    """Verify voice cloning, instant yield resource recovery, and N=1..8 batched replies."""
    logging.basicConfig(level=logging.INFO)
    backend = NativeDotsTalkerBackend(
        model_dir_raw,
        device="cuda",
        dtype=torch.bfloat16,
        max_open_sessions=8,
        ode_steps=10,
        enable_cuda_graph=True,
    )
    try:
        backend.warmup()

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
        clone_first = backend.voice_cache.get_speaker_embedding(
            "custom", voice_sample_pcm16=clone_pcm16
        )
        hits_before = backend.reference_encoder.speaker_service.hits
        clone_cached = backend.voice_cache.get_speaker_embedding(
            "custom", voice_sample_pcm16=clone_pcm16
        )
        assert backend.reference_encoder.speaker_service.hits > hits_before
        assert torch.equal(clone_first, clone_cached)
        assert clone_first.shape == (1, 512)

        # 3. Instant yield abort returns every engine and vocoder resource.
        baseline_counts = engine_pool_counts(backend)
        backend.open_session("yield-s", "serena", None)
        long_text = "This is a long sentence that should be interrupted immediately when the user speaks."
        for frame_index in range(10):
            backend.step_sessions(
                [
                    (
                        "yield-s",
                        TalkerFrameInput(
                            frame_index=frame_index,
                            reply_id=1,
                            reply_started=(frame_index == 0),
                            reply_text_delta=(long_text if frame_index == 0 else ""),
                            reply_text=long_text,
                            reply_finished=False,
                        ),
                    )
                ]
            )
        assert engine_pool_counts(backend) != baseline_counts
        yield_out = backend.step_sessions(
            [
                (
                    "yield-s",
                    TalkerFrameInput(
                        frame_index=10,
                        reply_id=1,
                        yield_fired=True,
                        yield_prob=0.95,
                    ),
                )
            ]
        )[0]
        assert yield_out.reply_done_reason == "yield"
        assert yield_out.pcm_patches == []
        assert engine_pool_counts(backend) == baseline_counts
        backend.close_session("yield-s")

        # 4. Multi-session batches (N=1, 2, 4, 8) finish on EOS and return every resource.
        sample_text = "Good morning, here are three quick updates."
        for concurrency in (1, 2, 4, 8):
            session_keys = [
                f"scale-{concurrency}-{index}" for index in range(concurrency)
            ]
            for session_key in session_keys:
                backend.open_session(session_key, "serena", None)
            done_reasons: dict[str, str] = {}
            pcm_bytes_by_session = {session_key: b"" for session_key in session_keys}
            patch_wall_seconds: list[float] = []
            for frame_index in range(2 * backend.max_patches):
                batch_items = [
                    (
                        session_key,
                        TalkerFrameInput(
                            frame_index=frame_index,
                            reply_id=1,
                            reply_started=(frame_index == 0),
                            reply_text_delta=(sample_text if frame_index == 0 else ""),
                            reply_text=sample_text,
                            reply_finished=(frame_index == 2),
                        ),
                    )
                    for session_key in session_keys
                    if session_key not in done_reasons
                ]
                torch.cuda.synchronize()
                step_start = time.perf_counter()
                step_outputs = backend.step_sessions(batch_items)
                torch.cuda.synchronize()
                elapsed_seconds = time.perf_counter() - step_start
                if any(step_output.pcm_patches for step_output in step_outputs):
                    patch_wall_seconds.append(elapsed_seconds)
                else:
                    pass
                for (session_key, _), step_output in zip(
                    batch_items, step_outputs, strict=True
                ):
                    pcm_bytes_by_session[session_key] += b"".join(
                        step_output.pcm_patches
                    )
                    if step_output.reply_done_reason is not None:
                        done_reasons[session_key] = step_output.reply_done_reason
                    else:
                        pass
                if len(done_reasons) == concurrency:
                    break
                else:
                    pass
            for session_key in session_keys:
                backend.close_session(session_key)
            assert done_reasons == {session_key: "eos" for session_key in session_keys}
            assert engine_pool_counts(backend) == baseline_counts
            assert backend.output_sample_rate_hz == DOTS_SAMPLE_RATE_HZ
            for pcm_bytes in pcm_bytes_by_session.values():
                waveform = (
                    torch.frombuffer(bytearray(pcm_bytes), dtype=torch.int16).float()
                    / 32768.0
                )
                assert waveform.numel() > DOTS_SAMPLE_RATE_HZ // 2
                assert float(waveform.square().mean().sqrt()) > 0.01
            median_patch_seconds = sorted(patch_wall_seconds)[
                len(patch_wall_seconds) // 2
            ]
            logger.info(
                f"Scaling N={concurrency}: "
                f"median_patch={median_patch_seconds * 1000:.2f}ms "
                f"RTF={median_patch_seconds / 0.160:.3f} "
                f"patches_per_second={concurrency / median_patch_seconds:.2f} "
                f"audio_seconds_per_wall_second="
                f"{concurrency * 0.160 / median_patch_seconds:.2f}"
            )
    finally:
        backend.shutdown()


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
        self.reply_id = reply_id
        self.total_patches = total_patches
        self.emitted_patches = 0
        self.text = ""
        self.text_finished = False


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
        self.output_sample_rate_hz = DOTS_SAMPLE_RATE_HZ
        self.patches_per_reply = patches_per_reply
        self.step_gate = step_gate
        self.step_started = step_started
        self.playout_end_frame_override = playout_end_frame_override
        self.sessions: dict[str, SlowFakeTurn | None] = {}
        self.abort_count = 0
        self.step_count = 0
        self.warmup_thread_ident: int | None = None
        self.is_shut_down = False

    def open_session(
        self,
        session_key: str,
        voice: str,
        voice_sample_pcm16: bytes | str | None,
    ) -> None:
        del voice, voice_sample_pcm16
        self.sessions[session_key] = None

    def abort_session(self, session_key: str) -> None:
        self.abort_count += 1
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
    ) -> str | None:
        if session_key not in self.sessions:
            return None
        else:
            pass
        if frame_input.yield_fired:
            self.sessions[session_key] = None
            return "yield"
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
                self.step_gate.wait(timeout=5.0)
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


def make_talker_append(
    identity: SessionIdentity,
    frame_index: int,
    data: dict[str, object],
    *,
    eos: bool = False,
) -> tuple[TimedChunk, StagePayload, SessionContext, list[TimedChunk]]:
    emitted: list[TimedChunk] = []
    chunk = TimedChunk(
        "text",
        float(frame_index * 80),
        80.0,
        frame_index,
        data,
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

        start_time = time.perf_counter()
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
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        assert elapsed_ms < 250.0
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
        collected_patches: list[bytes] = []
        finish_payload: dict[str, object] | None = None
        for frame_idx in range(2, 40):
            time.sleep(0.01)
            cf, pf, ctxf, ef = make_talker_append(
                identity,
                frame_idx,
                {
                    "frame_index": frame_idx,
                    "reply_id": None,
                    "reply_started": False,
                    "reply_text_delta": "",
                    "reply_text": "",
                    "reply_finished": False,
                },
            )
            hooks.append(cf, pf, ctxf)
            out_data = ef[0].payload
            collected_patches.extend(out_data["pcm_patches"])
            if out_data["reply_finished"]:
                finish_payload = out_data
                break
            else:
                pass
        assert finish_payload is not None
        assert len(collected_patches) == 3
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

        yield_start = time.perf_counter()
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
        assert (time.perf_counter() - yield_start) * 1000.0 < 250.0
        assert e1[0].payload["yield_fired"] is True
        assert e1[0].payload["reply_finished"] is True
        assert e1[0].payload["reply_done_reason"] == "yield"
        assert e1[0].payload["pcm_patches"] == []

        step_gate.set()
        time.sleep(0.05)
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
        reply2_patches: list[bytes] = []
        reply2_done: dict[str, object] | None = None
        for frame_idx in range(2, 40):
            time.sleep(0.01)
            cf, pf, ctxf, ef = make_talker_append(
                identity,
                frame_idx,
                {
                    "frame_index": frame_idx,
                    "reply_id": None,
                    "reply_started": False,
                    "reply_text_delta": "",
                    "reply_text": "",
                    "reply_finished": False,
                },
            )
            hooks.append(cf, pf, ctxf)
            reply2_patches.extend(ef[0].payload["pcm_patches"])
            if ef[0].payload["reply_finished"]:
                reply2_done = ef[0].payload
                break
            else:
                pass
        assert reply2_done is not None
        assert reply2_done["reply_id"] == 2
        assert reply2_done["reply_text"] == "Second reply."
        assert len(reply2_patches) == 2
        for patch in reply2_patches:
            assert (patch[0] >> 4) == 2
    finally:
        step_gate.set()
        hooks.close(identity)
        backend.shutdown()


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

        time.sleep(0.03)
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
        assert e3[0].payload["reply_finished"] is True
        assert e3[0].payload["reply_id"] == 2
        assert e3[0].payload["reply_text"] == "Final answer."
        assert len(e3[0].payload["pcm_patches"]) >= 1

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
        reply_overlap="cut",
    )
    async_backend = AsyncTalkerBackend(
        native_backend,
        run_ahead_ms=1000,
        cuda_device=native_backend.device,
        use_side_stream=False,
    )
    hooks = TalkerHooks(async_backend)
    identity = SessionIdentity(id="gpu-async-e2e")
    baseline_counts = engine_pool_counts(native_backend)
    try:
        hooks.open(identity, OmniRequest(inputs=None, params={"voice": "serena"}))
        words = ["Hello ", "there, ", "this ", "runs ", "asynchronously."]
        enqueue_times_ms: list[float] = []
        total_pcm_bytes = 0
        finished_seen = False

        for frame_idx in range(30):
            if frame_idx < len(words):
                delta = words[frame_idx]
                reply_text = "".join(words[: frame_idx + 1])
                reply_finished = frame_idx == len(words) - 1
                reply_id: int | None = 1
            else:
                delta = ""
                reply_text = ""
                reply_finished = False
                reply_id = None
            is_eos = frame_idx == 29
            chunk, payload, ctx, emitted = make_talker_append(
                identity,
                frame_idx,
                {
                    "frame_index": frame_idx,
                    "reply_id": reply_id,
                    "reply_started": frame_idx == 0,
                    "reply_text_delta": delta,
                    "reply_text": reply_text,
                    "reply_finished": reply_finished,
                    "reply_done_reason": "eos" if reply_finished else None,
                },
                eos=is_eos,
            )
            t0 = time.perf_counter()
            hooks.append(chunk, payload, ctx)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if not is_eos:
                enqueue_times_ms.append(elapsed_ms)
            else:
                pass
            out_data = emitted[0].payload
            total_pcm_bytes += sum(len(patch) for patch in out_data["pcm_patches"])
            if out_data["reply_finished"]:
                finished_seen = True
                assert out_data["reply_text"] == "".join(words)
                break
            else:
                pass
            time.sleep(0.05)

        if not finished_seen:
            chunk, payload, ctx, emitted = make_talker_append(
                identity,
                30,
                {
                    "frame_index": 30,
                    "reply_id": None,
                    "reply_started": False,
                    "reply_finished": False,
                },
                eos=True,
            )
            hooks.append(chunk, payload, ctx)
            total_pcm_bytes += sum(
                len(patch) for patch in emitted[0].payload["pcm_patches"]
            )
            finished_seen = bool(emitted[0].payload["reply_finished"])
        else:
            pass

        median_enqueue_ms = sorted(enqueue_times_ms)[len(enqueue_times_ms) // 2]
        logger.info(
            f"GPU async Talker: median_enqueue_ms={median_enqueue_ms:.3f} "
            f"max_enqueue_ms={max(enqueue_times_ms):.3f} total_pcm_bytes={total_pcm_bytes}"
        )
        assert finished_seen
        assert total_pcm_bytes > 0
        assert median_enqueue_ms < 2.0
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

        # Wait briefly so background synthesis finishes all 2 patches ahead of frame 8.
        time.sleep(0.05)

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
        time.sleep(0.05)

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


def test_http_flash_tts_synthesizer_encodes_bytes_reference() -> None:
    """A raw PCM16 voice sample was dropped from the Flash TTS request, so the server spoke in its default voice."""
    posted_bodies: list[dict[str, object]] = []

    def handle_request(request: httpx.Request) -> httpx.Response:
        posted_bodies.append(json.loads(request.content))
        return httpx.Response(200, content=b"\x00\x00\xff\x7f")

    synthesizer = HttpFlashTtsSynthesizer("http://flash-tts.test")
    synthesizer.client = httpx.Client(transport=httpx.MockTransport(handle_request))
    voice_sample = b"\x01\x02\x03\x04"
    waveform = synthesizer.synthesize("Hello.", "serena", voice_sample)

    assert waveform.numel() == 2
    [body] = posted_bodies
    reference_audio = body["reference_audio_base64"]
    assert isinstance(reference_audio, str)
    assert base64.b64decode(reference_audio) == voice_sample


def test_async_talker_eos_drain_nonblocking_across_sessions() -> None:
    """One session's EOS tail drain blocked every other session's appends behind it."""
    step_gate = threading.Event()
    step_started = threading.Event()
    inner = SlowFakeSteppableBackend(
        patches_per_reply=1, step_gate=step_gate, step_started=step_started
    )
    backend = AsyncTalkerBackend(inner, run_ahead_ms=1000)
    hooks = TalkerHooks(backend)
    scheduler = SessionScheduler(hooks, max_open_sessions=4, max_concurrency=4)
    assert scheduler.max_concurrency == 4
    draining_id = SessionIdentity(id="eos-draining-session")
    streaming_id = SessionIdentity(id="eos-streaming-session")
    cancelled_id = SessionIdentity(id="eos-cancelled-session")
    try:
        for identity in (draining_id, streaming_id, cancelled_id):
            hooks.open(identity, OmniRequest(inputs=None, params={"voice": "serena"}))
        hooks.append(
            *make_talker_append(
                draining_id,
                0,
                {
                    "frame_index": 0,
                    "reply_id": 1,
                    "reply_started": True,
                    "reply_text": "Hello.",
                    "reply_finished": True,
                },
            )[:3]
        )
        assert step_started.wait(timeout=2.0)

        eos_chunk, eos_payload, eos_context, eos_emitted = make_talker_append(
            draining_id, 1, {"frame_index": 1}, eos=True
        )
        eos_thread = threading.Thread(
            target=hooks.append, args=(eos_chunk, eos_payload, eos_context)
        )
        eos_thread.start()

        for frame_index in range(3):
            chunk, payload, context, emitted = make_talker_append(
                streaming_id,
                frame_index,
                {
                    "frame_index": frame_index,
                    "reply_id": 7,
                    "reply_started": frame_index == 0,
                    "reply_text_delta": "Still here. " if frame_index == 0 else "",
                    "reply_finished": False,
                },
            )
            hooks.append(chunk, payload, context)
            assert emitted[0].payload["reply_finished"] is False
        assert eos_thread.is_alive()
        assert not eos_emitted

        cancel_chunk, cancel_payload, cancel_context, cancel_emitted = (
            make_talker_append(cancelled_id, 0, {"frame_index": 0}, eos=True)
        )
        cancel_context.cancelled.set()
        hooks.append(cancel_chunk, cancel_payload, cancel_context)
        assert cancel_emitted[0].payload["talker_speaking"] is False
        assert eos_thread.is_alive()

        step_gate.set()
        eos_thread.join(timeout=5.0)
        assert not eos_thread.is_alive()
        assert eos_emitted[0].payload["reply_finished"] is True
        assert eos_emitted[0].payload["reply_id"] == 1
    finally:
        step_gate.set()
        for identity in (draining_id, streaming_id, cancelled_id):
            hooks.close(identity)
        backend.shutdown()
    assert inner.is_shut_down


class MissingVoicesReferenceEncoder(DotsReferenceEncoder):
    """Minimal typed DotsReferenceEncoder stub for empty-voices warmup test."""

    def __init__(self) -> None:
        pass


class EmptyVocoderSlotPool(DotsVocoderSlotPool):
    """Minimal typed vocoder pool stub for empty-voices warmup test."""

    def __init__(self) -> None:
        self.graph_runner = None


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
