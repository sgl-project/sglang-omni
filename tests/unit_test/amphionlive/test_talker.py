# SPDX-License-Identifier: Apache-2.0
"""Unit, parity, voice-cloning, yield-abort, and batch-scaling tests for AmphionLive Talker."""

from __future__ import annotations

import logging
import math
import os
import sys
import threading
import time
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from sglang_omni.models.amphionlive.dots_native.config import DOTS_SAMPLE_RATE_HZ
from sglang_omni.models.amphionlive.dots_native.dit import (
    BatchedDiT,
    DiTDecodeRequest,
    PatchEncodeRequest,
)
from sglang_omni.models.amphionlive.dots_native.speaker import (
    LeadSilenceTrimmer,
    spoken_number_words,
    stable_text_length,
)
from sglang_omni.models.amphionlive.spec import AMPHIONLIVE_OUTPUT_FORMAT
from sglang_omni.models.amphionlive.talker import (
    AsyncTalkerBackend,
    NativeDotsTalkerBackend,
    PluggableFlashTalkerBackend,
    TalkerFrameInput,
    TalkerHooks,
    TalkerStepOutput,
)
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import SessionIdentity, TimedChunk
from sglang_omni.proto.streams import CONTROL, INTERRUPT
from sglang_omni.scheduling.session import SessionContext

logger = logging.getLogger(__name__)


def compute_snr_db(reference: torch.Tensor, estimate: torch.Tensor) -> float:
    ref_flat = reference.reshape(-1).double()
    est_flat = estimate.reshape(-1).double()
    length = min(ref_flat.numel(), est_flat.numel())
    ref_slice = ref_flat[:length]
    est_slice = est_flat[:length]
    signal_power = float(torch.mean(ref_slice.pow(2)).item())
    noise_power = float(torch.mean((ref_slice - est_slice).pow(2)).item())
    if noise_power <= 1e-20:
        return 120.0
    else:
        return 10.0 * math.log10(max(signal_power, 1e-20) / noise_power)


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


@pytest.mark.accelerator
@pytest.mark.benchmark
@pytest.mark.serial
@torch.inference_mode()
def test_native_dots_gpu_parity_cloning_yield_and_scaling() -> None:
    """Verify native dots loading, CUDA-graph vs eager parity, vocoder SNR >= 60 dB, voice cloning, yield abort, and N=1..8 RTF."""
    from tests.unit_test.fixtures.accelerator import require_cuda

    require_cuda()
    model_dir = require_model_dir("AMPHIONLIVE_TALKER_MODEL_DIR")
    assert "dots_tts" not in sys.modules

    backend = NativeDotsTalkerBackend(
        model_dir,
        device="cuda",
        dtype=torch.bfloat16,
        max_open_sessions=8,
        ode_steps=10,
        enable_cuda_graph=True,
    )
    assert "dots_tts" not in sys.modules

    # 1. Verify released dots.tts-soar weights also load strictly if provided.
    base_dir_raw = os.environ.get("DOTS_TTS_BASE_DIR", "")
    if base_dir_raw and Path(base_dir_raw).is_dir():
        released_backend = NativeDotsTalkerBackend(
            base_dir_raw,
            device="cuda",
            dtype=torch.bfloat16,
            max_open_sessions=2,
            ode_steps=10,
            enable_cuda_graph=False,
        )
        assert released_backend.llm_model.embed_tokens.num_embeddings >= 151672
        del released_backend
        torch.cuda.empty_cache()
    else:
        pass

    # 2. Zero-shot voice cloning: named voices + arbitrary 5s PCM16 sample.
    voice_norms: dict[str, torch.Tensor] = {}
    for voice_name in ("serena", "vivian", "sohee", "ono_anna", "ryan"):
        conditioning = backend.voice_cache.get_voice_conditioning(voice_name)
        assert conditioning.shape == (1, 1024)
        voice_norms[voice_name] = conditioning
    assert cosine_similarity_flat(voice_norms["serena"], voice_norms["ryan"]) < 0.99

    sample_rate_16k = 16000
    t_axis = torch.arange(sample_rate_16k * 5, dtype=torch.float32) / sample_rate_16k
    synthetic_voice = 0.15 * torch.sin(
        2.0 * math.pi * 190.0 * t_axis
    ) + 0.08 * torch.sin(2.0 * math.pi * 380.0 * t_axis)
    clone_pcm16 = (synthetic_voice.numpy() * 32767.0).astype("<i2").tobytes()
    clone_first = backend.voice_cache.get_voice_conditioning(
        "custom", voice_sample_pcm16=clone_pcm16
    )
    clone_cached = backend.voice_cache.get_voice_conditioning(
        "custom", voice_sample_pcm16=clone_pcm16
    )
    assert clone_first.data_ptr() == clone_cached.data_ptr()
    assert clone_first.shape == (1, 1024)

    # 3. LLM CUDA-graphed step vs eager prefill parity.
    row_eager = backend.batched_llm.alloc_row()
    row_step = backend.batched_llm.alloc_row()
    token_ids = torch.tensor(
        [backend.prefix_token_ids + [100, 200, 300]], dtype=torch.long, device="cuda"
    )
    embeds = backend.batched_llm.embed_tokens(token_ids)
    eager_hidden = backend.batched_llm.prefill(row_eager, embeds)
    prefill_len = embeds.shape[1] - 2
    backend.batched_llm.prefill(row_step, embeds[:, :prefill_len])
    step_h1 = backend.batched_llm.step(
        [row_step], embeds[:, prefill_len : prefill_len + 1]
    )
    step_h2 = backend.batched_llm.step(
        [row_step], embeds[:, prefill_len + 1 : prefill_len + 2]
    )
    assert cosine_similarity_flat(eager_hidden[:, -2:-1], step_h1) >= 0.9995
    assert cosine_similarity_flat(eager_hidden[:, -1:], step_h2) >= 0.9995
    backend.batched_llm.release_row(row_eager)
    backend.batched_llm.release_row(row_step)

    # 4. BatchedDiT CUDA-graphed vs eager single-row parity with fixed noise seed.
    g_cond = voice_norms["serena"]
    dit_row = backend.batched_dit.alloc_row(g_cond)
    assert dit_row is not None
    fm_seq = torch.zeros(1, 30, 1024, dtype=backend.dtype, device="cuda")
    fm_cfg = torch.zeros_like(fm_seq)
    fm_seq[:, 0:1] = backend.projections.hidden_proj(step_h1)
    fm_cfg[:, 0:1] = backend.projections.hidden_proj(torch.zeros_like(step_h1))
    noise_gen = torch.Generator(device="cuda").manual_seed(1234)
    noise_0 = torch.randn(
        (1, 4, 128), generator=noise_gen, dtype=backend.dtype, device="cuda"
    )
    patch_graph_0 = backend.batched_dit.decode(
        [
            DiTDecodeRequest(
                row_index=dit_row,
                fm_sequence=fm_seq,
                fm_cfg_sequence=fm_cfg,
                fm_sequence_length=1,
                noise_patch=noise_0,
            )
        ]
    )
    patch_eager_0 = backend.batched_dit.decode_eager_single(
        fm_seq, fm_cfg, 1, noise_0, g_cond
    )
    assert cosine_similarity_flat(patch_graph_0, patch_eager_0) >= 0.9995

    hist_0 = backend.projections.latent_proj(patch_graph_0)
    fm_seq[:, 1:5] = hist_0
    fm_cfg[:, 1:5] = hist_0
    fm_seq[:, 5:6] = backend.projections.hidden_proj(step_h2)
    fm_cfg[:, 5:6] = backend.projections.hidden_proj(torch.zeros_like(step_h2))
    noise_1 = torch.randn(
        (1, 4, 128), generator=noise_gen, dtype=backend.dtype, device="cuda"
    )
    patch_graph_1 = backend.batched_dit.decode(
        [
            DiTDecodeRequest(
                row_index=dit_row,
                fm_sequence=fm_seq,
                fm_cfg_sequence=fm_cfg,
                fm_sequence_length=6,
                noise_patch=noise_1,
            )
        ]
    )
    patch_eager_1 = backend.batched_dit.decode_eager_single(
        fm_seq, fm_cfg, 6, noise_1, g_cond
    )
    assert cosine_similarity_flat(patch_graph_1, patch_eager_1) >= 0.999
    backend.batched_dit.release_row(dit_row)

    # 5. StreamingVocoder + BatchVocoder SNR >= 60 dB vs full AudioVaeModel decoder.
    torch.manual_seed(7)
    num_test_patches = 10
    denorm_patches = [
        backend.denormalize_latents(
            torch.randn(1, 4, 128, device="cuda", dtype=torch.float32) * 0.5
        )
        for _ in range(num_test_patches)
    ]
    full_latents = torch.cat(denorm_patches, dim=1)
    full_audio = backend.vocoder_model.decode_latents_full(full_latents)
    stream_a = backend.batch_vocoder.create_stream()
    stream_b = backend.batch_vocoder.create_stream()
    streamed_a: list[torch.Tensor] = []
    streamed_b: list[torch.Tensor] = []
    for patch in denorm_patches:
        front_a = stream_a.front(patch)
        front_b = stream_b.front(patch)
        out_a, out_b = backend.batch_vocoder.run(
            [(stream_a, front_a), (stream_b, front_b)]
        )
        streamed_a.append(out_a)
        streamed_b.append(out_b)
    cat_a = torch.cat(streamed_a, dim=-1)
    cat_b = torch.cat(streamed_b, dim=-1)
    snr_a = compute_snr_db(full_audio[..., : cat_a.shape[-1]], cat_a)
    snr_b = compute_snr_db(full_audio[..., : cat_b.shape[-1]], cat_b)
    logger.info(
        f"Vocoder SNR vs full decoder: stream_a={snr_a:.2f} dB stream_b={snr_b:.2f} dB"
    )
    assert snr_a >= 60.0, f"Expected vocoder SNR >= 60 dB, got {snr_a:.2f} dB"
    assert snr_b >= 60.0, f"Expected batched vocoder SNR >= 60 dB, got {snr_b:.2f} dB"

    # 6. Instant yield abort releases all LLM, DiT, and PatchEncoder rows immediately.
    free_llm_before = len(backend.batched_llm.free_rows)
    free_dit_before = backend.batched_dit.allocator.free_count
    free_enc_before = backend.batched_patch_encoder.allocator.free_count
    backend.open_session("yield-s", "serena", None)
    long_text = "This is a long sentence that should be interrupted immediately when the user speaks."
    for frame_idx in range(10):
        fi = TalkerFrameInput(
            frame_index=frame_idx,
            reply_id=1,
            reply_started=(frame_idx == 0),
            reply_text_delta=(long_text if frame_idx == 0 else ""),
            reply_text=long_text,
            reply_finished=False,
        )
        backend.step_sessions([("yield-s", fi)])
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
    assert len(backend.batched_llm.free_rows) == free_llm_before
    assert backend.batched_dit.allocator.free_count == free_dit_before
    assert backend.batched_patch_encoder.allocator.free_count == free_enc_before
    backend.close_session("yield-s")

    # 7. Multi-session batch scaling (N=1, 2, 4, 8): steady-state RTF < 0.85.
    sample_text = "Good morning! Today we have 3 quick updates on the project schedule and milestones."
    for concurrency in (1, 2, 4, 8):
        keys = [f"scale-{concurrency}-{index}" for index in range(concurrency)]
        for key in keys:
            backend.open_session(key, "serena", None)
        # Warm up graphs on first 4 patches, then time steady-state patches.
        patch_wall_seconds: list[float] = []
        for frame_idx in range(36):
            batch_items = [
                (
                    key,
                    TalkerFrameInput(
                        frame_index=frame_idx,
                        reply_id=1,
                        reply_started=(frame_idx == 0),
                        reply_text_delta=(sample_text if frame_idx == 0 else ""),
                        reply_text=sample_text,
                        reply_finished=(frame_idx == 2),
                    ),
                )
                for key in keys
            ]
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            step_outs = backend.step_sessions(batch_items)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0
            if frame_idx >= 12 and any(out.pcm_patches for out in step_outs):
                patch_wall_seconds.append(elapsed)
            else:
                pass
            if all(out.reply_done_reason == "eos" for out in step_outs):
                break
            else:
                pass
        for key in keys:
            backend.close_session(key)
        assert len(patch_wall_seconds) >= 3
        median_patch_s = sorted(patch_wall_seconds)[len(patch_wall_seconds) // 2]
        rtf = median_patch_s / 0.160
        patches_per_sec = concurrency / median_patch_s
        llm_tps_per_session = 2.0 / median_patch_s
        llm_tps_aggregate = 2.0 * concurrency / median_patch_s
        audio_sec_per_wall_sec = concurrency * 0.160 / median_patch_s
        logger.info(
            f"Scaling N={concurrency}: median_patch={median_patch_s * 1000:.2f}ms "
            f"RTF={rtf:.3f} patches/s={patches_per_sec:.2f} "
            f"dots_llm_tps_per_sess={llm_tps_per_session:.2f} "
            f"dots_llm_tps_agg={llm_tps_aggregate:.2f} "
            f"audio_s_per_wall_s={audio_sec_per_wall_sec:.2f}"
        )
        assert (
            rtf < 0.85
        ), f"Concurrency N={concurrency} median patch {median_patch_s * 1000:.1f}ms -> RTF {rtf:.3f} >= 0.85"

    # 8. DiT ODE steps ablation (10 / 6 / 4) timing and finite latent output.
    ode_timings_ms: dict[int, float] = {}
    for steps in (10, 6, 4):
        dit_ablation = BatchedDiT(
            backend.dit_model,
            backend.projections.coordinate_proj,
            latent_patch_size=backend.config.patch_size,
            max_rows=2,
            max_patches=32,
            ode_steps=steps,
            guidance_scale=backend.guidance_scale,
            enable_cuda_graph=True,
        )
        row_ab = dit_ablation.alloc_row(g_cond)
        assert row_ab is not None
        req_ab = DiTDecodeRequest(
            row_index=row_ab,
            fm_sequence=fm_seq,
            fm_cfg_sequence=fm_cfg,
            fm_sequence_length=1,
            noise_patch=noise_0,
        )
        for _ in range(3):
            out_ab = dit_ablation.decode([req_ab])
        assert torch.isfinite(out_ab).all()
        torch.cuda.synchronize()
        t_start = time.perf_counter()
        for _ in range(10):
            dit_ablation.decode([req_ab])
        torch.cuda.synchronize()
        ode_timings_ms[steps] = (time.perf_counter() - t_start) * 1000.0 / 10.0
        dit_ablation.release_row(row_ab)
        del dit_ablation
    logger.info(f"ODE steps timing (ms/patch): {ode_timings_ms}")
    assert ode_timings_ms[4] < ode_timings_ms[10]


@pytest.mark.accelerator
@pytest.mark.benchmark
@pytest.mark.serial
@torch.inference_mode()
def test_native_dots_reference_layer_parity() -> None:
    """Verify layer-by-layer numerical parity against dumped third_party/dots.tts reference tensors."""
    from tests.unit_test.fixtures.accelerator import require_cuda

    require_cuda()
    ref_path_raw = os.environ.get("DOTS_PARITY_REF_PATH", "")
    base_dir_raw = os.environ.get("DOTS_TTS_BASE_DIR", "")
    if (
        not ref_path_raw
        or not Path(ref_path_raw).is_file()
        or not base_dir_raw
        or not Path(base_dir_raw).is_dir()
    ):
        pytest.skip(
            "Set DOTS_PARITY_REF_PATH and DOTS_TTS_BASE_DIR to run reference parity"
        )
    else:
        pass

    ref = torch.load(ref_path_raw, map_location="cpu", weights_only=False)
    backend = NativeDotsTalkerBackend(
        base_dir_raw,
        device="cuda",
        dtype=torch.bfloat16,
        max_open_sessions=2,
        ode_steps=10,
        enable_cuda_graph=True,
    )

    # 1. Speaker conditioning + initial silence parity.
    serena_wav = Path(ref["serena_wav"])
    native_g_cond = backend.voice_cache.get_voice_conditioning(str(serena_wav))
    g_cond_cos = cosine_similarity_flat(native_g_cond.cpu(), ref["g_cond"])
    logger.info(f"Reference parity: g_cond cos={g_cond_cos:.6f}")
    assert g_cond_cos >= 0.9995
    native_init_sil = torch.cat(backend.initial_silence_patches, dim=1).cpu()
    sil_cos = cosine_similarity_flat(native_init_sil, ref["init_sil_latents"])
    logger.info(f"Reference parity: init_silence cos={sil_cos:.6f}")
    assert sil_cos >= 0.9995

    # 2. Teacher-forced layer-by-layer LLM -> DiT -> PatchEncoder parity with identical ODE noises.
    turn = backend.allocate_turn(
        reply_id=1, next_patch_frame=0, speaker_conditioning=native_g_cond
    )
    prefix_ids: list[int] = list(ref["prefix_ids"])
    text_ids: list[int] = list(ref["text_ids"])
    tce_id: int = int(ref["tce_id"])
    turn.dit_row = backend.batched_dit.alloc_row(native_g_cond)
    turn.encoder_row = backend.batched_patch_encoder.alloc_row()
    assert turn.dit_row is not None and turn.encoder_row is not None
    dit_cosines: list[float] = []

    for step_idx, ref_noise in enumerate(ref["noises"]):
        if step_idx == 0:
            ids: list[int] | None = prefix_ids + [text_ids[0]]
        elif step_idx < len(text_ids):
            ids = [text_ids[step_idx]]
        elif step_idx == len(text_ids):
            ids = [tce_id]
        else:
            ids = None

        if ids is not None:
            emb = backend.batched_llm.embed_tokens(
                torch.tensor([ids], dtype=torch.long, device="cuda")
            )
            if emb.shape[1] > 1:
                turn.llm_hidden = backend.batched_llm.prefill(turn.llm_row, emb)
            else:
                turn.llm_hidden = backend.batched_llm.step([turn.llm_row], emb)
        else:
            pass
        assert turn.llm_hidden is not None
        ref_hidden = ref["llm_text_hiddens"][step_idx]
        llm_cos = cosine_similarity_flat(turn.llm_hidden[:, -1:, :].cpu(), ref_hidden)
        assert llm_cos >= 0.999, f"Step {step_idx} LLM text hidden cos={llm_cos:.6f}"

        backend.append_hidden_to_fm(
            turn, ref_hidden.to(device="cuda", dtype=backend.dtype)
        )
        native_patch = backend.batched_dit.decode(
            [
                DiTDecodeRequest(
                    row_index=turn.dit_row,
                    fm_sequence=turn.fm_sequence,
                    fm_cfg_sequence=turn.fm_cfg_sequence,
                    fm_sequence_length=turn.fm_sequence_length,
                    noise_patch=ref_noise.to(device="cuda", dtype=backend.dtype),
                )
            ]
        )
        ref_patch = ref["dit_patches"][step_idx]
        dit_cos = cosine_similarity_flat(native_patch.cpu(), ref_patch)
        dit_cosines.append(dit_cos)

        backend.append_latent_to_fm(
            turn, ref_patch.to(device="cuda", dtype=backend.dtype)
        )
        denorm_ref = backend.denormalize_latents(
            ref_patch.to(device="cuda", dtype=torch.float32)
        )
        p_emb = backend.batched_patch_encoder.decode(
            [PatchEncodeRequest(row_index=turn.encoder_row, latent_patch=denorm_ref)]
        )
        ref_patch_emb = ref["patch_embs"][step_idx]
        enc_cos = cosine_similarity_flat(p_emb.cpu(), ref_patch_emb)
        logger.info(
            f"Reference parity step {step_idx}: llm_cos={llm_cos:.6f} dit_cos={dit_cos:.6f} enc_cos={enc_cos:.6f}"
        )
        assert dit_cos >= 0.97, f"Step {step_idx} DiT patch cos={dit_cos:.6f}"
        assert enc_cos >= 0.9995, f"Step {step_idx} PatchEncoder cos={enc_cos:.6f}"

        turn.llm_hidden = backend.batched_llm.step(
            [turn.llm_row], ref_patch_emb.to(device="cuda", dtype=backend.dtype)
        )
    assert sum(dit_cosines) / len(dit_cosines) >= 0.995

    # 3. Vocoder SNR >= 60 dB on identical reference latents.
    ref_voc_stream = backend.batch_vocoder.create_stream()
    ref_latents_chunks = [
        ref_voc_stream.step(
            backend.denormalize_latents(patch.to(device="cuda", dtype=torch.float32))
        ).cpu()
        for patch in ref["dit_patches"]
    ]
    native_from_ref = torch.cat(ref_latents_chunks, dim=-1)
    ref_windowed = torch.cat(ref["voc_stream_chunks"], dim=-1)
    snr_vs_windowed = compute_snr_db(ref_windowed, native_from_ref)
    logger.info(
        f"Reference parity: vocoder SNR vs third_party windowed={snr_vs_windowed:.2f} dB"
    )
    assert (
        snr_vs_windowed >= 60.0
    ), f"Vocoder SNR vs reference windowed vocoder was {snr_vs_windowed:.2f} dB < 60 dB"
    backend.release_turn(turn)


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
                    "dots_llm_ms": 1.0,
                    "dit_ode_ms": 2.0,
                    "patch_encoder_ms": 0.5,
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


@pytest.mark.accelerator
@pytest.mark.benchmark
@pytest.mark.serial
def test_async_native_dots_gpu_nonblocking_and_eos_drain() -> None:
    from tests.unit_test.fixtures.accelerator import require_cuda

    require_cuda()
    model_path = require_model_dir("AMPHIONLIVE_TALKER_MODEL_DIR")
    native_backend = NativeDotsTalkerBackend(
        model_path=model_path,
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
    )
    hooks = TalkerHooks(async_backend)
    identity = SessionIdentity(id="gpu-async-e2e")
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
    finally:
        hooks.close(identity)
        async_backend.shutdown()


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


def test_batched_dit_and_patch_encoder_fp32_random_pool_equivalence() -> None:
    """BatchedDiT and BatchedPatchEncoder must match single-row fp32 reference with random-filled cache pools."""
    from sglang_omni.models.amphionlive.dots_native.config import (
        DotsDiTConfig,
        DotsLlmConfig,
        DotsModelConfig,
        DotsPatchEncoderConfig,
        DotsVocoderConfig,
    )
    from sglang_omni.models.amphionlive.dots_native.dit import (
        BatchedDiT,
        BatchedPatchEncoder,
        DiTDecodeRequest,
        DiTModel,
        PatchEncodeRequest,
        PatchEncoderModel,
        compute_invariant_rows,
        linear_padded,
    )

    torch.manual_seed(123)
    cfg = DotsModelConfig(
        latent_dim=8,
        patch_size=4,
        campplus_embedding_size=16,
        xvec_max_audio_seconds=10.0,
        fm_sigma=1e-5,
        llm=DotsLlmConfig(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            rms_norm_eps=1e-6,
            rope_theta=10000.0,
            max_position_embeddings=128,
            tie_word_embeddings=False,
        ),
        dit=DotsDiTConfig(
            hidden_size=16,
            ffn_hidden_size=32,
            num_layers=2,
            num_heads=2,
            modulation=True,
            qkv_bias=True,
            qk_norm=True,
            norm_layer="RMSNorm",
            rotary_bias=True,
            rotary_theta=10000.0,
        ),
        patch_encoder=DotsPatchEncoderConfig(
            hidden_size=16,
            ffn_hidden_size=32,
            num_layers=2,
            num_heads=2,
            norm_layer="RMSNorm",
            input_dim=8,
            causal=True,
            qkv_bias=True,
            qk_norm=True,
            rotary_bias=True,
            rotary_theta=10000.0,
        ),
        vocoder=DotsVocoderConfig(
            sample_rate=48000,
            upsample_rates=(2,),
            upsample_kernel_sizes=(4,),
            upsample_initial_channel=16,
            resblock="1",
            resblock_kernel_sizes=(3,),
            resblock_dilation_sizes=((1, 3),),
            downsample_rates=(2,),
            downsample_channels=(16,),
            activation="snake",
            snake_logscale=False,
            latent_dim=8,
            causal=True,
            mi_num_layers=1,
            causal_encoder=True,
            use_bias_at_final=True,
            use_tanh_at_final=True,
            num_decoder_lookahead=1,
            num_encoder_lookahead=1,
        ),
    )

    # Check linear_padded exactness on CPU
    lin_w = torch.randn(16, 16)
    lin_b = torch.randn(16)
    lin_x = torch.randn(2, 5, 16)
    assert compute_invariant_rows(lin_w, lin_b, 5, 2) == 10
    assert torch.allclose(
        linear_padded(lin_x, lin_w, lin_b, 16),
        torch.nn.functional.linear(lin_x, lin_w, lin_b),
        atol=1e-6,
    )

    dit_model = DiTModel(cfg).eval()
    coord_proj = torch.nn.Linear(cfg.latent_dim, cfg.dit.hidden_size).eval()
    batched_dit = BatchedDiT(
        dit_model,
        coord_proj,
        latent_patch_size=cfg.patch_size,
        max_rows=4,
        max_patches=8,
        length_buckets=(4, 8),
        ode_steps=3,
        guidance_scale=1.2,
        enable_cuda_graph=False,
        enable_compile=False,
    )
    # Fill KV pools with random garbage to prove masks completely isolate unallocated/reused slots
    batched_dit.key_cache.normal_()
    batched_dit.value_cache.normal_()

    cond_a = torch.randn(1, cfg.dit.hidden_size)
    cond_b = torch.randn(1, cfg.dit.hidden_size)
    unit_len = 1 + cfg.patch_size
    seq_a = torch.randn(1, 30, cfg.dit.hidden_size)
    cfg_a = torch.randn(1, 30, cfg.dit.hidden_size)
    seq_b = torch.randn(1, 30, cfg.dit.hidden_size)
    cfg_b = torch.randn(1, 30, cfg.dit.hidden_size)

    row_a = batched_dit.alloc_row(cond_a)
    assert row_a == 0
    noise_a0 = torch.randn(1, cfg.patch_size, cfg.latent_dim)
    out_a0 = batched_dit.decode(
        [
            DiTDecodeRequest(
                row_index=row_a,
                fm_sequence=seq_a,
                fm_cfg_sequence=cfg_a,
                fm_sequence_length=1,
                noise_patch=noise_a0,
            )
        ]
    )
    ref_a0 = batched_dit.decode_eager_single(seq_a, cfg_a, 1, noise_a0, cond_a)
    assert (out_a0 - ref_a0).abs().max().item() < 2e-5

    # Staggered join: row_a at patch 1 + row_b at patch 0 in the same batched call
    row_b = batched_dit.alloc_row(cond_b)
    assert row_b == 1
    noise_a1 = torch.randn(1, cfg.patch_size, cfg.latent_dim)
    noise_b0 = torch.randn(1, cfg.patch_size, cfg.latent_dim)
    mixed_out = batched_dit.decode(
        [
            DiTDecodeRequest(
                row_index=row_a,
                fm_sequence=seq_a,
                fm_cfg_sequence=cfg_a,
                fm_sequence_length=1 + unit_len,
                noise_patch=noise_a1,
            ),
            DiTDecodeRequest(
                row_index=row_b,
                fm_sequence=seq_b,
                fm_cfg_sequence=cfg_b,
                fm_sequence_length=1,
                noise_patch=noise_b0,
            ),
        ]
    )
    ref_a1 = batched_dit.decode_eager_single(
        seq_a, cfg_a, 1 + unit_len, noise_a1, cond_a
    )
    ref_b0 = batched_dit.decode_eager_single(seq_b, cfg_b, 1, noise_b0, cond_b)
    assert (mixed_out[0:1] - ref_a1).abs().max().item() < 2e-5
    assert (mixed_out[1:2] - ref_b0).abs().max().item() < 2e-5

    # Row release and reuse without clearing cache
    batched_dit.release_row(row_a)
    row_c = batched_dit.alloc_row(cond_b)
    assert row_c == 0
    out_c0 = batched_dit.decode(
        [
            DiTDecodeRequest(
                row_index=row_c,
                fm_sequence=seq_b,
                fm_cfg_sequence=cfg_b,
                fm_sequence_length=1,
                noise_patch=noise_b0,
            )
        ]
    )
    assert (out_c0 - ref_b0).abs().max().item() < 2e-5

    # BatchedPatchEncoder multi-row + random pool + row reuse equivalence
    enc_model = PatchEncoderModel(cfg).eval()
    batched_enc = BatchedPatchEncoder(
        enc_model,
        max_rows=4,
        max_patches=8,
        length_buckets=(4, 8),
        enable_cuda_graph=False,
        enable_compile=False,
    )
    ref_enc = BatchedPatchEncoder(
        enc_model,
        max_rows=2,
        max_patches=8,
        length_buckets=(4, 8),
        enable_cuda_graph=False,
        enable_compile=False,
    )
    batched_enc.key_cache.normal_()
    batched_enc.value_cache.normal_()
    batched_enc.conv_tails.normal_()

    ea = batched_enc.alloc_row()
    eb = batched_enc.alloc_row()
    ra = ref_enc.alloc_row()
    rb = ref_enc.alloc_row()
    assert ea == 0 and eb == 1 and ra == 0 and rb == 1
    p_a0 = torch.randn(1, cfg.patch_size, cfg.latent_dim)
    p_a1 = torch.randn(1, cfg.patch_size, cfg.latent_dim)
    p_b0 = torch.randn(1, cfg.patch_size, cfg.latent_dim)

    batched_ea0 = batched_enc.decode(
        [PatchEncodeRequest(row_index=ea, latent_patch=p_a0)]
    )
    ref_ra0 = ref_enc.decode([PatchEncodeRequest(row_index=ra, latent_patch=p_a0)])
    assert (batched_ea0 - ref_ra0).abs().max().item() < 2e-5

    mixed_enc = batched_enc.decode(
        [
            PatchEncodeRequest(row_index=ea, latent_patch=p_a1),
            PatchEncodeRequest(row_index=eb, latent_patch=p_b0),
        ]
    )
    ref_ra1 = ref_enc.decode([PatchEncodeRequest(row_index=ra, latent_patch=p_a1)])
    ref_rb0 = ref_enc.decode([PatchEncodeRequest(row_index=rb, latent_patch=p_b0)])
    assert (mixed_enc[0:1] - ref_ra1).abs().max().item() < 2e-5
    assert (mixed_enc[1:2] - ref_rb0).abs().max().item() < 2e-5

    batched_enc.release_row(ea)
    ec = batched_enc.alloc_row()
    assert ec == 0
    reused_enc = batched_enc.decode(
        [PatchEncodeRequest(row_index=ec, latent_patch=p_b0)]
    )
    assert (reused_enc - ref_rb0).abs().max().item() < 2e-5


def test_native_dots_warmup_skips_missing_default_voice(tmp_path: Path) -> None:
    """Warmup must not crash when voices/ is empty (e.g. HF export without --voices-dir)."""
    from sglang_omni.models.amphionlive.dots_native.speaker import (
        VoiceConditioningCache,
    )

    empty_voices_dir = tmp_path / "voices"
    empty_voices_dir.mkdir()
    backend = object.__new__(NativeDotsTalkerBackend)
    backend.default_voice = "serena"
    backend.enable_cuda_graph = False
    backend.device = torch.device("cpu")
    backend.voice_cache = VoiceConditioningCache(
        speaker_encoder=torch.nn.Identity(),
        xvec_proj=torch.nn.Identity(),
        voices_dir=empty_voices_dir,
        device=torch.device("cpu"),
        dtype=torch.float32,
        speaker_scale=1.0,
    )
    backend.warmup()
