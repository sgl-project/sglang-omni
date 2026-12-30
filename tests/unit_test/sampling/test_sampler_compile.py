# SPDX-License-Identifier: Apache-2.0
"""Tests for compiling the sampler functions while a model loads."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from flashinfer.sampling import get_sampling_module
from sglang.srt.layers.sampler import multinomial_with_seed
from sglang.srt.sampling.penaltylib.repetition_penalty import apply_scaling_penalties
from sglang.srt.utils import DynamicGradMode
from torch._dynamo.utils import counters

from sglang_omni.sampling import flashinfer_prewarm, sampler_compile
from sglang_omni.sampling.sampler_compile import (
    SamplerCompileForms,
    compile_sampler_functions,
)

VOCAB_SIZE = 3072


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_compiled_forms_serve_views_and_standalone_tensors_at_every_batch_size() -> (
    None
):
    torch.compiler.reset()
    device = torch.device("cuda", torch.cuda.current_device())
    compile_sampler_functions(
        SamplerCompileForms(
            device=device,
            vocab_size=VOCAB_SIZE,
            seeded_log_probability_dtype=torch.float64,
            penalized_logits_dtype=torch.bfloat16,
        )
    )
    compiled_frames = counters["frames"]["ok"]

    seed_buffer = torch.arange(64, device=device)
    logits_buffer = torch.randn(64, VOCAB_SIZE, dtype=torch.bfloat16, device=device)
    with DynamicGradMode():
        for rows in (1, 2, 5, 13):
            log_probabilities = torch.randn(
                rows, VOCAB_SIZE, dtype=torch.float64, device=device
            )
            positions = torch.arange(rows, device=device)
            multinomial_with_seed(log_probabilities, seed_buffer[:rows], positions)
            multinomial_with_seed(
                log_probabilities, seed_buffer[:rows].clone(), positions
            )
            penalties = torch.ones(rows, VOCAB_SIZE, device=device)
            apply_scaling_penalties(logits_buffer[:rows], penalties)
            apply_scaling_penalties(logits_buffer[:rows].clone(), penalties)
        assert counters["frames"]["ok"] == compiled_frames

        apply_scaling_penalties(
            torch.randn(2, VOCAB_SIZE, dtype=torch.float16, device=device),
            torch.ones(2, VOCAB_SIZE, device=device),
        )
    assert counters["frames"]["ok"] == compiled_frames + 1


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("should_load_flashinfer_sampling", [False, True])
def test_flashinfer_form_loads_the_sampling_module(
    should_load_flashinfer_sampling: bool,
) -> None:
    get_sampling_module.cache_clear()

    compile_sampler_functions(
        SamplerCompileForms(
            device=torch.device("cuda", torch.cuda.current_device()),
            vocab_size=VOCAB_SIZE,
            should_load_flashinfer_sampling=should_load_flashinfer_sampling,
        )
    )

    assert get_sampling_module.cache_info().currsize == int(
        should_load_flashinfer_sampling
    )


class RecordingSamplingSpec:
    def __init__(
        self,
        *,
        is_aot: bool,
        is_compiled: bool,
        lock_path: Path,
        compile_on_lock: bool = False,
    ) -> None:
        self.is_aot = is_aot
        self.is_compiled = is_compiled
        self.lock_path = lock_path
        self.compile_on_lock = compile_on_lock
        self.build_calls: int = 0

    def build(self) -> None:
        self.build_calls += 1
        self.is_compiled = True


class RecordingFileLock:
    def __init__(
        self,
        path: Path,
        *,
        thread_local: bool = False,
        on_enter: object = None,
    ) -> None:
        self.path = path
        self.thread_local = thread_local
        self.on_enter = on_enter

    def __enter__(self) -> RecordingFileLock:
        if callable(self.on_enter):
            self.on_enter()
        else:
            pass
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        return None


@pytest.mark.parametrize(
    ("is_aot", "is_compiled", "expected_started", "expected_builds"),
    [
        (True, False, False, 0),
        (False, True, False, 0),
        (False, False, True, 1),
    ],
    ids=["aot_skips", "compiled_skips", "uncompiled_builds"],
)
def test_flashinfer_sampling_prewarm_builds_only_uncompiled_spec(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    is_aot: bool,
    is_compiled: bool,
    expected_started: bool,
    expected_builds: int,
) -> None:
    spec = RecordingSamplingSpec(
        is_aot=is_aot,
        is_compiled=is_compiled,
        lock_path=tmp_path / "sampling.lock",
    )
    monkeypatch.delenv("SGLANG_CRASH_ON_JIT_COMPILE", raising=False)
    monkeypatch.delenv("FLASHINFER_DISABLE_JIT", raising=False)
    monkeypatch.setattr(flashinfer_prewarm, "is_cuda_platform", lambda: True)
    monkeypatch.setattr(flashinfer_prewarm.FLASHINFER_PREWARM_STATE, "worker", None)
    monkeypatch.setattr(
        flashinfer_prewarm, "load_flashinfer_sampling_spec", lambda: spec
    )
    monkeypatch.setattr(
        flashinfer_prewarm,
        "make_flashinfer_file_lock",
        lambda path: RecordingFileLock(path, thread_local=False),
    )

    started = sampler_compile.start_flashinfer_sampling_prewarm()
    sampler_compile.wait_flashinfer_sampling_prewarm()

    assert started is expected_started, "prewarm start status matches spec state"
    assert spec.build_calls == expected_builds, "build count matches spec state"


def test_flashinfer_sampling_prewarm_skips_rebuild_when_peer_compiles_under_lock(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    spec = RecordingSamplingSpec(
        is_aot=False,
        is_compiled=False,
        lock_path=tmp_path / "sampling.lock",
    )
    seen_locks: list[Path] = []

    def make_lock(path: Path) -> RecordingFileLock:
        seen_locks.append(path)

        def peer_finishes_build() -> None:
            spec.is_compiled = True

        return RecordingFileLock(path, thread_local=False, on_enter=peer_finishes_build)

    monkeypatch.delenv("SGLANG_CRASH_ON_JIT_COMPILE", raising=False)
    monkeypatch.delenv("FLASHINFER_DISABLE_JIT", raising=False)
    monkeypatch.setattr(flashinfer_prewarm, "is_cuda_platform", lambda: True)
    monkeypatch.setattr(flashinfer_prewarm.FLASHINFER_PREWARM_STATE, "worker", None)
    monkeypatch.setattr(
        flashinfer_prewarm, "load_flashinfer_sampling_spec", lambda: spec
    )
    monkeypatch.setattr(flashinfer_prewarm, "make_flashinfer_file_lock", make_lock)

    started = sampler_compile.start_flashinfer_sampling_prewarm()
    sampler_compile.wait_flashinfer_sampling_prewarm()

    assert started is True, "uncompiled spec starts background prewarm worker"
    assert seen_locks == [
        tmp_path / "sampling.lock"
    ], "prewarm acquires FlashInfer's per-module lock"
    assert spec.build_calls == 0, "prewarm skips rebuild after peer compiles under lock"


def test_flashinfer_sampling_prewarm_skips_when_crash_on_jit_compile_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SGLANG_CRASH_ON_JIT_COMPILE", "true")
    monkeypatch.delenv("FLASHINFER_DISABLE_JIT", raising=False)
    monkeypatch.setattr(flashinfer_prewarm, "is_cuda_platform", lambda: True)
    monkeypatch.setattr(flashinfer_prewarm.FLASHINFER_PREWARM_STATE, "worker", None)

    started = sampler_compile.start_flashinfer_sampling_prewarm()

    assert started is False, "prewarm stays off under SGLANG_CRASH_ON_JIT_COMPILE"


def test_flashinfer_sampling_prewarm_skips_when_flashinfer_jit_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("SGLANG_CRASH_ON_JIT_COMPILE", raising=False)
    monkeypatch.setenv("FLASHINFER_DISABLE_JIT", "1")
    monkeypatch.setattr(flashinfer_prewarm, "is_cuda_platform", lambda: True)
    monkeypatch.setattr(flashinfer_prewarm.FLASHINFER_PREWARM_STATE, "worker", None)

    started = sampler_compile.start_flashinfer_sampling_prewarm()

    assert started is False, "prewarm stays off under FLASHINFER_DISABLE_JIT"


def test_flashinfer_sampling_prewarm_returns_false_without_publishing_failed_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_spec() -> object:
        raise RuntimeError("spec lookup failed")

    monkeypatch.delenv("SGLANG_CRASH_ON_JIT_COMPILE", raising=False)
    monkeypatch.delenv("FLASHINFER_DISABLE_JIT", raising=False)
    monkeypatch.setattr(flashinfer_prewarm, "is_cuda_platform", lambda: True)
    monkeypatch.setattr(flashinfer_prewarm.FLASHINFER_PREWARM_STATE, "worker", None)
    monkeypatch.setattr(flashinfer_prewarm, "load_flashinfer_sampling_spec", fail_spec)

    started = sampler_compile.start_flashinfer_sampling_prewarm()

    assert (
        started is False
    ), "failed spec lookup must not raise or claim prewarm started"
    assert (
        flashinfer_prewarm.FLASHINFER_PREWARM_STATE.worker is None
    ), "failed start must not publish an unstarted worker"


def test_defer_flashinfer_sampling_load_waits_and_loads_on_scope_exit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []

    def record_prewarm() -> bool:
        events.append("prewarm")
        return True

    def record_wait() -> None:
        events.append("wait")

    def record_sample(
        *,
        probs: torch.Tensor,
        top_k: int,
        top_p: float,
        filter_apply_order: str,
    ) -> None:
        assert probs.shape == (1, 64) and top_k == 1 and top_p == 1.0
        assert filter_apply_order == "joint"
        events.append("load")

    monkeypatch.setattr(
        sampler_compile, "start_flashinfer_sampling_prewarm", record_prewarm
    )
    monkeypatch.setattr(
        sampler_compile, "wait_flashinfer_sampling_prewarm", record_wait
    )
    monkeypatch.setattr(
        sampler_compile,
        "top_k_top_p_sampling_from_probs",
        record_sample,
        raising=False,
    )

    with sampler_compile.defer_flashinfer_sampling_load():
        sampler_compile.compile_sampler_functions(
            SamplerCompileForms(
                device=torch.device("cpu"),
                vocab_size=64,
                should_load_flashinfer_sampling=True,
            )
        )
        events.append("next_stage")

    assert events == [
        "prewarm",
        "next_stage",
        "wait",
        "load",
    ], "deferred scope starts prewarm, runs later stages, then waits and loads"


def test_defer_flashinfer_sampling_load_joins_waiter_without_loading_on_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []

    def record_prewarm() -> bool:
        events.append("prewarm")
        flashinfer_prewarm.register_flashinfer_prewarm_waiter(record_wait)
        return True

    def record_wait() -> None:
        events.append("wait")

    def record_sample(**kwargs: object) -> None:
        events.append(f"unexpected_load:{len(kwargs)}")

    monkeypatch.setattr(
        sampler_compile, "start_flashinfer_sampling_prewarm", record_prewarm
    )
    monkeypatch.setattr(
        sampler_compile, "wait_flashinfer_sampling_prewarm", record_wait
    )
    monkeypatch.setattr(
        sampler_compile,
        "top_k_top_p_sampling_from_probs",
        record_sample,
        raising=False,
    )

    with pytest.raises(RuntimeError, match="stage failed"):
        with sampler_compile.defer_flashinfer_sampling_load():
            sampler_compile.compile_sampler_functions(
                SamplerCompileForms(
                    device=torch.device("cpu"),
                    vocab_size=64,
                    should_load_flashinfer_sampling=True,
                )
            )
            raise RuntimeError("stage failed")

    assert events == [
        "prewarm",
        "wait",
    ], "failed deferred scope joins prewarm thread without running warmup load"
