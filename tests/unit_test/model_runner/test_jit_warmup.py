# SPDX-License-Identifier: Apache-2.0
"""Contract tests for parallel SGLang JIT kernel prewarming."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from sglang.srt.configs.model_config import AttentionArch
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.runtime_context import get_context

from sglang_omni.model_runner import jit_warmup, sglang_model_runner
from sglang_omni.model_runner.jit_warmup import (
    WarmupKernelSpec,
    build_jit_kernel_warmup_specs,
    start_jit_kernel_warmup,
)
from sglang_omni.model_runner.sglang_model_runner import SGLModelRunner


class StubModelConfig:
    """Minimal ModelConfig stand-in exposing fields read by JIT warmup."""

    def __init__(
        self,
        *,
        attention_arch: AttentionArch = AttentionArch.MHA,
        dtype: torch.dtype = torch.bfloat16,
        quantization: str | None = None,
        num_kv_heads: int = 8,
        head_dim: int = 128,
        v_head_dim: int = 128,
        vocab_size: int = 151936,
        hidden_act: str | None = "silu",
        intermediate_size: int | None = 6144,
        model_type: str | None = "qwen3",
        partial_rotary_factor: float = 1.0,
        use_qk_norm: bool = False,
    ) -> None:
        self.attention_arch = attention_arch
        self.dtype = dtype
        self.quantization = quantization
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.v_head_dim = v_head_dim
        self.vocab_size = vocab_size
        self.hf_text_config = SimpleNamespace(
            hidden_act=hidden_act,
            intermediate_size=intermediate_size,
            model_type=model_type,
            partial_rotary_factor=partial_rotary_factor,
            use_qk_norm=use_qk_norm,
        )

    def get_num_kv_heads(self, tp_size: int, dcp_size: int = 1) -> int:
        return max(1, self.num_kv_heads // (tp_size // dcp_size))


def test_start_jit_kernel_warmup_skips_non_cuda_platform(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-CUDA platforms must not query CUDA capabilities or start warmup threads."""
    monkeypatch.setattr(jit_warmup.current_platform, "is_cuda", lambda: False)

    def fail_if_called(gpu_id: int) -> tuple[int, int]:
        raise AssertionError(f"CUDA capability queried on non-CUDA for gpu {gpu_id}")

    monkeypatch.setattr(torch.cuda, "get_device_capability", fail_if_called)

    handle = start_jit_kernel_warmup(
        model_config=StubModelConfig(),
        gpu_id=0,
        tp_size=1,
        attn_tp_size=1,
        attn_dcp_size=1,
        kv_cache_dtype_name="auto",
    )

    assert handle is None


def test_start_jit_kernel_warmup_skips_when_crash_on_jit_compile_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SGLANG_CRASH_ON_JIT_COMPILE=1 disables speculative prewarm to avoid false crashes."""
    monkeypatch.setattr(jit_warmup.current_platform, "is_cuda", lambda: True)
    monkeypatch.setenv("SGLANG_CRASH_ON_JIT_COMPILE", "1")

    def fail_if_called(gpu_id: int) -> tuple[int, int]:
        raise AssertionError(f"Warmup should skip before querying gpu {gpu_id}")

    monkeypatch.setattr(torch.cuda, "get_device_capability", fail_if_called)

    handle = start_jit_kernel_warmup(
        model_config=StubModelConfig(),
        gpu_id=0,
        tp_size=1,
        attn_tp_size=1,
        attn_dcp_size=1,
        kv_cache_dtype_name="auto",
    )

    assert handle is None


@pytest.mark.parametrize(
    (
        "model_config",
        "tp_size",
        "attn_tp_size",
        "attn_dcp_size",
        "kv_cache_dtype_name",
        "max_vector_bytes",
        "expected_names",
        "expected_kv_args",
    ),
    [
        pytest.param(
            StubModelConfig(),
            1,
            1,
            1,
            "auto",
            16,
            [
                "kvcache(2048,2048)",
                "activation(torch.bfloat16)",
                "fused_rope(128,torch.bfloat16)",
                "qknorm(128,torch.bfloat16)",
                "clamp_position(torch.int64)",
                "sampling_argmax(torch.float32)",
            ],
            [(2048, 2048, 0)],
            id="dense-qwen3-bf16-sm90",
        ),
        pytest.param(
            StubModelConfig(
                num_kv_heads=12,
                head_dim=64,
                v_head_dim=64,
                model_type="minicpmtts",
            ),
            1,
            1,
            1,
            "auto",
            16,
            [
                "kvcache(1536,1536)",
                "activation(torch.bfloat16)",
                "fused_rope(64,torch.bfloat16)",
                "clamp_position(torch.int64)",
                "sampling_argmax(torch.float32)",
            ],
            [(1536, 1536, 0)],
            id="non-qknorm-talker-head64",
        ),
        pytest.param(
            StubModelConfig(
                num_kv_heads=8,
                head_dim=192,
                v_head_dim=128,
                intermediate_size=6144,
                model_type="llama",
                use_qk_norm=True,
            ),
            4,
            2,
            2,
            "fp8_e4m3",
            16,
            [
                "kvcache(1536,1024)",
                "activation(torch.bfloat16)",
                "clamp_position(torch.int64)",
                "sampling_argmax(torch.float32)",
            ],
            [(1536, 1024, 0)],
            id="asymmetric-fp8-attn-tp2-dcp2-vs-model-tp4",
        ),
        pytest.param(
            StubModelConfig(attention_arch=AttentionArch.MLA),
            1,
            1,
            1,
            "auto",
            16,
            [
                "activation(torch.bfloat16)",
                "clamp_position(torch.int64)",
                "sampling_argmax(torch.float32)",
            ],
            [],
            id="mla-skips-kvcache-rope-qknorm",
        ),
        pytest.param(
            StubModelConfig(
                quantization="fp8",
                hidden_act="relu",
                intermediate_size=None,
                vocab_size=3073,
                model_type="llama",
                partial_rotary_factor=0.25,
            ),
            1,
            1,
            1,
            "auto",
            16,
            ["clamp_position(torch.int64)"],
            [],
            id="quantized-nongated-unaligned-vocab-partial-rope",
        ),
        pytest.param(
            StubModelConfig(
                intermediate_size=1368,
                vocab_size=151748,
                model_type="llama",
                use_qk_norm=True,
            ),
            1,
            1,
            1,
            "auto",
            32,
            [
                "kvcache(2048,2048)",
                "fused_rope(128,torch.bfloat16)",
                "qknorm(128,torch.bfloat16)",
                "clamp_position(torch.int64)",
            ],
            [(2048, 2048, 0)],
            id="sm100-32b-vector-alignment-explicit-qknorm",
        ),
    ],
)
def test_build_jit_kernel_warmup_specs_selects_and_filters_kernels(
    monkeypatch: pytest.MonkeyPatch,
    model_config: StubModelConfig,
    tp_size: int,
    attn_tp_size: int,
    attn_dcp_size: int,
    kv_cache_dtype_name: str,
    max_vector_bytes: int,
    expected_names: list[str],
    expected_kv_args: list[tuple[int, int, int]],
) -> None:
    """Kernel selection matches KV geometry, dtype, activation, and direct JIT builders."""
    kv_calls: list[tuple[int, int, int]] = []
    activation_calls: list[tuple[torch.dtype, bool]] = []
    rope_calls: list[tuple[bool, int, torch.dtype, torch.dtype]] = []
    qknorm_calls: list[tuple[int, torch.dtype]] = []
    clamp_calls: list[torch.dtype] = []
    argmax_calls: list[torch.dtype] = []

    monkeypatch.setattr(
        jit_warmup.envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE, "get", lambda: False
    )
    monkeypatch.setattr(
        jit_warmup.kvcache_ops,
        "_jit_kvcache_module",
        lambda key_bytes, value_bytes, num_threads: kv_calls.append(
            (key_bytes, value_bytes, num_threads)
        ),
    )
    monkeypatch.setattr(
        jit_warmup,
        "activation_module",
        lambda dtype, *, fast_math: activation_calls.append((dtype, fast_math)),
    )
    monkeypatch.setattr(
        jit_warmup.rope_ops,
        "_jit_fused_rope_module",
        lambda is_neox, rotary_dim, dtype, q_dtype: rope_calls.append(
            (is_neox, rotary_dim, dtype, q_dtype)
        ),
    )
    monkeypatch.setattr(
        jit_warmup.norm_ops,
        "_jit_qknorm_module",
        lambda head_dim, dtype: qknorm_calls.append((head_dim, dtype)),
    )
    monkeypatch.setattr(
        jit_warmup.clamp_position_ops,
        "_jit_clamp_position_module",
        lambda dtype: clamp_calls.append(dtype),
    )
    monkeypatch.setattr(
        jit_warmup.argmax_jit,
        "_jit_argmax_module",
        lambda dtype: argmax_calls.append(dtype),
    )

    specs = build_jit_kernel_warmup_specs(
        model_config,
        tp_size=tp_size,
        attn_tp_size=attn_tp_size,
        attn_dcp_size=attn_dcp_size,
        kv_cache_dtype_name=kv_cache_dtype_name,
        max_vector_bytes=max_vector_bytes,
    )

    assert [spec.name for spec in specs] == expected_names
    for spec in specs:
        spec.action()

    assert kv_calls == expected_kv_args
    assert clamp_calls == [torch.int64]
    if f"activation({model_config.dtype})" in expected_names:
        assert activation_calls == [(model_config.dtype, True)]
    else:
        assert activation_calls == []
    if f"fused_rope({model_config.head_dim},{model_config.dtype})" in expected_names:
        assert rope_calls == [
            (True, model_config.head_dim, model_config.dtype, model_config.dtype)
        ]
    else:
        assert rope_calls == []
    if f"qknorm({model_config.head_dim},{model_config.dtype})" in expected_names:
        assert qknorm_calls == [(model_config.head_dim, model_config.dtype)]
    else:
        assert qknorm_calls == []
    if "sampling_argmax(torch.float32)" in expected_names:
        assert argmax_calls == [torch.float32]
    else:
        assert argmax_calls == []


def test_parallel_warmup_runs_concurrently_and_isolates_builder_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Workers compile concurrently on the target GPU and isolate individual failures."""
    barrier = threading.Barrier(2, timeout=5.0)
    devices_seen: list[int] = []
    lock = threading.Lock()
    completed: list[str] = []

    def record_device(gpu_id: int) -> None:
        with lock:
            devices_seen.append(gpu_id)

    def first_builder() -> None:
        barrier.wait()
        with lock:
            completed.append("first")

    def second_builder() -> None:
        barrier.wait()
        with lock:
            completed.append("second")

    def failing_builder() -> None:
        raise RuntimeError("simulated nvcc failure")

    specs = [
        WarmupKernelSpec(name="first", action=first_builder),
        WarmupKernelSpec(name="second", action=second_builder),
        WarmupKernelSpec(name="failing", action=failing_builder),
    ]

    monkeypatch.setattr(jit_warmup.current_platform, "is_cuda", lambda: True)
    monkeypatch.delenv("SGLANG_CRASH_ON_JIT_COMPILE", raising=False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda gpu_id: (9, 0))
    monkeypatch.setattr(torch.cuda, "set_device", record_device)
    monkeypatch.setattr(
        jit_warmup,
        "build_jit_kernel_warmup_specs",
        lambda *args, **kwargs: specs,
    )

    handle = start_jit_kernel_warmup(
        model_config=StubModelConfig(),
        gpu_id=3,
        tp_size=1,
        attn_tp_size=1,
        attn_dcp_size=1,
        kv_cache_dtype_name="auto",
    )
    assert handle is not None

    results = handle.join()

    assert sorted(completed) == ["first", "second"]
    assert devices_seen == [3, 3, 3]
    result_by_name = {result.name: result for result in results}
    assert result_by_name["first"].error_message is None
    assert result_by_name["second"].error_message is None
    assert result_by_name["failing"].error_message is not None
    assert "simulated nvcc failure" in result_by_name["failing"].error_message
    assert handle.join() == []


@pytest.mark.parametrize("raise_in_base_init", [False, True])
def test_sgl_model_runner_init_starts_warmup_before_base_init_and_joins_on_exit(
    monkeypatch: pytest.MonkeyPatch,
    raise_in_base_init: bool,
) -> None:
    """SGLModelRunner starts JIT warmup with attention TP/DCP sizes and joins in finally."""
    events: list[str] = []

    class FakeWarmupHandle:
        def join(self) -> list[object]:
            events.append("join")
            return []

    def fake_start(
        *,
        model_config: StubModelConfig,
        gpu_id: int,
        tp_size: int,
        attn_tp_size: int,
        attn_dcp_size: int,
        kv_cache_dtype_name: str,
    ) -> FakeWarmupHandle:
        assert gpu_id == 1
        assert tp_size == 1
        assert attn_tp_size == 1
        assert attn_dcp_size == 1
        assert kv_cache_dtype_name == "auto"
        events.append("start")
        return FakeWarmupHandle()

    def fake_base_init(self: SGLModelRunner, **kwargs) -> None:
        events.append("base_init")
        if raise_in_base_init:
            raise RuntimeError("boom during load_model")
        else:
            pass

    monkeypatch.setattr(SGLModelRunner, "register_omni_model", lambda self: None)
    monkeypatch.setattr(sglang_model_runner, "start_jit_kernel_warmup", fake_start)
    monkeypatch.setattr(sglang_model_runner.current_platform, "is_cuda", lambda: False)
    monkeypatch.setattr(ModelRunner, "__init__", fake_base_init)

    with get_context().override_server_args():
        if raise_in_base_init:
            with pytest.raises(RuntimeError, match="boom during load_model"):
                SGLModelRunner(
                    model_config=StubModelConfig(),
                    server_args=None,
                    gpu_id=1,
                    nccl_port=0,
                )
        else:
            SGLModelRunner(
                model_config=StubModelConfig(),
                server_args=None,
                gpu_id=1,
                nccl_port=0,
            )

    assert events == ["start", "base_init", "join"]


@pytest.mark.accelerator
def test_real_cuda_parallel_jit_warmup_populates_cache_and_hits_under_crash_gate(
    tmp_path: Path,
) -> None:
    """Cold CUDA warmup builds all six JIT .so modules; warm lookup passes SGLANG_CRASH_ON_JIT_COMPILE=1."""
    if not jit_warmup.current_platform.is_cuda() or not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    else:
        pass
    cache_dir = tmp_path / "jit_cache"
    cold_script = """
from types import SimpleNamespace
import torch
from sglang.srt.configs.model_config import AttentionArch
from sglang_omni.model_runner.jit_warmup import start_jit_kernel_warmup

class Config:
    attention_arch = AttentionArch.MHA
    dtype = torch.bfloat16
    quantization = None
    head_dim = 128
    v_head_dim = 128
    vocab_size = 151936
    hf_text_config = SimpleNamespace(
        hidden_act="silu",
        intermediate_size=6144,
        model_type="qwen3",
    )

    def get_num_kv_heads(self, tp_size: int, dcp_size: int = 1) -> int:
        return 8 // (tp_size // dcp_size)

handle = start_jit_kernel_warmup(
    model_config=Config(),
    gpu_id=0,
    tp_size=1,
    attn_tp_size=1,
    attn_dcp_size=1,
    kv_cache_dtype_name="auto",
)
assert handle is not None
results = handle.join()
assert len(results) == 6
errors = [r for r in results if r.error_message is not None]
assert not errors, f"unexpected JIT warmup errors: {errors}"
"""
    cold_env = os.environ.copy()
    cold_env["SGLANG_JIT_CACHE_DIR"] = str(cache_dir)
    cold_env.pop("SGLANG_CRASH_ON_JIT_COMPILE", None)
    cold_run = subprocess.run(
        [sys.executable, "-c", cold_script],
        env=cold_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert cold_run.returncode == 0, f"cold stderr:\n{cold_run.stderr}"

    built_names = sorted(path.name for path in cache_dir.rglob("*.so"))
    for prefix in (
        "sgl_kernel_jit_kvcache_",
        "sgl_kernel_jit_activation_",
        "sgl_kernel_jit_fused_rope_",
        "sgl_kernel_jit_qknorm_",
        "sgl_kernel_jit_clamp_position_",
        "sgl_kernel_jit_sampling_argmax_",
    ):
        assert any(
            name.startswith(prefix) for name in built_names
        ), f"missing {prefix}* in {built_names}"

    warm_script = """
from types import SimpleNamespace
import torch
from sglang.kernels.ops.activation.activation import activation_module
from sglang.kernels.ops.attention import clamp_position
from sglang.kernels.ops.attention import rope as rope_ops
from sglang.kernels.ops.kvcache.kvcache import can_use_store_cache
from sglang.kernels.ops.layernorm.norm import can_use_fused_inplace_qknorm
from sglang.kernels.ops.sampling import argmax_jit
from sglang.srt.configs.model_config import AttentionArch
from sglang_omni.model_runner.jit_warmup import start_jit_kernel_warmup

class Config:
    attention_arch = AttentionArch.MHA
    dtype = torch.bfloat16
    quantization = None
    head_dim = 128
    v_head_dim = 128
    vocab_size = 151936
    hf_text_config = SimpleNamespace(
        hidden_act="silu",
        intermediate_size=6144,
        model_type="qwen3",
    )

    def get_num_kv_heads(self, tp_size: int, dcp_size: int = 1) -> int:
        return 8 // (tp_size // dcp_size)

assert start_jit_kernel_warmup(
    model_config=Config(),
    gpu_id=0,
    tp_size=1,
    attn_tp_size=1,
    attn_dcp_size=1,
    kv_cache_dtype_name="auto",
) is None
assert can_use_store_cache(2048, 2048)
assert activation_module(torch.bfloat16, fast_math=True) is not None
assert rope_ops._jit_fused_rope_module(True, 128, torch.bfloat16, torch.bfloat16) is not None
assert can_use_fused_inplace_qknorm(128, torch.bfloat16)
assert clamp_position._jit_clamp_position_module(torch.int64) is not None
assert argmax_jit._jit_argmax_module(torch.float32) is not None
"""
    warm_env = cold_env.copy()
    warm_env["SGLANG_CRASH_ON_JIT_COMPILE"] = "1"
    warm_run = subprocess.run(
        [sys.executable, "-c", warm_script],
        env=warm_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert warm_run.returncode == 0, f"warm stderr:\n{warm_run.stderr}"
