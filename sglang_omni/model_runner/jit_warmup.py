# SPDX-License-Identifier: Apache-2.0
"""Parallel background prewarming for SGLang JIT CUDA kernels during runner startup.

Temporary startup optimization for our pinned SGLang release until SGLang ships
native startup prewarming covering kvcache, activation, fused_rope, qknorm,
clamp_position, and sampling_argmax.
"""

from __future__ import annotations

import logging
import time
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from typing import Protocol

import torch
from sglang.kernels.ops.activation.activation import activation_module
from sglang.kernels.ops.attention import clamp_position as clamp_position_ops
from sglang.kernels.ops.attention import rope as rope_ops
from sglang.kernels.ops.kvcache import kvcache as kvcache_ops
from sglang.kernels.ops.layernorm import norm as norm_ops
from sglang.kernels.ops.sampling import argmax_jit
from sglang.srt.configs.model_config import AttentionArch, ModelConfig
from sglang.srt.environ import envs

from sglang_omni.platforms import current_platform

logger = logging.getLogger(__name__)

MAX_WARMUP_WORKERS = 6
SM100_COMPUTE_MAJOR = 10
SM100_MAX_VECTOR_BYTES = 32
DEFAULT_MAX_VECTOR_BYTES = 16
ACTIVATION_DTYPES: tuple[torch.dtype, ...] = (torch.bfloat16, torch.float16)
FUSED_ROPE_HEAD_DIMS: frozenset[int] = frozenset({64, 128, 256, 512})
QKNORM_HEAD_DIMS: frozenset[int] = frozenset({64, 128, 256, 512, 1024})
QKNORM_MODEL_TYPE_TOKENS: tuple[str, ...] = ("qwen3", "gemma3", "olmo2", "cohere2")
GATED_ACTIVATION_NAMES: frozenset[str] = frozenset(
    {"silu", "gelu", "gelu_pytorch_tanh", "gelu_new", "swiglu"}
)
FP8_KV_CACHE_DTYPE_NAMES: frozenset[str] = frozenset({"fp8_e4m3", "fp8_e5m2", "mxfp8"})
BF16_KV_CACHE_DTYPE_NAMES: frozenset[str] = frozenset({"bf16", "bfloat16"})
ARGMAX_DTYPE = torch.float32
CLAMP_POSITION_DTYPE = torch.int64
KVCACHE_AUTO_THREADS = 0


class WarmupAction(Protocol):
    """Zero-argument kernel builder triggered during startup prewarm."""

    def __call__(self) -> None: ...


@dataclass(frozen=True, kw_only=True)
class WarmupKernelSpec:
    """Description of one JIT kernel prewarm task."""

    name: str
    action: WarmupAction


@dataclass(frozen=True, kw_only=True)
class WarmupKernelResult:
    """Timing and error outcome for one local JIT prewarm task."""

    name: str
    elapsed_seconds: float
    error_message: str | None


class JitKernelWarmup:
    """Handle for draining background JIT kernel builds before graph capture."""

    def __init__(
        self,
        *,
        executor: ThreadPoolExecutor,
        futures: list[Future[WarmupKernelResult]],
        started_at_seconds: float,
    ) -> None:
        self.executor = executor
        self.futures = futures
        self.started_at_seconds = started_at_seconds
        self.joined = False

    def join(self) -> list[WarmupKernelResult]:
        """Wait for all queued JIT kernel builds to finish."""
        if self.joined:
            return []
        else:
            self.joined = True

        try:
            wait(self.futures)
            results = [future.result() for future in self.futures]
        finally:
            self.executor.shutdown(wait=True)

        elapsed_seconds = time.perf_counter() - self.started_at_seconds
        failed_results = [
            result for result in results if result.error_message is not None
        ]
        if failed_results:
            failure_summary = ", ".join(
                f"{result.name}: {result.error_message}" for result in failed_results
            )
            logger.debug(
                f"Parallel JIT warmup finished in {elapsed_seconds:.2f} s "
                f"with skipped builds ({failure_summary})"
            )
        else:
            kernel_summary = ", ".join(
                f"{result.name}={result.elapsed_seconds:.2f}s" for result in results
            )
            logger.debug(
                f"Parallel JIT warmup finished in {elapsed_seconds:.2f} s "
                f"({kernel_summary})"
            )
        return results


def max_vector_bytes_for_device(gpu_id: int) -> int:
    """Return vectorized load width in bytes used by SGLang CUDA JIT kernels."""
    major, _ = torch.cuda.get_device_capability(gpu_id)
    if major >= SM100_COMPUTE_MAJOR:
        return SM100_MAX_VECTOR_BYTES
    else:
        return DEFAULT_MAX_VECTOR_BYTES


def resolve_kv_cache_element_bytes(
    model_config: ModelConfig,
    kv_cache_dtype_name: str,
) -> int | None:
    """Resolve KV-cache storage element size in bytes before weights load."""
    if kv_cache_dtype_name == "auto":
        # note (0xtoward): quantized checkpoints can override auto to FP8 inside
        # configure_kv_cache_dtype after load_model, so avoid guessing their width.
        if model_config.quantization is not None:
            return None
        else:
            return model_config.dtype.itemsize
    elif kv_cache_dtype_name in FP8_KV_CACHE_DTYPE_NAMES:
        return 1
    elif kv_cache_dtype_name in BF16_KV_CACHE_DTYPE_NAMES:
        return 2
    else:
        return None


def resolve_kv_cache_row_bytes(
    model_config: ModelConfig,
    attn_tp_size: int,
    attn_dcp_size: int,
    kv_cache_dtype_name: str,
) -> tuple[int, int] | None:
    """Compute per-rank K and V row widths in bytes for standard MHA/GQA pools."""
    if model_config.attention_arch == AttentionArch.MLA:
        return None
    else:
        pass

    element_size_bytes = resolve_kv_cache_element_bytes(
        model_config, kv_cache_dtype_name
    )
    if element_size_bytes is None:
        return None
    else:
        pass

    kv_head_count_per_rank = model_config.get_num_kv_heads(attn_tp_size, attn_dcp_size)
    key_head_dim = model_config.head_dim
    value_head_dim = model_config.v_head_dim
    if kv_head_count_per_rank <= 0 or key_head_dim <= 0 or value_head_dim <= 0:
        return None
    else:
        return (
            kv_head_count_per_rank * key_head_dim * element_size_bytes,
            kv_head_count_per_rank * value_head_dim * element_size_bytes,
        )


def should_warmup_activation(
    model_config: ModelConfig,
    tp_size: int,
    max_vector_bytes: int,
) -> bool:
    """Whether the model uses the vectorized SGLang JIT gated activation kernel."""
    if model_config.dtype not in ACTIVATION_DTYPES:
        return False
    else:
        pass

    text_config = model_config.hf_text_config
    hidden_activation = getattr(text_config, "hidden_act", None)
    if (
        not isinstance(hidden_activation, str)
        or hidden_activation.lower() not in GATED_ACTIVATION_NAMES
    ):
        return False
    else:
        pass

    intermediate_size = getattr(text_config, "intermediate_size", None)
    if not isinstance(intermediate_size, int) or intermediate_size <= 0:
        return False
    else:
        pass

    vector_elements = max_vector_bytes // model_config.dtype.itemsize
    return (
        intermediate_size % tp_size == 0
        and (intermediate_size // tp_size) % vector_elements == 0
    )


def should_warmup_argmax(
    model_config: ModelConfig,
    max_vector_bytes: int,
) -> bool:
    """Whether fp32 logits satisfy SGLang JIT argmax vector alignment."""
    vocab_size = model_config.vocab_size
    vector_elements = max_vector_bytes // ARGMAX_DTYPE.itemsize
    return vocab_size > 0 and vocab_size % vector_elements == 0


def resolve_fused_rope_dim(model_config: ModelConfig) -> int | None:
    """Return NeoX fused RoPE dimension when this model uses SGLang's JIT RoPE."""
    if model_config.attention_arch == AttentionArch.MLA:
        return None
    else:
        pass

    if model_config.dtype not in ACTIVATION_DTYPES:
        return None
    else:
        pass

    head_dim = model_config.head_dim
    if head_dim not in FUSED_ROPE_HEAD_DIMS:
        return None
    else:
        pass

    partial_rotary_factor = getattr(
        model_config.hf_text_config, "partial_rotary_factor", 1.0
    )
    if (
        isinstance(partial_rotary_factor, bool)
        or not isinstance(partial_rotary_factor, (int, float))
        or partial_rotary_factor <= 0.0
        or partial_rotary_factor > 1.0
    ):
        return None
    else:
        pass

    rotary_dim = int(head_dim * partial_rotary_factor)
    if rotary_dim not in FUSED_ROPE_HEAD_DIMS:
        return None
    else:
        return rotary_dim


def should_warmup_qknorm(model_config: ModelConfig) -> bool:
    """Whether this model is expected to invoke SGLang's JIT fused QK-norm kernel."""
    if model_config.attention_arch == AttentionArch.MLA:
        return False
    else:
        pass

    if model_config.dtype not in ACTIVATION_DTYPES:
        return False
    else:
        pass

    if model_config.head_dim not in QKNORM_HEAD_DIMS:
        return False
    else:
        pass

    if envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.get():
        return False
    else:
        pass

    text_config = model_config.hf_text_config
    if bool(getattr(text_config, "use_qk_norm", False)) or bool(
        getattr(text_config, "qk_norm", False)
    ):
        return True
    else:
        pass

    model_type = getattr(text_config, "model_type", None)
    if isinstance(model_type, str):
        normalized_model_type = model_type.lower()
        return any(token in normalized_model_type for token in QKNORM_MODEL_TYPE_TOKENS)
    else:
        return False


def build_jit_kernel_warmup_specs(
    model_config: ModelConfig,
    *,
    tp_size: int,
    attn_tp_size: int,
    attn_dcp_size: int,
    kv_cache_dtype_name: str,
    max_vector_bytes: int,
) -> list[WarmupKernelSpec]:
    """Select the exact SGLang JIT kernels to prewarm for this model config."""
    specs: list[WarmupKernelSpec] = []

    kv_row_bytes = resolve_kv_cache_row_bytes(
        model_config, attn_tp_size, attn_dcp_size, kv_cache_dtype_name
    )
    if kv_row_bytes is not None:
        key_row_bytes, value_row_bytes = kv_row_bytes

        def run_kvcache_warmup() -> None:
            kvcache_ops._jit_kvcache_module(  # noqa: leading-underscore  # sglang JIT entry point
                key_row_bytes, value_row_bytes, KVCACHE_AUTO_THREADS
            )

        specs.append(
            WarmupKernelSpec(
                name=f"kvcache({key_row_bytes},{value_row_bytes})",
                action=run_kvcache_warmup,
            )
        )
    else:
        pass

    if should_warmup_activation(model_config, tp_size, max_vector_bytes):
        model_dtype = model_config.dtype

        def run_activation_warmup() -> None:
            activation_module(model_dtype, fast_math=True)

        specs.append(
            WarmupKernelSpec(
                name=f"activation({model_dtype})",
                action=run_activation_warmup,
            )
        )
    else:
        pass

    rotary_dim = resolve_fused_rope_dim(model_config)
    if rotary_dim is not None:
        rope_dtype = model_config.dtype

        def run_fused_rope_warmup() -> None:
            rope_ops._jit_fused_rope_module(  # noqa: leading-underscore  # sglang JIT entry point
                True, rotary_dim, rope_dtype, rope_dtype
            )

        specs.append(
            WarmupKernelSpec(
                name=f"fused_rope({rotary_dim},{rope_dtype})",
                action=run_fused_rope_warmup,
            )
        )
    else:
        pass

    if should_warmup_qknorm(model_config):
        qknorm_head_dim = model_config.head_dim
        qknorm_dtype = model_config.dtype

        def run_qknorm_warmup() -> None:
            norm_ops._jit_qknorm_module(  # noqa: leading-underscore  # sglang JIT entry point
                qknorm_head_dim, qknorm_dtype
            )

        specs.append(
            WarmupKernelSpec(
                name=f"qknorm({qknorm_head_dim},{qknorm_dtype})",
                action=run_qknorm_warmup,
            )
        )
    else:
        pass

    def run_clamp_position_warmup() -> None:
        clamp_position_ops._jit_clamp_position_module(  # noqa: leading-underscore  # sglang JIT entry point
            CLAMP_POSITION_DTYPE
        )

    specs.append(
        WarmupKernelSpec(
            name=f"clamp_position({CLAMP_POSITION_DTYPE})",
            action=run_clamp_position_warmup,
        )
    )

    if should_warmup_argmax(model_config, max_vector_bytes):

        def run_argmax_warmup() -> None:
            argmax_jit._jit_argmax_module(  # noqa: leading-underscore  # sglang JIT entry point
                ARGMAX_DTYPE
            )

        specs.append(
            WarmupKernelSpec(
                name=f"sampling_argmax({ARGMAX_DTYPE})",
                action=run_argmax_warmup,
            )
        )
    else:
        pass

    return specs


def run_warmup_spec_on_device(
    spec: WarmupKernelSpec,
    gpu_id: int,
) -> WarmupKernelResult:
    """Compile or load one JIT kernel on the target CUDA device without raising."""
    started_at_seconds = time.perf_counter()
    try:
        torch.cuda.set_device(gpu_id)
        spec.action()
    except Exception as error:
        return WarmupKernelResult(
            name=spec.name,
            elapsed_seconds=time.perf_counter() - started_at_seconds,
            error_message=repr(error),
        )
    else:
        return WarmupKernelResult(
            name=spec.name,
            elapsed_seconds=time.perf_counter() - started_at_seconds,
            error_message=None,
        )


def start_jit_kernel_warmup(
    *,
    model_config: ModelConfig,
    gpu_id: int,
    tp_size: int,
    attn_tp_size: int,
    attn_dcp_size: int,
    kv_cache_dtype_name: str,
) -> JitKernelWarmup | None:
    """Start background compilation of SGLang JIT kernels needed by this runner."""
    if not current_platform.is_cuda():
        return None
    else:
        pass

    # note (0xtoward): honor SGLang's cache-verification gate so prewarming never
    # triggers a false crash for a kernel this workload never compiled.
    if envs.SGLANG_CRASH_ON_JIT_COMPILE.get():
        return None
    else:
        pass

    if tp_size <= 0:
        raise ValueError(f"tp_size must be positive, got {tp_size}")
    else:
        pass

    if attn_tp_size <= 0:
        raise ValueError(f"attn_tp_size must be positive, got {attn_tp_size}")
    else:
        pass

    if attn_dcp_size <= 0:
        raise ValueError(f"attn_dcp_size must be positive, got {attn_dcp_size}")
    else:
        pass

    max_vector_bytes = max_vector_bytes_for_device(gpu_id)
    specs = build_jit_kernel_warmup_specs(
        model_config,
        tp_size=tp_size,
        attn_tp_size=attn_tp_size,
        attn_dcp_size=attn_dcp_size,
        kv_cache_dtype_name=kv_cache_dtype_name,
        max_vector_bytes=max_vector_bytes,
    )
    if not specs:
        return None
    else:
        pass

    started_at_seconds = time.perf_counter()
    executor = ThreadPoolExecutor(
        max_workers=min(len(specs), MAX_WARMUP_WORKERS),
        thread_name_prefix="omni-jit-warmup",
    )
    futures = [
        executor.submit(run_warmup_spec_on_device, spec, gpu_id) for spec in specs
    ]
    return JitKernelWarmup(
        executor=executor,
        futures=futures,
        started_at_seconds=started_at_seconds,
    )
