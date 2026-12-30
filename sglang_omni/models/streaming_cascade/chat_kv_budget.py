# SPDX-License-Identifier: Apache-2.0
"""Process-scoped NVML KV-cache profiling for spawned SGLang chat servers.

Kept in a dedicated importable module rather than chat_service.py so Python's
spawn pickler always resolves run_scheduler_process_with_total_gpu_memory_fraction
by module path even when chat_service.py runs as __main__ and calls runpy.
"""

from __future__ import annotations

import functools
import gc
import importlib
import logging
from multiprocessing.connection import Connection
from typing import Protocol

import torch
from sglang.srt.managers.scheduler import run_scheduler_process
from sglang.srt.mem_cache import kv_cache_configurator
from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator
from sglang.srt.runtime_context import get_mm, get_parallel
from sglang.srt.server_args import PortArgs, ServerArgs

from sglang_omni.utils.gpu_memory import (
    format_bytes_gib,
    get_gpu_device_info,
    get_process_gpu_memory_bytes,
)

logger = logging.getLogger(__name__)

TOTAL_GPU_MEMORY_FRACTION_FLAG = "--total-gpu-memory-fraction"
MEM_FRACTION_STATIC_FLAG = "--mem-fraction-static"
MAX_PHYSICAL_CAP_RESERVE_FRACTION = 0.10


class SchedulerProcessFn(Protocol):
    def __call__(
        self,
        server_args: ServerArgs,
        port_args: PortArgs,
        gpu_id: int,
        tp_rank: int,
        pp_rank: int,
        dp_rank: int | None,
        pipe_writer: Connection,
        display_tp_rank: int | None = None,
        display_dp_rank: int | None = None,
        display_moe_ep_rank: int | None = None,
    ) -> None:
        """Run one SGLang scheduler worker process."""


class TokenizerInitFn(Protocol):
    def __call__(
        self, server_args: ServerArgs, port_args: PortArgs
    ) -> tuple[object, object]:
        """Initialize the SGLang tokenizer manager."""


class DetokenizerProcessFn(Protocol):
    def __call__(self, server_args: ServerArgs, port_args: PortArgs) -> None:
        """Run the SGLang detokenizer worker process."""


class WarmupFn(Protocol):
    def __call__(self, server_args: ServerArgs) -> bool:
        """Run SGLang startup warmup."""


class LaunchCallback(Protocol):
    def __call__(self) -> None:
        """Invoke after server launch completes."""


class LaunchServerFn(Protocol):
    def __call__(
        self,
        server_args: ServerArgs,
        init_tokenizer_manager_func: TokenizerInitFn = ...,
        run_scheduler_process_func: SchedulerProcessFn = ...,
        run_detokenizer_process_func: DetokenizerProcessFn = ...,
        execute_warmup_func: WarmupFn | None = None,
        launch_callback: LaunchCallback | None = None,
    ) -> None:
        """Launch the SGLang HTTP server."""


SGLANG_PROFILE_AVAILABLE_BYTES = (
    KVCacheConfigurator._profile_available_bytes  # noqa: leading-underscore
)


def extract_total_gpu_memory_fraction_arg(
    argv: list[str],
) -> tuple[list[str], float | None]:
    """Strip --total-gpu-memory-fraction from chat_service argv and validate it.

    Forwards the same value as --mem-fraction-static so SGLang's fallback path
    and server metadata stay aligned, and rejects combining both flags.
    """
    filtered: list[str] = []
    fraction_raw: str | None = None
    has_mem_fraction_static = False
    index = 0
    while index < len(argv):
        arg = argv[index]
        if arg == TOTAL_GPU_MEMORY_FRACTION_FLAG:
            if index + 1 >= len(argv):
                raise ValueError(
                    f"{TOTAL_GPU_MEMORY_FRACTION_FLAG} requires a float value in (0, 1)."
                )
            else:
                fraction_raw = argv[index + 1]
                index += 2
        elif arg.startswith(f"{TOTAL_GPU_MEMORY_FRACTION_FLAG}="):
            fraction_raw = arg.split("=", 1)[1]
            index += 1
        else:
            if arg == MEM_FRACTION_STATIC_FLAG or arg.startswith(
                f"{MEM_FRACTION_STATIC_FLAG}="
            ):
                has_mem_fraction_static = True
            else:
                pass
            filtered.append(arg)
            index += 1

    if fraction_raw is None:
        return filtered, None
    else:
        pass
    if has_mem_fraction_static:
        raise ValueError(
            f"Cannot pass both {TOTAL_GPU_MEMORY_FRACTION_FLAG} and "
            f"{MEM_FRACTION_STATIC_FLAG}."
        )
    else:
        pass
    try:
        fraction = float(fraction_raw)
    except ValueError as exc:
        raise ValueError(
            f"{TOTAL_GPU_MEMORY_FRACTION_FLAG} must be a float in (0, 1), "
            f"got {fraction_raw!r}."
        ) from exc
    if not 0.0 < fraction < 1.0:
        raise ValueError(
            f"{TOTAL_GPU_MEMORY_FRACTION_FLAG} must be in (0, 1), got {fraction}."
        )
    else:
        pass
    filtered.extend([MEM_FRACTION_STATIC_FLAG, f"{fraction:g}"])
    return filtered, fraction


def min_across_launch_ranks(value: int) -> int:
    """Keep KV sizing and fallback decisions identical across tensor-parallel ranks."""
    parallel = get_parallel()
    if parallel.launch_world_size > 1:
        tensor = torch.tensor(value, dtype=torch.int64)
        torch.distributed.all_reduce(
            tensor,
            op=torch.distributed.ReduceOp.MIN,
            group=parallel.world_group.cpu_group,
        )
        return int(tensor.item())
    else:
        return value


def profile_available_bytes_total_gpu_fraction(
    configurator: KVCacheConfigurator,
    pre_model_load_memory: float,
    *,
    total_gpu_memory_fraction: float,
) -> int:
    """Size SGLang's KV pool from total GPU memory minus this PID's NVML usage.

    Immune to concurrent neighbor allocations both before and during model load
    under parallel startup, while clamping to physically free GPU memory minus
    bounded activation headroom. Falls back to upstream SGLang profiling on
    non-CUDA devices, Mamba models, or missing/failing NVML attribution.
    """
    if not str(configurator.device).startswith("cuda"):
        logger.warning(
            f"{TOTAL_GPU_MEMORY_FRACTION_FLAG}={total_gpu_memory_fraction:.3f} "
            f"is inactive on non-CUDA device {configurator.device!r}; "
            "falling back to upstream SGLang KV profiling."
        )
        return SGLANG_PROFILE_AVAILABLE_BYTES(configurator, pre_model_load_memory)
    else:
        pass
    if configurator.mambaish_config is not None:
        logger.warning(
            f"{TOTAL_GPU_MEMORY_FRACTION_FLAG}={total_gpu_memory_fraction:.3f} "
            "is inactive for Mamba models; falling back to upstream SGLang KV profiling."
        )
        return SGLANG_PROFILE_AVAILABLE_BYTES(configurator, pre_model_load_memory)
    else:
        pass

    gc.collect()
    parallel = get_parallel()
    available_gpu_memory = kv_cache_configurator.get_available_gpu_memory(
        configurator.device,
        configurator.gpu_id,
        distributed=parallel.launch_world_size > 1,
        cpu_group=parallel.world_group.cpu_group,
    )

    try:
        process_memory = get_process_gpu_memory_bytes(configurator.gpu_id)
        total_memory = get_gpu_device_info(configurator.gpu_id).total_memory_bytes
    except Exception as exc:
        logger.warning(
            f"Cascade chat NVML query failed on gpu_id={configurator.gpu_id}; "
            f"{TOTAL_GPU_MEMORY_FRACTION_FLAG}={total_gpu_memory_fraction:.3f} "
            f"falling back to upstream SGLang KV profiling: {exc}"
        )
        process_memory = None
        total_memory = None

    can_use_nvml = min_across_launch_ranks(
        1
        if (
            process_memory is not None
            and process_memory > 0
            and total_memory is not None
            and total_memory > 0
        )
        else 0
    )
    if can_use_nvml == 0:
        logger.warning(
            f"{TOTAL_GPU_MEMORY_FRACTION_FLAG}={total_gpu_memory_fraction:.3f} "
            f"could not attribute process GPU memory via NVML on gpu_id={configurator.gpu_id}; "
            "falling back to upstream SGLang KV profiling."
        )
        return SGLANG_PROFILE_AVAILABLE_BYTES(configurator, pre_model_load_memory)
    else:
        pass
    assert process_memory is not None and total_memory is not None

    total_memory_gb = total_memory / (1 << 30)
    process_memory_gb = process_memory / (1 << 30)
    process_budget_gb = total_memory_gb * total_gpu_memory_fraction - process_memory_gb
    physical_reserve_gb = min(
        total_memory_gb * (1.0 - total_gpu_memory_fraction),
        available_gpu_memory * MAX_PHYSICAL_CAP_RESERVE_FRACTION,
    )
    physical_cap_gb = available_gpu_memory - physical_reserve_gb
    effective_budget_gb = min(process_budget_gb, physical_cap_gb)
    mm_reservation_gb = kv_cache_configurator.mm_runtime_reservation_gb(
        is_multimodal=configurator.model_config.is_multimodal,
        mm_feature_transport=get_mm().mm_feature_transport,
    )
    rest_memory = (
        effective_budget_gb
        - mm_reservation_gb
        - configurator._dflash_draft_kv_ring_bytes()  # noqa: leading-underscore
        / (1 << 30)
    )
    # note (0xtoward): Reduce signed bytes across launch ranks before validating so TP ranks raise together instead of hanging on all_reduce.
    available_bytes = min_across_launch_ranks(int(rest_memory * (1 << 30)))
    if available_bytes <= 0:
        raise ValueError(
            "Loaded weights leave no GPU memory for the KV cache under "
            f"{TOTAL_GPU_MEMORY_FRACTION_FLAG}={total_gpu_memory_fraction:.3f} "
            f"(total={format_bytes_gib(total_memory)}, "
            f"process_used={format_bytes_gib(process_memory)}, "
            f"available={available_gpu_memory:.2f}GiB)."
        )
    else:
        pass
    logger.info(
        f"Cascade chat memory profile: gpu_mem_accounting=nvml_process "
        f"gpu_id={configurator.gpu_id} "
        f"total_gpu_memory_fraction={total_gpu_memory_fraction:.3f} "
        f"total={format_bytes_gib(total_memory)} "
        f"process_used={format_bytes_gib(process_memory)} "
        f"available={available_gpu_memory:.2f}GiB "
        f"available_for_kv={format_bytes_gib(available_bytes)}"
    )
    return available_bytes


def install_total_gpu_memory_fraction_profiling(
    total_gpu_memory_fraction: float,
) -> None:
    """Hook KVCacheConfigurator inside spawned SGLang scheduler workers."""

    def profile_bound(
        configurator: KVCacheConfigurator,
        pre_model_load_memory: float,
    ) -> int:
        return profile_available_bytes_total_gpu_fraction(
            configurator,
            pre_model_load_memory,
            total_gpu_memory_fraction=total_gpu_memory_fraction,
        )

    KVCacheConfigurator._profile_available_bytes = (  # noqa: leading-underscore
        profile_bound
    )


def run_scheduler_process_with_total_gpu_memory_fraction(
    server_args: ServerArgs,
    port_args: PortArgs,
    gpu_id: int,
    tp_rank: int,
    pp_rank: int,
    dp_rank: int | None,
    pipe_writer: Connection,
    display_tp_rank: int | None = None,
    display_dp_rank: int | None = None,
    display_moe_ep_rank: int | None = None,
    *,
    total_gpu_memory_fraction: float,
) -> None:
    """Top-level spawnable scheduler entrypoint for total-GPU-fraction NVML KV sizing."""
    install_total_gpu_memory_fraction_profiling(total_gpu_memory_fraction)
    run_scheduler_process(
        server_args,
        port_args,
        gpu_id,
        tp_rank,
        pp_rank,
        dp_rank,
        pipe_writer,
        display_tp_rank=display_tp_rank,
        display_dp_rank=display_dp_rank,
        display_moe_ep_rank=display_moe_ep_rank,
    )


def build_launch_server_with_total_gpu_memory_fraction(
    total_gpu_memory_fraction: float,
    *,
    original_launch_server: LaunchServerFn,
    default_init_tokenizer_manager: TokenizerInitFn,
    default_run_detokenizer_process: DetokenizerProcessFn,
) -> LaunchServerFn:
    """Return an http_server.launch_server wrapper bound to total_gpu_memory_fraction."""
    default_scheduler_fn = functools.partial(
        run_scheduler_process_with_total_gpu_memory_fraction,
        total_gpu_memory_fraction=total_gpu_memory_fraction,
    )

    def launch_server_with_total_gpu_memory_fraction(
        server_args: ServerArgs,
        init_tokenizer_manager_func: TokenizerInitFn = default_init_tokenizer_manager,
        run_scheduler_process_func: SchedulerProcessFn = default_scheduler_fn,
        run_detokenizer_process_func: DetokenizerProcessFn = default_run_detokenizer_process,
        execute_warmup_func: WarmupFn | None = None,
        launch_callback: LaunchCallback | None = None,
    ) -> None:
        if execute_warmup_func is None:
            original_launch_server(
                server_args,
                init_tokenizer_manager_func=init_tokenizer_manager_func,
                run_scheduler_process_func=run_scheduler_process_func,
                run_detokenizer_process_func=run_detokenizer_process_func,
                launch_callback=launch_callback,
            )
        else:
            original_launch_server(
                server_args,
                init_tokenizer_manager_func=init_tokenizer_manager_func,
                run_scheduler_process_func=run_scheduler_process_func,
                run_detokenizer_process_func=run_detokenizer_process_func,
                execute_warmup_func=execute_warmup_func,
                launch_callback=launch_callback,
            )

    launch_server_with_total_gpu_memory_fraction.original_launch_server = (
        original_launch_server
    )
    return launch_server_with_total_gpu_memory_fraction


def install_launch_server_total_gpu_memory_fraction(
    total_gpu_memory_fraction: float,
) -> None:
    """Patch sglang.srt.entrypoints.http_server.launch_server lazily for chat_service."""
    # note (0xtoward): load http_server lazily via importlib so importing chat_service or chat_kv_budget does not trigger SGLang's global uvloop event-loop policy side effect.
    http_server = importlib.import_module("sglang.srt.entrypoints.http_server")

    original_launch_server = getattr(
        http_server.launch_server,
        "original_launch_server",
        http_server.launch_server,
    )
    http_server.launch_server = build_launch_server_with_total_gpu_memory_fraction(
        total_gpu_memory_fraction,
        original_launch_server=original_launch_server,
        default_init_tokenizer_manager=http_server.init_tokenizer_manager,
        default_run_detokenizer_process=http_server.run_detokenizer_process,
    )
