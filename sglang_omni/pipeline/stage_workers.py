# SPDX-License-Identifier: Apache-2.0
"""Stage worker process specifications, entrypoints, and lifecycle groups."""

from __future__ import annotations

import asyncio
import gc
import logging
import multiprocessing
import os
import queue
import re
import sys
import time
import traceback
from collections.abc import Awaitable, Callable, Generator, Iterable, Mapping
from contextlib import contextmanager, nullcontext, suppress
from dataclasses import dataclass, field, replace
from multiprocessing.process import BaseProcess
from multiprocessing.queues import Queue
from multiprocessing.sharedctypes import Synchronized
from multiprocessing.synchronize import Event
from typing import Literal, Sequence

import torch
from sglang.srt.utils import kill_itself_when_parent_died
from torch._dynamo.callback import CallbackArgs, callback_handler

from sglang_omni.config.runtime import (
    apply_typed_stage_kwargs,
    resolve_factory_signature_args,
)
from sglang_omni.pipeline.control_plane import StageControlPlane
from sglang_omni.pipeline.local_dispatch import LocalStageDispatcher
from sglang_omni.pipeline.stage.input import AggregatedInput, DirectInput
from sglang_omni.pipeline.stage.runtime import ProcessFailureCallback, Stage
from sglang_omni.pipeline.stage.stream_queue import StreamQueue
from sglang_omni.pipeline.tp_control import (
    TPFollowerControlPlane,
    TPLeaderFanout,
    TPWorkQueueMessage,
)
from sglang_omni.platforms import current_platform, get_platform_spec
from sglang_omni.profiler.event_recorder import (
    DEFAULT_FINALIZATION_TIMEOUT_SECONDS,
    get_recorder,
)
from sglang_omni.proto import AbortMessage, AdminResultMessage
from sglang_omni.scheduling.message import StageScheduler
from sglang_omni.scheduling.stage_cache import StageCacheRegistry, stage_cache_scope
from sglang_omni.scheduling.stage_kv_budget import (
    stage_gpu_memory_fraction_budget,
    stage_kv_cache_budget,
)
from sglang_omni.utils.cpu import LAUNCHER_CPUS_ENV
from sglang_omni.utils.gpu_compat import (
    apply_gpu_compat_env_defaults,
    get_gpu_compat_env_defaults,
)
from sglang_omni.utils.gpu_memory import (
    StartupLockWaitCallback,
    can_account_process_gpu_memory,
    gpu_startup_lock,
    require_process_scoped_gpu_memory,
)
from sglang_omni.utils.imports import import_string
from sglang_omni.utils.ipc_weights import prepare_weight_share_process_compat
from sglang_omni.utils.logging import configure_dependency_loggers
from sglang_omni.utils.process import (
    exit_without_teardown,
    register_prewarm_cuda_ipc_handle,
)

logger = logging.getLogger(__name__)


@dataclass
class StageLaunchConfig:
    """Resolved launch metadata for one logical stage instance.

    StageWorkerProcessSpec is the OS-process payload. A worker process may
    carry multiple launch configs for colocated non-TP stages, while TP ranks
    each get their own launch config and process.

    All string references (factory, merge_fn) are dotted import
    paths resolved by the child via import_string.
    """

    # Identity
    stage_name: str
    role: Literal["single", "leader", "follower"] = "single"
    tp_rank: int = 0
    tp_size: int = 1
    placement_gpu_id: int | None = None
    gpu_id: int | None = None
    nccl_port: int | None = None

    # Factory
    factory: str = ""
    # Constructor kwargs from PipelineConfig.stage_factory_kwargs (plus TP
    # wiring). Typed group kwargs are overlaid against the factory's
    # signature in the child, which imports the factory anyway.
    factory_kwargs: dict[str, object] = field(default_factory=dict)
    typed_kwargs: dict[str, object] = field(default_factory=dict)
    factory_arg_defaults: dict[str, str | int | float | None] = field(
        default_factory=dict
    )
    require_factory_gpu_id: bool = False
    allow_child_processes: bool = False
    env_defaults: dict[str, str] = field(default_factory=dict)
    # note (Richard Wang): the env_defaults keys the pipeline or stage config
    # wrote, as opposed to values a model derived at launch.
    written_env: frozenset[str] = frozenset()
    # Note (Jiaxin Deng): the byte budgets are first-class fields, never
    # factory kwargs, so no factory signature can accidentally absorb them.
    kv_cache_bytes: int | None = None
    total_reserve_bytes: int | None = None
    enforce_total_reserve: bool = True
    # Whether the stage drives an SGLang engine, so its process holds a KV cache.
    holds_kv_cache: bool = False

    # Routing: static next stage(s)
    next_stages: str | list[str] | None = None
    route_fn: str | None = None
    is_terminal: bool = False

    # Fan-in
    wait_for: list[str] | None = None
    wait_for_fn: str | None = None
    merge_fn: str | None = None
    project_payload: dict[str, str] = field(default_factory=dict)

    # Communication pool/options. Transport selection belongs to CommRouter.
    comm_config: dict[str, int | str | None] = field(default_factory=dict)

    # Unix socket of the stage's HTTP routes, set on the instance that serves
    # them (the single stage or the TP leader) when the stage declares any.
    http_socket_path: str | None = None

    # Endpoints
    recv_endpoint: str = ""
    coordinator_endpoint: str = ""
    abort_endpoint: str = ""
    stage_endpoints: dict[str, str] = field(default_factory=dict)
    rank_endpoints: dict[str, tuple[str, ...]] = field(default_factory=dict)

    # Stream wiring
    stream_targets: list[str] = field(default_factory=list)
    stream_done_to_fn: str | None = None
    # GPU-resident stage names (for the transport router to pick GPU vs host transport).
    gpu_stage_names: set[str] = field(default_factory=set)
    stage_gpu_ids: dict[str, tuple[int, ...]] = field(default_factory=dict)
    # Explicit cross-node stage names. These edges use Mooncake when present.
    remote_stage_names: set[str] = field(default_factory=set)
    is_stream_receiver: bool = False
    can_accept_stream_before_payload: bool = False
    disable_direct_cuda_ipc_payload: bool = False
    torch_profiler_owner: bool = False
    torch_profiler_process_has_owner: bool = False

    # Same-process full payload wiring
    same_process_targets: set[str] = field(default_factory=set)

    # Replica topology (logical stage name -> instance names)
    replica_topology: dict[str, list[str]] = field(default_factory=dict)

    # TP internal control (leader -> followers)
    follower_work_queues: list[Queue[TPWorkQueueMessage]] = field(default_factory=list)
    follower_abort_queues: list[Queue[AbortMessage]] = field(default_factory=list)
    follower_admin_result_queues: list[Queue[AdminResultMessage]] = field(
        default_factory=list
    )
    internal_work_queue: Queue[TPWorkQueueMessage] | None = None
    internal_abort_queue: Queue[AbortMessage] | None = None
    internal_admin_result_queue: Queue[AdminResultMessage] | None = None

    @property
    def owns_external_io(self) -> bool:
        return self.role in {"single", "leader"}

    @property
    def owned_gpu_ids(self) -> list[int]:
        """The placed GPUs, including those a native engine reserves."""
        runtime_gpu_ids = self.factory_kwargs.get("runtime_gpu_ids")
        if runtime_gpu_ids is not None:
            return list(runtime_gpu_ids)
        elif self.gpu_id is not None:
            return [int(self.gpu_id)]
        else:
            return []

    @property
    def is_leader(self) -> bool:
        return self.role == "leader"

    @property
    def is_follower(self) -> bool:
        return self.role == "follower"


@dataclass
class StageWorkerProcessSpec:
    """Everything one OS process needs to run one or more stages."""

    process_name: str
    stage_specs: list[StageLaunchConfig]
    # note (Dayuxiaoshui): root logger level for the spawned process. The
    # launcher passes its own root level so --log-level reaches every stage.
    log_level: int = logging.INFO
    cpu_threads: int | None = None
    cpu_affinity: frozenset[int] | None = None
    # note (Richard Wang): a counter the stage process bumps whenever its
    # startup moves forward, so the launcher times out on a stall, not on a
    # slow but progressing start such as a cold compile.
    startup_progress: Synchronized | None = field(
        default=None, repr=False, compare=False
    )
    failure_event: Event | None = field(default=None, repr=False, compare=False)


def get_process_placement_env(
    spec: StageWorkerProcessSpec, env: Mapping[str, str] | None
) -> dict[str, str]:
    """Env placing the whole process, which only CPU does."""
    if not current_platform.is_cpu():
        return {}
    else:
        return current_platform.get_process_placement_env(
            spec.process_name, list(spec.stage_specs), env=env
        )


def get_worker_process_env(
    spec: StageWorkerProcessSpec, env: Mapping[str, str] | None = None
) -> dict[str, str]:
    """Return the spawn-time env overrides for *spec*.

    Hard invariant: a TP stage (tp_size > 1) must own its OS process
    exclusively. Its CUDA env remap and NCCL settings depend on being the sole
    tenant, so mixing a TP stage with any other stage in the same process group
    is a placement bug. A stage that owns native child processes also owns its
    process, which the platform may narrow to that stage's GPUs.

    On CPU the platform also places the whole process, since CPU has no device index to place a stage with.
    """
    native = [s for s in spec.stage_specs if s.allow_child_processes]
    if native and len(spec.stage_specs) > 1:
        raise ValueError(
            "A stage that owns native child processes must own its OS process"
        )
    elif native:
        stage_env = current_platform.get_stage_process_env(native[0])
        narrowed = {NATIVE_GPUS_NARROWED_ENV: "true"} if stage_env else {}
        return {**stage_env, **narrowed, **get_process_placement_env(spec, env)}
    else:
        pass
    tp_stages = [s for s in spec.stage_specs if s.tp_size > 1]
    if tp_stages and (len(tp_stages) > 1 or len(spec.stage_specs) > 1):
        raise AssertionError(
            f"Process {spec.process_name!r} mixes a TP stage with other "
            "stages; TP stages must own their OS process exclusively. "
            f"stage_specs={[s.stage_name for s in spec.stage_specs]}"
        )
    else:
        pass
    stage_env = (
        current_platform.get_stage_process_env(tp_stages[0]) if tp_stages else {}
    )
    return {**stage_env, **get_process_placement_env(spec, env)}


@contextmanager
def spawn_affinity(spec: StageWorkerProcessSpec) -> Generator[None, None, None]:
    """Run the spawning thread on the process's planned CPUs while it starts it.

    The affinity call moves only the calling thread, and a child starts with
    that thread's mask, so every thread the child creates, including pools
    started while it imports its stages, stays on the planned CPUs.
    """
    planned_cpus = spec.cpu_affinity
    on_cpu = current_platform.is_cpu()
    if on_cpu:
        planned_cpus = current_platform.get_process_cpu_mask(os.environ) or planned_cpus
    else:
        pass
    if not planned_cpus:
        yield
        return
    else:
        pass
    launcher_cpus = os.sched_getaffinity(0)
    target_cpus = launcher_cpus & set(planned_cpus) if on_cpu else set(planned_cpus)
    if not target_cpus:
        logger.warning(
            f"Process {spec.process_name} plans CPUs outside the launcher's allowed CPUs; starting it unbound."
        )
        yield
        return
    else:
        pass
    previous_launcher_env = os.environ.get(LAUNCHER_CPUS_ENV)
    if on_cpu:
        # The child reads the topology before narrowing itself, but it inherits this narrowed mask.
        os.environ[LAUNCHER_CPUS_ENV] = ",".join(map(str, sorted(launcher_cpus)))
    else:
        pass
    os.sched_setaffinity(0, target_cpus)
    try:
        yield
    finally:
        os.sched_setaffinity(0, launcher_cpus)
        if on_cpu and previous_launcher_env is None:
            os.environ.pop(LAUNCHER_CPUS_ENV, None)
        elif on_cpu:
            os.environ[LAUNCHER_CPUS_ENV] = previous_launcher_env
        else:
            pass


@contextmanager
def patched_spawn_env(
    spec: StageWorkerProcessSpec,
    extra_env: Mapping[str, str] | None = None,
) -> Generator[None, None, None]:
    env_default_updates: dict[str, str] = {}
    for stage_spec in spec.stage_specs:
        for key, value in stage_spec.env_defaults.items():
            if key == "LD_PRELOAD":
                libraries = re.split(r"[:\s]+", f"{value}:{os.environ.get(key, '')}")
                value = ":".join(
                    dict.fromkeys(library for library in libraries if library)
                )
            else:
                pass
            existing = env_default_updates.get(key)
            if existing is not None and existing != value:
                raise AssertionError(
                    f"Process {spec.process_name!r} has conflicting env default "
                    f"for {key!r}: {existing!r} != {value!r}"
                )
            else:
                pass
            if key == "LD_PRELOAD" or key not in os.environ:
                env_default_updates[key] = value
            else:
                pass
    worker_process_env = get_worker_process_env(
        spec, {**os.environ, **env_default_updates}
    )
    compat_env_defaults = get_gpu_compat_env_defaults(
        {
            **os.environ,
            **env_default_updates,
            **worker_process_env,
        }
    )
    on_cpu = current_platform.is_cpu()
    bound_cpus = (
        current_platform.get_process_cpu_mask(
            {**os.environ, **env_default_updates, **worker_process_env}
        )
        if on_cpu
        else None
    )
    launcher_cpus = os.sched_getaffinity(0) if on_cpu else set()
    caps = []
    for cpus in (spec.cpu_affinity, bound_cpus):
        if cpus:
            # The spawn narrows to the planned CPUs the launcher may use, and starts unbound when none are.
            usable = (set(cpus) & launcher_cpus) or launcher_cpus
            caps.append(len(usable) if on_cpu else len(cpus))
        else:
            pass
    if on_cpu and spec.cpu_threads is not None:
        caps.append(spec.cpu_threads)
    else:
        pass
    thread_cap = min(caps) if caps else None
    planned_threads = env_default_updates.get("OMP_NUM_THREADS", "")
    if (
        thread_cap is not None
        and planned_threads.isdigit()
        and int(planned_threads) > thread_cap
        and not any(
            "OMP_NUM_THREADS" in stage_spec.written_env
            for stage_spec in spec.stage_specs
        )
    ):
        # note (Richard Wang): a derived default sized for the whole host would
        # put more threads than CPUs on a bound process. Written values still win.
        env_default_updates["OMP_NUM_THREADS"] = str(thread_cap)
    else:
        pass
    updates = {
        **env_default_updates,
        **compat_env_defaults,
        **worker_process_env,
        "SGLANG_OMNI_PLATFORM_SPEC": get_platform_spec(current_platform),
        **(extra_env or {}),
    }
    if (
        spec.cpu_threads is not None
        and "OMP_NUM_THREADS" not in os.environ
        and "OMP_NUM_THREADS" not in updates
    ):
        updates["OMP_NUM_THREADS"] = str(
            spec.cpu_threads
            if thread_cap is None
            else min(spec.cpu_threads, thread_cap)
        )
        updates["SGLANG_OMNI_OMP_FROM_CPU_PLAN"] = "1"
        omp_source = "cpu_plan_fallback"
    else:
        omp_source = "environment_or_policy"
    backup = {key: os.environ.get(key) for key in updates}
    try:
        for key, value in updates.items():
            os.environ[key] = value
        logger.info(
            f"Worker spawn environment: process={spec.process_name} "
            f"OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS', 'unset')} "
            f"source={omp_source} fallback_threads={spec.cpu_threads}"
        )
        yield
    finally:
        for key, value in backup.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


class StageGroup:
    """Lifecycle manager for one or more OS processes in a topology group."""

    def __init__(
        self,
        group_name: str,
        process_specs: Sequence[StageWorkerProcessSpec],
    ) -> None:
        if not process_specs:
            raise ValueError(
                f"StageGroup requires at least one process spec (group={group_name})"
            )
        else:
            pass
        self.group_name = group_name
        self.process_specs = list(process_specs)
        self._processes: list[BaseProcess] = (
            []
        )  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
        self.failure_events: list[Event] = []
        self.ready_events: list[Event] = []
        self.startup_error_channels: list[Queue[str]] = []
        self.startup_progress: list[Synchronized] = []
        self._process_start_attempts: set[str] = (
            set()
        )  # noqa: leading-underscore  # upstream spelling, or the public name is already taken

    @property
    def process_count(self) -> int:
        return len(self.process_specs)

    @property
    def specs(self) -> list[StageLaunchConfig]:
        return [
            stage_spec
            for process_spec in self.process_specs
            for stage_spec in process_spec.stage_specs
        ]

    @property
    def leader_spec(self) -> StageLaunchConfig:
        for spec in self.specs:
            if spec.role in {"single", "leader"}:
                return spec
            else:
                pass
        raise RuntimeError(f"StageGroup {self.group_name} has no leader-owned spec")

    @property
    def leader_endpoint(self) -> str:
        """Control-plane recv endpoint for tp_rank 0 (used by Coordinator)."""
        return self.leader_spec.recv_endpoint

    @property
    def stage_control_endpoints(self) -> dict[str, str]:
        return {
            spec.stage_name: spec.recv_endpoint
            for spec in self.specs
            if spec.owns_external_io
        }

    @property
    def processes(self) -> list[BaseProcess]:
        return list(
            self._processes
        )  # noqa: leading-underscore  # upstream spelling, or the public name is already taken

    def process_start_attempts(self) -> set[str]:
        """Return process names whose Process.start() was called."""
        return set(
            self._process_start_attempts
        )  # noqa: leading-underscore  # upstream spelling, or the public name is already taken

    def spawn(
        self,
        ctx: multiprocessing.context.SpawnContext,
        process_env_overrides: Mapping[str, Mapping[str, str]] | None = None,
    ) -> None:
        """Spawn the OS process(es) owned by this group."""
        for spec in self.process_specs:
            event = ctx.Event()
            failure_event = ctx.Event()
            startup_error_channel = ctx.Queue()
            progress = ctx.Value("q", 0)
            proc_name = process_name(spec)
            proc = ctx.Process(
                target=stage_process_main,
                args=(
                    replace(
                        spec, startup_progress=progress, failure_event=failure_event
                    ),
                    event,
                    startup_error_channel,
                ),
                name=proc_name,
                daemon=not any(s.allow_child_processes for s in spec.stage_specs),
            )
            try:
                extra_env = (
                    process_env_overrides.get(spec.process_name)
                    if process_env_overrides is not None
                    else None
                )
                with patched_spawn_env(spec, extra_env=extra_env), spawn_affinity(spec):
                    self._process_start_attempts.add(
                        spec.process_name
                    )  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
                    proc.start()
            except Exception:
                close_queue(startup_error_channel)
                raise
            self._processes.append(
                proc
            )  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
            self.failure_events.append(failure_event)
            self.ready_events.append(event)
            self.startup_error_channels.append(startup_error_channel)
            self.startup_progress.append(progress)

        logger.info(
            "StageGroup %s: spawned %d process(es) (pids=%s)",
            self.group_name,
            len(
                self._processes
            ),  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
            [
                p.pid for p in self._processes
            ],  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
        )

    async def wait_ready(self, timeout: float) -> None:
        """Block until every TP rank signals ready, or until one dies or goes
        *timeout* seconds without startup progress."""
        loop = asyncio.get_running_loop()
        # note (Richard Wang): every rank is checked on each poll, with its own
        # progress deadline, so one slow but progressing rank never hides a
        # dead or stalled sibling, including one that was already ready.
        progress = [
            self.startup_progress[i] if i < len(self.startup_progress) else None
            for i in range(len(self.ready_events))
        ]
        seen = [counter.value if counter is not None else 0 for counter in progress]
        last_progress = [time.monotonic()] * len(self.ready_events)
        reported = [False] * len(self.ready_events)

        while True:
            failure_summary = self.failure_summary()
            if failure_summary:
                details = ""
                for failure_event, startup_error_channel in zip(
                    self.failure_events, self.startup_error_channels
                ):
                    if failure_event.is_set():
                        try:
                            traceback_text = startup_error_channel.get(timeout=0.2)
                        except queue.Empty:
                            pass
                        else:
                            details += f"\nStartup failure detail:\n{traceback_text}"
                    else:
                        pass
                raise RuntimeError(
                    f"Stage process failure during startup: {failure_summary}{details}"
                )
            else:
                pass
            now = time.monotonic()
            pending: Event | None = None
            remaining = timeout
            for i, event in enumerate(self.ready_events):
                proc = self._processes[
                    i
                ]  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
                process_label = self.process_specs[i].process_name
                startup_error_channel = self.startup_error_channels[i]
                if not proc.is_alive():
                    details = ""
                    try:
                        traceback_text = startup_error_channel.get(timeout=0.2)
                    except queue.Empty:
                        pass
                    else:
                        details = f"\nStartup failure detail:\n{traceback_text}"
                    raise RuntimeError(
                        f"Process {process_label} died during startup "
                        f"(exit code {proc.exitcode}){details}"
                    )
                else:
                    pass
                if event.is_set():
                    if not reported[i]:
                        reported[i] = True
                        logger.info("Process %s ready", process_label)
                    else:
                        pass
                    continue
                else:
                    pass
                count = progress[i].value if progress[i] is not None else 0
                if count != seen[i]:
                    seen[i] = count
                    last_progress[i] = now
                else:
                    pass
                left = last_progress[i] + timeout - now
                if left <= 0:
                    details = ""
                    try:
                        traceback_text = startup_error_channel.get_nowait()
                    except queue.Empty:
                        pass
                    else:
                        details = f"\nStartup failure detail:\n{traceback_text}"
                    raise TimeoutError(
                        f"Process {process_label} made no startup progress "
                        f"for {timeout:.0f}s. A start that needs longer between "
                        "steps can raise SGLANG_OMNI_STARTUP_TIMEOUT."
                        f"{details}"
                    )
                else:
                    pass
                pending = event if pending is None else pending
                remaining = min(remaining, left)
            if pending is None:
                return
            else:
                pass
            await loop.run_in_executor(None, pending.wait, min(remaining, 1.0))

    def failure_summary(self) -> str:
        """Identify workers that reported a fatal error before exiting."""
        return ", ".join(
            f"{spec.process_name} (pid={process.pid})"
            for spec, process, failure_event in zip(
                self.process_specs, self.processes, self.failure_events
            )
            if failure_event.is_set()
        )

    def any_dead(self) -> bool:
        """Return True if any process in the group exited while runner is active."""
        return any(
            not p.is_alive() for p in self._processes
        )  # noqa: leading-underscore  # upstream spelling, or the public name is already taken

    def dead_summary(self) -> str:
        """Human-readable summary of dead processes (for error messages)."""
        parts = []
        for i, p in enumerate(
            self._processes
        ):  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
            if not p.is_alive():
                process_spec = self.process_specs[i]
                parts.append(
                    f"{process_spec.process_name} (pid={p.pid}, exit={p.exitcode})"
                )
            else:
                pass
        return ", ".join(parts) if parts else "(none)"

    def close_control_channels(self) -> None:
        for q in self.startup_error_channels:
            close_queue(q)
        for stage_spec in self.specs:
            for q in (
                stage_spec.follower_work_queues
                + stage_spec.follower_abort_queues
                + stage_spec.follower_admin_result_queues
            ):
                close_queue(q)

    async def shutdown(
        self,
        join_timeout: float = 30.0,
        before_signal: Callable[[str], Awaitable[None]] | None = None,
    ) -> None:
        try:
            for spec, p in zip(
                self.process_specs, self._processes
            ):  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
                p.join(timeout=join_timeout)
                if p.is_alive():
                    logger.warning(
                        "Terminating stuck process %s (pid=%s)",
                        p.name,
                        p.pid,
                    )
                    if before_signal is not None:
                        await before_signal(spec.process_name)
                    else:
                        pass
                    p.terminate()
                    p.join(timeout=5)
                    if p.is_alive():
                        p.kill()
                        p.join(timeout=2)
                    else:
                        pass
                else:
                    pass
        finally:
            self.close_control_channels()
            self._processes.clear()  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
            self.failure_events.clear()
            self.ready_events.clear()
            self.startup_error_channels.clear()
            self.startup_progress.clear()


# Set by the parent when it narrows a stage that owns native child processes
# to its GPUs, so the child maps placement to local device ids.
NATIVE_GPUS_NARROWED_ENV = "SGLANG_OMNI_NATIVE_GPUS_NARROWED"


def finalize_stage_process_recorder(log: logging.Logger) -> None:
    """Bound recorder finalization at the stage process shutdown boundary."""
    try:
        recorder = get_recorder()
        recorder.deactivate()
        finalization_complete = recorder.wait_for_finalizations(
            timeout_seconds=DEFAULT_FINALIZATION_TIMEOUT_SECONDS
        )
        if not finalization_complete:
            log.warning(
                f"Stage process profiler event finalization did not finish within "
                f"{DEFAULT_FINALIZATION_TIMEOUT_SECONDS:g}s"
            )
        else:
            pass
    except Exception:
        log.warning(
            "Stage process profiler cleanup failed during shutdown", exc_info=True
        )


def stage_process_main(
    spec: StageWorkerProcessSpec,
    ready_event: Event,
    startup_error_channel: Queue[str] | None = None,
) -> None:
    """Subprocess entrypoint: construct stage(s) from *spec* and run them."""
    # note (Richard Wang): exit with the parent, so a killed server does not
    # leave its stage workers holding the GPUs. A parent that died before the
    # signal was registered sends none, so check it once registered.
    kill_itself_when_parent_died()
    parent = multiprocessing.parent_process()
    if parent is not None and not parent.is_alive():
        raise SystemExit(1)
    else:
        pass
    # note (Dayuxiaoshui): a spawned process starts with fresh logging, and
    # importing sglang already installs a root handler at INFO, which turns
    # basicConfig into a no-op. Set the level explicitly so the stage follows
    # the launcher's --log-level.
    logging.basicConfig(
        level=spec.log_level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stdout,
    )
    logging.getLogger().setLevel(spec.log_level)
    configure_dependency_loggers()
    if not spec.stage_specs:
        raise ValueError(f"Process {spec.process_name!r} requires at least one stage")
    else:
        pass
    log = logging.getLogger(f"stage_workers.{spec.process_name}")

    try:
        if current_platform.is_cpu():
            current_platform.prepare_worker_process()
        else:
            pass
        for stage_spec in spec.stage_specs:
            prepare_accelerator_environment(stage_spec, log)
        apply_gpu_compat_env_defaults()
        if current_platform.is_cuda():
            # note (ratish): the compiled replacement rounds a few outputs differently and builds one kernel per hidden size at the first call.
            torch.backends.python_native.disable_operations(
                "_fused_rms_norm", "_fused_rms_norm_backward"
            )
        else:
            pass
        prepare_weight_share_process_compat()
        run_process(spec, ready_event, log, startup_error_channel)
    except (KeyboardInterrupt, SystemExit) as exc:
        destroy_torch_distributed_process_group(log)
        reclaim_process_gpu_memory(
            stage_gpu_ids(host_owned_stage_specs(spec)),
            log,
            reason=f"stage process {spec.process_name} terminated during startup",
        )
        finalize_stage_process_recorder(log)
        if isinstance(exc, SystemExit):
            raise
        else:
            pass
        # note (Richard Wang): a signal to the process group interrupts the
        # stage, which has stopped by now. The exit code is the one an
        # interrupted child had.
        exit_without_teardown(1)
    except Exception as exc:
        traceback_text = "".join(
            traceback.format_exception(type(exc), exc, exc.__traceback__)
        )
        if startup_error_channel is not None:
            startup_error_channel.put(traceback_text)
        else:
            pass
        if spec.failure_event is not None:
            spec.failure_event.set()
        else:
            pass
        with suppress(Exception):
            traceback.clear_frames(exc.__traceback__)
        log.error("Stage process %s failed\n%s", spec.process_name, traceback_text)
        destroy_torch_distributed_process_group(log)
        reclaim_process_gpu_memory(
            stage_gpu_ids(host_owned_stage_specs(spec)),
            log,
            reason=f"stage process {spec.process_name} exit after failure",
        )
        finalize_stage_process_recorder(log)
        sys.exit(1)
    # note (Richard Wang): tearing down every module and object of a stage that
    # held a model takes seconds after the stage stopped, and the server's stop
    # waits for it, while the operating system releases the process at exit.
    finalize_stage_process_recorder(log)
    exit_without_teardown(0)


def report_startup_progress(spec: StageWorkerProcessSpec) -> None:
    """Count one step of startup progress for the launcher's stall deadline."""
    progress = spec.startup_progress
    if progress is None:
        return
    else:
        pass
    with progress.get_lock():
        progress.value += 1


# note (db-ol): held so torch cannot reset its CUDA IPC ref counter file mid export.
_cuda_ipc_warm_shares: list[torch.Tensor] = []


def prewarm_cuda_ipc_export(spec: StageWorkerProcessSpec, log: logging.Logger) -> None:
    """Hold one CUDA IPC share before constructing stages when this process has a GPU.

    The ref counter file is process global, so the single threaded held slot keeps a
    later export from being reset, up to the file rollover the relay pool never hits.
    """
    if not (current_platform.is_cuda() or current_platform.is_rocm()):
        return
    else:
        pass
    gpu_ids = stage_gpu_ids(host_owned_stage_specs(spec))
    if not gpu_ids:
        return
    else:
        pass
    tensor = torch.empty(1, dtype=torch.uint8, device=f"cuda:{gpu_ids[0]}")
    shared = (
        tensor.untyped_storage()._share_cuda_()
    )  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
    _cuda_ipc_warm_shares.append(tensor)
    register_prewarm_cuda_ipc_handle(shared[4])
    log.info(f"Warmed CUDA IPC on cuda:{gpu_ids[0]} before constructing stages")


def run_process(
    spec: StageWorkerProcessSpec,
    ready_event: Event,
    log: logging.Logger,
    startup_error_channel: Queue[str] | None = None,
) -> None:
    """Construct and drive all stages owned by one OS process.

    Multi-stage semantics (since the topology PR):
    - All stages in spec.stage_specs share this OS process and one asyncio
      event loop. asyncio.gather runs them concurrently; **if any stage
      raises, the whole process exits** and MultiProcessPipelineRunner's
      _monitor_children will fail-all in-flight requests on the
      coordinator. There is no per-stage failure isolation inside one process
      group.
    - Scheduler construction is serialized by gpu_startup_lock per GPU
      inside _construct_scheduler — so when N stages on the same GPU
      live in this process, cold-start time degrades from max to sum
      across them.
    """
    local_dispatcher = LocalStageDispatcher()
    stages: list[Stage] = []
    failure_reported = False

    def report_failure(exc: BaseException) -> None:
        nonlocal failure_reported
        # note (Richard Wang): an orderly SIGINT stop raises KeyboardInterrupt or asyncio cancellation here, so only an Exception is a stage failure.
        if failure_reported or not isinstance(exc, Exception):
            return
        else:
            pass
        if startup_error_channel is not None:
            startup_error_channel.put("".join(traceback.format_exception(exc)))
        else:
            pass
        if spec.failure_event is not None:
            spec.failure_event.set()
        else:
            pass
        failure_reported = True

    # note (Richard Wang): each finished torch.compile frame counts as startup
    # progress, since a cold compile and autotune can run for many minutes.
    def on_compile_end(_args: CallbackArgs) -> None:
        report_startup_progress(spec)

    # note (Yuanfan Chen): a process queued on its GPU's startup lock is not stalled, and the process holding the lock still answers to its own deadline.
    def on_startup_lock_wait() -> None:
        report_startup_progress(spec)

    callback_handler.register_end_callback(on_compile_end)

    async def _start_and_run() -> None:
        tasks: list[asyncio.Task[None]] = []
        try:
            for stage in stages:
                await stage.start()
                report_startup_progress(spec)
            log.info(
                "Process %s ready with stages=%s",
                spec.process_name,
                [stage.name for stage in stages],
            )
            callback_handler.remove_end_callback(on_compile_end)
            ready_event.set()
            tasks = [asyncio.create_task(stage.run()) for stage in stages]
            await asyncio.gather(*tasks)
        except BaseException as exc:
            report_failure(exc)
            raise
        finally:
            for task in tasks:
                task.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            else:
                pass
            for stage in stages:
                if stage.running:
                    await stage.stop()
                else:
                    pass

    try:
        prewarm_cuda_ipc_export(spec, log)
        for stage_spec in spec.stage_specs:
            stages.append(
                construct_stage(
                    stage_spec,
                    log,
                    local_dispatcher=local_dispatcher,
                    process_failure_callback=(
                        spec.failure_event.set
                        if spec.failure_event is not None
                        else None
                    ),
                    startup_lock_wait_callback=on_startup_lock_wait,
                    process_cache_owner=spec.stage_specs[0].stage_name,
                )
            )
            report_startup_progress(spec)
        local_dispatcher.register_many(stages)
        asyncio.run(_start_and_run())
    except BaseException as exc:
        report_failure(exc)
        cleanup_constructed_stages(
            stages,
            log,
            reason=f"stage process {spec.process_name} failure",
        )
        raise


def cleanup_constructed_stages(
    stages: list[Stage],
    log: logging.Logger,
    *,
    reason: str,
) -> None:
    if stages:
        log.warning(
            "Cleaning up %d constructed stage(s) after %s",
            len(stages),
            reason,
        )
    else:
        pass
    for stage in reversed(stages):
        try:
            asyncio.run(stage.stop())
        except Exception as exc:
            log.warning(
                "Stage %s cleanup failed after process failure: %s",
                stage.name,
                exc,
                exc_info=True,
            )
        finally:
            stage.scheduler = None


def host_owned_stage_specs(spec: StageWorkerProcessSpec) -> list[StageLaunchConfig]:
    """Stages whose device work runs in this host process.

    A stage whose native engine owns subprocesses keeps its device state in
    those children, so the host has nothing to pin or reclaim for it.
    """
    return [s for s in spec.stage_specs if not s.allow_child_processes]


def stage_gpu_ids(stage_specs: Iterable[StageLaunchConfig]) -> list[int]:
    return sorted(
        {
            int(stage_spec.gpu_id)
            for stage_spec in stage_specs
            if stage_spec.gpu_id is not None
        }
    )


def destroy_torch_distributed_process_group(log: logging.Logger) -> None:
    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            log.warning("Destroying torch.distributed process group after failure")
            dist.destroy_process_group()
        else:
            pass
    except Exception as exc:
        log.warning(
            "torch.distributed cleanup failed after stage process failure: %s",
            exc,
            exc_info=True,
        )


def reclaim_process_gpu_memory(
    gpu_ids: Iterable[int],
    log: logging.Logger,
    *,
    reason: str,
) -> None:
    gpu_id_list = list(gpu_ids)
    if not gpu_id_list:
        return
    else:
        pass
    gc.collect()
    try:
        if current_platform.is_cpu():
            return
        else:
            pass
        log.warning(f"Reclaiming GPU memory after {reason} on gpu_ids={gpu_id_list}")
        for gpu_id in gpu_id_list:
            try:
                current_platform.set_device(current_platform.get_device(int(gpu_id)))
                with suppress(Exception):
                    current_platform.synchronize()
                current_platform.empty_cache()
                if current_platform.is_cuda_alike():
                    with suppress(Exception):
                        torch.cuda.ipc_collect()
                else:
                    pass
            except Exception as exc:
                log.warning(
                    f"GPU memory reclaim failed for gpu_id={gpu_id} after "
                    f"{reason}: {exc}",
                    exc_info=True,
                )
        gc.collect()
        log.warning(
            f"GPU memory reclaim complete after {reason} on gpu_ids={gpu_id_list}"
        )
    except Exception as exc:
        log.warning(
            f"GPU memory reclaim skipped after {reason}: {exc}",
            exc_info=True,
        )


def construct_stage(
    spec: StageLaunchConfig,
    log: logging.Logger,
    local_dispatcher: LocalStageDispatcher | None = None,
    process_failure_callback: ProcessFailureCallback | None = None,
    startup_lock_wait_callback: StartupLockWaitCallback | None = None,
    *,
    process_cache_owner: str | None = None,
) -> Stage:
    gpu_id = spec.gpu_id
    # A stage whose native engine owns subprocesses never computes in this
    # host process. Pinning the device here would only create an unused
    # CUDA context that costs device memory and shutdown time. The engine
    # receives its devices through the factory arguments instead.
    if gpu_id is not None and not spec.allow_child_processes:
        current_platform.set_device(int(gpu_id))
        log.info("Set current device to %s for stage %s", gpu_id, spec.stage_name)
    else:
        pass

    # --- Build scheduler via factory ---
    log.info(
        "Building scheduler for %s (tp_rank=%d/%d) ...",
        spec.stage_name,
        spec.tp_rank,
        spec.tp_size,
    )

    stage_caches = StageCacheRegistry()
    scheduler = construct_scheduler(
        spec, gpu_id, log, startup_lock_wait_callback, stage_caches=stage_caches
    )

    def _target_list(targets: str | list[str] | None) -> list[str]:
        if targets is None:
            return []
        else:
            pass
        if isinstance(targets, str):
            return [targets]
        else:
            pass
        if isinstance(targets, list):
            return list(targets)
        else:
            pass
        raise ValueError(
            f"Dynamic route function for stage {spec.stage_name!r} returned "
            f"unsupported target value {targets!r}"
        )

    def _wait_source_list(sources: str | Iterable[str] | None) -> list[str] | None:
        if sources is None:
            return None
        else:
            pass
        if isinstance(sources, str):
            return [sources]
        else:
            pass
        if isinstance(sources, Iterable):
            return list(sources)
        else:
            pass
        raise ValueError(
            f"wait_for_fn for stage {spec.stage_name!r} returned unsupported "
            f"source value {sources!r}"
        )

    def _target_result(
        targets: str | list[str] | None,
        *,
        allowed_targets: set[str],
        allow_empty: bool,
        hook_name: str,
    ) -> str | list[str] | None:
        returned_targets = _target_list(targets)
        if not returned_targets:
            if allow_empty:
                return None
            else:
                pass
            raise ValueError(
                f"{hook_name} for stage {spec.stage_name!r} returned no targets; "
                "dynamic route functions must return downstream stage(s)"
            )
        else:
            pass
        unknown = set(returned_targets) - allowed_targets
        if unknown:
            raise ValueError(
                f"{hook_name} for stage {spec.stage_name!r} returned targets "
                f"outside the static topology: {sorted(unknown)}. "
                f"Allowed targets: {sorted(allowed_targets)}"
            )
        else:
            pass
        return returned_targets[0] if isinstance(targets, str) else returned_targets

    # --- Build routing ---
    if spec.is_terminal:
        get_next = lambda request_id, output: None
    elif spec.route_fn:
        route_fn = import_string(spec.route_fn)
        allowed_route_targets = set(_target_list(spec.next_stages))

        def get_next(request_id, output, _fn=route_fn):
            return _target_result(
                _fn(request_id, output),
                allowed_targets=allowed_route_targets,
                allow_empty=False,
                hook_name="route_fn",
            )

    else:
        target = spec.next_stages
        if isinstance(target, str):
            get_next = lambda request_id, output, _t=target: _t
        elif isinstance(target, list):
            get_next = lambda request_id, output, _t=list(target): _t
        else:
            get_next = lambda request_id, output: None

    if spec.stream_done_to_fn:
        stream_done_to_fn = import_string(spec.stream_done_to_fn)
        allowed_stream_targets = set(spec.stream_targets)
        get_stream_done_targets = (
            lambda request_id, output, _fn=stream_done_to_fn: _target_result(
                _fn(request_id, output),
                allowed_targets=allowed_stream_targets,
                allow_empty=True,
                hook_name="stream_done_to_fn",
            )
        )
    else:
        get_stream_done_targets = None

    # --- Build input handler ---
    if spec.wait_for and spec.merge_fn:
        merge_fn = import_string(spec.merge_fn)
        sources = set(spec.wait_for)
        expected_sources_fn = None
        if spec.wait_for_fn:
            wait_for_fn = import_string(spec.wait_for_fn)

            def expected_sources_fn(request_id, from_stage, data, _fn=wait_for_fn):
                resolved_sources = _fn(request_id, from_stage, data)
                return _wait_source_list(resolved_sources)

        else:
            pass

        input_handler = AggregatedInput(
            sources=sources,
            merge=merge_fn,
            expected_sources_fn=expected_sources_fn,
        )
    else:
        input_handler = DirectInput()
    project_payload = {
        target: import_string(dotted_path)
        for target, dotted_path in spec.project_payload.items()
    }

    if spec.owns_external_io:
        control_plane = StageControlPlane(
            stage_name=spec.stage_name,
            recv_endpoint=spec.recv_endpoint,
            coordinator_endpoint=spec.coordinator_endpoint,
            abort_endpoint=spec.abort_endpoint,
        )
    else:
        control_plane = TPFollowerControlPlane(
            stage_name=spec.stage_name,
            recv_endpoint=spec.recv_endpoint,
            work_queue=spec.internal_work_queue,
            abort_queue=spec.internal_abort_queue,
            admin_result_queue=spec.internal_admin_result_queue,
        )

    tp_fanout = None
    if spec.is_leader:
        tp_fanout = TPLeaderFanout(
            stage_name=spec.stage_name,
            follower_work_queues=spec.follower_work_queues,
            follower_abort_queues=spec.follower_abort_queues,
            follower_admin_result_queues=spec.follower_admin_result_queues,
        )
    else:
        pass

    # --- Construct Stage ---
    stage = Stage(
        process_failure_callback=process_failure_callback,
        name=spec.stage_name,
        role=spec.role,
        get_next=get_next,
        gpu_id=spec.gpu_id,
        placement_gpu_id=spec.placement_gpu_id,
        endpoints=spec.stage_endpoints,
        rank_endpoints=spec.rank_endpoints,
        tp_rank=spec.tp_rank,
        tp_size=spec.tp_size,
        control_plane=control_plane,
        input_handler=input_handler,
        comm_config=spec.comm_config,
        scheduler=scheduler,
        stage_caches=stage_caches,
        process_cache_owner=process_cache_owner,
        project_payload=project_payload or None,
        stream_targets=spec.stream_targets or None,
        get_stream_done_targets=get_stream_done_targets,
        gpu_stage_names=spec.gpu_stage_names or None,
        stage_gpu_ids=spec.stage_gpu_ids or None,
        remote_stage_names=spec.remote_stage_names or None,
        same_process_targets=spec.same_process_targets or None,
        local_dispatcher=local_dispatcher,
        can_accept_stream_before_payload=spec.can_accept_stream_before_payload,
        disable_direct_cuda_ipc_payload=spec.disable_direct_cuda_ipc_payload,
        torch_profiler_owner=spec.torch_profiler_owner,
        torch_profiler_process_has_owner=spec.torch_profiler_process_has_owner,
        tp_fanout=tp_fanout,
        is_terminal=spec.is_terminal,
        replica_topology=spec.replica_topology or None,
        allow_child_processes=spec.allow_child_processes,
        http_socket_path=spec.http_socket_path,
    )

    if spec.is_stream_receiver:
        stage.stream_queue = StreamQueue()
    else:
        pass
    return stage


# Summed declared reserves per device for this OS process; colocated stages
# sharing a worker accumulate into one allocator cap.
_process_reserve_bytes: dict[int, int] = {}


def apply_total_reserve_cap(
    spec: StageLaunchConfig,
    gpu_id: int | None,
    log: logging.Logger,
) -> None:
    """Cap this process's torch allocator at its summed declared reserves.

    Note (Jiaxin Deng): with the cap, a stage that outgrows its declared
    budget OOMs itself instead of a co-tenant on the same GPU, which makes
    the failure attributable.
    """

    if (
        spec.total_reserve_bytes is None
        or not spec.enforce_total_reserve
        or gpu_id is None
    ):
        return
    else:
        pass
    if not torch.cuda.is_available():
        return
    else:
        pass
    device = int(gpu_id)
    total = torch.cuda.get_device_properties(device).total_memory
    _process_reserve_bytes[device] = (
        _process_reserve_bytes.get(device, 0) + spec.total_reserve_bytes
    )
    fraction = min(1.0, _process_reserve_bytes[device] / total)
    torch.cuda.set_per_process_memory_fraction(fraction, device)
    log.info(
        "Stage %s: torch allocator capped at %d bytes on cuda:%d (fraction %.4f)",
        spec.stage_name,
        _process_reserve_bytes[device],
        device,
        fraction,
    )


def stage_fraction_budget_for_spec(
    spec: StageLaunchConfig,
    factory_args: Mapping[str, object] | None = None,
) -> tuple[float | None, float | None]:
    """Return (stage_fraction, process_fraction) declared for one stage."""

    defaults = spec.factory_arg_defaults
    resolved = factory_args if factory_args is not None else {}
    stage_raw = resolved.get(
        "total_gpu_memory_fraction",
        defaults.get("total_gpu_memory_fraction"),
    )
    process_raw = resolved.get(
        "process_total_gpu_memory_fraction",
        defaults.get("process_total_gpu_memory_fraction"),
    )
    stage_fraction = float(stage_raw) if stage_raw is not None else None
    process_fraction = float(process_raw) if process_raw is not None else None
    return stage_fraction, process_fraction


def stage_uses_shared_gpu_startup_lock(
    spec: StageLaunchConfig,
    gpu_id: int,
    factory_args: Mapping[str, object] | None = None,
    factory: object | None = None,
) -> bool:
    """Return whether a stage can safely share the GPU startup lock."""

    if spec.allow_child_processes or getattr(
        factory, "requires_exclusive_gpu_startup_lock", False
    ):
        return False
    else:
        pass
    if not spec.holds_kv_cache or spec.kv_cache_bytes is not None:
        return True
    else:
        pass
    stage_fraction, process_fraction = stage_fraction_budget_for_spec(
        spec, factory_args
    )
    # note (0xtoward): require explicit process-scoped fraction support on the factory so builders that only set mem_fraction_static fail closed to LOCK_EX.
    has_fraction_budget = getattr(
        factory, "supports_process_scoped_gpu_memory_fraction", False
    ) and (stage_fraction is not None or process_fraction is not None)
    if not has_fraction_budget:
        return False
    else:
        # note (0xtoward): fail closed to an exclusive lock when NVML cannot attribute this process.
        return can_account_process_gpu_memory(gpu_id)


def construct_scheduler(
    spec: StageLaunchConfig,
    gpu_id: int | None,
    log: logging.Logger,
    startup_lock_wait_callback: StartupLockWaitCallback | None = None,
    *,
    stage_caches: StageCacheRegistry | None = None,
) -> StageScheduler:
    """Build a scheduler, serializing GPU factory work per visible device."""

    apply_total_reserve_cap(spec, gpu_id, log)
    # Module-level caches belong to the process, even if one stage imports them first.
    factory = import_string(spec.factory)
    factory_args = apply_typed_stage_kwargs(
        factory,
        spec.factory_kwargs,
        spec.typed_kwargs,
        stage_name=spec.stage_name,
    )
    kv_cache_bytes = spec.kv_cache_bytes
    factory_args = resolve_factory_signature_args(
        factory,
        factory_args,
        defaults=spec.factory_arg_defaults,
        require_gpu_id=spec.require_factory_gpu_id,
        stage_name=spec.stage_name,
    )
    stage_fraction, process_fraction = stage_fraction_budget_for_spec(
        spec, factory_args
    )
    uses_scoped_fraction_budget = (
        kv_cache_bytes is None
        and getattr(factory, "supports_process_scoped_gpu_memory_fraction", False)
        and (stage_fraction is not None or process_fraction is not None)
    )

    def _invoke() -> StageScheduler:
        cache_scope = (
            stage_cache_scope(stage_caches)
            if stage_caches is not None
            else nullcontext()
        )
        with cache_scope:
            if kv_cache_bytes is not None:
                with stage_kv_cache_budget(spec.stage_name, kv_cache_bytes):
                    return factory(**factory_args)
            elif uses_scoped_fraction_budget:
                with stage_gpu_memory_fraction_budget(
                    spec.stage_name,
                    stage_fraction=stage_fraction,
                    process_fraction=process_fraction,
                ):
                    return factory(**factory_args)
            else:
                return factory(**factory_args)

    if gpu_id is None:
        return _invoke()
    else:
        pass

    shared_lock = stage_uses_shared_gpu_startup_lock(
        spec, int(gpu_id), factory_args, factory=factory
    )
    enforce_process_memory = (
        shared_lock and spec.holds_kv_cache and kv_cache_bytes is None
    )
    lock_mode = "shared" if shared_lock else "exclusive"
    with gpu_startup_lock(
        int(gpu_id),
        startup_lock_wait_callback,
        shared=shared_lock,
    ) as lock_path:
        log.info(
            f"Acquired {lock_mode} GPU startup lock for stage {spec.stage_name}: {lock_path}"
        )
        # note (0xtoward): never retry in-place after partial SGLang runtime init; fail closed under shared lock instead.
        accounting_guard = (
            require_process_scoped_gpu_memory()
            if enforce_process_memory
            else nullcontext()
        )
        with accounting_guard:
            return _invoke()


def prepare_accelerator_environment(
    spec: StageLaunchConfig,
    log: logging.Logger,
) -> None:
    """Map TP rank processes to their accelerator before torch init.

    Which variables to set is platform policy; this only applies whatever the platform
    returns, and normalizes gpu_id only when the platform narrowed the process to a
    single visible device.
    """
    if spec.allow_child_processes:
        # The parent narrows this process before it starts, so local ids
        # follow the declared GPU order.
        if os.environ.get(NATIVE_GPUS_NARROWED_ENV) == "true":
            normalize_spec_gpu_id_to_local_device(spec)
            log.info(
                "Stage %s sees only its GPUs, CUDA_VISIBLE_DEVICES=%s",
                spec.stage_name,
                os.environ.get("CUDA_VISIBLE_DEVICES"),
            )
        else:
            pass
        return
    elif (
        current_platform.is_cuda_alike()
        and os.environ.get("SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS") == "true"
    ):
        if spec.gpu_id is None:
            # A CPU stage colocated in a GPU-narrowed process keeps its
            # identity; normalizing it would bind it to the local device.
            return
        else:
            pass
        mapped_gpu = os.environ.get("CUDA_VISIBLE_DEVICES", str(spec.gpu_id))
        normalize_spec_gpu_id_to_local_device(spec)
        log.info(
            "TP stage %s rank %d sees CUDA_VISIBLE_DEVICES=%s (local gpu_id=0)",
            spec.stage_name,
            spec.tp_rank,
            mapped_gpu,
        )
        return
    else:
        pass

    env_updates = current_platform.get_stage_process_env(spec)
    if not env_updates:
        return
    else:
        pass

    for key, value in env_updates.items():
        os.environ[key] = value

    mapped_gpu = env_updates.get("CUDA_VISIBLE_DEVICES")
    if mapped_gpu is None:
        log.info(
            "TP stage %s rank %d keeps every card visible, using gpu_id=%s",
            spec.stage_name,
            spec.tp_rank,
            spec.gpu_id,
        )
        return
    else:
        pass

    normalize_spec_gpu_id_to_local_device(spec)
    log.info(
        "Mapped TP stage %s rank %d to CUDA_VISIBLE_DEVICES=%s (local gpu_id=0)",
        spec.stage_name,
        spec.tp_rank,
        mapped_gpu,
    )


def normalize_spec_gpu_id_to_local_device(spec: StageLaunchConfig) -> None:
    if spec.placement_gpu_id is None:
        spec.placement_gpu_id = spec.gpu_id
    else:
        pass
    spec.gpu_id = 0
    for kwargs in (
        spec.typed_kwargs,
        spec.factory_arg_defaults,
        spec.comm_config,
    ):
        if kwargs.get("gpu_id") is not None:
            kwargs["gpu_id"] = 0
        else:
            pass
    runtime_gpu_ids = spec.factory_kwargs.get("runtime_gpu_ids")
    if runtime_gpu_ids is not None:
        spec.factory_kwargs["runtime_gpu_ids"] = list(range(len(runtime_gpu_ids)))
    else:
        pass


def process_name(spec: StageWorkerProcessSpec) -> str:
    if len(spec.stage_specs) > 1:
        return f"process-{spec.process_name}"
    else:
        pass
    stage_spec = spec.stage_specs[0]
    if stage_spec.role == "single":
        return f"stage-{stage_spec.stage_name}"
    else:
        pass
    if stage_spec.role == "leader":
        return f"stage-{stage_spec.stage_name}-leader"
    else:
        pass
    return f"stage-{stage_spec.stage_name}-tp{stage_spec.tp_rank}-follower"


def close_queue(q: object) -> None:
    q.close()
    join_thread = getattr(q, "join_thread", None)
    if callable(join_thread):
        join_thread()
    else:
        pass
