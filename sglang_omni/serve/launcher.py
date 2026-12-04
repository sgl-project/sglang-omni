# SPDX-License-Identifier: Apache-2.0
"""Launch an OpenAI-compatible server from a PipelineConfig.

Usage (programmatic)::

    from sglang_omni.serve.launcher import launch_server
    launch_server(pipeline_config, host="0.0.0.0", port=8000)

Usage (CLI — with config file)::

    sglang-omni-server --config pipeline.json --port 8000

Usage (CLI — built-in pipeline, no JSON needed)::

    sglang-omni-server \\
        --pipeline qwen3-omni \\
        --model-id Qwen/Qwen3-Omni-30B-A3B-Instruct \\
        --port 8000

Export a config to JSON::

    sglang-omni-server --pipeline qwen3-omni --model-id ... --export-config out.json
"""

from __future__ import annotations

import asyncio
import gc
import json
import logging
import os
import signal
import socket
import threading
import time
from collections.abc import Awaitable, Callable, Generator
from contextlib import contextmanager, suppress
from dataclasses import replace
from types import FrameType
from typing import Literal, Protocol, TypedDict

import httpx
import uvicorn
from fastapi import APIRouter, Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field, model_validator
from sglang.srt.entrypoints.server_utils import set_prometheus_multiproc_dir
from sglang.srt.utils.network import NetworkAddress

from sglang_omni.client import Client
from sglang_omni.client.types import GenerateChunk
from sglang_omni.config import PipelineConfig
from sglang_omni.config.runtime import apply_engine_writes, metrics_label_engine_writes
from sglang_omni.http import admin_auth
from sglang_omni.models.model_capabilities import get_model_capabilities
from sglang_omni.native_generation.config import native_generation_metrics_enabled
from sglang_omni.pipeline.coordinator import Coordinator
from sglang_omni.pipeline.mp_runner import MultiProcessPipelineRunner
from sglang_omni.preprocessing.resource_connector import export_media_policy
from sglang_omni.profiler.event_recorder import DEFAULT_FINALIZATION_TIMEOUT_SECONDS
from sglang_omni.profiler.event_recorder import get_recorder as _get_event_recorder
from sglang_omni.profiler.event_recorder_types import DEFAULT_MAX_EVENT_FILE_BYTES
from sglang_omni.profiler.profiler_control import ProfilerControlClient
from sglang_omni.proto.messages import StreamMessage
from sglang_omni.serve.audio_metrics import OmniMetrics, create_omni_metrics
from sglang_omni.serve.openai_api import ServerStatus, create_app
from sglang_omni.serve.protocol import (
    DEFAULT_TTS_BATCH_MAX_ITEMS,
    ChatCompletionRequest,
    CreateSpeechRequest,
)
from sglang_omni.serve.realtime.manager import RealtimeDeployment
from sglang_omni.serve.realtime.types import ProtocolError, RuntimeLimits
from sglang_omni.serve.server_warmup import TranscriptionWarmupRequest
from sglang_omni.serve.services import ServiceProcesses
from sglang_omni.serve.stage_routes import (
    KEEP_ALIVE_S,
    StageRoutes,
    check_route_ownership,
    export_server_port,
)
from sglang_omni.serve.transcriptions import TRANSCRIPTIONS_ENDPOINT
from sglang_omni.utils.gpu_compat import apply_gpu_compat_env_defaults
from sglang_omni.utils.gpu_memory import (
    GpuDeviceInfo,
    format_bytes_gib,
    get_gpu_device_info,
)
from sglang_omni.utils.imports import import_string

logger = logging.getLogger(__name__)

_HANDLED_SIGNALS = (signal.SIGINT, signal.SIGTERM)
SERVER_START_POLL_S = 0.1


class ClientOptions(TypedDict, total=False):
    result_builder: Callable[[str, object], GenerateChunk] | None
    stream_builder: Callable[[str, StreamMessage], GenerateChunk] | None


class StageRuntimeLog(TypedDict):
    gpu: int | list[int] | None
    total_gpu_memory_fraction: float | None
    kv_cache_bytes: int | None
    total_reserve_bytes: int | None
    mem_fraction_static: float | None


class GpuDeviceLog(TypedDict):
    device_id: int | str | None
    name: str
    total_memory: str


class ProcessGroupLog(TypedDict):
    stages: list[str]
    gpu: int | None


class GpuPlacementLog(TypedDict):
    hardware: GpuDeviceLog
    stages: list[str]
    total_gpu_memory_fraction: float
    missing_fraction_stages: list[str]
    total_kv_cache_bytes: int
    total_reserve_bytes: int


class PlacementLog(TypedDict):
    topology: str
    pipeline: str | None
    process_groups: dict[str, ProcessGroupLog]
    tp_process_groups: dict[str, list[str]]
    stage_runtime: dict[str, StageRuntimeLog]
    gpus: dict[int, GpuPlacementLog]


class ModelCapabilitiesLog(TypedDict):
    architecture: str
    reference_audio: bool
    batch_vocoder: bool
    streaming_vocoder: bool
    cuda_graph: bool
    torch_compile: bool
    breakable_prefill_cuda_graph: bool
    full_prefill_cuda_graph: bool


class PipelineUvicornServer(uvicorn.Server):
    """Keep Uvicorn's graceful handling without re-raising process signals.

    Uvicorn re-raises a captured SIGTERM after HTTP shutdown. That terminates
    the interpreter before _run_server can stop spawned pipeline workers.
    The pipeline launcher owns child-process cleanup, so it restores the
    original handlers but deliberately consumes the already-handled signal.

    The post-warmup GC freeze is process-wide and lasts until serve exits.
    """

    def __init__(self, config: uvicorn.Config) -> None:
        super().__init__(config)
        self.has_frozen_api_gc: bool = False

    async def serve(self, sockets: list[socket.socket] | None = None) -> None:
        try:
            await super().serve(sockets=sockets)
        finally:
            if self.has_frozen_api_gc:
                gc.unfreeze()
                self.has_frozen_api_gc = False
            else:
                pass

    def freeze_api_gc(self) -> None:
        # note (yxs): New request cycles retain normal GC outside the startup graph.
        gc.freeze()
        self.has_frozen_api_gc = True
        logger.info(
            f"Frozen API startup object graph ({gc.get_freeze_count()} objects)"
        )

    @contextmanager
    def capture_signals(self) -> Generator[None, None, None]:
        if threading.current_thread() is not threading.main_thread():
            yield
            return
        else:
            pass

        original_handlers = {
            sig: signal.signal(sig, self.handle_exit) for sig in _HANDLED_SIGNALS
        }
        try:
            yield
        finally:
            for sig, handler in original_handlers.items():
                signal.signal(sig, handler)
            self._captured_signals.clear()  # noqa: leading-underscore


# ---------------------------------------------------------------------------
# Built-in pipeline registry
# ---------------------------------------------------------------------------


def find_available_port(host: str, port: int) -> int:
    """Return *port* if available, otherwise find a free port and warn.

    SGLANG_OMNI_STRICT_PORT=1 turns the fallback into a hard error: a
    supervisor that health-checks the requested port (the same-GPU DP
    launcher) must fail fast instead of silently serving elsewhere.
    """
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            # note (Richard Wang): probe the way the server binds. Uvicorn sets
            # SO_REUSEADDR, so a port whose last connections are still in
            # TIME_WAIT after a restart is free for it, while a live listener
            # still fails this bind.
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind((host, port))
            return port
    except OSError as exc:
        if (os.environ.get("SGLANG_OMNI_STRICT_PORT") or "").strip() == "1":
            raise RuntimeError(
                f"port {port} is already in use on {host} and "
                "SGLANG_OMNI_STRICT_PORT=1 forbids falling back"
            ) from exc
        else:
            pass
    logger.warning(f"Port {port} is already in use on {host}.")
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        free_port = s.getsockname()[1]
    logger.warning(f"Using port {free_port} instead.")
    return free_port


def default_run_id() -> str:
    return time.strftime("run_%Y%m%d_%H%M%S")


def default_template(profiler_dir: str, run_id: str) -> str:
    return os.path.join(profiler_dir, run_id, "trace")


# ---------------------------------------------------------------------------
def stage_runtime_log_summary(
    pipeline_config: PipelineConfig,
) -> dict[str, StageRuntimeLog]:
    """Build stage placement and runtime budget fields for startup logs."""

    summary: dict[str, StageRuntimeLog] = {}
    for stage in pipeline_config.stages:
        fraction = stage.gpu_memory_fraction
        kv_cache_bytes = (
            stage.engine.kv_cache_bytes if stage.engine is not None else None
        )
        mem_fraction = (
            stage.engine.mem_fraction_static if stage.engine is not None else None
        )
        if stage.gpu is None and fraction is None and kv_cache_bytes is None:
            continue
        else:
            pass
        summary[stage.name] = {
            "gpu": stage.gpu,
            "total_gpu_memory_fraction": fraction,
            "kv_cache_bytes": kv_cache_bytes,
            "total_reserve_bytes": stage.total_reserve_bytes,
            "mem_fraction_static": mem_fraction,
        }
    return summary


def format_gpu_device_info(info: GpuDeviceInfo) -> GpuDeviceLog:
    return {
        "device_id": info.device_id,
        "name": info.name or "unknown",
        "total_memory": (
            format_bytes_gib(info.total_memory_bytes)
            if info.total_memory_bytes is not None
            else "unknown"
        ),
    }


def placement_log_summary(
    placement_plan,
    process_plan,
    pipeline_config: PipelineConfig,
) -> PlacementLog:
    """Build the resolved startup placement summary.

    The summary includes topology, stage placement, stage budgets, per-GPU
    totals, and best-effort hardware metadata.
    """

    hardware = {
        gpu_id: format_gpu_device_info(get_gpu_device_info(gpu_id))
        for gpu_id in sorted(placement_plan.gpus)
    }
    return {
        "topology": pipeline_config.config_cls or type(pipeline_config).__name__,
        "pipeline": pipeline_config.name,
        "process_groups": {
            group.name: {"stages": list(group.stage_names), "gpu": group.gpu_id}
            for group in process_plan.groups
        },
        "tp_process_groups": {
            stage_name: list(process_names)
            for stage_name, process_names in process_plan.tp_stage_to_processes.items()
        },
        "stage_runtime": stage_runtime_log_summary(pipeline_config),
        "gpus": {
            gpu_id: {
                "hardware": hardware[gpu_id],
                "stages": list(gpu.stage_names),
                "total_gpu_memory_fraction": round(gpu.total_gpu_memory_fraction, 3),
                "missing_fraction_stages": list(gpu.missing_fraction_stage_names),
                "total_kv_cache_bytes": gpu.total_kv_cache_bytes,
                "total_reserve_bytes": gpu.total_reserve_bytes,
            }
            for gpu_id, gpu in placement_plan.gpus.items()
        },
    }


def model_capabilities_log_summary(
    pipeline_config: PipelineConfig,
) -> ModelCapabilitiesLog | None:
    architecture = getattr(type(pipeline_config), "architecture", None)
    if architecture is None:
        return None
    else:
        pass
    capabilities = get_model_capabilities(architecture)
    if capabilities is None:
        return None
    else:
        pass
    return {
        "architecture": architecture,
        "reference_audio": capabilities.supports_reference_audio,
        "batch_vocoder": capabilities.supports_batch_vocoder,
        "streaming_vocoder": capabilities.supports_streaming_vocoder,
        "cuda_graph": capabilities.supports_cuda_graph,
        "torch_compile": capabilities.supports_torch_compile,
        "breakable_prefill_cuda_graph": (
            capabilities.supports_breakable_prefill_cuda_graph
        ),
        "full_prefill_cuda_graph": capabilities.supports_full_prefill_cuda_graph,
    }


def log_model_capabilities(pipeline_config: PipelineConfig) -> None:
    try:
        summary = model_capabilities_log_summary(pipeline_config)
    except Exception:
        logger.warning(
            "Failed to resolve model capabilities for startup log",
            exc_info=True,
        )
        return
    if summary is not None:
        logger.info("Model capabilities: %s", json.dumps(summary, sort_keys=True))
    else:
        pass


class StartReq(BaseModel):
    run_id: str | None = None
    trace_path_template: str | None = None
    config: dict[str, object] | None = None
    event_dir: str | None = None
    enable_torch: bool = True
    event_buffer_capacity: int | None = Field(default=None, gt=0, strict=True)


class StopReq(BaseModel):
    run_id: str | None = None


class StartRequestProfileReq(BaseModel):
    run_id: str | None = None
    event_dir: str | None = None
    event_buffer_capacity: int | None = Field(default=None, gt=0, strict=True)
    mode: Literal["performance", "runtime"] = "performance"
    sampling_unit: Literal["request", "session"] | None = None
    sample_rate: float | None = Field(
        default=None,
        gt=0,
        le=1,
        allow_inf_nan=False,
        strict=True,
    )
    max_event_file_bytes: int | None = Field(default=None, gt=0, strict=True)

    @model_validator(mode="after")
    def validate_runtime_configuration(self) -> StartRequestProfileReq:
        if self.mode == "runtime":
            if self.sampling_unit is None or self.sample_rate is None:
                raise ValueError("runtime mode requires sampling_unit and sample_rate")
            else:
                pass
        elif (
            self.sampling_unit is not None
            or self.sample_rate is not None
            or self.max_event_file_bytes is not None
        ):
            raise ValueError("runtime options require mode='runtime'")
        else:
            pass
        return self


def default_event_dir(profiler_dir: str, run_id: str) -> str:
    return os.path.join(profiler_dir, run_id, "events")


def mount_profiler_routes(
    app, profiler_ctl: ProfilerControlClient, profiler_dir: str | None
) -> None:
    auth = admin_auth.make_admin_auth_dependency(admin_auth.resolve_admin_api_key())
    router = APIRouter(dependencies=[Depends(auth)])

    @router.post("/start_profile")
    async def start(req: StartReq):
        run_id = req.run_id or default_run_id()
        event_dir = req.event_dir
        if event_dir is None and profiler_dir is not None:
            event_dir = default_event_dir(profiler_dir, run_id)
        else:
            pass
        if req.enable_torch:
            if req.trace_path_template is not None:
                tpl = req.trace_path_template
            elif profiler_dir is not None:
                tpl = default_template(profiler_dir, run_id)
            else:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        "trace_path_template is required when "
                        "SGLANG_TORCH_PROFILER_DIR is not set"
                    ),
                )
        else:
            if event_dir is None:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        "event_dir is required when enable_torch=false and "
                        "SGLANG_TORCH_PROFILER_DIR is not set"
                    ),
                )
            else:
                pass
            tpl = req.trace_path_template or ""
        if event_dir is not None:
            try:
                _get_event_recorder().start(
                    run_id=run_id,
                    event_dir=event_dir,
                    stage="coordinator",
                    event_buffer_capacity=req.event_buffer_capacity,
                )
            except RuntimeError as exc:
                logger.warning(
                    "Failed to start coordinator request event recorder",
                    exc_info=False,
                )
                raise HTTPException(status_code=409, detail=str(exc)) from exc
            except Exception as exc:
                logger.warning(
                    "Failed to start coordinator request event recorder",
                    exc_info=True,
                )
                raise HTTPException(status_code=500, detail=str(exc)) from exc
        else:
            pass
        await profiler_ctl.broadcast_start(
            run_id=run_id,
            trace_path_template=tpl,
            config=req.config,
            event_dir=event_dir,
            enable_torch=req.enable_torch,
            event_buffer_capacity=(
                req.event_buffer_capacity if event_dir is not None else None
            ),
        )
        return {
            "run_id": run_id,
            "trace_path_template": tpl,
            "event_dir": event_dir,
            "enable_torch": req.enable_torch,
        }

    @router.post("/start_request_profile")
    async def start_request(req: StartRequestProfileReq):
        """Start request-level (JSONL) event profiling only (no torch trace)."""
        run_id = req.run_id or default_run_id()
        event_dir = req.event_dir
        if event_dir is None:
            if profiler_dir is None:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        "event_dir is required when "
                        "SGLANG_TORCH_PROFILER_DIR is not set"
                    ),
                )
            else:
                pass
            event_dir = default_event_dir(profiler_dir, run_id)
        else:
            pass
        try:
            max_event_file_bytes = req.max_event_file_bytes
            if req.mode == "runtime" and max_event_file_bytes is None:
                max_event_file_bytes = DEFAULT_MAX_EVENT_FILE_BYTES
            else:
                pass
            _get_event_recorder().start(
                run_id=run_id,
                event_dir=event_dir,
                stage="coordinator",
                event_buffer_capacity=req.event_buffer_capacity,
                mode=req.mode,
                sampling_unit=req.sampling_unit,
                sample_rate=req.sample_rate,
                max_event_file_bytes=max_event_file_bytes,
            )
        except RuntimeError as exc:
            logger.warning(
                "Failed to start coordinator request event recorder",
                exc_info=False,
            )
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except Exception as exc:
            logger.warning(
                "Failed to start coordinator request event recorder",
                exc_info=True,
            )
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        await profiler_ctl.broadcast_start(
            run_id=run_id,
            trace_path_template="",
            event_dir=event_dir,
            enable_torch=False,
            event_buffer_capacity=req.event_buffer_capacity,
            mode=req.mode,
            sampling_unit=req.sampling_unit,
            sample_rate=req.sample_rate,
            max_event_file_bytes=max_event_file_bytes,
        )
        response: dict[str, str | float | int | None] = {
            "run_id": run_id,
            "event_dir": event_dir,
        }
        if req.mode == "runtime":
            response.update(
                {
                    "mode": req.mode,
                    "sampling_unit": req.sampling_unit,
                    "sample_rate": req.sample_rate,
                    "max_event_file_bytes": max_event_file_bytes,
                }
            )
        else:
            pass
        return response

    @router.post("/stop_profile")
    async def stop(req: StopReq):
        # run_id=None is a wildcard (stop whatever's active).
        run_id = req.run_id
        recorder = _get_event_recorder()
        active = recorder.active_run_id() if recorder.is_active() else None
        if recorder.is_active() and (run_id is None or active == run_id):
            recorder.stop(run_id=run_id, wait=False)
        else:
            pass
        await profiler_ctl.broadcast_stop(run_id=run_id)
        return {"run_id": run_id or active}

    @router.post("/stop_request_profile")
    async def stop_request(req: StopReq):
        """Stop request-level event profiling."""
        run_id = req.run_id
        recorder = _get_event_recorder()
        active = recorder.active_run_id() if recorder.is_active() else None
        if recorder.is_active() and (run_id is None or active == run_id):
            recorder.stop(run_id=run_id, wait=False)
        else:
            pass
        await profiler_ctl.broadcast_stop(run_id=run_id)
        return {"run_id": run_id or active}

    app.include_router(router)


async def freeze_serving_gc(
    server: PipelineUvicornServer, coordinator: Coordinator
) -> None:
    """Freeze the heap of every stage process, then of the API process."""
    # note (ratish): warmup builds long-lived state lazily, so the freeze follows
    # it; a freeze moves the heap in constant time, so it can follow the up status.
    await coordinator.freeze_gc()
    server.freeze_api_gc()


async def send_warmup_requests(
    server: PipelineUvicornServer,
    *,
    base_url: str,
    requests: list[
        ChatCompletionRequest | CreateSpeechRequest | TranscriptionWarmupRequest
    ],
    timeout_s: float,
) -> bool:
    """Send the warmup requests one at a time; False when a shutdown drops one."""
    async with httpx.AsyncClient(
        base_url=base_url, timeout=timeout_s, trust_env=False
    ) as http_client:
        # note (ratish): one request at a time keeps warmup within the
        # coordinator's admission limit; consecutive admissions still bind
        # every replica of each process.
        for request in requests:
            if isinstance(request, ChatCompletionRequest):
                post = http_client.post(
                    "/v1/chat/completions",
                    json=request.model_dump(exclude_none=True),
                )
            elif isinstance(request, CreateSpeechRequest):
                post = http_client.post(
                    "/v1/audio/speech",
                    json=request.model_dump(exclude_none=True),
                )
            else:
                post = http_client.post(
                    TRANSCRIPTIONS_ENDPOINT,
                    data={"max_new_tokens": str(request.max_new_tokens)},
                    files={"file": ("warmup.wav", request.wav_bytes, "audio/wav")},
                )
            post_task = asyncio.create_task(post)
            while not post_task.done() and not server.should_exit:
                await asyncio.wait({post_task}, timeout=SERVER_START_POLL_S)
            if not post_task.done():
                # note (ratish): HTTP shutdown waits for in-flight requests, so
                # the warmup drops its own; the route aborts it on disconnect.
                post_task.cancel()
                with suppress(asyncio.CancelledError):
                    await post_task
                return False
            else:
                pass
            response = post_task.result()
            if response.status_code != 200:
                raise RuntimeError(
                    f"Server warmup failed with status {response.status_code}: "
                    f"{response.text}"
                )
            else:
                pass
    return True


class ServerReadyCallback(Protocol):
    """Callback invoked when the server transitions to ready."""

    def __call__(self) -> None: ...


async def warm_up_server(
    server: PipelineUvicornServer,
    app: FastAPI,
    coordinator: Coordinator,
    *,
    base_url: str,
    requests: list[
        ChatCompletionRequest | CreateSpeechRequest | TranscriptionWarmupRequest
    ],
    timeout_s: float,
    realtime_warmup: Callable[[float], Awaitable[None]] | None = None,
    on_server_ready: ServerReadyCallback | None = None,
) -> None:
    """Mark the server up once its warmup requests have crossed every stage.

    A fresh process builds kernels on its first request; this keeps that cost
    off user requests. The realtime deployment's warmup, when it has one, runs
    after the requests. Every process then freezes the heap warmup built. A
    failed warmup stops the server and raises; a shutdown that starts first
    drops the work in flight and leaves the server down.
    """
    while not server.started:
        await asyncio.sleep(SERVER_START_POLL_S)
    if not requests and realtime_warmup is None:
        app.state.server_status = ServerStatus.UP
        if on_server_ready is not None:
            on_server_ready()
        else:
            pass
        await freeze_serving_gc(server, coordinator)
        return
    else:
        pass
    start = time.perf_counter()
    try:
        is_warmed_up = await send_warmup_requests(
            server, base_url=base_url, requests=requests, timeout_s=timeout_s
        )
        if is_warmed_up and realtime_warmup is not None:
            warmup_task = asyncio.create_task(
                asyncio.wait_for(realtime_warmup(timeout_s), timeout_s)
            )
            try:
                while not warmup_task.done() and not server.should_exit:
                    await asyncio.wait({warmup_task}, timeout=SERVER_START_POLL_S)
                if warmup_task.done():
                    warmup_task.result()
                else:
                    is_warmed_up = False
            finally:
                # note (Junnan Li): run_server cancels this coroutine on shutdown, and the warmup session must not outlive the pipeline.
                if not warmup_task.done():
                    warmup_task.cancel()
                    with suppress(asyncio.CancelledError):
                        await warmup_task
                else:
                    pass
        else:
            pass
    except (httpx.HTTPError, ProtocolError, RuntimeError, TimeoutError) as exc:
        logger.error(f"Server warmup failed, stopping the server: {exc!r}")
        server.should_exit = True
        raise
    if not is_warmed_up:
        return
    else:
        pass
    # note (ratish): an httpx response and its stream reference each other, so the
    # warmup responses, out of scope once the sends return, wait for a collection;
    # it runs before the server is up, as the freeze would keep them for good.
    gc.collect()
    app.state.server_status = ServerStatus.UP
    if on_server_ready is not None:
        on_server_ready()
    else:
        pass
    await freeze_serving_gc(server, coordinator)
    realtime_note = "" if realtime_warmup is None else " and a realtime session"
    logger.info(
        f"Server warmup of {len(requests)} request(s){realtime_note} "
        f"and GC freeze completed in {time.perf_counter() - start:.1f} s"
    )


async def run_server(
    pipeline_config: PipelineConfig,
    *,
    host: str = "0.0.0.0",
    port: int = 8000,
    model_name: str | None = None,
    log_level: str = "info",
    client_kwargs: ClientOptions | None = None,
    enable_realtime: bool = False,
    realtime_session_update_timeout_s: float | None = None,
    realtime_idle_timeout_s: float | None = None,
    realtime_listening_event_enabled: bool | None = None,
    realtime_listening_event_grace_s: float | None = None,
    allowed_local_media_path: str | None = None,
    allowed_media_domains: list[str] | None = None,
    tts_batch_max_items: int = DEFAULT_TTS_BATCH_MAX_ITEMS,
    enable_speech_sse_named_events: bool = False,
    skip_server_warmup: bool = False,
) -> None:
    """Start the pipeline and run the OpenAI server.

    This is the async entry point.  For a blocking call use launch_server.
    """
    export_media_policy(allowed_local_media_path, allowed_media_domains)
    deployment_factory = type(pipeline_config).realtime_deployment_factory
    realtime_limit_overrides: dict[str, float | bool] = {
        limit_name: limit_value
        for limit_name, limit_value in (
            ("session_update_timeout_s", realtime_session_update_timeout_s),
            ("idle_timeout_s", realtime_idle_timeout_s),
            ("is_listening_event_enabled", realtime_listening_event_enabled),
            ("listening_event_grace_s", realtime_listening_event_grace_s),
        )
        if limit_value is not None
    }
    # note (Haiyang Luo): Validate overrides before starting any pipeline process.
    RuntimeLimits(**realtime_limit_overrides)
    if realtime_limit_overrides and (
        not enable_realtime or deployment_factory is None
    ):
        raise ValueError(
            "Realtime limit overrides require --enable-realtime and a pipeline "
            "with a shared duplex realtime deployment"
        )
    else:
        pass
    for stage in pipeline_config.stages:
        stage.check_launch_inputs()
    # 0. Check port availability before loading models
    port = find_available_port(host, port)
    export_server_port(port)
    metrics_label_writes = metrics_label_engine_writes(pipeline_config)
    serves_metrics = bool(metrics_label_writes) or native_generation_metrics_enabled(
        pipeline_config
    )
    omni_metrics: OmniMetrics | None = None
    if serves_metrics:
        pipeline_config = apply_engine_writes(pipeline_config, metrics_label_writes)
        # note (wilsonzheng0327): each stage's scheduler writes its series to this directory,
        # so it must exist before the stage processes start and import prometheus_client.
        set_prometheus_multiproc_dir()
        omni_metrics = create_omni_metrics()
    else:
        pass

    server_start_seconds = time.monotonic()
    async with ServiceProcesses(
        pipeline_config.services,
        service_startup_policy=pipeline_config.service_startup_policy,
    ) as services:
        pipeline_start_seconds = time.monotonic()
        services_elapsed_seconds = pipeline_start_seconds - server_start_seconds
        mp_runner = MultiProcessPipelineRunner(pipeline_config)
        startup_timeout = float(os.environ.get("SGLANG_OMNI_STARTUP_TIMEOUT", "600"))
        await mp_runner.start(timeout=startup_timeout)
        http_setup_start_seconds = time.monotonic()
        pipeline_elapsed_seconds = http_setup_start_seconds - pipeline_start_seconds
        coordinator = mp_runner.coordinator

        # Plans are resolved once inside mp_runner.start() (which applies
        # stage fusion); read them back from the runner for logging rather than
        # recomputing on the un-fused config.
        placement_plan = mp_runner.prep.placement_plan
        process_plan = mp_runner.prep.process_plan
        gpu_ids = set(placement_plan.gpus)
        placement_summary = placement_log_summary(
            placement_plan,
            process_plan,
            pipeline_config,
        )
        logger.info(
            f"Resolved placement/topology plan: placement={placement_summary}",
        )
        log_model_capabilities(pipeline_config)
        logger.info(
            f"Pipeline {pipeline_config.name!r} started ({len(gpu_ids)} GPU(s)) "
            f"in {pipeline_elapsed_seconds:.2f} s"
        )

        try:
            warmup_factory = type(pipeline_config).server_warmup_request_factory
            if skip_server_warmup or warmup_factory is None:
                warmup_requests = []
            else:
                # note (ratish): admission binds each replicated process round robin,
                # so one request per replica of the most replicated process warms
                # every replica.
                num_replicas = max(
                    process.num_replicas
                    for process in mp_runner.prep.logical_process_plan.processes
                )
                warmup_requests = [
                    import_string(warmup_factory)(pipeline_config)
                ] * num_replicas
            cl_kwargs = client_kwargs or {}
            client = Client(coordinator, **cl_kwargs)
            if enable_realtime and deployment_factory is not None:
                realtime_deployment: RealtimeDeployment | None = import_string(
                    deployment_factory
                )(client, pipeline_config)
                if realtime_limit_overrides:
                    realtime_deployment = replace(
                        realtime_deployment,
                        limits=replace(
                            realtime_deployment.limits,
                            **realtime_limit_overrides,
                        ),
                    )
                else:
                    pass
            else:
                realtime_deployment = None
            resolved_model_name = model_name or pipeline_config.name
            app = create_app(
                client,
                model_name=resolved_model_name,
                supports_image_api=pipeline_config.supports_image_api,
                image_decode_mode=pipeline_config.image_decode_mode(),
                image_decode_steps=pipeline_config.image_decode_steps(),
                requires_uploaded_voice_for_named_voice=(
                    pipeline_config.requires_uploaded_voice_for_named_voice()
                ),
                supports_uploaded_voice_references=(
                    pipeline_config.supports_uploaded_voice_references()
                ),
                custom_voice_config=pipeline_config.resolve_custom_voice_config(),
                supports_audio_translation=(
                    pipeline_config.supports_audio_translation()
                ),
                required_speech_reference_count=(
                    pipeline_config.required_speech_reference_count
                ),
                speaker_embedding_size=pipeline_config.resolve_speaker_embedding_size(),
                speech_reference_text_required=(
                    pipeline_config.speech_reference_text_required
                ),
                speech_reference_text_excludes_instructions=(
                    pipeline_config.speech_reference_text_excludes_instructions
                ),
                speech_request_validator_cls=(
                    import_string(pipeline_config.speech_request_validator_factory)
                    if pipeline_config.speech_request_validator_factory is not None
                    else None
                ),
                additional_speech_languages=pipeline_config.additional_speech_languages,
                max_speech_input_chars=pipeline_config.max_speech_input_chars,
                supported_speech_fields=pipeline_config.supported_speech_fields,
                enable_realtime=enable_realtime,
                realtime_deployment=realtime_deployment,
                supports_realtime_audio_output=(
                    type(pipeline_config).code2wav_stage() is not None
                ),
                realtime_transcription=type(pipeline_config).realtime_transcription,
                allowed_local_media_path=allowed_local_media_path,
                allowed_media_domains=allowed_media_domains,
                tts_batch_max_items=tts_batch_max_items,
                enable_speech_sse_named_events=enable_speech_sse_named_events,
                architectures=[pipeline_config.architecture],
                audio_chunking=pipeline_config.resolved_audio_chunking,
                interleaved_output=type(pipeline_config).interleaved_output,
                audio_metrics=omni_metrics.audio if omni_metrics is not None else None,
            )
            profiler_dir = os.environ.get("SGLANG_TORCH_PROFILER_DIR")
            profiler_ctl = ProfilerControlClient(mp_runner.stage_control_endpoints)
            mount_profiler_routes(app, profiler_ctl, profiler_dir)
            if omni_metrics is not None:
                omni_metrics.mount(app)
            else:
                pass
            # Added last, and refused where a stage prefix reaches Omni's own routes.
            omni_routes = list(app.router.routes)
            for stage_name, prefixes, socket_path in mp_runner.stage_http_routes:
                route = StageRoutes(stage_name, prefixes, socket_path)
                check_route_ownership(omni_routes, route)
                app.router.routes.append(route)
                logger.info(
                    "Stage %s serves %s from its own process",
                    stage_name,
                    ", ".join(prefixes),
                )
            app.state.server_status = ServerStatus.STARTING

            config = uvicorn.Config(
                app,
                host=host,
                port=port,
                log_level=log_level,
                timeout_keep_alive=KEEP_ALIVE_S,
                ws_per_message_deflate=pipeline_config.ws_per_message_deflate,
            )
            server = PipelineUvicornServer(config)
            # note (ratish): a wildcard bind address is not a destination, so the
            # server reaches itself on loopback.
            if not host or host == "0.0.0.0":
                loopback_host = "127.0.0.1"
            elif host == "::":
                loopback_host = "::1"
            else:
                loopback_host = host
            base_url = NetworkAddress(loopback_host, port).to_url()

            def log_server_ready() -> None:
                ready_seconds = time.monotonic()
                ready_elapsed_seconds = ready_seconds - server_start_seconds
                http_setup_and_warmup_elapsed_seconds = (
                    ready_seconds - http_setup_start_seconds
                )
                logger.info(
                    f"Server ready for {resolved_model_name!r} in {ready_elapsed_seconds:.2f} s "
                    f"(services={services_elapsed_seconds:.2f} s, "
                    f"pipeline={pipeline_elapsed_seconds:.2f} s, "
                    f"http_setup_and_warmup={http_setup_and_warmup_elapsed_seconds:.2f} s)"
                )

            warmup_task = asyncio.create_task(
                warm_up_server(
                    server,
                    app,
                    coordinator,
                    base_url=base_url,
                    requests=warmup_requests,
                    timeout_s=float(
                        os.environ.get("SGLANG_OMNI_WARMUP_TIMEOUT", "600")
                    ),
                    realtime_warmup=(
                        None
                        if skip_server_warmup or realtime_deployment is None
                        else realtime_deployment.warmup
                    ),
                    on_server_ready=log_server_ready,
                )
            )
            try:
                await serve_with_failure_watch(
                    server, [mp_runner.wait_failed(), services.watch()]
                )
            finally:
                warmup_task.cancel()
                with suppress(asyncio.CancelledError):
                    await warmup_task
        finally:
            logger.info("Shutting down pipeline …")
            try:
                await mp_runner.stop()
            finally:
                recorder = _get_event_recorder()
                try:
                    recorder.deactivate()
                    finalization_complete = await asyncio.to_thread(
                        recorder.wait_for_finalizations,
                        DEFAULT_FINALIZATION_TIMEOUT_SECONDS,
                    )
                    if not finalization_complete:
                        logger.warning(
                            f"Coordinator profiler event finalization did not finish "
                            f"within {DEFAULT_FINALIZATION_TIMEOUT_SECONDS:g}s"
                        )
                    else:
                        pass
                except Exception:
                    logger.warning(
                        "Coordinator profiler cleanup failed during shutdown",
                        exc_info=True,
                    )
            logger.info("Pipeline stopped.")


async def serve_with_failure_watch(
    server: uvicorn.Server,
    runtime_watchers,
) -> None:
    server_task = asyncio.create_task(server.serve())
    watcher_tasks = [
        watcher if isinstance(watcher, asyncio.Task) else asyncio.create_task(watcher)
        for watcher in runtime_watchers
        if watcher is not None
    ]
    try:
        done, _ = await asyncio.wait(
            [server_task, *watcher_tasks],
            return_when=asyncio.FIRST_COMPLETED,
        )
        if server_task in done:
            await server_task
            return
        else:
            pass

        server.should_exit = True
        with suppress(asyncio.CancelledError):
            await server_task

        for task in done:
            if task is server_task:
                continue
            else:
                pass
            if task.cancelled():
                raise RuntimeError("Pipeline runtime task was cancelled")
            else:
                pass
            exc = task.exception()
            if exc is not None:
                raise exc
            else:
                pass
            raise RuntimeError("Pipeline runtime task exited unexpectedly")
    finally:
        if not server_task.done():
            server_task.cancel()
            with suppress(asyncio.CancelledError):
                await server_task
        else:
            pass
        for task in watcher_tasks:
            if not task.done():
                task.cancel()
            else:
                pass


def launch_server(
    pipeline_config: PipelineConfig,
    *,
    host: str = "0.0.0.0",
    port: int = 8000,
    model_name: str | None = None,
    log_level: str = "info",
    client_kwargs: ClientOptions | None = None,
    enable_realtime: bool = False,
    realtime_session_update_timeout_s: float | None = None,
    realtime_idle_timeout_s: float | None = None,
    realtime_listening_event_enabled: bool | None = None,
    realtime_listening_event_grace_s: float | None = None,
    allowed_local_media_path: str | None = None,
    allowed_media_domains: list[str] | None = None,
    tts_batch_max_items: int = DEFAULT_TTS_BATCH_MAX_ITEMS,
    enable_speech_sse_named_events: bool = False,
    skip_server_warmup: bool = False,
) -> None:
    """Blocking helper: start the pipeline and OpenAI-compatible server.

    Args:
        pipeline_config: Declarative pipeline configuration.
        host: Bind address for the HTTP server.
        port: Bind port for the HTTP server.
        model_name: Model name reported in /v1/models responses.
            Defaults to the pipeline name.
        log_level: Uvicorn log level.
        client_kwargs: Extra keyword arguments forwarded to
            sglang_omni.client.Client.
        enable_realtime: If True, mount the WebSocket /v1/realtime
            endpoint (OpenAI Realtime API).
        realtime_session_update_timeout_s: Set the timeout for the first session.update, in seconds. To keep the pipeline configuration, use None.
        realtime_idle_timeout_s: Set the idle timeout for shared sessions, in seconds. To keep the pipeline configuration, use None.
        realtime_listening_event_enabled: Emit sglang.turn.listening after input ends without a response. To keep the pipeline configuration, use None.
        realtime_listening_event_grace_s: Seconds after drain without a started response before the listening event. To keep the pipeline configuration, use None.
        allowed_local_media_path: Directory that local media references in TTS
            requests must resolve inside. file:// references are disabled
            when omitted; bare local paths remain allowed by default but are
            also restricted to this directory once it is configured.
        allowed_media_domains: Domains allowed for remote TTS reference audio.
        tts_batch_max_items: Maximum items accepted by
            /v1/audio/speech/batch.
        enable_speech_sse_named_events: Add event names to speech SSE frames.
        skip_server_warmup: Report ready without running the pipeline's
            warmup requests or its realtime deployment's warmup first.
    """
    apply_gpu_compat_env_defaults()
    sigterm_received = False
    cleanup_failed = False

    async def run_server_with_sigterm_cleanup() -> None:
        """Let SIGTERM cancel run_server while HTTP serving is not running.

        PipelineUvicornServer replaces this handler while it serves. Once runner
        cleanup succeeds, launch_server raises SIGTERM again for the previous handler.
        """
        nonlocal cleanup_failed
        server_run = run_server(
            pipeline_config,
            host=host,
            port=port,
            model_name=model_name,
            log_level=log_level,
            client_kwargs=client_kwargs,
            enable_realtime=enable_realtime,
            realtime_session_update_timeout_s=realtime_session_update_timeout_s,
            realtime_idle_timeout_s=realtime_idle_timeout_s,
            realtime_listening_event_enabled=realtime_listening_event_enabled,
            realtime_listening_event_grace_s=realtime_listening_event_grace_s,
            allowed_local_media_path=allowed_local_media_path,
            allowed_media_domains=allowed_media_domains,
            tts_batch_max_items=tts_batch_max_items,
            enable_speech_sse_named_events=enable_speech_sse_named_events,
            skip_server_warmup=skip_server_warmup,
        )
        previous_handler = signal.getsignal(signal.SIGTERM)
        if (
            threading.current_thread() is not threading.main_thread()
            or previous_handler in (None, signal.SIG_IGN)
        ):
            await server_run
            return
        else:
            pass
        loop = asyncio.get_running_loop()
        main_task = asyncio.current_task()

        def cancel_main_task() -> None:
            nonlocal sigterm_received
            logger.warning("Received SIGTERM, stopping the pipeline")
            if not sigterm_received:
                sigterm_received = True
                main_task.cancel()
            else:
                pass

        def handle_sigterm(signal_number: int, frame: FrameType | None) -> None:
            loop.call_soon_threadsafe(cancel_main_task)

        signal.signal(signal.SIGTERM, handle_sigterm)
        try:
            await server_run
        except asyncio.CancelledError as cancelled:
            # note (Richard Wang): Python 3.10 drops the cause outside asyncio.run
            cleanup_failed = cancelled.__cause__ is not None
            raise
        finally:
            signal.signal(signal.SIGTERM, previous_handler)

    try:
        asyncio.run(run_server_with_sigterm_cleanup())
    except asyncio.CancelledError:
        if sigterm_received and not cleanup_failed:
            signal.raise_signal(signal.SIGTERM)
        else:
            pass
        raise
