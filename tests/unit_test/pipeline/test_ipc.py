# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import gc
import signal
import threading
import time
import weakref
from collections.abc import Awaitable, Callable, Coroutine
from dataclasses import replace
from pathlib import Path
from traceback import format_exception
from types import FrameType, SimpleNamespace
from typing import ClassVar, Literal
from unittest.mock import AsyncMock, Mock

import httpx
import msgspec
import pytest
import uvicorn
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

import sglang_omni.pipeline.mp_runner as mp_runner
import sglang_omni.pipeline.runtime_config as runtime_config
from sglang_omni.config.schema import (
    CustomVoiceConfig,
    EndpointsConfig,
    EngineStageConfig,
    FactoryArgs,
    PipelineConfig,
    ProcessConfig,
    StageConfig,
)
from sglang_omni.config.topology import (
    compile_logical_processes,
    resolve_coordinator_max_in_flight,
)
from sglang_omni.pipeline.stage_workers import StageLaunchConfig, StageWorkerProcessSpec
from sglang_omni.profiler.event_recorder import get_recorder
from sglang_omni.proto.admin import (
    ADMIN_CACHE_STATS,
    ADMIN_FLUSH_CACHE,
    ADMIN_PD_KV_LAYOUT,
    AdminResponse,
    AdminResult,
)
from sglang_omni.proto.kv_transfer import PDStageKVLayout
from sglang_omni.serve import launcher
from sglang_omni.serve.openai_api import ServerStatus
from sglang_omni.serve.protocol import (
    ChatCompletionRequest,
    ChatMessage,
    CreateSpeechRequest,
)
from sglang_omni.serve.realtime.types import ProtocolError
from sglang_omni.serve.server_warmup import (
    TranscriptionWarmupRequest,
    warmup_tone_wav_bytes,
)
from sglang_omni.serve.speech_to_text import SpeechToTextForm, parse_speech_to_text_form
from sglang_omni.serve.transcriptions import TRANSCRIPTIONS_ENDPOINT
from tests.unit_test.fixtures.pipeline_fakes import (
    FakeMpContext,
    FakeRelay,
    FakeScheduler,
)
from tests.unit_test.pipeline.test_kv_transfer import Receiver, make_pool


def noop_factory():
    return None


def failing_factory():
    raise RuntimeError("factory boom")


class PDKVLayoutProbe(FakeScheduler):
    def __init__(
        self,
        pd_role: Literal["prefill", "decode"],
        page_size: int,
        pool_id: str,
        extra_pool_id: str | None = None,
    ) -> None:
        super().__init__()
        self.pd_partner_stage = "decode" if pd_role == "prefill" else None
        pool = replace(make_pool(pool_id), page_size=page_size)
        receiver = Receiver((0,)) if pd_role == "decode" else None
        self.kv_registrations = ((pool, receiver),)
        if extra_pool_id is not None:
            self.kv_registrations += ((make_pool(extra_pool_id), receiver),)
        else:
            pass


class FakeControlPlane:
    def __init__(self, recv_endpoint: str):
        self.recv_endpoint = recv_endpoint


class FakeStage:
    name = "preprocessing"

    def __init__(self, recv_endpoint: str):
        self.control_plane = FakeControlPlane(recv_endpoint)

    async def run(self) -> None:
        await asyncio.Event().wait()


class StubCoordinator:
    def __init__(self, *args, **kwargs):
        del args, kwargs
        self.started = False
        self.stopped = False

    async def start(self) -> None:
        self.started = True

    async def run_completion_loop(self) -> None:
        await asyncio.Event().wait()

    async def stop(self) -> None:
        self.stopped = True

    async def freeze_gc(self) -> None:
        pass


def make_config(base_path: Path) -> PipelineConfig:
    return PipelineConfig(
        model_path="Qwen/Qwen3-Omni-30B-A3B-Instruct",
        entry_stage="preprocessing",
        stages=[
            StageConfig(
                name="preprocessing",
                process="pipeline",
                factory_path=f"{__name__}.noop_factory",
                terminal=True,
            )
        ],
        endpoints=EndpointsConfig(base_path=str(base_path)),
    )


@pytest.fixture(autouse=True)
def fake_stage_relay(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "sglang_omni.comm.router.create_relay",
        lambda relay_type, **kwargs: FakeRelay(device=kwargs.get("device", "cpu")),
    )


def test_ipc_runtime_dir_creation_and_close_contracts(tmp_path: Path) -> None:
    """Preserves IPC runtime directory creation, uniqueness, and idempotent cleanup."""
    ipc_config = make_config(tmp_path)

    runtime_a = runtime_config.create_ipc_runtime_dir(ipc_config)
    runtime_b = runtime_config.create_ipc_runtime_dir(ipc_config)
    assert runtime_a is not None
    assert runtime_b is not None
    assert runtime_a.path != runtime_b.path

    runtime_path = runtime_a.path
    runtime_a.close()
    runtime_a.close()
    runtime_b.close()
    assert not runtime_path.exists()
    assert list(tmp_path.iterdir()) == []


def test_prepare_pipeline_runtime_owns_or_preserves_ipc_runtime_dir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Preserves owned IPC cleanup and caller-owned IPC directory preservation."""
    config = make_config(tmp_path)

    def fail_allocate_endpoints(*args, **kwargs):
        del args, kwargs
        raise RuntimeError("boom")

    monkeypatch.setattr(runtime_config, "allocate_endpoints", fail_allocate_endpoints)

    with pytest.raises(RuntimeError, match="boom"):
        runtime_config.prepare_pipeline_runtime(config)
    assert list(tmp_path.iterdir()) == []

    caller_owned = runtime_config.create_ipc_runtime_dir(config)
    assert caller_owned is not None
    caller_path = caller_owned.path
    with pytest.raises(RuntimeError, match="boom"):
        runtime_config.prepare_pipeline_runtime(config, ipc_runtime_dir=caller_owned)
    assert caller_path.exists()
    caller_owned.close()
    assert list(tmp_path.iterdir()) == []


def test_prepare_pipeline_runtime_returns_managed_ipc_runtime_dir(
    tmp_path: Path,
) -> None:
    """Preserves managed IPC runtime directory ownership in runtime prep."""
    prep = runtime_config.prepare_pipeline_runtime(make_config(tmp_path))
    runtime_dir = prep.runtime_dir
    assert runtime_dir is not None
    try:
        assert runtime_dir.path.exists()
        assert str(runtime_dir.path) in prep.endpoints["stage_preprocessing"]
    finally:
        runtime_dir.close()

    assert list(tmp_path.iterdir()) == []


def test_ipc_stage_groups_use_unique_endpoints_for_same_model_name(
    tmp_path: Path,
) -> None:
    """Preserves unique IPC endpoints across same-model pipeline instances."""
    config = make_config(tmp_path)
    prep_a = runtime_config.prepare_pipeline_runtime(config)
    prep_b = runtime_config.prepare_pipeline_runtime(config)
    assert prep_a.runtime_dir is not None
    assert prep_b.runtime_dir is not None

    try:
        groups_a = mp_runner.build_stage_groups(
            config,
            FakeMpContext(),
            stages_cfg=prep_a.stages_cfg,
            endpoints=prep_a.endpoints,
            placement_plan=prep_a.placement_plan,
            process_plan=prep_a.process_plan,
        )
        groups_b = mp_runner.build_stage_groups(
            config,
            FakeMpContext(),
            stages_cfg=prep_b.stages_cfg,
            endpoints=prep_b.endpoints,
            placement_plan=prep_b.placement_plan,
            process_plan=prep_b.process_plan,
        )

        assert prep_a.endpoints["completion"] != prep_b.endpoints["completion"]
        assert groups_a[0].leader_endpoint != groups_b[0].leader_endpoint
    finally:
        prep_a.runtime_dir.close()
        prep_b.runtime_dir.close()

    assert list(tmp_path.iterdir()) == []


@pytest.mark.asyncio
async def test_mp_runner_cleans_runtime_dir_on_start_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Preserves IPC runtime directory cleanup when runner startup fails."""

    class FailingCoordinator:
        def __init__(self, *args, **kwargs) -> None:
            del args, kwargs

        async def start(self) -> None:
            raise RuntimeError("boom")

        async def stop(self) -> None:
            return None

    monkeypatch.setattr(mp_runner, "Coordinator", FailingCoordinator)
    runner = mp_runner.MultiProcessPipelineRunner(make_config(tmp_path))

    with pytest.raises(RuntimeError, match="boom"):
        await runner.start()

    assert list(tmp_path.iterdir()) == []


@pytest.mark.asyncio
async def test_mp_runner_cleans_spawned_groups_when_later_spawn_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Preserves spawned process cleanup if a later stage group fails to spawn."""

    class FakeProcess:
        def __init__(self) -> None:
            self.terminated = False
            self.killed = False
            self.join_count = 0
            self.alive = True

        def is_alive(self) -> bool:
            return self.alive

        def terminate(self) -> None:
            self.terminated = True
            self.alive = False

        def kill(self) -> None:
            self.killed = True
            self.alive = False

        def join(self, timeout=None) -> None:
            del timeout
            self.join_count += 1

    class FakeGroup:
        def __init__(self, stage_name: str, *, fail_spawn: bool = False) -> None:
            self.stage_name = stage_name
            self.fail_spawn = fail_spawn
            self.process = FakeProcess() if not fail_spawn else None
            self.channels_closed = False
            self.process_specs = [
                StageWorkerProcessSpec(stage_name, [StageLaunchConfig(stage_name)])
            ]

        @property
        def processes(self) -> list[FakeProcess]:
            return [self.process] if self.process is not None else []

        def spawn(self, ctx) -> None:
            del ctx
            if self.fail_spawn:
                raise RuntimeError(f"spawn failed for {self.stage_name}")

        async def wait_ready(self, timeout: float) -> None:
            del timeout

        def close_control_channels(self) -> None:
            self.channels_closed = True

    first_group = FakeGroup("preprocessing")
    second_group = FakeGroup("thinker", fail_spawn=True)
    monkeypatch.setattr(mp_runner, "Coordinator", StubCoordinator)
    monkeypatch.setattr(
        mp_runner,
        "build_stage_groups",
        lambda *a, **k: [first_group, second_group],
    )

    runner = mp_runner.MultiProcessPipelineRunner(make_config(tmp_path))
    with pytest.raises(RuntimeError, match="spawn failed"):
        await runner.start()

    assert first_group.process.terminated
    assert first_group.process.join_count >= 1
    assert first_group.channels_closed
    assert second_group.channels_closed
    assert list(tmp_path.iterdir()) == []


@pytest.mark.asyncio
async def test_mp_runner_startup_failure_includes_child_factory_traceback(
    tmp_path: Path,
) -> None:
    config = PipelineConfig(
        model_path="Qwen/Qwen3-Omni-30B-A3B-Instruct",
        name="x",
        entry_stage="preprocessing",
        stages=[
            StageConfig(
                name="preprocessing",
                process="pipeline",
                factory_path=f"{__name__}.failing_factory",
                terminal=True,
            )
        ],
        endpoints=EndpointsConfig(base_path=str(tmp_path)),
    )
    runner = mp_runner.MultiProcessPipelineRunner(config)

    # A cold child can spend close to 10s importing torch before the factory
    # even runs; the dead-process fail-fast branch needs the child to have
    # exited, so give slow hosts room instead of racing the teardown.
    with pytest.raises(RuntimeError, match="factory boom"):
        await runner.start(timeout=30.0)

    assert list(tmp_path.iterdir()) == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    (
        "decode_replicas",
        "decode_page_size",
        "decode_pool_id",
        "extra_pool_id",
        "startup_error",
    ),
    [
        (
            1,
            2,
            "decode:kv",
            None,
            "KV layouts do not match between 'prefill' and 'decode'",
        ),
        (2, 1, "decode:kv", None, None),
        (
            2,
            1,
            "decode@r0:kv",
            None,
            "Decode stage 'decode@r0' registered KV pool 'decode@r0:kv', expected 'decode:kv'",
        ),
        (1, 1, "decode:kv", "extra:kv", "PD stage must register exactly one KV pool"),
    ],
)
async def test_mp_runner_validates_pd_pair_at_startup(
    tmp_path: Path,
    decode_replicas: int,
    decode_page_size: int,
    decode_pool_id: str,
    extra_pool_id: str | None,
    startup_error: str | None,
) -> None:
    config = PipelineConfig(
        model_path="model",
        entry_stage="prefill",
        stages=[
            StageConfig(
                name="prefill",
                process="prefill",
                factory_path=f"{__name__}.PDKVLayoutProbe",
                factory=FactoryArgs(
                    pd_role="prefill", page_size=1, pool_id="prefill:kv"
                ),
                next="decode",
            ),
            StageConfig(
                name="decode",
                process="decode",
                factory_path=f"{__name__}.PDKVLayoutProbe",
                factory=FactoryArgs(
                    pd_role="decode",
                    page_size=decode_page_size,
                    pool_id=decode_pool_id,
                    extra_pool_id=extra_pool_id,
                ),
                terminal=True,
            ),
        ],
        processes={"decode": ProcessConfig(num_replicas=decode_replicas)},
        endpoints=EndpointsConfig(base_path=str(tmp_path)),
    )
    runner = mp_runner.MultiProcessPipelineRunner(config)

    try:
        if startup_error is None:
            await runner.start(timeout=30.0)
            assert set(runner.stage_control_endpoints) == {
                "prefill",
                "decode@r0",
                "decode@r1",
            }
            response = await runner.coordinator.admin(ADMIN_PD_KV_LAYOUT)
            assert response["success"]
            reports = {
                result["stage"]: msgspec.convert(result["data"], type=PDStageKVLayout)
                for result in response["results"]
            }
            decode = PDStageKVLayout(
                role="decode", pool_id="decode:kv", layout=make_pool("decode:kv").layout
            )
            assert reports == {
                "prefill": PDStageKVLayout(
                    role="prefill",
                    pool_id="prefill:kv",
                    layout=make_pool("prefill:kv").layout,
                    partner_stage="decode",
                ),
                "decode@r0": decode,
                "decode@r1": decode,
            }
        else:
            with pytest.raises(RuntimeError, match=startup_error):
                await runner.start(timeout=30.0)
            assert not runner.started
    finally:
        await runner.stop()
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("entry_limit", "engine_admission_limits", "expected_max_in_flight"),
    [(None, (), None), (3, (), 6), (3, ((8, 8), (1, 1)), 4)],
)
def test_coordinator_cap_follows_an_entry_stage_that_admits_requests(
    tmp_path: Path,
    entry_limit: int | None,
    engine_admission_limits: tuple[tuple[int, int], ...],
    expected_max_in_flight: int | None,
) -> None:
    class EntryAdmitsConfig(PipelineConfig):
        stage_config_types: ClassVar[dict[str, type[StageConfig]]] = {
            "engine0": EngineStageConfig,
            "engine1": EngineStageConfig,
        }

        def entry_stage_admission_limit(self) -> int | None:
            return entry_limit

    base = make_config(tmp_path).model_dump()
    engine_stages = [
        {
            "name": f"engine{index}",
            "process": "pipeline",
            "factory_path": f"{__name__}.noop_factory",
            "terminal": True,
            "engine": {"max_running_requests": running, "max_queued_requests": queued},
        }
        for index, (running, queued) in enumerate(engine_admission_limits)
    ]
    config = EntryAdmitsConfig(
        **{
            **base,
            "stages": [*base["stages"], *engine_stages],
            "processes": {"pipeline": ProcessConfig(num_replicas=2)},
        }
    )
    plan, _ = compile_logical_processes(config)

    assert (
        resolve_coordinator_max_in_flight(config, logical_process_plan=plan)
        == expected_max_in_flight
    )


@pytest.mark.asyncio
async def test_mp_runner_stop_cleans_runtime_dir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Preserves IPC runtime directory cleanup when the runner stops."""

    class FakeCoordinator:
        def __init__(
            self,
            completion_endpoint: str,
            abort_endpoint: str,
            entry_stage: str,
            terminal_stages: list[str] | None = None,
            terminal_stages_resolver=None,
            replica_topology=None,
            logical_process_plan=None,
            max_in_flight=None,
            max_total_backlog_bytes: int | None = None,
            session_route=None,
            session_graph=None,
            max_output_lead_ms=None,
            tentative_barge_in_sources_resolver=None,
        ) -> None:
            del (
                abort_endpoint,
                entry_stage,
                terminal_stages,
                terminal_stages_resolver,
                replica_topology,
                logical_process_plan,
                max_in_flight,
                session_route,
                session_graph,
                max_output_lead_ms,
                tentative_barge_in_sources_resolver,
            )
            self.max_total_backlog_bytes = max_total_backlog_bytes
            self.control_plane = SimpleNamespace(
                completion_endpoint=completion_endpoint
            )

        async def start(self) -> None:
            return None

        async def run_completion_loop(self) -> None:
            await asyncio.Event().wait()

        def register_stage(self, name: str, endpoint: str) -> None:
            del name, endpoint

        async def shutdown_stages(self) -> None:
            return None

        async def stop(self) -> None:
            return None

    class FakeGroup:
        stage_name = "preprocessing"
        leader_endpoint = "ipc://stage.sock"
        tp_size = 1
        process_count = 1
        processes: list[object] = []
        stage_control_endpoints = {"preprocessing": "ipc://stage.sock"}

        def __init__(self) -> None:
            self.shutdown_called = False
            self.process_specs = [
                StageWorkerProcessSpec(
                    self.stage_name, [StageLaunchConfig(self.stage_name)]
                )
            ]

        def spawn(self, ctx) -> None:
            del ctx
            assert self.process_specs[0].cpu_threads == 8

        async def wait_ready(self, timeout: float) -> None:
            del timeout

        def failure_summary(self) -> str:
            return ""

        def any_dead(self) -> bool:
            return False

        def dead_summary(self) -> str:
            return "(none)"

        async def shutdown(self, before_signal=None) -> None:
            del before_signal
            self.shutdown_called = True

    group = FakeGroup()
    monkeypatch.setattr(mp_runner, "Coordinator", FakeCoordinator)
    monkeypatch.setattr(mp_runner, "build_stage_groups", lambda *a, **k: [group])
    capacity = Mock(return_value=8)
    monkeypatch.setattr(mp_runner, "effective_cpu_count", capacity)

    runner = mp_runner.MultiProcessPipelineRunner(make_config(tmp_path))
    await runner.start()
    capacity.assert_called_once_with()
    assert len([path for path in tmp_path.iterdir() if path.is_dir()]) == 1
    assert runner.coordinator.max_total_backlog_bytes == 1024**3

    await runner.stop()

    assert group.shutdown_called
    assert list(tmp_path.iterdir()) == []


async def run_launcher_with_fake_runner(
    *,
    config: PipelineConfig,
    serve_mock: AsyncMock | None,
    monkeypatch: pytest.MonkeyPatch,
    replica_counts: tuple[int, ...] = (1,),
    host: str = "0.0.0.0",
    created_runners: list[object] | None = None,
    runner_stop_error: Exception | None = None,
    runner_start_mock: AsyncMock | None = None,
    skip_server_warmup: bool = False,
) -> tuple[object, FastAPI, SimpleNamespace]:
    app = FastAPI()
    profiler_calls = SimpleNamespace(starts=[], stops=[])
    runners = [] if created_runners is None else created_runners

    from sglang_omni.serve import launcher

    runner_ref = None

    class FakeRunner:
        def __init__(self, pipeline_config: PipelineConfig) -> None:
            del pipeline_config
            nonlocal runner_ref
            runners.append(self)
            self.coordinator = StubCoordinator()
            self.stage_control_endpoints = {
                "preprocessing": "ipc://stage_preprocessing.sock"
            }
            self.stage_http_routes = []
            self.started = False
            self.stopped = False
            # launcher._run_server reads .prep.placement_plan / .process_plan
            # after start() to log the resolved topology. Provide empty stubs
            # that satisfy _placement_log_summary's attribute access.
            self.prep = SimpleNamespace(
                placement_plan=SimpleNamespace(gpus={}),
                process_plan=SimpleNamespace(
                    groups=(),
                    tp_stage_to_processes={},
                ),
                logical_process_plan=SimpleNamespace(
                    processes=tuple(
                        SimpleNamespace(num_replicas=count) for count in replica_counts
                    )
                ),
            )
            runner_ref = self

        async def start(self, timeout: float) -> None:
            del timeout
            if runner_start_mock is not None:
                await runner_start_mock()
            else:
                pass
            self.started = True

        async def stop(self) -> None:
            self.stopped = True
            if runner_stop_error is not None:
                raise runner_stop_error
            else:
                pass

        async def wait_failed(self) -> None:
            await asyncio.Future()

    class FakeProfilerControl:
        def __init__(self, stage_control_endpoints: dict[str, str]) -> None:
            del stage_control_endpoints

        async def broadcast_start(self, **kwargs) -> None:
            profiler_calls.starts.append(kwargs)

        async def broadcast_stop(self, **kwargs) -> None:
            profiler_calls.stops.append(kwargs)

    monkeypatch.setattr(launcher, "find_available_port", lambda host, port: port)
    monkeypatch.setattr(launcher, "MultiProcessPipelineRunner", FakeRunner)
    monkeypatch.setattr(launcher, "ProfilerControlClient", FakeProfilerControl)

    def fake_create_app(*args, **kwargs):
        del args
        app.state.create_app_kwargs = kwargs
        return app

    monkeypatch.setattr(launcher, "create_app", fake_create_app)
    if serve_mock is not None:
        monkeypatch.setattr(launcher.uvicorn.Server, "serve", serve_mock)
    else:
        pass

    await launcher.run_server(
        config, host=host, port=8000, skip_server_warmup=skip_server_warmup
    )
    assert runner_ref is not None
    return runner_ref, app, profiler_calls


@pytest.mark.asyncio
async def test_launcher_passes_one_resolved_custom_voice_config(
    tmp_path, monkeypatch
) -> None:
    config = make_config(tmp_path)
    custom_voice_config = CustomVoiceConfig(
        speakers=("speaker",), task_type="CustomVoice"
    )
    resolve = Mock(return_value=custom_voice_config)
    monkeypatch.setattr(PipelineConfig, "resolve_custom_voice_config", resolve)
    _, app, _ = await run_launcher_with_fake_runner(
        config=config,
        serve_mock=AsyncMock(return_value=None),
        monkeypatch=monkeypatch,
    )
    resolve.assert_called_once_with()
    kwargs = app.state.create_app_kwargs
    assert kwargs["custom_voice_config"] is custom_voice_config
    assert kwargs["requires_uploaded_voice_for_named_voice"] is False
    assert kwargs["supports_uploaded_voice_references"] is False


@pytest.mark.asyncio
async def test_launcher_passes_moss_tts_speech_input_limit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sglang_omni.models.moss_tts.config import MossTTSPipelineConfig

    config = MossTTSPipelineConfig(
        model_path="OpenMOSS-Team/MOSS-TTS-v1.5",
        endpoints=EndpointsConfig(base_path=str(tmp_path)),
    )
    _, app, _ = await run_launcher_with_fake_runner(
        config=config,
        serve_mock=AsyncMock(return_value=None),
        monkeypatch=monkeypatch,
    )

    assert app.state.create_app_kwargs["max_speech_input_chars"] is None


@pytest.mark.parametrize(
    ("update", "deflate"), [({}, False), ({"ws_per_message_deflate": True}, True)]
)
@pytest.mark.asyncio
async def test_launcher_passes_ws_per_message_deflate_to_uvicorn(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    update: dict[str, bool],
    deflate: bool,
) -> None:
    uvicorn_kwargs = []
    uvicorn_config = launcher.uvicorn.Config

    def record_config(*args, **kwargs) -> uvicorn.Config:
        uvicorn_kwargs.append(kwargs)
        return uvicorn_config(*args, **kwargs)

    monkeypatch.setattr(launcher.uvicorn, "Config", record_config)
    await run_launcher_with_fake_runner(
        config=make_config(tmp_path).model_copy(update=update),
        serve_mock=AsyncMock(return_value=None),
        monkeypatch=monkeypatch,
    )

    assert [kwargs["ws_per_message_deflate"] for kwargs in uvicorn_kwargs] == [deflate]


def route_warmup_to(
    monkeypatch: pytest.MonkeyPatch, transport: httpx.AsyncBaseTransport
) -> None:
    real_client = httpx.AsyncClient

    def routed_client(
        *, base_url: str, timeout: float, trust_env: bool
    ) -> httpx.AsyncClient:
        return real_client(
            base_url=base_url,
            timeout=timeout,
            trust_env=trust_env,
            transport=transport,
        )

    monkeypatch.setattr(launcher.httpx, "AsyncClient", routed_client)


def answer_warmup_with(
    monkeypatch: pytest.MonkeyPatch,
    status_code: int,
    posted: list[ChatCompletionRequest],
) -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        posted.append(ChatCompletionRequest.model_validate_json(request.content))
        return httpx.Response(status_code, text="warmup answer")

    route_warmup_to(monkeypatch, httpx.MockTransport(respond))


def build_test_warmup_request(pipeline_config: PipelineConfig) -> ChatCompletionRequest:
    return ChatCompletionRequest(
        messages=[ChatMessage(role="user", content="Hi")], max_tokens=8
    )


def make_started_server() -> SimpleNamespace:
    return SimpleNamespace(started=True, should_exit=False, freeze_api_gc=lambda: None)


@pytest.mark.asyncio
@pytest.mark.parametrize("request_count", [0, 2])
async def test_server_reports_up_after_warmup_then_freezes_every_process_heap(
    monkeypatch: pytest.MonkeyPatch, request_count: int
) -> None:
    """A warmed-up server rescanned the heap its warmup built in every full collection."""
    app = FastAPI()
    app.state.server_status = ServerStatus.STARTING
    posted: list[ChatCompletionRequest] = []
    events: list[tuple[str, ServerStatus]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        posted.append(ChatCompletionRequest.model_validate_json(request.content))
        events.append(("warmup request", app.state.server_status))
        return httpx.Response(200)

    class FreezeRecordingCoordinator:
        async def freeze_gc(self) -> None:
            events.append(("stage gc frozen", app.state.server_status))

    route_warmup_to(monkeypatch, httpx.MockTransport(respond))
    monkeypatch.setattr(
        launcher.gc,
        "collect",
        lambda: events.append(("api gc collected", app.state.server_status)),
    )
    server = SimpleNamespace(
        started=True,
        should_exit=False,
        freeze_api_gc=lambda: events.append(("api gc frozen", app.state.server_status)),
    )
    request = ChatCompletionRequest(
        messages=[ChatMessage(role="user", content="Hi")], max_tokens=8
    )

    await launcher.warm_up_server(
        server,
        app,
        FreezeRecordingCoordinator(),
        base_url="http://127.0.0.1:8000",
        requests=[request] * request_count,
        timeout_s=5,
    )

    assert posted == [request] * request_count
    collected = [("api gc collected", ServerStatus.STARTING)] if request_count else []
    assert events == (
        [("warmup request", ServerStatus.STARTING)] * request_count
        + collected
        + [
            ("stage gc frozen", ServerStatus.UP),
            ("api gc frozen", ServerStatus.UP),
        ]
    )
    assert app.state.server_status is ServerStatus.UP
    assert server.should_exit is False


@pytest.mark.asyncio
async def test_api_heap_freeze_keeps_no_warmup_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The API heap freeze kept every warmup response for the server's lifetime."""
    response_references: list[weakref.ref[httpx.Response]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        response = httpx.Response(200)
        response_references.append(weakref.ref(response))
        return response

    route_warmup_to(monkeypatch, httpx.MockTransport(respond))
    server = launcher.PipelineUvicornServer(uvicorn.Config("unused:app"))
    server.started = True
    app = FastAPI()
    app.state.server_status = ServerStatus.STARTING
    request = ChatCompletionRequest(messages=[ChatMessage(role="user", content="Hi")])

    try:
        await launcher.warm_up_server(
            server,
            app,
            StubCoordinator(),
            base_url="http://127.0.0.1:8000",
            requests=[request] * 2,
            timeout_s=5,
        )
        gc.collect()

        assert server.has_frozen_api_gc is True
        assert [reference() for reference in response_references] == [None, None]
    finally:
        gc.unfreeze()


@pytest.mark.asyncio
async def test_warmup_sends_its_requests_one_at_a_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    in_flight_counts: list[int] = []
    in_flight: list[httpx.Request] = []

    async def respond(request: httpx.Request) -> httpx.Response:
        in_flight.append(request)
        in_flight_counts.append(len(in_flight))
        await asyncio.sleep(0.01)
        in_flight.remove(request)
        return httpx.Response(200)

    route_warmup_to(monkeypatch, httpx.MockTransport(respond))
    server = make_started_server()
    app = FastAPI()
    app.state.server_status = ServerStatus.STARTING
    request = ChatCompletionRequest(messages=[ChatMessage(role="user", content="Hi")])

    await launcher.warm_up_server(
        server,
        app,
        StubCoordinator(),
        base_url="http://127.0.0.1:8000",
        requests=[request] * 3,
        timeout_s=5,
    )

    assert in_flight_counts == [1, 1, 1]
    assert app.state.server_status is ServerStatus.UP


@pytest.mark.asyncio
async def test_warmup_drops_its_request_when_the_server_starts_shutting_down(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started = asyncio.Event()
    cancelled: list[bool] = []

    async def hold(request: httpx.Request) -> httpx.Response:
        started.set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            cancelled.append(True)
            raise
        return httpx.Response(200)

    route_warmup_to(monkeypatch, httpx.MockTransport(hold))
    server = make_started_server()
    app = FastAPI()
    app.state.server_status = ServerStatus.STARTING
    request = ChatCompletionRequest(messages=[ChatMessage(role="user", content="Hi")])
    warmup = asyncio.create_task(
        launcher.warm_up_server(
            server,
            app,
            StubCoordinator(),
            base_url="http://127.0.0.1:8000",
            requests=[request],
            timeout_s=30,
        )
    )
    await started.wait()

    server.should_exit = True
    await asyncio.wait_for(warmup, timeout=5)

    assert cancelled == [True]
    assert app.state.server_status is ServerStatus.STARTING


@pytest.mark.asyncio
async def test_transcription_warmup_uploads_a_form_the_transcription_route_parses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    forms: list[SpeechToTextForm] = []
    uploaded_wavs: list[bytes] = []
    route_app = FastAPI()

    @route_app.post(TRANSCRIPTIONS_ENDPOINT)
    async def transcribe(
        form: SpeechToTextForm = Depends(parse_speech_to_text_form),
    ) -> dict[str, str]:
        forms.append(form)
        uploaded_wavs.append(await form.file.read())
        return {"text": ""}

    route_warmup_to(monkeypatch, httpx.ASGITransport(app=route_app))
    server = make_started_server()
    app = FastAPI()
    app.state.server_status = ServerStatus.STARTING
    request = TranscriptionWarmupRequest(
        wav_bytes=warmup_tone_wav_bytes(), max_new_tokens=8
    )

    await launcher.warm_up_server(
        server,
        app,
        StubCoordinator(),
        base_url="http://127.0.0.1:8000",
        requests=[request],
        timeout_s=5,
    )

    assert app.state.server_status is ServerStatus.UP
    assert uploaded_wavs == [request.wav_bytes]
    assert (forms[0].max_new_tokens, forms[0].response_format, forms[0].stream) == (
        8,
        "json",
        False,
    )


@pytest.mark.asyncio
async def test_speech_warmup_posts_its_request_to_the_speech_route(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    posted: list[tuple[str, CreateSpeechRequest]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        posted.append(
            (
                request.url.path,
                CreateSpeechRequest.model_validate_json(request.content),
            )
        )
        return httpx.Response(200)

    route_warmup_to(monkeypatch, httpx.MockTransport(respond))
    server = make_started_server()
    app = FastAPI()
    app.state.server_status = ServerStatus.STARTING
    request = CreateSpeechRequest(
        input="Hi", voice="Ryan", response_format="pcm", stream=True
    )

    await launcher.warm_up_server(
        server,
        app,
        StubCoordinator(),
        base_url="http://127.0.0.1:8000",
        requests=[request],
        timeout_s=5,
    )

    assert posted == [("/v1/audio/speech", request)]
    assert app.state.server_status is ServerStatus.UP


@pytest.mark.asyncio
async def test_launcher_sends_one_warmup_request_per_replica_of_the_most_replicated_process(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        PipelineConfig,
        "server_warmup_request_factory",
        f"{__name__}.build_test_warmup_request",
    )
    warmup_requests: list[list[ChatCompletionRequest]] = []

    def record_warmup(
        server: uvicorn.Server,
        app: FastAPI,
        coordinator: StubCoordinator,
        *,
        base_url: str,
        requests: list[ChatCompletionRequest],
        timeout_s: float,
        realtime_warmup: Callable[[float], Awaitable[None]] | None,
        on_server_ready: launcher.ServerReadyCallback | None = None,
    ) -> Coroutine[None, None, None]:
        del (
            server,
            app,
            coordinator,
            base_url,
            timeout_s,
            realtime_warmup,
            on_server_ready,
        )
        warmup_requests.append(requests)
        return asyncio.sleep(0)

    monkeypatch.setattr(launcher, "warm_up_server", record_warmup)
    await run_launcher_with_fake_runner(
        config=make_config(tmp_path),
        serve_mock=AsyncMock(return_value=None),
        monkeypatch=monkeypatch,
        replica_counts=(1, 3, 2),
    )

    assert warmup_requests == [[build_test_warmup_request(make_config(tmp_path))] * 3]


@pytest.mark.parametrize(
    ("host", "base_url"),
    [
        ("0.0.0.0", "http://127.0.0.1:8000"),
        ("", "http://127.0.0.1:8000"),
        ("::", "http://[::1]:8000"),
        ("::1", "http://[::1]:8000"),
        ("10.1.2.3", "http://10.1.2.3:8000"),
    ],
)
@pytest.mark.asyncio
async def test_launcher_warms_up_through_the_bind_host_or_loopback_for_a_wildcard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    host: str,
    base_url: str,
) -> None:
    warmup_base_urls: list[str] = []

    def record_warmup(
        server: uvicorn.Server,
        app: FastAPI,
        coordinator: StubCoordinator,
        *,
        base_url: str,
        requests: list[ChatCompletionRequest],
        timeout_s: float,
        realtime_warmup: Callable[[float], Awaitable[None]] | None,
        on_server_ready: launcher.ServerReadyCallback | None = None,
    ) -> Coroutine[None, None, None]:
        del (
            server,
            app,
            coordinator,
            requests,
            timeout_s,
            realtime_warmup,
            on_server_ready,
        )
        warmup_base_urls.append(base_url)
        return asyncio.sleep(0)

    monkeypatch.setattr(launcher, "warm_up_server", record_warmup)
    await run_launcher_with_fake_runner(
        config=make_config(tmp_path),
        serve_mock=AsyncMock(return_value=None),
        monkeypatch=monkeypatch,
        host=host,
    )

    assert warmup_base_urls == [base_url]


@pytest.mark.asyncio
async def test_failed_warmup_stops_the_server_before_it_reports_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    answer_warmup_with(monkeypatch, 500, [])
    server = make_started_server()
    app = FastAPI()
    app.state.server_status = ServerStatus.STARTING
    request = ChatCompletionRequest(messages=[ChatMessage(role="user", content="Hi")])

    with pytest.raises(RuntimeError, match="status 500: warmup answer"):
        await launcher.warm_up_server(
            server,
            app,
            StubCoordinator(),
            base_url="http://127.0.0.1:8000",
            requests=[request],
            timeout_s=5,
        )

    assert app.state.server_status is ServerStatus.STARTING
    assert server.should_exit is True


@pytest.mark.asyncio
async def test_realtime_warmup_runs_before_the_server_reports_up() -> None:
    server = make_started_server()
    app = FastAPI()
    app.state.server_status = ServerStatus.STARTING
    warmup_calls: list[tuple[ServerStatus, float]] = []

    async def warm_up_realtime(timeout_s: float) -> None:
        warmup_calls.append((app.state.server_status, timeout_s))

    await launcher.warm_up_server(
        server,
        app,
        StubCoordinator(),
        base_url="http://127.0.0.1:8000",
        requests=[],
        timeout_s=5,
        realtime_warmup=warm_up_realtime,
    )

    assert warmup_calls == [(ServerStatus.STARTING, 5)]
    assert app.state.server_status is ServerStatus.UP


@pytest.mark.asyncio
async def test_cancelled_server_warmup_cancels_the_realtime_warmup() -> None:
    server = make_started_server()
    app = FastAPI()
    app.state.server_status = ServerStatus.STARTING
    started = asyncio.Event()
    cancelled: list[bool] = []

    async def warm_up_realtime(timeout_s: float) -> None:
        started.set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            cancelled.append(True)
            raise

    warmup = asyncio.create_task(
        launcher.warm_up_server(
            server,
            app,
            StubCoordinator(),
            base_url="http://127.0.0.1:8000",
            requests=[],
            timeout_s=30,
            realtime_warmup=warm_up_realtime,
        )
    )
    await started.wait()

    warmup.cancel()
    with pytest.raises(asyncio.CancelledError):
        await warmup

    assert cancelled == [True]
    assert app.state.server_status is ServerStatus.STARTING


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("warmup session failed"),
        ProtocolError("admission_rejected", "warmup session refused"),
    ],
)
async def test_failed_realtime_warmup_stops_the_server_before_it_reports_up(
    error: Exception,
) -> None:
    server = make_started_server()
    app = FastAPI()
    app.state.server_status = ServerStatus.STARTING

    async def warm_up_realtime(timeout_s: float) -> None:
        raise error

    with pytest.raises(type(error), match=str(error)):
        await launcher.warm_up_server(
            server,
            app,
            StubCoordinator(),
            base_url="http://127.0.0.1:8000",
            requests=[],
            timeout_s=5,
            realtime_warmup=warm_up_realtime,
        )

    assert app.state.server_status is ServerStatus.STARTING
    assert server.should_exit is True


@pytest.mark.asyncio
async def test_launcher_uses_runner_and_mounts_profiler_routes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = make_config(tmp_path)
    server_serve = AsyncMock(return_value=None)

    runner, app, profiler_calls = await run_launcher_with_fake_runner(
        config=config,
        serve_mock=server_serve,
        monkeypatch=monkeypatch,
    )

    assert runner.started
    assert runner.stopped
    server_serve.assert_awaited_once()
    try:
        with TestClient(app) as client:
            start_resp = client.post(
                "/start_profile",
                json={
                    "enable_torch": False,
                    "event_dir": str(tmp_path / "events"),
                },
            )
            stop_resp = client.post("/stop_profile", json={})
        assert start_resp.status_code == 200
        assert stop_resp.status_code == 200
        assert profiler_calls.starts
        assert profiler_calls.starts[0]["enable_torch"] is False
        assert profiler_calls.starts[0]["event_dir"] == str(tmp_path / "events")
        assert profiler_calls.stops == [{"run_id": None}]
    finally:
        rec = get_recorder()
        if rec.is_active():
            rec.stop(wait=True)


def test_start_profile_request_only_mode_does_not_require_trace_template(
    tmp_path: Path,
) -> None:
    from sglang_omni.serve import launcher

    class FakeProfilerControl:
        def __init__(self) -> None:
            self.starts: list[dict] = []

        async def broadcast_start(self, **kwargs) -> None:
            self.starts.append(kwargs)

    app = FastAPI()
    ctl = FakeProfilerControl()
    launcher.mount_profiler_routes(app, ctl, profiler_dir=None)
    event_dir = str(tmp_path / "events")

    try:
        with TestClient(app) as client:
            resp = client.post(
                "/start_profile",
                json={"enable_torch": False, "event_dir": event_dir},
            )
        assert resp.status_code == 200
        body = resp.json()
        assert body["enable_torch"] is False
        assert body["trace_path_template"] == ""
        assert body["event_dir"] == event_dir
        assert ctl.starts
        assert ctl.starts[0]["enable_torch"] is False
        assert ctl.starts[0]["trace_path_template"] == ""
        assert ctl.starts[0]["event_dir"] == event_dir
    finally:
        rec = get_recorder()
        if rec.is_active():
            rec.stop(wait=True)


@pytest.mark.parametrize("endpoint", ["/start_profile", "/start_request_profile"])
def test_profiler_start_routes_pass_event_buffer_capacity(
    endpoint: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeRecorder:
        def __init__(self) -> None:
            self.capacities: list[int | None] = []

        def start(
            self,
            run_id: str,
            event_dir: str,
            stage: str,
            *,
            event_buffer_capacity: int | None = None,
            mode: str = "performance",
            sampling_unit: str | None = None,
            sample_rate: float | None = None,
            max_event_file_bytes: int | None = None,
        ) -> str:
            self.capacities.append(event_buffer_capacity)
            return "/tmp/events.jsonl"

    class FakeProfilerControl:
        def __init__(self) -> None:
            self.capacities: list[int | None] = []

        async def broadcast_start(
            self,
            run_id: str,
            trace_path_template: str,
            config: dict[str, object] | None = None,
            stages: list[str] | None = None,
            event_dir: str | None = None,
            enable_torch: bool = True,
            event_buffer_capacity: int | None = None,
            mode: str = "performance",
            sampling_unit: str | None = None,
            sample_rate: float | None = None,
            max_event_file_bytes: int | None = None,
        ) -> None:
            self.capacities.append(event_buffer_capacity)

    recorder = FakeRecorder()
    control = FakeProfilerControl()
    monkeypatch.setattr(launcher, "_get_event_recorder", lambda: recorder)
    app = FastAPI()
    launcher.mount_profiler_routes(app, control, profiler_dir=str(tmp_path))
    event_dir = str(tmp_path / "events")
    body: dict[str, object] = {
        "run_id": "capacity-test",
        "event_dir": event_dir,
        "event_buffer_capacity": 1500,
    }
    if endpoint == "/start_profile":
        body["enable_torch"] = False
    else:
        pass

    with TestClient(app) as client:
        response = client.post(endpoint, json=body)

    assert response.status_code == 200
    assert recorder.capacities == [1500]
    assert control.capacities == [1500]
    if endpoint == "/start_request_profile":
        assert response.json() == {"run_id": "capacity-test", "event_dir": event_dir}
    else:
        pass


@pytest.mark.parametrize("invalid_capacity", [0, -1, True, 1.5, "1500"])
def test_profiler_start_routes_reject_invalid_event_buffer_capacity(
    invalid_capacity: object,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeRecorder:
        def __init__(self) -> None:
            self.starts = 0

        def start(
            self,
            run_id: str,
            event_dir: str,
            stage: str,
            *,
            event_buffer_capacity: int | None = None,
        ) -> str:
            self.starts += 1
            return "/tmp/events.jsonl"

    class FakeProfilerControl:
        def __init__(self) -> None:
            self.starts = 0

        async def broadcast_start(
            self,
            run_id: str,
            trace_path_template: str,
            config: dict[str, object] | None = None,
            stages: list[str] | None = None,
            event_dir: str | None = None,
            enable_torch: bool = True,
            event_buffer_capacity: int | None = None,
        ) -> None:
            self.starts += 1

    recorder = FakeRecorder()
    control = FakeProfilerControl()
    monkeypatch.setattr(launcher, "_get_event_recorder", lambda: recorder)
    app = FastAPI()
    launcher.mount_profiler_routes(app, control, profiler_dir=str(tmp_path))
    event_dir = str(tmp_path / "events")
    request_body: dict[str, object] = {
        "run_id": "invalid-capacity",
        "event_dir": event_dir,
        "enable_torch": False,
        "event_buffer_capacity": invalid_capacity,
    }

    with TestClient(app) as client:
        for endpoint in ("/start_profile", "/start_request_profile"):
            response = client.post(endpoint, json=request_body)
            assert response.status_code == 422

    assert recorder.starts == 0
    assert control.starts == 0


def test_runtime_profile_route_forwards_runtime_configuration(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sglang_omni.serve import launcher

    class FakeRecorder:
        def __init__(self) -> None:
            self.configurations: list[dict[str, object]] = []

        def start(self, **configuration: object) -> str:
            self.configurations.append(configuration)
            return "/tmp/events.jsonl"

    class FakeProfilerControl:
        def __init__(self) -> None:
            self.configurations: list[dict[str, object]] = []

        async def broadcast_start(self, **configuration: object) -> None:
            self.configurations.append(configuration)

    recorder = FakeRecorder()
    control = FakeProfilerControl()
    monkeypatch.setattr(launcher, "_get_event_recorder", lambda: recorder)
    app = FastAPI()
    launcher.mount_profiler_routes(app, control, profiler_dir=str(tmp_path))

    with TestClient(app) as client:
        response = client.post(
            "/start_request_profile",
            json={
                "run_id": "runtime-test",
                "event_dir": str(tmp_path / "events"),
                "mode": "runtime",
                "sampling_unit": "session",
                "sample_rate": 0.01,
                "event_buffer_capacity": 1024,
            },
        )

    assert response.status_code == 200
    assert response.json()["mode"] == "runtime"
    assert response.json()["max_event_file_bytes"] == 268435456
    assert recorder.configurations[0]["mode"] == "runtime"
    assert recorder.configurations[0]["sampling_unit"] == "session"
    assert recorder.configurations[0]["sample_rate"] == 0.01
    assert recorder.configurations[0]["max_event_file_bytes"] == 268435456
    assert control.configurations[0]["enable_torch"] is False
    assert control.configurations[0]["mode"] == "runtime"


@pytest.mark.parametrize(
    "configuration",
    [
        {"mode": "runtime"},
        {"mode": "runtime", "sampling_unit": "request"},
        {"mode": "runtime", "sample_rate": 0.1},
        {"mode": "runtime", "sampling_unit": "other", "sample_rate": 0.1},
        {"mode": "runtime", "sampling_unit": "request", "sample_rate": 0},
        {"mode": "runtime", "sampling_unit": "request", "sample_rate": 1.01},
        {"mode": "runtime", "sampling_unit": "session", "sample_rate": True},
        {"mode": "runtime", "sampling_unit": "session", "sample_rate": float("inf")},
        {"mode": "performance", "sampling_unit": "request", "sample_rate": 0.1},
        {
            "mode": "runtime",
            "sampling_unit": "session",
            "sample_rate": 0.1,
            "max_event_file_bytes": 0,
        },
    ],
)
def test_request_profile_model_rejects_invalid_runtime_configuration(
    configuration: dict[str, object],
) -> None:
    with pytest.raises(ValueError):
        launcher.StartRequestProfileReq.model_validate(configuration)


class RecordingProfilerControl:
    def __init__(self) -> None:
        self.calls: list[str] = []

    async def broadcast_start(self, **kwargs: object) -> None:
        self.calls.append("start")

    async def broadcast_stop(self, **kwargs: object) -> None:
        self.calls.append("stop")


@pytest.mark.parametrize("busy", [False, True])
def test_flush_cache_route_reports_stage_outcomes(
    busy: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("SGLANG_OMNI_ADMIN_KEY", raising=False)
    message = (
        "prefix cache busy with active requests or retained sessions" if busy else "ok"
    )
    result = AdminResult(
        op_id="flush-operation",
        action=ADMIN_FLUSH_CACHE,
        stage="thinker",
        success=not busy,
        message=message,
        data={
            "prefix_cache": "busy" if busy else "flushed",
            "busy_stage_caches": [],
            "process_cache_owner": "thinker",
            "busy_process_caches": [],
        },
        error=message if busy else None,
    )
    admin_response: AdminResponse = {
        "op_id": result.op_id,
        "action": result.action,
        "success": result.success,
        "message": result.message,
        "results": [result.to_dict()],
    }
    admin = AsyncMock(return_value=admin_response)
    from sglang_omni.serve.openai_api import create_app

    app = create_app(SimpleNamespace(admin=admin), model_name="test-model")
    with TestClient(app) as client:
        response = client.post("/flush_cache")
        assert client.get("/flush_cache").status_code == 405
        operation = client.get("/openapi.json").json()["paths"]["/flush_cache"]["post"]
    assert response.status_code == (400 if busy else 200)
    assert response.json() == ({"detail": admin_response} if busy else admin_response)
    assert "requestBody" not in operation
    for status, schema_name in {
        "200": "AdminResponse",
        "400": "AdminErrorResponse",
        "504": "AdminErrorResponse",
    }.items():
        schema = operation["responses"][status]["content"]["application/json"]["schema"]
        assert schema["$ref"] == f"#/components/schemas/{schema_name}"
    admin.assert_awaited_once_with(ADMIN_FLUSH_CACHE, include_api_process_caches=True)


@pytest.mark.parametrize("success", [True, False])
def test_cache_stats_route_uses_the_admin_response_schema(
    success: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SGLANG_OMNI_ADMIN_KEY", "admin-key")
    message = "ok" if success else "cache snapshot failed"
    data = {
        "prefix_cache": {"new_tokens": 4, "cached_tokens": 6, "cached_share": 0.6},
        "stage_caches": {},
        "process_cache_owner": "thinker",
        "process_caches": {},
    }
    result = AdminResult(
        op_id="snapshot-operation",
        action=ADMIN_CACHE_STATS,
        stage="thinker",
        success=success,
        message=message,
        data=data if success else {},
        error=None if success else message,
    )
    admin_response: AdminResponse = {
        "op_id": result.op_id,
        "action": result.action,
        "success": success,
        "message": message,
        "results": [result.to_dict()],
    }
    admin = AsyncMock(return_value=admin_response)
    from sglang_omni.serve.openai_api import create_app

    app = create_app(SimpleNamespace(admin=admin), model_name="test-model")
    with TestClient(app) as client:
        assert client.get("/cache_stats").status_code == 401
        assert (
            client.get(
                "/cache_stats", headers={"Authorization": "Bearer wrong-key"}
            ).status_code
            == 403
        )
        assert client.post("/cache_stats").status_code == 405
        response = client.get(
            "/cache_stats", headers={"Authorization": "Bearer admin-key"}
        )
        operation = client.get("/openapi.json").json()["paths"]["/cache_stats"]["get"]
    assert response.status_code == (200 if success else 400)
    expected_body = admin_response if success else {"detail": admin_response}
    assert response.json() == expected_body
    assert "requestBody" not in operation
    schemas = {
        "200": "AdminResponse",
        "400": "AdminErrorResponse",
        "504": "AdminErrorResponse",
    }
    for status, schema_name in schemas.items():
        schema = operation["responses"][status]["content"]["application/json"]["schema"]
        assert schema["$ref"] == f"#/components/schemas/{schema_name}"
    admin.assert_awaited_once_with(ADMIN_CACHE_STATS, include_api_process_caches=True)


@pytest.mark.parametrize(
    "path",
    [
        "/start_profile",
        "/stop_profile",
        "/start_request_profile",
        "/stop_request_profile",
    ],
)
def test_profiler_routes_take_the_admin_key(
    path: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sglang_omni.serve import launcher

    monkeypatch.setenv("SGLANG_OMNI_ADMIN_KEY", "admin-key")
    app = FastAPI()
    control = RecordingProfilerControl()
    launcher.mount_profiler_routes(app, control, profiler_dir=str(tmp_path))
    body = {"enable_torch": False, "event_dir": str(tmp_path / "events")}

    with TestClient(app) as client:
        assert client.post(path, json=body).status_code == 401
    assert control.calls == []


def test_start_profile_torch_mode_still_requires_trace_template() -> None:
    from sglang_omni.serve import launcher

    class FakeProfilerControl:
        async def broadcast_start(self, **kwargs) -> None:
            raise AssertionError("start_profile should fail before broadcasting")

    app = FastAPI()
    launcher.mount_profiler_routes(app, FakeProfilerControl(), profiler_dir=None)

    with TestClient(app) as client:
        resp = client.post("/start_profile", json={"enable_torch": True})
    assert resp.status_code == 400
    assert "trace_path_template is required" in resp.json()["detail"]


@pytest.mark.asyncio
async def test_launcher_stops_runner_when_server_raises(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = make_config(tmp_path)
    server_serve = AsyncMock(side_effect=RuntimeError("server failed"))
    runners: list[object] = []

    with pytest.raises(RuntimeError, match="server failed"):
        await run_launcher_with_fake_runner(
            config=config,
            serve_mock=server_serve,
            monkeypatch=monkeypatch,
            created_runners=runners,
        )

    server_serve.assert_awaited_once()
    assert len(runners) == 1
    assert runners[0].started
    assert runners[0].stopped


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "runner_stop_error",
    [None, RuntimeError("runner stop failed")],
    ids=["runner-stop-success", "runner-stop-failure"],
)
async def test_coordinator_shutdown_always_finalizes_profiler(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    runner_stop_error: Exception | None,
) -> None:
    recorder = get_recorder()
    if recorder.is_active():
        recorder.stop(wait=True)
    else:
        pass
    event_dir = tmp_path / "events"
    recorder.start("shutdown-finalization", str(event_dir), "coordinator")

    server_serve = AsyncMock(return_value=None)
    if runner_stop_error is None:
        await run_launcher_with_fake_runner(
            config=make_config(tmp_path),
            serve_mock=server_serve,
            monkeypatch=monkeypatch,
        )
    else:
        with pytest.raises(RuntimeError, match="runner stop failed"):
            await run_launcher_with_fake_runner(
                config=make_config(tmp_path),
                serve_mock=server_serve,
                monkeypatch=monkeypatch,
                runner_stop_error=runner_stop_error,
            )
    assert recorder.is_active() is False
    assert len(list(event_dir.glob("run_status_*.json"))) == 1


@pytest.mark.asyncio
async def test_coordinator_shutdown_waits_for_profiler_off_event_loop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorder = get_recorder()
    if recorder.is_active():
        recorder.stop(wait=True)
    else:
        pass
    recorder.start("coordinator-shutdown", str(tmp_path / "events"), "coordinator")

    loop = asyncio.get_running_loop()
    wait_started = asyncio.Event()
    release_wait = threading.Event()

    def wait_for_finalizations(timeout_seconds: float) -> bool:
        del timeout_seconds
        loop.call_soon_threadsafe(wait_started.set)
        return release_wait.wait(timeout=5)

    monkeypatch.setattr(recorder, "wait_for_finalizations", wait_for_finalizations)
    server_serve = AsyncMock(side_effect=RuntimeError("server failed"))
    task = asyncio.create_task(
        run_launcher_with_fake_runner(
            config=make_config(tmp_path),
            serve_mock=server_serve,
            monkeypatch=monkeypatch,
        )
    )
    try:
        await asyncio.wait_for(wait_started.wait(), timeout=5)
        assert task.done() is False
        release_wait.set()
        with pytest.raises(RuntimeError, match="server failed"):
            await task
    finally:
        release_wait.set()
        if not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        else:
            pass
        if recorder.is_active():
            recorder.stop(wait=True)
        else:
            pass


@pytest.mark.asyncio
async def test_pipeline_uvicorn_server_consumes_handled_sigterm(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sglang_omni.serve import launcher

    config = make_config(tmp_path)
    replayed_signals: list[int] = []
    server_ref: launcher.uvicorn.Server | None = None
    original_handler = signal.getsignal(signal.SIGTERM)

    def recording_handler(sig: int, frame: FrameType | None) -> None:
        del frame
        replayed_signals.append(sig)

    async def serve_until_sigterm(
        server: launcher.uvicorn.Server,
        sockets=None,
    ) -> None:
        del sockets
        nonlocal server_ref
        server_ref = server
        signal.raise_signal(signal.SIGTERM)
        assert server.should_exit

    monkeypatch.setattr(launcher.uvicorn.Server, "_serve", serve_until_sigterm)
    signal.signal(signal.SIGTERM, recording_handler)
    try:
        runner, _, _ = await run_launcher_with_fake_runner(
            config=config,
            serve_mock=None,
            monkeypatch=monkeypatch,
        )
        assert signal.getsignal(signal.SIGTERM) is recording_handler
    finally:
        signal.signal(signal.SIGTERM, original_handler)

    assert isinstance(server_ref, launcher.PipelineUvicornServer)
    assert runner.started
    assert runner.stopped
    assert replayed_signals == []
    assert (
        server_ref._captured_signals == []
    )  # noqa: leading-underscore  # upstream name


@pytest.mark.asyncio
async def test_launcher_preserves_runner_start_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = make_config(tmp_path)

    from sglang_omni.serve import launcher

    class FakeRunner:
        def __init__(self, pipeline_config: PipelineConfig) -> None:
            del pipeline_config

        async def start(self, timeout: float) -> None:
            del timeout
            raise RuntimeError("start failed")

        async def stop(self) -> None:
            raise AssertionError("launcher should not stop a runner that failed start")

    monkeypatch.setattr(launcher, "find_available_port", lambda host, port: port)
    monkeypatch.setattr(launcher, "MultiProcessPipelineRunner", FakeRunner)

    with pytest.raises(RuntimeError, match="start failed"):
        await launcher.run_server(config, port=8000)


@pytest.mark.parametrize(
    "window", ["start", "handover", "serve", "stop", "failed_stop"]
)
def test_launcher_cleans_up_before_passing_on_sigterm(
    window: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sglang_omni.serve import launcher

    events: list[str] = []
    original_handler = signal.getsignal(signal.SIGTERM)

    def previous_handler(sig: int, frame: FrameType | None) -> None:
        events.append("previous handler")

    async def receive_sigterm_then_clean_up() -> None:
        signal.raise_signal(signal.SIGTERM)
        try:
            await asyncio.sleep(0)
        except asyncio.CancelledError as cancelled:
            events.append("cancelled")
            signal.raise_signal(signal.SIGTERM)
            await asyncio.sleep(0)
            if window == "failed_stop":
                raise cancelled from RuntimeError("stop failed")
            else:
                pass
            events.append("cleaned up")
            raise

    class FakeRunner:
        def __init__(self, pipeline_config: PipelineConfig) -> None:
            self.coordinator = StubCoordinator()
            self.stage_control_endpoints = {}
            self.stage_http_routes = []
            self.prep = SimpleNamespace(
                placement_plan=SimpleNamespace(gpus={}),
                process_plan=SimpleNamespace(groups=(), tp_stage_to_processes={}),
            )

        async def start(self, timeout: float) -> None:
            if window == "start":
                await receive_sigterm_then_clean_up()
            else:
                pass

        async def stop(self) -> None:
            events.append("stop")
            if window in ("stop", "failed_stop"):
                await receive_sigterm_then_clean_up()
            else:
                pass

        async def wait_failed(self) -> None:
            await asyncio.Future()

    def create_app(*args, **kwargs) -> FastAPI:
        if window == "handover":
            signal.raise_signal(signal.SIGTERM)
        else:
            pass
        return FastAPI()

    async def serve(server: launcher.uvicorn.Server, sockets=None) -> None:
        if window == "serve":
            signal.raise_signal(signal.SIGTERM)
            await asyncio.sleep(0.01)
            assert server.should_exit
        elif window == "handover":
            for _ in range(100):
                await asyncio.sleep(0)
        else:
            pass

    monkeypatch.setattr(launcher, "apply_gpu_compat_env_defaults", Mock())
    monkeypatch.setattr(launcher, "find_available_port", lambda host, port: port)
    monkeypatch.setattr(launcher, "MultiProcessPipelineRunner", FakeRunner)
    monkeypatch.setattr(launcher, "ProfilerControlClient", Mock())
    monkeypatch.setattr(launcher, "create_app", create_app)
    monkeypatch.setattr(launcher.uvicorn.Server, "_serve", serve)
    signal.signal(signal.SIGTERM, previous_handler)
    try:
        if window == "serve":
            launcher.launch_server(make_config(tmp_path), port=8000)
        else:
            with pytest.raises(asyncio.CancelledError) as raised:
                launcher.launch_server(make_config(tmp_path), port=8000)
        assert signal.getsignal(signal.SIGTERM) is previous_handler
    finally:
        signal.signal(signal.SIGTERM, original_handler)

    expected_events = {
        "start": ["cancelled", "cleaned up", "previous handler"],
        "handover": ["stop", "previous handler"],
        "serve": ["stop"],
        "stop": ["stop", "cancelled", "cleaned up", "previous handler"],
        "failed_stop": ["stop", "cancelled"],
    }
    assert events == expected_events[window]
    if window == "failed_stop":
        error_text = "".join(format_exception(raised.value))
        assert "RuntimeError: stop failed" in error_text
    else:
        pass


@pytest.mark.parametrize("skip_warmup", [True, False])
@pytest.mark.asyncio
async def test_launcher_logs_pipeline_and_server_ready_phase_timings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    skip_warmup: bool,
) -> None:
    config = make_config(tmp_path)
    posted: list[ChatCompletionRequest] = []
    current_seconds = [100.0]
    freeze_finished = asyncio.Event()
    ready_statuses_at_freeze: list[ServerStatus] = []

    def fake_monotonic() -> float:
        return current_seconds[0]

    async def timed_service_start(
        services: launcher.ServiceProcesses,
    ) -> launcher.ServiceProcesses:
        current_seconds[0] += 12.0
        return services

    def timed_runner_start() -> None:
        current_seconds[0] += 5.0

    async def fake_serve(server: uvicorn.Server, sockets=None) -> None:
        current_seconds[0] += 1.25
        server.started = True
        await freeze_finished.wait()

    def timed_warmup_respond(request: httpx.Request) -> httpx.Response:
        posted.append(ChatCompletionRequest.model_validate_json(request.content))
        current_seconds[0] += 3.5
        return httpx.Response(200)

    async def timed_freeze_serving_gc(
        server: launcher.PipelineUvicornServer, coordinator: StubCoordinator
    ) -> None:
        ready_statuses_at_freeze.append(server.config.app.state.server_status)
        assert any(
            "Server ready for " in record.getMessage() for record in caplog.records
        ), "Server ready log must happen at ServerStatus.UP before freeze_serving_gc"
        current_seconds[0] += 4.0
        freeze_finished.set()

    monkeypatch.setattr(
        PipelineConfig,
        "server_warmup_request_factory",
        f"{__name__}.build_test_warmup_request",
    )
    route_warmup_to(monkeypatch, httpx.MockTransport(timed_warmup_respond))
    monkeypatch.setattr(
        launcher,
        "time",
        SimpleNamespace(
            monotonic=fake_monotonic,
            perf_counter=fake_monotonic,
            strftime=time.strftime,
        ),
    )
    monkeypatch.setattr(launcher.ServiceProcesses, "__aenter__", timed_service_start)
    monkeypatch.setattr(launcher, "freeze_serving_gc", timed_freeze_serving_gc)
    monkeypatch.setattr(launcher.uvicorn.Server, "_serve", fake_serve)
    caplog.set_level("INFO", logger=launcher.__name__)

    async with asyncio.timeout(5):
        await run_launcher_with_fake_runner(
            config=config,
            serve_mock=None,
            monkeypatch=monkeypatch,
            host="127.0.0.1",
            runner_start_mock=AsyncMock(side_effect=timed_runner_start),
            skip_server_warmup=skip_warmup,
        )

    messages = caplog.messages
    assert f"Pipeline {config.name!r} started (0 GPU(s)) in 5.00 s" in messages
    assert ready_statuses_at_freeze == [ServerStatus.UP]
    if skip_warmup:
        assert not posted
        expected_http_setup_and_warmup = 1.25
    else:
        assert len(posted) == 1
        assert "and GC freeze completed in" in caplog.text
        assert "the server is ready" not in caplog.text
        expected_http_setup_and_warmup = 4.75
    expected_total = 17.0 + expected_http_setup_and_warmup
    expected_ready = (
        f"Server ready for {config.name!r} in {expected_total:.2f} s "
        f"(services=12.00 s, pipeline=5.00 s, "
        f"http_setup_and_warmup={expected_http_setup_and_warmup:.2f} s)"
    )
    assert expected_ready in messages


def test_create_app_admin_routes_auth_precedence_and_504_timeout_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sglang_omni.proto.admin import AdminTimeoutError
    from sglang_omni.serve.openai_api import create_app

    monkeypatch.setenv("SGLANG_OMNI_ADMIN_KEY", "env-key")
    partial_flush: AdminResponse = {
        "op_id": "op-flush-timeout",
        "action": ADMIN_FLUSH_CACHE,
        "success": False,
        "message": "stage talker timed out after 1.0s",
        "results": [
            AdminResult(
                op_id="op-flush-timeout",
                stage="thinker",
                action=ADMIN_FLUSH_CACHE,
                success=True,
                message="ok",
                data={"prefix_cache": "flushed"},
            ).to_dict(),
            AdminResult(
                op_id="op-flush-timeout",
                stage="talker",
                action=ADMIN_FLUSH_CACHE,
                success=False,
                message="stage talker timed out after 1.0s",
                data={"timed_out": True},
                error="stage talker timed out after 1.0s",
            ).to_dict(),
        ],
    }
    admin = AsyncMock(side_effect=AdminTimeoutError(partial_flush))
    app = create_app(
        SimpleNamespace(admin=admin),
        model_name="test-model",
        admin_api_key="explicit-key",
    )
    with TestClient(app) as client:
        assert client.post("/flush_cache").status_code == 401
        assert (
            client.post(
                "/flush_cache", headers={"Authorization": "Bearer env-key"}
            ).status_code
            == 403
        )
        flush_resp = client.post(
            "/flush_cache", headers={"Authorization": "Bearer explicit-key"}
        )
        assert flush_resp.status_code == 504
        assert flush_resp.json() == {"detail": partial_flush}

        stats_resp = client.get(
            "/cache_stats", headers={"Authorization": "Bearer explicit-key"}
        )
        assert stats_resp.status_code == 504
        assert stats_resp.json() == {"detail": partial_flush}

        openapi = client.get("/openapi.json").json()["paths"]
        assert "504" not in openapi["/model_info"]["get"]["responses"]
