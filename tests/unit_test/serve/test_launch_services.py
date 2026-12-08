# SPDX-License-Identifier: Apache-2.0
"""The services a launch.yaml declares: started by policy, reused, stopped together."""

import asyncio
import os
import socket
import sys
from pathlib import Path

import pytest

import sglang_omni.utils.gpu_memory as gpu_memory
from sglang_omni.config.schema import PipelineConfig, ServiceConfig, StageConfig
from sglang_omni.serve import services as services_module
from sglang_omni.serve.services import ServiceProcesses, is_serving

FAKE_SERVICE = """
import http.server, sys, time
time.sleep(float(sys.argv[2]))
class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200 if self.path == "/v1/models" else 404)
        self.end_headers()
    def log_message(self, *args):
        pass
http.server.HTTPServer(("127.0.0.1", int(sys.argv[1])), Handler).serve_forever()
"""


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def fake_service(
    name: str,
    port: int,
    delay_s: float = 0.0,
    env: dict[str, str] | None = None,
) -> ServiceConfig:
    return ServiceConfig(
        name=name,
        command=[sys.executable, "-c", FAKE_SERVICE, str(port), str(delay_s)],
        port=port,
        env=env or {},
    )


def pinned_service(name: str, port: int, gpus: str, report_path: Path) -> ServiceConfig:
    write_report = f"import os, pathlib; pathlib.Path({str(report_path)!r}).write_text(os.environ['CUDA_VISIBLE_DEVICES'])"
    return ServiceConfig(
        name=name,
        command=[sys.executable, "-c", write_report + FAKE_SERVICE, str(port), "0"],
        port=port,
        env={"CUDA_VISIBLE_DEVICES": gpus},
    )


class ControlledStartup:
    def __init__(self, service_names: list[str]) -> None:
        self.started = {name: asyncio.Event() for name in service_names}
        self.ready = {name: asyncio.Event() for name in service_names}
        self.finished = {name: asyncio.Event() for name in service_names}

    async def start(self, service: ServiceConfig) -> None:
        self.started[service.name].set()
        await self.ready[service.name].wait()
        self.finished[service.name].set()


class FakeProcess:
    def __init__(self, pid: int) -> None:
        self.pid = pid
        self.returncode: int | None = None
        self.exit_observed = asyncio.Event()
        self.wait_calls = 0

    def poll(self) -> int | None:
        if self.returncode is not None:
            self.exit_observed.set()
        else:
            pass
        return self.returncode

    def wait(self, timeout: float | None = None) -> int:
        self.wait_calls += 1
        if self.returncode is None:
            self.returncode = 0
        else:
            pass
        return self.returncode


def exiting_service(name: str, port: int, code: int) -> ServiceConfig:
    return ServiceConfig(
        name=name,
        command=[sys.executable, "-c", f"import sys; sys.exit({code})"],
        port=port,
    )


def is_process_group_alive(pid: int) -> bool:
    try:
        os.killpg(pid, 0)
        return True
    except ProcessLookupError:
        return False


@pytest.fixture(autouse=True)
def fast_polling(monkeypatch):
    monkeypatch.setattr(services_module, "POLL_INTERVAL_S", 0.05)
    monkeypatch.setattr(services_module, "STOP_GRACE_S", 5.0)


@pytest.mark.asyncio
async def test_services_start_in_order_and_stop_together():
    first, second = fake_service("a", free_port(), 0.3), fake_service("b", free_port())
    async with ServiceProcesses([first, second]) as services:
        assert [service.name for service, _ in services.started] == ["a", "b"]
        assert is_serving(first.port) and is_serving(second.port)
        pids = [process.pid for _, process in services.started]
    assert not any(is_process_group_alive(pid) for pid in pids)
    assert not is_serving(first.port) and not is_serving(second.port)


@pytest.mark.asyncio
async def test_a_service_already_serving_is_reused_not_started():
    port = free_port()
    async with ServiceProcesses([fake_service("a", port)]) as running:
        async with ServiceProcesses([fake_service("a", port)]) as services:
            assert services.started == []
        assert is_serving(port)
        assert running.started[0][1].poll() is None
        broken = exiting_service("broken", free_port(), 3)
        with pytest.raises(RuntimeError, match="'broken' exited with code 3 before"):
            async with ServiceProcesses([fake_service("a", port), broken]):
                pass
        assert is_serving(port)


@pytest.mark.asyncio
async def test_a_service_exiting_before_ready_fails_the_start_and_stops_the_others():
    first = fake_service("a", free_port())
    broken = exiting_service("b", free_port(), 3)
    services = ServiceProcesses([first, broken])
    with pytest.raises(RuntimeError, match="'b' exited with code 3 before"):
        async with services:
            pass
    assert services.started == []
    assert not is_serving(first.port)


@pytest.mark.asyncio
async def test_watch_raises_when_a_started_service_exits():
    service = fake_service("a", free_port())
    async with ServiceProcesses([service]) as services:
        services.started[0][1].terminate()
        with pytest.raises(RuntimeError, match="'a' exited with code"):
            await services.watch()


@pytest.mark.parametrize(
    ("caller", "pinned", "expected_visible_devices"),
    [
        ("2,5", "1", "5"),
        ("3,4", "-1", "-1"),
        ("3", "", ""),
        (None, "1", "1"),
    ],
)
@pytest.mark.asyncio
async def test_a_service_gpu_indexes_the_callers_visible_devices(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caller: str | None,
    pinned: str,
    expected_visible_devices: str,
) -> None:
    """A service pinned to GPU 1 ran on physical GPU 1 when the caller exposed GPUs 2 and 5."""
    if caller is None:
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    else:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", caller)
    report_path = tmp_path / "gpus"
    async with ServiceProcesses(
        [pinned_service("a", free_port(), pinned, report_path)]
    ):
        assert report_path.read_text() == expected_visible_devices


@pytest.mark.parametrize("caller", ["3", "3,"])
@pytest.mark.asyncio
async def test_a_service_gpu_past_the_callers_devices_fails_the_start(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caller: str
) -> None:
    """A service pinned to GPU 1 started on physical GPU 1 when the caller exposed only GPU 3."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", caller)
    report_path = tmp_path / "gpus"
    message = r"service 'a': GPUs \[1\] need 2 visible devices, but CUDA_VISIBLE_DEVICES only exposes \['3'\]"
    with pytest.raises(ValueError, match=message):
        async with ServiceProcesses(
            [pinned_service("a", free_port(), "1", report_path)]
        ):
            pass
    assert not report_path.exists()


@pytest.mark.asyncio
async def test_a_reused_service_is_not_held_to_the_callers_devices(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Whoever started a reused service placed it, so its pin cannot fail this start."""
    port = free_port()
    async with ServiceProcesses([fake_service("a", port)]):
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")
        reused = pinned_service("a", port, "1", tmp_path / "gpus")
        async with ServiceProcesses([reused]) as services:
            assert services.started == []


def test_services_need_distinct_names_and_ports():
    def config(services):
        return PipelineConfig(
            model_path="m",
            stages=[StageConfig(name="s", factory_path="tests.fake:create_stage")],
            services=services,
        )

    base = {"command": ["true"], "port": 9000}
    with pytest.raises(ValueError, match="distinct names and ports"):
        config([{"name": "a", **base}, {"name": "a", **base, "port": 9001}])
    with pytest.raises(ValueError, match="distinct names and ports"):
        config([{"name": "a", **base}, {"name": "b", **base}])
    with pytest.raises(ValueError):
        ServiceConfig(name="a", command=[], port=9000)


@pytest.mark.asyncio
async def test_disjoint_gpu_services_start_concurrently_and_startup_waits_for_both(
    monkeypatch,
):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    services = [
        fake_service("chat", free_port(), env={"CUDA_VISIBLE_DEVICES": "0"}),
        fake_service("asr", free_port()),
    ]
    controller = ControlledStartup([service.name for service in services])
    manager = ServiceProcesses(services, service_startup_policy="gpu_aware")
    monkeypatch.setattr(manager, "start", controller.start)

    startup = asyncio.create_task(manager.__aenter__())
    await controller.started["chat"].wait()
    await controller.started["asr"].wait()
    assert not startup.done()

    controller.ready["asr"].set()
    await controller.finished["asr"].wait()
    assert not startup.done()

    controller.ready["chat"].set()
    await startup


@pytest.mark.asyncio
async def test_same_gpu_services_wait_for_the_local_predecessor(monkeypatch):
    services = [
        fake_service("chat", free_port(), env={"CUDA_VISIBLE_DEVICES": "0"}),
        fake_service("asr", free_port(), env={"CUDA_VISIBLE_DEVICES": "1"}),
        fake_service("tts", free_port(), env={"CUDA_VISIBLE_DEVICES": "1"}),
    ]
    controller = ControlledStartup([service.name for service in services])
    manager = ServiceProcesses(services, service_startup_policy="gpu_aware")
    monkeypatch.setattr(manager, "start", controller.start)

    startup = asyncio.create_task(manager.__aenter__())
    await controller.started["chat"].wait()
    await controller.started["asr"].wait()
    await asyncio.sleep(0)
    assert not controller.started["tts"].is_set()

    controller.ready["asr"].set()
    await controller.finished["asr"].wait()
    await controller.started["tts"].wait()
    assert not controller.finished["chat"].is_set()

    controller.ready["tts"].set()
    await controller.finished["tts"].wait()
    assert not startup.done()
    controller.ready["chat"].set()
    await startup


@pytest.mark.asyncio
async def test_multigpu_service_blocks_only_its_overlapping_predecessor(monkeypatch):
    services = [
        fake_service("a", free_port(), env={"CUDA_VISIBLE_DEVICES": "0,1"}),
        fake_service("b", free_port(), env={"CUDA_VISIBLE_DEVICES": "2"}),
        fake_service("c", free_port(), env={"CUDA_VISIBLE_DEVICES": "1"}),
    ]
    controller = ControlledStartup([service.name for service in services])
    manager = ServiceProcesses(services, service_startup_policy="gpu_aware")
    monkeypatch.setattr(manager, "start", controller.start)

    startup = asyncio.create_task(manager.__aenter__())
    await controller.started["a"].wait()
    await controller.started["b"].wait()
    await asyncio.sleep(0)
    assert not controller.started["c"].is_set()

    controller.ready["b"].set()
    await controller.finished["b"].wait()
    assert not startup.done()
    controller.ready["a"].set()
    await controller.finished["a"].wait()
    await controller.started["c"].wait()
    controller.ready["c"].set()
    await startup


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("policy", "first_devices", "second_devices"),
    [
        ("default", "0", "1"),
        ("gpu_aware", "0", "0"),
        ("gpu_aware", None, "1"),
    ],
)
async def test_sequential_policy_same_gpu_and_unknown_placement_keep_yaml_order(
    monkeypatch, policy, first_devices, second_devices
):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    first_env = {} if first_devices is None else {"CUDA_VISIBLE_DEVICES": first_devices}
    second_env = {"CUDA_VISIBLE_DEVICES": second_devices}
    services = [
        fake_service("first", free_port(), env=first_env),
        fake_service("second", free_port(), env=second_env),
    ]
    controller = ControlledStartup([service.name for service in services])
    if policy == "default":
        pipeline_config = PipelineConfig(
            model_path="m",
            stages=[
                StageConfig(
                    name="s",
                    factory_path="tests.fake:create_stage",
                    process="s",
                    terminal=True,
                )
            ],
            services=services,
        )
        manager = ServiceProcesses(
            services, service_startup_policy=pipeline_config.service_startup_policy
        )
    else:
        manager = ServiceProcesses(services, service_startup_policy=policy)
    monkeypatch.setattr(manager, "start", controller.start)

    startup = asyncio.create_task(manager.__aenter__())
    await controller.started["first"].wait()
    await asyncio.sleep(0)
    assert not controller.started["second"].is_set()

    controller.ready["first"].set()
    await controller.finished["first"].wait()
    await controller.started["second"].wait()
    controller.ready["second"].set()
    await startup


@pytest.mark.asyncio
async def test_concurrent_start_failure_cancels_waiters_and_cleans_owned_processes(
    monkeypatch,
):
    services = [
        fake_service("chat", free_port(), env={"CUDA_VISIBLE_DEVICES": "0"}),
        fake_service("asr", free_port(), env={"CUDA_VISIBLE_DEVICES": "1"}),
        fake_service("tts", free_port(), env={"CUDA_VISIBLE_DEVICES": "1"}),
    ]
    chat_started = asyncio.Event()
    chat_cancelled = asyncio.Event()
    tts_started = asyncio.Event()
    processes = {
        "chat": FakeProcess(101),
        "asr": FakeProcess(102),
        "tts": FakeProcess(103),
    }
    manager = ServiceProcesses(services, service_startup_policy="gpu_aware")

    async def controlled_start(service: ServiceConfig) -> None:
        manager.started.append((service, processes[service.name]))
        if service.name == "chat":
            chat_started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                chat_cancelled.set()
                raise
            else:
                pass
        elif service.name == "asr":
            raise RuntimeError("asr startup failed")
        else:
            tts_started.set()
        await asyncio.Event().wait()

    killed_groups = []
    monkeypatch.setattr(manager, "start", controlled_start)
    monkeypatch.setattr(
        services_module.os, "killpg", lambda pid, sig: killed_groups.append(pid)
    )

    with pytest.raises(RuntimeError, match="asr startup failed"):
        await manager.__aenter__()

    assert chat_started.is_set()
    assert chat_cancelled.is_set()
    assert not tts_started.is_set()
    assert killed_groups == [101, 102]
    assert processes["chat"].wait_calls == 1
    assert processes["asr"].wait_calls == 1
    assert manager.started == []


@pytest.mark.asyncio
async def test_ready_owned_service_exit_fails_while_another_service_starts(monkeypatch):
    services = [
        fake_service("chat", free_port(), env={"CUDA_VISIBLE_DEVICES": "0"}),
        fake_service("asr", free_port(), env={"CUDA_VISIBLE_DEVICES": "1"}),
    ]
    chat = FakeProcess(201)
    asr = FakeProcess(202)
    chat_ready = asyncio.Event()
    asr_started = asyncio.Event()
    hold_asr = asyncio.Event()
    manager = ServiceProcesses(services, service_startup_policy="gpu_aware")

    async def controlled_start(service: ServiceConfig) -> None:
        if service.name == "chat":
            manager.started.append((service, chat))
            manager.ready_pids.add(chat.pid)
            chat_ready.set()
        else:
            manager.started.append((service, asr))
            asr_started.set()
            await hold_asr.wait()

    monkeypatch.setattr(manager, "start", controlled_start)
    monkeypatch.setattr(services_module.os, "killpg", lambda pid, sig: None)
    startup = asyncio.create_task(manager.__aenter__())
    await chat_ready.wait()
    await asr_started.wait()

    chat.returncode = 7
    await chat.exit_observed.wait()
    with pytest.raises(RuntimeError, match="service 'chat' exited with code 7"):
        await startup
    assert asr.wait_calls == 1
    assert manager.started == []


def test_gpu_resource_sets_resolve_numeric_and_uuid_aliases(monkeypatch):
    class FakeNvml:
        @staticmethod
        def nvmlInit() -> None:
            return None

        @staticmethod
        def nvmlShutdown() -> None:
            return None

        @staticmethod
        def nvmlDeviceGetHandleByIndex(index: int) -> str:
            return f"device-{index}"

        @staticmethod
        def nvmlDeviceGetHandleByUUID(uuid: str) -> str:
            return "device-0" if uuid == "GPU-short" else "device-1"

        @staticmethod
        def nvmlDeviceGetUUID(handle: str) -> str:
            return "GPU-full-0" if handle == "device-0" else "GPU-full-1"

    monkeypatch.setattr(gpu_memory, "try_import_pynvml", lambda: FakeNvml)

    assert gpu_memory.resolve_gpu_resource_sets([[0], ["GPU-short"], [1], [0, 1]]) == [
        frozenset({"uuid:GPU-full-0"}),
        frozenset({"uuid:GPU-full-0"}),
        frozenset({"uuid:GPU-full-1"}),
        frozenset({"uuid:GPU-full-0", "uuid:GPU-full-1"}),
    ]
