# SPDX-License-Identifier: Apache-2.0
"""The services a launch.yaml declares: started by policy, reused, stopped together."""

import asyncio
import os
import socket
import sys
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Literal

import pytest
import yaml

from sglang_omni.config.schema import ServiceConfig
from sglang_omni.serve import model_prefetch
from sglang_omni.serve import services as services_module
from sglang_omni.serve.model_prefetch import (
    ModelSpec,
    service_model_specs,
    should_prefetch,
)
from sglang_omni.serve.services import ServiceProcesses, is_serving
from sglang_omni.utils import gpu_compat

PROFILES = Path(__file__).resolve().parents[3] / "examples/streaming_cascade/profiles"
VISIBILITY_VARIABLES = ("CUDA_VISIBLE_DEVICES", "ZE_AFFINITY_MASK")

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


def pinned_service(
    name: str,
    port: int,
    gpus: str,
    report_path: Path,
    variable: Literal[
        "CUDA_VISIBLE_DEVICES", "ZE_AFFINITY_MASK"
    ] = "CUDA_VISIBLE_DEVICES",
) -> ServiceConfig:
    write_report = f"import os, pathlib; pathlib.Path({str(report_path)!r}).write_text(os.environ[{variable!r}])"
    return ServiceConfig(
        name=name,
        command=[sys.executable, "-c", write_report + FAKE_SERVICE, str(port), "0"],
        port=port,
        env={variable: gpus},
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

    def poll(self) -> int | None:
        if self.returncode is not None:
            self.exit_observed.set()
        else:
            pass
        return self.returncode

    def wait(self, timeout: float | None = None) -> int:
        self.returncode = 0
        return 0


@asynccontextmanager
async def startup_task(
    manager: ServiceProcesses,
) -> AsyncIterator[asyncio.Task[ServiceProcesses]]:
    task = asyncio.create_task(manager.__aenter__())
    try:
        yield task
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


def exiting_service(
    name: str, port: int, code: int, env: dict[str, str] | None = None
) -> ServiceConfig:
    return ServiceConfig(
        name=name,
        command=[sys.executable, "-c", f"import sys; sys.exit({code})"],
        port=port,
        env=env or {},
    )


def is_process_group_alive(pid: int) -> bool:
    try:
        os.killpg(pid, 0)
        return True
    except ProcessLookupError:
        return False


@pytest.fixture(autouse=True)
def fast_polling(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(services_module, "POLL_INTERVAL_S", 0.05)
    monkeypatch.setattr(services_module, "STOP_GRACE_S", 5.0)
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "FASTEST_FIRST")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("ZE_AFFINITY_MASK", raising=False)


@pytest.fixture
def killed_groups(monkeypatch: pytest.MonkeyPatch) -> set[int]:
    pids: set[int] = set()
    monkeypatch.setattr(services_module.os, "killpg", lambda pid, sig: pids.add(pid))
    return pids


@pytest.mark.asyncio
async def test_gpu_aware_services_start_and_stop_together() -> None:
    first = fake_service("a", free_port(), env={"CUDA_VISIBLE_DEVICES": "0"})
    second = fake_service("b", free_port(), env={"CUDA_VISIBLE_DEVICES": "1"})
    async with asyncio.timeout(15):
        async with ServiceProcesses(
            [first, second], service_startup_policy="gpu_aware"
        ) as services:
            assert {service.name for service, _ in services.started} == {"a", "b"}
            assert is_serving(first.port) and is_serving(second.port)
            pids = [process.pid for _, process in services.started]
            next(
                process for service, process in services.started if service.name == "a"
            ).terminate()
            with pytest.raises(RuntimeError, match="'a' exited with code"):
                await services.watch()
        assert not any(is_process_group_alive(pid) for pid in pids)
        assert not is_serving(first.port) and not is_serving(second.port)


@pytest.mark.parametrize(
    ("caller", "pinned", "expected_visible_devices", "device_order"),
    [
        ("2,5", "1", "5", None),
        ("3,4", "-1", "-1", None),
        ("3", "", "", None),
        (None, "1", "1", None),
        ("6,2,7,3,5,0,4,1", "0,1,2,3", "6,2,7,3", "PCI_BUS_ID"),
        ("6,2,7,3,5,0,4,1", "4,5,6,7", "5,0,4,1", "PCI_BUS_ID"),
    ],
)
@pytest.mark.asyncio
async def test_a_service_gpu_indexes_the_callers_visible_devices(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caller: str | None,
    pinned: str,
    expected_visible_devices: str,
    device_order: str | None,
) -> None:
    """Numeric service pins index the caller's list; nonnumeric pins pass through."""
    if caller is None:
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    else:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", caller)
    if device_order is not None:
        monkeypatch.setenv("CUDA_DEVICE_ORDER", device_order)
    else:
        pass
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
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", caller)
    report_path = tmp_path / "gpus"
    message = r"service 'a': GPUs \[1\] need 2 visible devices, but CUDA_VISIBLE_DEVICES only exposes \['3'\]"
    with pytest.raises(ValueError, match=message):
        async with ServiceProcesses(
            [pinned_service("a", free_port(), "1", report_path)],
            service_startup_policy="gpu_aware",
        ):
            pass
    assert not report_path.exists()


@pytest.mark.parametrize(
    ("caller", "pinned", "expected_mask"),
    [
        ("", "1", "1"),
        ("5,2,7", "0", "2"),
        ("5,2,7", "2,1", "7,5"),
    ],
)
@pytest.mark.asyncio
async def test_a_service_xpu_pin_counts_the_callers_cards_in_ascending_order(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caller: str,
    pinned: str,
    expected_mask: str,
) -> None:
    monkeypatch.setenv("ZE_AFFINITY_MASK", caller)
    report_path = tmp_path / "mask"
    async with ServiceProcesses(
        [
            pinned_service(
                "a", free_port(), pinned, report_path, variable="ZE_AFFINITY_MASK"
            )
        ]
    ):
        assert report_path.read_text() == expected_mask


@pytest.mark.parametrize(
    ("caller", "pinned", "message"),
    [
        (None, "", r"service 'a': ZE_AFFINITY_MASK='' must list XPU indexes"),
        (None, "1.1", r"service 'a': ZE_AFFINITY_MASK='1.1' must list XPU indexes"),
        (
            "3",
            "1",
            r"service 'a': GPUs \[1\] need 2 visible devices, but ZE_AFFINITY_MASK only exposes \['3'\]",
        ),
        (
            "1.0",
            "0",
            r"service 'a': the caller's ZE_AFFINITY_MASK='1.0' must list whole XPUs",
        ),
    ],
)
@pytest.mark.asyncio
async def test_an_xpu_pin_level_zero_would_misread_fails_the_start(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caller: str | None,
    pinned: str,
    message: str,
) -> None:
    if caller is not None:
        monkeypatch.setenv("ZE_AFFINITY_MASK", caller)
    else:
        pass
    report_path = tmp_path / "mask"
    with pytest.raises(ValueError, match=message):
        async with ServiceProcesses(
            [
                pinned_service(
                    "a", free_port(), pinned, report_path, variable="ZE_AFFINITY_MASK"
                )
            ]
        ):
            pass
    assert not report_path.exists()


@pytest.mark.parametrize(
    ("caller", "expected_masks"),
    [
        (None, {"chat": "0", "asr": "1", "unpinned": None}),
        ("4,6", {"chat": "4", "asr": "6", "unpinned": "4,6"}),
    ],
)
@pytest.mark.asyncio
async def test_each_service_gets_its_own_xpu_and_the_caller_keeps_its_mask(
    monkeypatch: pytest.MonkeyPatch,
    killed_groups: set[int],
    caller: str | None,
    expected_masks: dict[str, str | None],
) -> None:
    if caller is not None:
        monkeypatch.setenv("ZE_AFFINITY_MASK", caller)
    else:
        pass
    services = [
        fake_service("chat", 9800, env={"ZE_AFFINITY_MASK": "0"}),
        fake_service("asr", 9801, env={"ZE_AFFINITY_MASK": "1"}),
        fake_service("unpinned", 9802),
    ]
    launched_environments: dict[int, dict[str, str]] = {}

    def launch(
        command: list[str], env: dict[str, str], start_new_session: bool
    ) -> FakeProcess:
        port = int(command[3])
        launched_environments[port] = env
        return FakeProcess(port)

    def is_launched(port: int) -> bool:
        return port in launched_environments

    monkeypatch.setattr(services_module.subprocess, "Popen", launch)
    monkeypatch.setattr(services_module, "is_serving", is_launched)
    async with ServiceProcesses(services):
        pass

    assert {
        service.name: launched_environments[service.port].get("ZE_AFFINITY_MASK")
        for service in services
    } == expected_masks
    assert not any(
        "CUDA_VISIBLE_DEVICES" in environment
        for environment in launched_environments.values()
    )
    assert os.environ.get("ZE_AFFINITY_MASK") == caller


@pytest.mark.parametrize(
    "profile_name", sorted(path.parent.name for path in PROFILES.glob("*/launch.yaml"))
)
def test_a_shipped_profile_hands_each_service_only_its_own_pin(
    profile_name: str,
) -> None:
    profile = yaml.safe_load((PROFILES / profile_name / "launch.yaml").read_text())
    services = [
        ServiceConfig.model_validate(service) for service in profile.get("services", [])
    ]
    manager = ServiceProcesses(services)
    for service in services:
        environment = manager.service_environment(service)
        assert {
            variable: environment.get(variable) for variable in VISIBILITY_VARIABLES
        } == {variable: service.env.get(variable) for variable in VISIBILITY_VARIABLES}


@pytest.mark.parametrize("policy", ["sequential", "gpu_aware"])
@pytest.mark.asyncio
async def test_a_reused_service_is_not_held_to_the_callers_devices(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    policy: Literal["sequential", "gpu_aware"],
) -> None:
    port = free_port()
    async with ServiceProcesses([fake_service("a", port)]):
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")
        reused = pinned_service("a", port, "1", tmp_path / "gpus")
        async with ServiceProcesses(
            [reused], service_startup_policy=policy
        ) as services:
            assert services.started == []
        monkeypatch.setenv("SGLANG_OMNI_REQUIRE_FRESH_SERVICES", "1")
        with pytest.raises(RuntimeError, match=f"Cannot start .* on :{port}"):
            async with ServiceProcesses([reused], service_startup_policy=policy):
                pytest.fail("calibration reused an unrelated service")
        assert is_serving(port)


@pytest.mark.asyncio
async def test_a_warming_listener_cannot_pass_as_a_fresh_service(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    port = free_port()
    async with ServiceProcesses([fake_service("warming", port)]):
        monkeypatch.setenv("SGLANG_OMNI_REQUIRE_FRESH_SERVICES", "1")
        readiness = iter([False, True])
        monkeypatch.setattr(
            services_module, "is_serving", lambda port: next(readiness, True)
        )
        with pytest.raises(RuntimeError, match=f"Cannot start .* on :{port}"):
            async with ServiceProcesses([fake_service("new", port, delay_s=3)]):
                pytest.fail("accepted a warming listener before the new child bound")


@pytest.mark.asyncio
async def test_a_listener_started_after_the_port_probe_is_not_our_child(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    port = free_port()
    monkeypatch.setenv("SGLANG_OMNI_REQUIRE_FRESH_SERVICES", "1")
    # Fresh launches can wait past the usual service deadline for graph capture.
    monkeypatch.setattr(services_module, "READY_TIMEOUT_S", 0)
    monkeypatch.setenv("SGLANG_OMNI_STARTUP_TIMEOUT", "1500")
    loading = ServiceProcesses([fake_service("loading", port, delay_s=30)])
    try:
        async with asyncio.timeout(10), startup_task(loading) as startup:
            while not loading.started:
                await asyncio.sleep(0)
            async with ServiceProcesses([fake_service("second", port)]):
                with pytest.raises(RuntimeError, match="loading.*does not own"):
                    await startup
                assert is_serving(port)
    finally:
        await loading.stop()


@pytest.mark.asyncio
async def test_a_service_already_serving_is_reused_not_started() -> None:
    port = free_port()
    async with asyncio.timeout(15):
        async with ServiceProcesses(
            [fake_service("a", port, env={"CUDA_VISIBLE_DEVICES": "0"})]
        ):
            async with ServiceProcesses([fake_service("a", port)]) as services:
                assert services.started == []
            assert is_serving(port)
            initializing = fake_service(
                "initializing", free_port(), 5, env={"CUDA_VISIBLE_DEVICES": "1"}
            )
            broken = exiting_service(
                "broken", free_port(), 3, env={"CUDA_VISIBLE_DEVICES": "2"}
            )
            failed_startup = ServiceProcesses(
                [
                    fake_service("a", port, env={"CUDA_VISIBLE_DEVICES": "0"}),
                    initializing,
                    broken,
                ],
                service_startup_policy="gpu_aware",
            )
            with pytest.raises(
                RuntimeError, match="'broken' exited with code 3 before"
            ):
                await failed_startup.__aenter__()
            assert is_serving(port)
            assert not is_serving(initializing.port)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("device_sets", "predecessor", "unrelated"),
    [
        (["0", "1", "1"], "b", "a"),
        (["0,1", "2", "1"], "a", "b"),
    ],
)
async def test_gpu_aware_startup_waits_only_for_overlapping_predecessors(
    monkeypatch: pytest.MonkeyPatch,
    device_sets: list[str],
    predecessor: str,
    unrelated: str,
) -> None:
    services = [
        fake_service(name, 9000 + index, env={"CUDA_VISIBLE_DEVICES": devices})
        for index, (name, devices) in enumerate(zip(("a", "b", "c"), device_sets))
    ]
    controller = ControlledStartup([service.name for service in services])
    manager = ServiceProcesses(services, service_startup_policy="gpu_aware")
    monkeypatch.setattr(manager, "start", controller.start)

    async with asyncio.timeout(5):
        async with startup_task(manager) as startup:
            await asyncio.gather(
                controller.started["a"].wait(), controller.started["b"].wait()
            )
            assert not controller.started["c"].is_set()

            controller.ready[predecessor].set()
            await controller.started["c"].wait()
            assert not controller.ready[unrelated].is_set()

            controller.ready["c"].set()
            await controller.finished["c"].wait()
            assert not startup.done()
            controller.ready[unrelated].set()
            await startup


@pytest.mark.asyncio
async def test_gpu_aware_startup_waits_for_all_overlapping_predecessors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    services = [
        fake_service("a", 9600, env={"CUDA_VISIBLE_DEVICES": "0,1"}),
        fake_service("b", 9601, env={"CUDA_VISIBLE_DEVICES": "2,3"}),
        fake_service("c", 9602, env={"CUDA_VISIBLE_DEVICES": "1,2"}),
    ]
    manager = ServiceProcesses(services, service_startup_policy="gpu_aware")
    controller = ControlledStartup([service.name for service in services])
    monkeypatch.setattr(manager, "start", controller.start)

    assert manager.startup_dependencies() == [[], [], [0, 1]]
    async with asyncio.timeout(5):
        async with startup_task(manager) as startup:
            await asyncio.gather(
                controller.started["a"].wait(), controller.started["b"].wait()
            )
            assert not controller.started["c"].is_set()

            controller.ready["a"].set()
            await controller.finished["a"].wait()
            await asyncio.sleep(0)
            assert not controller.started["c"].is_set()
            assert not controller.finished["b"].is_set()

            controller.ready["b"].set()
            await controller.finished["b"].wait()
            await controller.started["c"].wait()
            assert not startup.done()

            controller.ready["c"].set()
            await controller.finished["c"].wait()
            await startup


@pytest.mark.parametrize(
    ("policy", "inherited", "placements", "independent"),
    [
        (None, {}, (("0", None), ("1", None)), False),
        ("gpu_aware", {}, (("0", None), ("1", None)), True),
        ("gpu_aware", {}, (("0", None), ("0", None)), False),
        ("gpu_aware", {}, (("0", None), (None, None)), False),
        ("gpu_aware", {}, (("0", None), ("GPU-abcd", None)), False),
        ("gpu_aware", {}, (("0", None), ("MIG-GPU-abcd/1/0", None)), False),
        ("gpu_aware", {}, (("0,,1", None), ("2", None)), False),
        ("gpu_aware", {}, (("0", None), ("", None)), False),
        (
            "gpu_aware",
            {"CUDA_VISIBLE_DEVICES": ""},
            (("0", None), ("1", None)),
            False,
        ),
        (
            "gpu_aware",
            {"CUDA_VISIBLE_DEVICES": "2,,5"},
            (("0", None), ("1", None)),
            False,
        ),
        (
            "gpu_aware",
            {"CUDA_VISIBLE_DEVICES": "0,-1,1"},
            (("0", None), ("2", None)),
            False,
        ),
        ("gpu_aware", {}, (("-1", None), ("1", None)), False),
        ("gpu_aware", {}, (("0", "FASTEST_FIRST"), ("1", "PCI_BUS_ID")), False),
        ("gpu_aware", {}, (("0", "OTHER"), ("1", "OTHER")), False),
        (
            "gpu_aware",
            {"CUDA_VISIBLE_DEVICES": "2,5", "CUDA_DEVICE_ORDER": "PCI_BUS_ID"},
            (("0", None), ("1", None)),
            True,
        ),
        (
            "gpu_aware",
            {"CUDA_VISIBLE_DEVICES": "2,5", "CUDA_DEVICE_ORDER": "PCI_BUS_ID"},
            (("0", "FASTEST_FIRST"), ("1", None)),
            False,
        ),
        (
            "gpu_aware",
            {"CUDA_VISIBLE_DEVICES": "2,5"},
            (("0", None), ("1", None)),
            True,
        ),
        (
            "gpu_aware",
            {"CUDA_VISIBLE_DEVICES": "2,5"},
            (("1", None), (None, None)),
            False,
        ),
        (
            "gpu_aware",
            {"CUDA_VISIBLE_DEVICES": "2,5"},
            (("0,1", None), ("1", None)),
            False,
        ),
        (
            "gpu_aware",
            {
                "CUDA_VISIBLE_DEVICES": "6,2,7,3,5,0,4,1",
                "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            },
            (("0,1,2,3", None), ("4,5,6,7", None)),
            True,
        ),
        (
            "gpu_aware",
            {"CUDA_VISIBLE_DEVICES": "GPU-a,GPU-b"},
            (("0", None), ("1", None)),
            False,
        ),
        (
            "gpu_aware",
            {"CUDA_VISIBLE_DEVICES": "3"},
            (("1", None), ("0", None)),
            False,
        ),
    ],
)
def test_gpu_placement_compatibility_falls_back_to_yaml_order(
    monkeypatch: pytest.MonkeyPatch,
    policy: Literal["gpu_aware"] | None,
    inherited: dict[str, str],
    placements: tuple[tuple[str | None, str | None], ...],
    independent: bool,
) -> None:
    keys = ("CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER")
    for key in keys:
        monkeypatch.delenv(key, raising=False)
    for key, value in inherited.items():
        monkeypatch.setenv(key, value)
    services = [
        fake_service(
            f"service-{index}",
            9100 + index,
            env={
                key: value for key, value in zip(keys, placement) if value is not None
            },
        )
        for index, placement in enumerate(placements)
    ]
    if policy is None:
        manager = ServiceProcesses(services)
    else:
        manager = ServiceProcesses(services, service_startup_policy=policy)
    dependencies = manager.startup_dependencies()
    assert dependencies == ([[], []] if independent else [[], [0]])


@pytest.mark.asyncio
async def test_startup_failure_propagates_through_transitive_dependencies(
    monkeypatch: pytest.MonkeyPatch, killed_groups: set[int]
) -> None:
    services = [
        fake_service("a", 9200, env={"CUDA_VISIBLE_DEVICES": "0"}),
        fake_service("b", 9201, env={"CUDA_VISIBLE_DEVICES": "0,1"}),
        fake_service("c", 9202, env={"CUDA_VISIBLE_DEVICES": "1"}),
        fake_service("d", 9203, env={"CUDA_VISIBLE_DEVICES": "2"}),
    ]
    d_started = asyncio.Event()
    d_cancelled = asyncio.Event()
    processes = {"a": FakeProcess(101), "d": FakeProcess(104)}
    manager = ServiceProcesses(services, service_startup_policy="gpu_aware")
    started_names: list[str] = []

    async def controlled_start(service: ServiceConfig) -> None:
        started_names.append(service.name)
        if service.name == "a":
            manager.started.append((service, processes["a"]))
            await d_started.wait()
            raise RuntimeError("a startup failed")
        elif service.name == "d":
            manager.started.append((service, processes["d"]))
            d_started.set()
            try:
                await asyncio.Event().wait()
            finally:
                d_cancelled.set()
        else:
            raise AssertionError(f"dependent service {service.name} started")

    monkeypatch.setattr(manager, "start", controlled_start)
    async with asyncio.timeout(5):
        async with startup_task(manager) as startup:
            await d_started.wait()
            with pytest.raises(RuntimeError, match="a startup failed"):
                await startup
            assert d_cancelled.is_set()
            assert killed_groups == {101, 104}
            assert manager.started == []
            assert sorted(started_names) == ["a", "d"]


@pytest.mark.asyncio
async def test_ready_owned_service_exit_fails_while_another_service_starts(
    monkeypatch: pytest.MonkeyPatch, killed_groups: set[int]
) -> None:
    services = [
        fake_service("chat", 9300, env={"CUDA_VISIBLE_DEVICES": "0"}),
        fake_service("asr", 9301, env={"CUDA_VISIBLE_DEVICES": "1"}),
    ]
    chat = FakeProcess(201)
    asr = FakeProcess(202)
    asr_started = asyncio.Event()
    manager = ServiceProcesses(services, service_startup_policy="gpu_aware")

    async def controlled_start(service: ServiceConfig) -> None:
        if service.name == "chat":
            manager.started.append((service, chat))
            manager.ready_processes.add(chat)
        else:
            manager.started.append((service, asr))
            asr_started.set()
            await asyncio.Event().wait()

    monkeypatch.setattr(manager, "start", controlled_start)
    async with asyncio.timeout(5):
        async with startup_task(manager) as startup:
            await asr_started.wait()
            chat.returncode = 7
            await chat.exit_observed.wait()
            with pytest.raises(RuntimeError, match="service 'chat' exited with code 7"):
                await startup
            assert killed_groups == {202}
            assert manager.started == []


@pytest.mark.asyncio
async def test_cancellation_during_startup_finalization_cleans_owned_processes(
    monkeypatch: pytest.MonkeyPatch, killed_groups: set[int]
) -> None:
    services = [
        fake_service("a", 9400, env={"CUDA_VISIBLE_DEVICES": "0"}),
        fake_service("b", 9401, env={"CUDA_VISIBLE_DEVICES": "1"}),
    ]
    processes = {"a": FakeProcess(301), "b": FakeProcess(302)}
    watcher_finalizing = asyncio.Event()
    release_watcher = asyncio.Event()
    watcher_finished = asyncio.Event()
    manager = ServiceProcesses(services, service_startup_policy="gpu_aware")

    async def controlled_start(service: ServiceConfig) -> None:
        process = processes[service.name]
        manager.started.append((service, process))
        manager.ready_processes.add(process)

    async def blocked_watcher() -> None:
        try:
            await asyncio.Event().wait()
        finally:
            watcher_finalizing.set()
            try:
                await release_watcher.wait()
            finally:
                watcher_finished.set()

    monkeypatch.setattr(manager, "start", controlled_start)
    monkeypatch.setattr(manager, "watch", blocked_watcher)
    async with asyncio.timeout(5):
        async with startup_task(manager) as startup:
            try:
                await watcher_finalizing.wait()
                assert manager.ready_processes == {
                    processes["a"],
                    processes["b"],
                }
                assert not startup.done()
                startup.cancel()
                release_watcher.set()
                with pytest.raises(asyncio.CancelledError):
                    await startup
                assert watcher_finished.is_set()
                assert killed_groups == {301, 302}
                assert manager.started == []
                assert manager.ready_processes == set()
            finally:
                release_watcher.set()


@pytest.mark.asyncio
async def test_start_rejects_process_exit_after_ready_probe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = fake_service("exited", 9500)
    process = FakeProcess(401)
    process.returncode = 4
    manager = ServiceProcesses([service])
    probes = iter((False, True))
    monkeypatch.setattr(services_module, "is_serving", lambda port: next(probes))
    monkeypatch.setattr(
        services_module.subprocess, "Popen", lambda *args, **kwargs: process
    )

    with pytest.raises(RuntimeError, match="'exited' exited with code 4 before"):
        await asyncio.wait_for(manager.start(service), timeout=5)
    assert process not in manager.ready_processes
    await manager.stop()
    assert manager.started == []


@pytest.mark.asyncio
async def test_service_processes_records_and_logs_sequential_startup_timings(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    killed_groups: set[int],
) -> None:
    services = [
        fake_service("reused", 9600, env={"CUDA_VISIBLE_DEVICES": "0"}),
        fake_service("fresh", 9601, env={"CUDA_VISIBLE_DEVICES": "1"}),
    ]
    # An enclosing launch deadline must not change normal service readiness.
    monkeypatch.delenv("SGLANG_OMNI_REQUIRE_FRESH_SERVICES", raising=False)
    monkeypatch.setenv("SGLANG_OMNI_STARTUP_TIMEOUT", "1")
    poll_counts = {9600: 0, 9601: 0}
    current_seconds = [10.0]

    def probe_port(port: int) -> bool:
        poll_counts[port] += 1
        if port == 9600:
            current_seconds[0] += 0.4
            return True
        else:
            if poll_counts[port] == 1:
                return False
            elif poll_counts[port] == 2:
                current_seconds[0] += 5.0
                return False
            else:
                current_seconds[0] += 7.5
                return True

    process = FakeProcess(501)
    monkeypatch.setattr(services_module, "is_serving", probe_port)
    monkeypatch.setattr(
        services_module.subprocess, "Popen", lambda *args, **kwargs: process
    )
    monkeypatch.setattr(
        services_module, "time", SimpleNamespace(monotonic=lambda: current_seconds[0])
    )
    caplog.set_level("INFO", logger=services_module.__name__)

    async with asyncio.timeout(5):
        async with ServiceProcesses(
            services, service_startup_policy="sequential"
        ) as manager:
            startup_timings = manager.startup_timings
            startup_elapsed_seconds = manager.startup_elapsed_seconds

    assert 501 in killed_groups, "started service process group is stopped on exit"
    assert set(startup_timings) == {
        "reused",
        "fresh",
    }, "every declared service records a startup timing entry"
    assert startup_timings["reused"].status == "reused"
    assert startup_timings["reused"].port == 9600
    assert startup_timings["reused"].elapsed_seconds == pytest.approx(0.4)
    assert startup_timings["fresh"].status == "started"
    assert startup_timings["fresh"].port == 9601
    assert startup_timings["fresh"].elapsed_seconds == pytest.approx(12.5)
    assert startup_elapsed_seconds == pytest.approx(12.9)
    messages = [record.getMessage() for record in caplog.records]
    assert any(
        "service 'reused' already serving on :9600 in 0.40 s" in message
        for message in messages
    ), "reused service log includes readiness duration"
    assert any(
        "service 'fresh' serving on :9601 in 12.50 s" in message for message in messages
    ), "started service log includes readiness duration"
    assert any(
        "services startup summary (policy=sequential, total=12.90 s): reused=0.40 s (reused), fresh=12.50 s"
        in message
        for message in messages
    ), "summary log includes total and per-service sequential breakdown"


@pytest.mark.asyncio
async def test_service_processes_summary_preserves_declaration_order_under_gpu_aware_overlap(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    first = fake_service("first", 9700, env={"CUDA_VISIBLE_DEVICES": "0"})
    second = fake_service("second", 9701, env={"CUDA_VISIBLE_DEVICES": "1"})
    manager = ServiceProcesses([first, second], service_startup_policy="gpu_aware")
    second_finished = asyncio.Event()

    async def controlled_start(service: ServiceConfig) -> None:
        if service is first:
            await second_finished.wait()
        else:
            pass
        manager.startup_timings[service.name] = services_module.ServiceStartupTiming(
            name=service.name,
            port=service.port,
            status="started",
            elapsed_seconds=2.0 if service is first else 1.0,
        )
        if service is second:
            second_finished.set()
        else:
            pass

    monkeypatch.setattr(manager, "start", controlled_start)
    caplog.set_level("INFO", logger=services_module.__name__)

    async with asyncio.timeout(5):
        async with manager:
            assert list(manager.startup_timings) == ["second", "first"]

    assert (
        f"services startup summary (policy=gpu_aware, total={manager.startup_elapsed_seconds:.2f} s): "
        "first=2.00 s, second=1.00 s"
    ) in caplog.messages


@pytest.mark.parametrize(
    ("parent_jit_directory", "service_overrides", "expected_jit_directory"),
    [
        ("parent/jit", {}, "parent/jit"),
        ("", {}, "child/jit"),
        ("parent/jit", {"SGLANG_JIT_CACHE_DIR": "custom"}, "custom"),
    ],
)
def test_service_root_change_replaces_only_the_omni_jit_default(
    monkeypatch: pytest.MonkeyPatch,
    parent_jit_directory: str,
    service_overrides: dict[str, str],
    expected_jit_directory: str,
) -> None:
    monkeypatch.setattr(gpu_compat, "DEFAULTED_JIT_CACHE_DIR", None)
    monkeypatch.setenv("SGLANG_CACHE_DIR", "parent")
    monkeypatch.setenv("SGLANG_JIT_CACHE_DIR", parent_jit_directory)
    monkeypatch.setenv("FLASHINFER_WORKSPACE_BASE", "parent")
    gpu_compat.apply_sglang_jit_cache_env(os.environ)
    service = fake_service(
        "child", 9600, env={"SGLANG_CACHE_DIR": "child", **service_overrides}
    )

    environment = ServiceProcesses([service]).service_environment(service)

    assert os.environ["SGLANG_JIT_CACHE_DIR"] == "parent/jit"
    assert environment["SGLANG_JIT_CACHE_DIR"] == expected_jit_directory
    assert environment["FLASHINFER_WORKSPACE_BASE"] == "parent"


class ControlledDownloads:
    """Stands in for the Hub: each model's download blocks until released."""

    def __init__(self, failing_repo_ids: frozenset[str] = frozenset()) -> None:
        self.failing_repo_ids = failing_repo_ids
        self.lock = threading.Lock()
        self.calls: list[ModelSpec] = []
        self.started = threading.Condition(self.lock)
        self.released: dict[str, threading.Event] = {}

    def release(self, repo_id: str) -> None:
        with self.lock:
            self.released.setdefault(repo_id, threading.Event()).set()

    def wait_started(self, count: int) -> None:
        with self.started:
            self.started.wait_for(lambda: len(self.calls) >= count)

    def __call__(self, spec: ModelSpec) -> None:
        with self.started:
            self.calls.append(spec)
            release = self.released.setdefault(spec.repo_id, threading.Event())
            self.started.notify_all()
        release.wait()
        if spec.repo_id in self.failing_repo_ids:
            raise OSError(f"cannot reach the Hub for {spec.repo_id}")
        else:
            pass


@pytest.fixture
def downloads(monkeypatch: pytest.MonkeyPatch) -> ControlledDownloads:
    for key in (model_prefetch.PREFETCH_ENV, "HF_HUB_OFFLINE"):
        monkeypatch.delenv(key, raising=False)
    controlled = ControlledDownloads()
    monkeypatch.setattr(model_prefetch, "prefetch_model", controlled)
    return controlled


def model_service(
    name: str,
    port: int,
    model_arguments: list[str],
    gpus: str | None = None,
    delay_s: float = 0.0,
) -> ServiceConfig:
    service = fake_service(
        name,
        port,
        delay_s,
        env={} if gpus is None else {"CUDA_VISIBLE_DEVICES": gpus},
    )
    return service.model_copy(update={"command": service.command + model_arguments})


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        (
            ["sgl-omni", "serve", "--model-path", "org/asr", "--port", "8002"],
            [ModelSpec(repo_id="org/asr", revision=None)],
        ),
        (
            ["serve", "--revision=abc", "--model-path=org/chat"],
            [ModelSpec(repo_id="org/chat", revision="abc")],
        ),
        (
            [
                "launch_server",
                "--model-path",
                "org/target",
                "--revision",
                "r1",
                "--speculative-draft-model-path",
                "org/draft",
                "--speculative-draft-model-revision",
                "r2",
            ],
            [
                ModelSpec(repo_id="org/target", revision="r1"),
                ModelSpec(repo_id="org/draft", revision="r2"),
            ],
        ),
        (
            ["sgl-omni", "serve", "org/positional", "--revision", "abc"],
            [ModelSpec(repo_id="org/positional", revision="abc")],
        ),
        (
            ["sgl-omni", "serve", "--model-path", "org/pinned@abc"],
            [ModelSpec(repo_id="org/pinned", revision="abc")],
        ),
        (["bash", "chat_service.sh", "serve", "--port", "8000"], []),
        (["serve", "--model-path"], []),
    ],
)
def test_service_model_specs_reads_model_and_draft_from_the_command(
    command: list[str], expected: list[ModelSpec]
) -> None:
    assert service_model_specs(command) == expected


def test_a_local_model_folder_is_not_downloaded(tmp_path: Path) -> None:
    assert service_model_specs(["serve", "--model-path", str(tmp_path)]) == []


@pytest.mark.parametrize(
    ("launcher_env", "service_env", "expected"),
    [
        ({}, {}, True),
        ({"SGLANG_OMNI_PREFETCH_SERVICE_MODELS": "0"}, {}, False),
        ({"HF_HUB_OFFLINE": "1"}, {}, False),
        ({}, {"HF_HUB_OFFLINE": "true"}, False),
        ({}, {"HF_HOME": "/elsewhere"}, False),
        ({}, {"HF_TOKEN": "service-token"}, False),
    ],
)
def test_should_prefetch_leaves_offline_opted_out_and_own_hub_services_alone(
    monkeypatch: pytest.MonkeyPatch,
    launcher_env: dict[str, str],
    service_env: dict[str, str],
    expected: bool,
) -> None:
    for key in (model_prefetch.PREFETCH_ENV, "HF_HUB_OFFLINE"):
        monkeypatch.delenv(key, raising=False)
    for key, value in launcher_env.items():
        monkeypatch.setenv(key, value)
    service = ServiceConfig(
        name="a", command=["serve", "--model-path", "org/a"], port=1, env=service_env
    )
    assert should_prefetch(service) is expected


@pytest.mark.asyncio
async def test_services_on_separate_gpus_download_together_and_wait_only_for_their_own(
    downloads: ControlledDownloads,
) -> None:
    """A service on its own GPU starts once its own model is in, not after the others."""
    slow = model_service("slow", free_port(), ["--model-path", "org/slow"], "0")
    fast = model_service("fast", free_port(), ["--model-path", "org/fast"], "1")
    manager = ServiceProcesses([slow, fast], service_startup_policy="gpu_aware")
    async with asyncio.timeout(15):
        async with startup_task(manager) as startup:
            await asyncio.to_thread(downloads.wait_started, 2)
            downloads.release("org/fast")
            while not is_serving(fast.port):
                await asyncio.sleep(0.05)
            assert [service.name for service, _ in manager.started] == ["fast"]
            downloads.release("org/slow")
            await startup
        await manager.stop()
    assert not is_serving(slow.port) and not is_serving(fast.port)


@pytest.mark.asyncio
async def test_sequential_services_download_in_order_ahead_of_their_startup(
    downloads: ControlledDownloads,
) -> None:
    """A later service downloads while an earlier one loads, never in parallel."""
    first = model_service(
        "first", free_port(), ["--model-path", "org/first"], delay_s=30
    )
    second = model_service("second", free_port(), ["--model-path", "org/second"])
    manager = ServiceProcesses([first, second])
    async with asyncio.timeout(15):
        async with startup_task(manager) as startup:
            await asyncio.to_thread(downloads.wait_started, 1)
            assert downloads.calls == [ModelSpec(repo_id="org/first", revision=None)]
            downloads.release("org/first")
            await asyncio.to_thread(downloads.wait_started, 2)
            assert "first" not in manager.startup_timings
            downloads.release("org/second")
            startup.cancel()
            await asyncio.gather(startup, return_exceptions=True)
        await manager.stop()


@pytest.mark.asyncio
async def test_a_failed_prefetch_still_starts_the_service(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A prefetch error must not make startup worse than downloading in the service."""
    for key in (model_prefetch.PREFETCH_ENV, "HF_HUB_OFFLINE"):
        monkeypatch.delenv(key, raising=False)
    failing = ControlledDownloads(failing_repo_ids=frozenset({"org/missing"}))
    failing.release("org/missing")
    monkeypatch.setattr(model_prefetch, "prefetch_model", failing)
    service = model_service("a", free_port(), ["--model-path", "org/missing"])
    async with asyncio.timeout(15):
        async with ServiceProcesses([service]) as services:
            assert [name.name for name, _ in services.started] == ["a"]
            assert is_serving(service.port)


@pytest.mark.asyncio
async def test_services_sharing_a_model_download_it_once(
    downloads: ControlledDownloads,
) -> None:
    pinned = ["--model-path", "org/shared", "--revision", "abc"]
    first = model_service("first", free_port(), pinned)
    second = model_service("second", free_port(), pinned)
    downloads.release("org/shared")
    async with asyncio.timeout(15):
        async with ServiceProcesses([first, second]):
            assert downloads.calls == [ModelSpec(repo_id="org/shared", revision="abc")]


@pytest.mark.asyncio
async def test_a_reused_service_does_not_wait_for_its_download(
    downloads: ControlledDownloads,
) -> None:
    port = free_port()
    async with asyncio.timeout(15):
        async with ServiceProcesses([fake_service("a", port)]):
            reused = model_service("a", port, ["--model-path", "org/never-released"])
            async with ServiceProcesses([reused]) as services:
                assert services.startup_timings["a"].status == "reused"
