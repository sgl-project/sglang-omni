# SPDX-License-Identifier: Apache-2.0
"""Start the services a pipeline depends on and stop them with it."""

import asyncio
import logging
import os
import signal
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Literal

from sglang_omni.config.schema import ServiceConfig
from sglang_omni.utils.gpu_memory import narrow_visible_devices

logger = logging.getLogger(__name__)

READY_PATH = "/v1/models"
READY_TIMEOUT_S = 600.0
POLL_INTERVAL_S = 1.0
STOP_GRACE_S = 15.0
PROC_ROOT = Path("/proc")
LISTEN_STATE = "0A"


def is_serving(port: int) -> bool:
    try:
        with urllib.request.urlopen(
            f"http://127.0.0.1:{port}{READY_PATH}", timeout=2
        ) as response:
            return response.status == 200
    except (urllib.error.URLError, TimeoutError):
        return False


def foreign_listener(port: int) -> str | None:
    """Name who serves a port, unless a process of this user that the launcher can see does.

    Where the kernel lists no socket owners, the owner is unknown and the result is None.
    """
    socket_tables = [
        table
        for table in (PROC_ROOT / "net" / "tcp", PROC_ROOT / "net" / "tcp6")
        if table.exists()
    ]
    if not socket_tables:
        return None
    else:
        pass
    user_id_by_socket_inode: dict[str, int] = {}
    for table in socket_tables:
        for row in table.read_text().splitlines()[1:]:
            columns = row.split()
            local_port = int(columns[1].rpartition(":")[2], 16)
            if columns[3] == LISTEN_STATE and local_port == port:
                user_id_by_socket_inode[columns[9]] = int(columns[7])
            else:
                pass
    foreign_user_ids = set(user_id_by_socket_inode.values()) - {os.geteuid()}
    if foreign_user_ids:
        return f"uid {min(foreign_user_ids)}"
    else:
        pass
    # note (wenyao): Another user's descriptors are unreadable, and a process or a descriptor can go away during the scan.
    visible_descriptor_links: set[str] = set()
    for process_directory in PROC_ROOT.glob("[0-9]*"):
        try:
            descriptors = list((process_directory / "fd").iterdir())
        except OSError:
            descriptors = []
        for descriptor in descriptors:
            try:
                visible_descriptor_links.add(os.readlink(descriptor))
            except OSError:
                pass
    if user_id_by_socket_inode and all(
        f"socket:[{inode}]" in visible_descriptor_links
        for inode in user_id_by_socket_inode
    ):
        return None
    else:
        return "a process this launcher cannot see"


class ServiceProcesses:
    """A pipeline's services, started by policy and stopped together."""

    def __init__(
        self,
        services: list[ServiceConfig],
        service_startup_policy: Literal["sequential", "gpu_aware"] = "sequential",
    ) -> None:
        self.services = services
        self.service_startup_policy = service_startup_policy
        self.started: list[tuple[ServiceConfig, subprocess.Popen[bytes]]] = []
        self.ready_processes: set[subprocess.Popen[bytes]] = set()

    async def __aenter__(self) -> "ServiceProcesses":
        if not self.services:
            return self
        else:
            pass

        dependencies = self.startup_dependencies()
        tasks: list[asyncio.Task[None]] = []
        for service_index, service in enumerate(self.services):
            predecessors = [tasks[index] for index in dependencies[service_index]]
            tasks.append(asyncio.create_task(self.start_after(service, predecessors)))
        all_ready = asyncio.gather(*tasks)
        watcher = asyncio.create_task(self.watch())
        try:
            done, _ = await asyncio.wait(
                {all_ready, watcher}, return_when=asyncio.FIRST_COMPLETED
            )
            if watcher in done:
                watcher.result()
                raise RuntimeError("service watcher stopped during startup")
            else:
                pass

            await all_ready
            watcher.cancel()
            await asyncio.gather(watcher, return_exceptions=True)
            if not watcher.cancelled():
                watcher.result()
                raise RuntimeError("service watcher stopped during startup")
            else:
                pass
            self.check_ready_processes()
            return self
        except BaseException:
            for task in tasks:
                task.cancel()
            watcher.cancel()
            await asyncio.gather(*tasks, all_ready, watcher, return_exceptions=True)
            await self.stop()
            raise

    async def start_after(
        self, service: ServiceConfig, predecessors: list[asyncio.Task[None]]
    ) -> None:
        for predecessor in predecessors:
            await predecessor
        await self.start(service)

    def service_environment(self, service: ServiceConfig) -> dict[str, str]:
        environment = {**os.environ, **service.env}
        pinned_devices = [
            device.strip()
            for device in service.env.get("CUDA_VISIBLE_DEVICES", "").split(",")
        ]
        # note(chenye): Numeric pins index the caller's visible-device list; other
        # values pass through.
        if all(device.isdecimal() for device in pinned_devices):
            try:
                environment["CUDA_VISIBLE_DEVICES"] = narrow_visible_devices(
                    os.environ.get("CUDA_VISIBLE_DEVICES"),
                    [int(device) for device in pinned_devices],
                    "CUDA_VISIBLE_DEVICES",
                )
            except ValueError as error:
                raise ValueError(f"service {service.name!r}: {error}") from error
        else:
            pass
        return environment

    def startup_dependencies(self) -> list[list[int]]:
        sequential = [
            [service_index - 1] if service_index else []
            for service_index in range(len(self.services))
        ]
        if self.service_startup_policy == "sequential":
            return sequential
        else:
            pass
        caller_visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        if caller_visible is not None and not all(
            device.isascii() and device.isdecimal()
            for device in map(str.strip, caller_visible.split(","))
        ):
            return sequential
        else:
            pass

        def service_placement(
            service: ServiceConfig,
        ) -> tuple[str, frozenset[int]] | None:
            try:
                effective_env = self.service_environment(service)
            except ValueError:
                return None
            else:
                pass
            device_order = effective_env.get("CUDA_DEVICE_ORDER", "FASTEST_FIRST")
            if device_order not in ("FASTEST_FIRST", "PCI_BUS_ID"):
                return None
            else:
                pass
            visible_devices = effective_env.get("CUDA_VISIBLE_DEVICES")
            if not visible_devices:
                return None
            else:
                pass
            device_ids: list[int] = []
            for value in visible_devices.split(","):
                value = value.strip()
                if not value or not value.isascii() or not value.isdecimal():
                    return None
                else:
                    pass
                device_ids.append(int(value))
            return device_order, frozenset(device_ids)

        placements: list[frozenset[int]] = []
        common_device_order: str | None = None
        for service in self.services:
            placement = service_placement(service)
            if placement is None:
                return sequential
            else:
                pass
            device_order, resources = placement
            if common_device_order is not None and device_order != common_device_order:
                return sequential
            else:
                pass
            common_device_order = device_order
            placements.append(resources)

        return [
            [earlier for earlier in range(index) if resources & placements[earlier]]
            for index, resources in enumerate(placements)
        ]

    async def __aexit__(self, *exc_info: object) -> None:
        await self.stop()

    async def start(self, service: ServiceConfig) -> None:
        if await asyncio.to_thread(is_serving, service.port):
            stranger = await asyncio.to_thread(foreign_listener, service.port)
            if stranger is not None:
                raise RuntimeError(
                    f"service {service.name!r}: :{service.port} is already served by {stranger}, and a launch reuses only this user's own services; give the profile other ports, or remove the entry from services to use that one"
                )
            else:
                pass
            logger.info("service %r already serving on :%d", service.name, service.port)
            return
        else:
            pass
        environment = self.service_environment(service)
        logger.info(
            f"starting service {service.name!r} with CUDA_VISIBLE_DEVICES={environment.get('CUDA_VISIBLE_DEVICES', 'unset')}: {' '.join(service.command)}"
        )
        process = subprocess.Popen(
            service.command,
            env=environment,
            start_new_session=True,
        )
        self.started.append((service, process))
        deadline = time.monotonic() + READY_TIMEOUT_S
        while True:
            ready = await asyncio.to_thread(is_serving, service.port)
            if process.poll() is not None:
                raise RuntimeError(
                    f"service {service.name!r} exited with code {process.returncode} before :{service.port} answered"
                )
            else:
                pass
            if ready:
                break
            else:
                pass
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"service {service.name!r} did not answer on :{service.port} within {READY_TIMEOUT_S:g} s"
                )
            else:
                await asyncio.sleep(POLL_INTERVAL_S)
        self.ready_processes.add(process)
        logger.info("service %r serving on :%d", service.name, service.port)

    def check_ready_processes(self) -> None:
        for service, process in self.started:
            if process in self.ready_processes and process.poll() is not None:
                raise RuntimeError(
                    f"service {service.name!r} exited with code {process.returncode}"
                )
            else:
                pass

    async def watch(self) -> None:
        while True:
            self.check_ready_processes()
            await asyncio.sleep(POLL_INTERVAL_S)

    async def stop(self) -> None:
        for service, process in self.started:
            if process.poll() is None:
                logger.info("stopping service %r", service.name)
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
            else:
                pass
        deadline = time.monotonic() + STOP_GRACE_S
        for service, process in self.started:
            remaining = max(0.0, deadline - time.monotonic())
            try:
                await asyncio.to_thread(process.wait, remaining)
            except subprocess.TimeoutExpired:
                logger.warning(
                    "service %r did not stop in %g s; killing",
                    service.name,
                    STOP_GRACE_S,
                )
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                await asyncio.to_thread(process.wait)
        self.started = []
        self.ready_processes.clear()
