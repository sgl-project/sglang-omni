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
from typing import Literal

from sglang_omni.config.schema import ServiceConfig
from sglang_omni.utils.gpu_memory import (
    narrow_visible_devices,
    parse_cuda_visible_devices,
    resolve_gpu_resource_sets,
)

logger = logging.getLogger(__name__)

READY_PATH = "/v1/models"
READY_TIMEOUT_S = 600.0
POLL_INTERVAL_S = 1.0
STOP_GRACE_S = 15.0


def is_serving(port: int) -> bool:
    try:
        with urllib.request.urlopen(
            f"http://127.0.0.1:{port}{READY_PATH}", timeout=2
        ) as response:
            return response.status == 200
    except (urllib.error.URLError, TimeoutError):
        return False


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
        self.ready_pids: set[int] = set()

    async def __aenter__(self) -> "ServiceProcesses":
        if not self.services:
            return self
        else:
            pass

        dependencies = self.startup_dependencies()
        tasks: dict[int, asyncio.Task[None]] = {}
        for service_index, service in enumerate(self.services):
            predecessors = [tasks[index] for index in dependencies[service_index]]
            tasks[service_index] = asyncio.create_task(
                self.start_after(service, predecessors)
            )
        watch_task = asyncio.create_task(self.watch())
        pending = set(tasks.values())
        try:
            while pending:
                completed, _ = await asyncio.wait(
                    pending | {watch_task}, return_when=asyncio.FIRST_COMPLETED
                )
                if watch_task in completed:
                    watch_task.result()
                    raise RuntimeError("service watcher stopped during startup")
                else:
                    pass
                for task in completed:
                    if task in pending:
                        pending.remove(task)
                        task.result()
                    else:
                        pass
        except BaseException:
            for task in tasks.values():
                task.cancel()
            watch_task.cancel()
            await asyncio.gather(*tasks.values(), watch_task, return_exceptions=True)
            await self.stop()
            raise
        else:
            watch_task.cancel()
            await asyncio.gather(watch_task, return_exceptions=True)
            return self

    async def start_after(
        self, service: ServiceConfig, predecessors: list[asyncio.Task[None]]
    ) -> None:
        for predecessor in predecessors:
            try:
                await predecessor
            except Exception:
                # The supervisor reports this failure; don't launch dependents.
                return
            else:
                pass
        await self.start(service)

    def startup_dependencies(self) -> list[list[int]]:
        if self.service_startup_policy == "sequential":
            return [
                list(range(service_index))
                for service_index in range(len(self.services))
            ]
        else:
            pass

        device_sets = []
        for service in self.services:
            effective_env = {**os.environ, **service.env}
            devices = parse_cuda_visible_devices(
                effective_env.get("CUDA_VISIBLE_DEVICES")
            )
            device_sets.append(devices if devices else None)
        resource_sets = resolve_gpu_resource_sets(device_sets)
        if resource_sets is None:
            return [
                list(range(service_index))
                for service_index in range(len(self.services))
            ]
        else:
            pass

        dependencies = []
        for service_index, resources in enumerate(resource_sets):
            dependencies.append(
                [
                    earlier_index
                    for earlier_index in range(service_index)
                    if resources & resource_sets[earlier_index]
                ]
            )
        return dependencies

    async def __aexit__(self, *exc_info: object) -> None:
        await self.stop()

    async def start(self, service: ServiceConfig) -> None:
        if await asyncio.to_thread(is_serving, service.port):
            logger.info("service %r already serving on :%d", service.name, service.port)
            return
        else:
            pass
        environment = {**os.environ, **service.env}
        pinned_devices = [
            device.strip()
            for device in service.env.get("CUDA_VISIBLE_DEVICES", "").split(",")
        ]
        # note (wenyao): only plain indexes are positions in the caller's list, so a GPU UUID, -1 or an empty value passes through as written.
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
        while not await asyncio.to_thread(is_serving, service.port):
            if process.poll() is not None:
                raise RuntimeError(
                    f"service {service.name!r} exited with code {process.returncode} before :{service.port} answered"
                )
            elif time.monotonic() >= deadline:
                raise TimeoutError(
                    f"service {service.name!r} did not answer on :{service.port} within {READY_TIMEOUT_S:g} s"
                )
            else:
                await asyncio.sleep(POLL_INTERVAL_S)
        self.ready_pids.add(process.pid)
        logger.info("service %r serving on :%d", service.name, service.port)

    async def watch(self) -> None:
        while True:
            for service, process in self.started:
                if process.pid in self.ready_pids and process.poll() is not None:
                    raise RuntimeError(
                        f"service {service.name!r} exited with code {process.returncode}"
                    )
                else:
                    pass
            await asyncio.sleep(POLL_INTERVAL_S)

    async def stop(self) -> None:
        for service, process in self.started:
            if process.poll() is None:
                logger.info("stopping service %r", service.name)
                os.killpg(process.pid, signal.SIGTERM)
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
                os.killpg(process.pid, signal.SIGKILL)
                await asyncio.to_thread(process.wait)
        self.started = []
        self.ready_pids.clear()
