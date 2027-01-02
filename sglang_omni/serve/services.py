# SPDX-License-Identifier: Apache-2.0
"""Start the services a pipeline depends on and stop them with it."""

import asyncio
import logging
import math
import os
import signal
import socket
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Literal

from sglang_omni.config.schema import ServiceConfig
from sglang_omni.serve.model_prefetch import ModelPrefetcher
from sglang_omni.utils import gpu_compat
from sglang_omni.utils.connection import owns_service_port
from sglang_omni.utils.gpu_memory import narrow_visible_devices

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


@dataclass(frozen=True, kw_only=True)
class ServiceStartupTiming:
    """Recorded startup outcome and duration for one external service."""

    name: str
    port: int
    status: Literal["started", "reused"]
    elapsed_seconds: float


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
        self.startup_timings: dict[str, ServiceStartupTiming] = {}
        self.startup_elapsed_seconds: float = 0.0
        self.model_prefetcher = ModelPrefetcher(services=services)

    async def __aenter__(self) -> "ServiceProcesses":
        if not self.services:
            self.startup_elapsed_seconds = 0.0
            return self
        else:
            pass

        startup_start_seconds = time.monotonic()
        dependencies = self.startup_dependencies()
        self.model_prefetcher.start(dependencies)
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
            self.startup_elapsed_seconds = time.monotonic() - startup_start_seconds
            summary_parts: list[str] = []
            for service in self.services:
                timing = self.startup_timings.get(service.name)
                if timing is not None:
                    suffix = " (reused)" if timing.status == "reused" else ""
                    summary_parts.append(
                        f"{timing.name}={timing.elapsed_seconds:.2f} s{suffix}"
                    )
                else:
                    pass
            if summary_parts:
                breakdown = ", ".join(summary_parts)
                logger.info(
                    f"services startup summary (policy={self.service_startup_policy}, "
                    f"total={self.startup_elapsed_seconds:.2f} s): {breakdown}"
                )
            else:
                pass
            return self
        except BaseException:
            self.model_prefetcher.cancel()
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
        environment = os.environ.copy()
        if (
            "SGLANG_CACHE_DIR" in service.env
            and gpu_compat.DEFAULTED_JIT_CACHE_DIR is not None
            and environment.get("SGLANG_JIT_CACHE_DIR")
            == gpu_compat.DEFAULTED_JIT_CACHE_DIR
        ):
            environment.pop("SGLANG_JIT_CACHE_DIR", None)
        else:
            pass
        environment.update(service.env)
        gpu_compat.apply_sglang_jit_cache_env(environment)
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
        if "ZE_AFFINITY_MASK" in service.env:
            pinned_mask = service.env["ZE_AFFINITY_MASK"]
            caller_mask = os.environ.get("ZE_AFFINITY_MASK") or ""
            pinned_entries = [entry.strip() for entry in pinned_mask.split(",")]
            caller_entries = [
                entry.strip() for entry in caller_mask.split(",") if entry.strip()
            ]
            # note (siju-samuel): Level Zero exposes every card for an empty mask and crashes on a malformed one.
            if not all(
                entry.isascii() and entry.isdecimal() for entry in pinned_entries
            ):
                raise ValueError(
                    f"service {service.name!r}: ZE_AFFINITY_MASK={pinned_mask!r} must list XPU indexes, such as 0 or 0,1"
                )
            elif not all(
                entry.isascii() and entry.isdecimal() for entry in caller_entries
            ):
                raise ValueError(
                    f"service {service.name!r}: the caller's ZE_AFFINITY_MASK={caller_mask!r} must list whole XPUs to place a service among them"
                )
            else:
                pass
            # note (siju-samuel): Level Zero numbers the cards a mask exposes in ascending order, whatever order the mask lists them in.
            caller_cards = sorted({int(entry) for entry in caller_entries})
            try:
                environment["ZE_AFFINITY_MASK"] = narrow_visible_devices(
                    ",".join(str(card) for card in caller_cards),
                    [int(entry) for entry in pinned_entries],
                    "ZE_AFFINITY_MASK",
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
        service_start_seconds = time.monotonic()
        require_fresh = os.environ.get("SGLANG_OMNI_REQUIRE_FRESH_SERVICES") == "1"
        ready_timeout = READY_TIMEOUT_S
        if require_fresh:
            ready_timeout = float(
                os.environ.get("SGLANG_OMNI_STARTUP_TIMEOUT", str(READY_TIMEOUT_S))
            )
            if not math.isfinite(ready_timeout) or ready_timeout <= 0:
                raise ValueError(
                    "SGLANG_OMNI_STARTUP_TIMEOUT must be positive and finite"
                )
            else:
                pass
            # A listener can become healthy while the new child is still loading.
            try:
                with socket.socket() as probe:
                    probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                    probe.bind(("127.0.0.1", service.port))
            except OSError as exc:
                raise RuntimeError(
                    f"Cannot start {service.name!r} on :{service.port}: {exc}"
                ) from exc
        elif await asyncio.to_thread(is_serving, service.port):
            elapsed_seconds = time.monotonic() - service_start_seconds
            self.startup_timings[service.name] = ServiceStartupTiming(
                name=service.name,
                port=service.port,
                status="reused",
                elapsed_seconds=elapsed_seconds,
            )
            logger.info(
                f"service {service.name!r} already serving on :{service.port} "
                f"in {elapsed_seconds:.2f} s"
            )
            return
        else:
            pass
        await self.model_prefetcher.wait_for(service)
        environment = self.service_environment(service)
        visibility_variable = (
            "ZE_AFFINITY_MASK"
            if "ZE_AFFINITY_MASK" in service.env
            else "CUDA_VISIBLE_DEVICES"
        )
        logger.info(
            f"starting service {service.name!r} with {visibility_variable}={environment.get(visibility_variable, 'unset')}: {' '.join(service.command)}"
        )
        process = subprocess.Popen(
            service.command,
            env=environment,
            start_new_session=True,
        )
        self.started.append((service, process))
        deadline = time.monotonic() + ready_timeout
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
                    f"service {service.name!r} did not answer on :{service.port} within {ready_timeout:g} s"
                )
            else:
                await asyncio.sleep(POLL_INTERVAL_S)
        if require_fresh and not await asyncio.to_thread(
            owns_service_port, process.pid, service.port
        ):
            raise RuntimeError(
                f"service {service.name!r} does not own the listener on :{service.port}"
            )
        else:
            pass
        self.ready_processes.add(process)
        elapsed_seconds = time.monotonic() - service_start_seconds
        self.startup_timings[service.name] = ServiceStartupTiming(
            name=service.name,
            port=service.port,
            status="started",
            elapsed_seconds=elapsed_seconds,
        )
        logger.info(
            f"service {service.name!r} serving on :{service.port} "
            f"in {elapsed_seconds:.2f} s"
        )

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
