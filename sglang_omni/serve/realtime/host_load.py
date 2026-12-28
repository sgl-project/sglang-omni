# SPDX-License-Identifier: Apache-2.0
"""What the host did while a session was behind: whether the stage threads ran, waited for a CPU or ran on a slow one."""

from __future__ import annotations

import asyncio
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

logger = logging.getLogger(__name__)

PROC = Path("/proc")
CPU_DEVICES = Path("/sys/devices/system/cpu")
SAMPLE_S = 1.0
REPORT_INTERVAL_S = 10.0
# Fields of /proc/<pid>/stat after the command name.
STAT_LAST_CPU = 36


@dataclass(frozen=True, kw_only=True)
class ThreadUse:
    name: str
    ran_ns: int
    waited_ns: int
    last_cpu: int


class BehindCheck(Protocol):
    def __call__(self) -> bool: ...


def stage_processes(root_pid: int) -> list[int]:
    """This server's processes: root_pid and its descendants."""
    found = [root_pid]
    for pid in found:
        for children in PROC.glob(f"{pid}/task/*/children"):
            try:
                found.extend(int(child) for child in children.read_text().split())
            except OSError:
                continue
    return found


def sample_threads(root_pid: int) -> dict[int, ThreadUse]:
    threads: dict[int, ThreadUse] = {}
    for pid in stage_processes(root_pid):
        for task in PROC.glob(f"{pid}/task/*"):
            try:
                ran_ns, waited_ns, _ = (task / "schedstat").read_text().split()
                name, fields = (
                    (task / "stat").read_text().split("(", 1)[1].rsplit(")", 1)
                )
            except OSError:
                # The thread or process has ended.
                continue
            threads[int(task.name)] = ThreadUse(
                name=name,
                ran_ns=int(ran_ns),
                waited_ns=int(waited_ns),
                last_cpu=int(fields.split()[STAT_LAST_CPU]),
            )
    return threads


def describe_host_load(
    before: dict[int, ThreadUse], after: dict[int, ThreadUse], elapsed_s: float
) -> str:
    use_ms = {
        thread_id: (
            (thread.ran_ns - before[thread_id].ran_ns) / 1e6 / elapsed_s,
            (thread.waited_ns - before[thread_id].waited_ns) / 1e6 / elapsed_s,
        )
        for thread_id, thread in after.items()
        if thread_id in before
    }
    if not use_ms:
        return "no thread to sample"
    else:
        busiest = max(use_ms, key=lambda thread_id: sum(use_ms[thread_id]))
    ran_ms, waited_ms = use_ms[busiest]
    last_cpu = after[busiest].last_cpu
    try:
        clock = (CPU_DEVICES / f"cpu{last_cpu}/cpufreq/scaling_cur_freq").read_text()
        clock_mhz = f"{int(clock) // 1000} MHz"
    except OSError:
        clock_mhz = "unknown"
    return (
        f"busiest thread {after[busiest].name} ran {ran_ms:.0f} ms and waited for a CPU "
        f"{waited_ms:.0f} ms per second, on CPU {last_cpu} at {clock_mhz}; all threads "
        f"waited {sum(waited for _, waited in use_ms.values()):.0f} ms per second; "
        f"host load {os.getloadavg()[0]:.0f}"
    )


async def report_host_load(session_id: str, is_behind: BehindCheck) -> None:
    """Log the host's part in the delay every REPORT_INTERVAL_S while the session is behind."""
    loop = asyncio.get_running_loop()
    while is_behind():
        started_s = loop.time()
        before = await asyncio.to_thread(sample_threads, os.getpid())
        await asyncio.sleep(SAMPLE_S)
        after = await asyncio.to_thread(sample_threads, os.getpid())
        logger.warning(
            f"Realtime session {session_id} host load while behind: "
            f"{describe_host_load(before, after, loop.time() - started_s)}"
        )
        await asyncio.sleep(REPORT_INTERVAL_S - SAMPLE_S)


__all__ = ["ThreadUse", "describe_host_load", "report_host_load", "sample_threads"]
