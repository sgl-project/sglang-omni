# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import ctypes
import multiprocessing
import os
import platform
import struct
import threading
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from sglang_omni.utils import cpu


def write(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value, encoding="utf-8")


def test_cgroup_v2_cpu_quota(tmp_path: Path) -> None:
    cgroup_root = tmp_path / "cgroup"
    proc_self_cgroup = tmp_path / "self.cgroup"
    write(proc_self_cgroup, "0::/pod/container\n")
    write(cgroup_root / "pod/container/cpu.max", "1600000 100000\n")

    assert (
        cpu.cgroup_cpu_quota_count(
            cgroup_root=cgroup_root,
            proc_self_cgroup=proc_self_cgroup,
        )
        == 16
    )


def test_cgroup_v2_inherits_tighter_parent_quota(tmp_path: Path) -> None:
    cgroup_root = tmp_path / "cgroup"
    proc_self_cgroup = tmp_path / "self.cgroup"
    write(proc_self_cgroup, "0::/pod/container\n")
    write(cgroup_root / "cpu.max", "max 100000\n")
    write(cgroup_root / "pod/cpu.max", "800000 100000\n")
    write(cgroup_root / "pod/container/cpu.max", "max 100000\n")

    assert (
        cpu.cgroup_cpu_quota_count(
            cgroup_root=cgroup_root,
            proc_self_cgroup=proc_self_cgroup,
        )
        == 8
    )


def test_cgroup_v1_cpu_quota_rounds_partial_cpu_up(tmp_path: Path) -> None:
    cgroup_root = tmp_path / "cgroup"
    proc_self_cgroup = tmp_path / "self.cgroup"
    write(proc_self_cgroup, "2:cpu,cpuacct:/pod/container\n")
    controller = cgroup_root / "cpu/pod/container"
    write(controller / "cpu.cfs_quota_us", "150000\n")
    write(controller / "cpu.cfs_period_us", "100000\n")

    assert (
        cpu.cgroup_cpu_quota_count(
            cgroup_root=cgroup_root,
            proc_self_cgroup=proc_self_cgroup,
        )
        == 2
    )


@pytest.mark.parametrize("cpu_max", ["max 100000\n", "invalid\n"])
def test_unlimited_or_invalid_cgroup_v2_quota(
    tmp_path: Path,
    cpu_max: str,
) -> None:
    cgroup_root = tmp_path / "cgroup"
    proc_self_cgroup = tmp_path / "self.cgroup"
    write(proc_self_cgroup, "0::/\n")
    write(cgroup_root / "cpu.max", cpu_max)

    assert (
        cpu.cgroup_cpu_quota_count(
            cgroup_root=cgroup_root,
            proc_self_cgroup=proc_self_cgroup,
        )
        is None
    )


def test_effective_cpu_count_uses_lower_affinity_or_quota(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cpu.os, "sched_getaffinity", lambda _pid: set(range(224)))
    monkeypatch.setattr(cpu, "cgroup_cpu_quota_count", lambda: 16)

    assert cpu.effective_cpu_count() == 16


def test_bounded_intraop_threads_accounts_for_outer_workers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cpu, "effective_cpu_count", lambda: 32)

    assert cpu.bounded_intraop_threads(worker_count=16, max_threads=8) == 2


@pytest.mark.parametrize(
    ("current", "near", "switch", "expected"),
    [
        pytest.param(
            range(36, 144), range(72), "1", frozenset(range(36, 72)), id="narrowed"
        ),
        pytest.param(range(144), [], "1", None, id="unknown"),
        pytest.param(range(144), range(72), "0", None, id="switched-off"),
    ],
)
def test_gpu_local_affinity(
    monkeypatch: pytest.MonkeyPatch,
    current: range,
    near: range | list[int],
    switch: str,
    expected: frozenset[int] | None,
) -> None:
    monkeypatch.setattr(cpu.os, "sched_getaffinity", lambda _pid: set(current))
    monkeypatch.setattr(cpu, "gpu_local_cpus", lambda _ids: set(near))
    monkeypatch.setenv(cpu.GPU_LOCAL_CPUS_ENV, switch)

    assert cpu.gpu_local_affinity([0]) == expected


@pytest.mark.parametrize("local_cpu_text", ["0-3,8,10-11", None, "invalid"])
@pytest.mark.parametrize("domain", [0, 0x10000])
def test_gpu_cpu_locality_uses_sysfs_without_changing_thread_affinity(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    local_cpu_text: str | None,
    domain: int,
) -> None:
    """A truncated PCI domain can select another device's CPU locality."""
    local_cpu_file = tmp_path / f"{domain:04x}:01:00.0" / "local_cpulist"
    if local_cpu_text is not None:
        write(local_cpu_file, local_cpu_text)
    else:
        pass

    def nvml_affinity(handle: int, words: int) -> list[int]:
        assert local_cpu_text != "0-3,8,10-11"
        return [0b110]

    nvml = SimpleNamespace(
        nvmlInit=lambda: None,
        nvmlShutdown=lambda: None,
        nvmlDeviceGetPciInfo=lambda handle: SimpleNamespace(
            busId=f"{domain:08x}:01:00.0".encode()
        ),
        nvmlDeviceGetCpuAffinity=nvml_affinity,
    )
    monkeypatch.setattr(cpu, "PCI_DEVICES_ROOT", tmp_path)
    monkeypatch.setattr(cpu, "try_import_pynvml", lambda: nvml)
    monkeypatch.setattr(cpu, "get_device_handle", lambda api, visible_id: 0)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    expected = {0, 1, 2, 3, 8, 10, 11} if local_cpu_text == "0-3,8,10-11" else {1, 2}
    assert cpu.gpu_local_cpus([0]) == expected


def read_scheduler_slice_ns(thread_id: int) -> int:
    _, get_attributes = cpu.SCHED_ATTR_SYSCALLS[platform.machine()]
    attributes = ctypes.create_string_buffer(struct.calcsize(cpu.SCHED_ATTR_FORMAT))
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.syscall(get_attributes, thread_id, attributes, len(attributes), 0):
        raise OSError(ctypes.get_errno(), "sched_getattr")
    else:
        return struct.unpack(cpu.SCHED_ATTR_FORMAT, attributes.raw)[5]


def slices_after_shortening() -> tuple[int, int, int]:
    """The slice of a thread started before the call, of one started after it, and the nice value."""
    slices: list[int] = []
    shortened = threading.Event()

    def record() -> None:
        shortened.wait()
        slices.append(read_scheduler_slice_ns(threading.get_native_id()))

    earlier = threading.Thread(target=record)
    earlier.start()
    is_shortened = cpu.shorten_scheduler_slice()
    shortened.set()
    earlier.join()
    later = threading.Thread(target=record)
    later.start()
    later.join()
    assert is_shortened
    return slices[0], slices[1], os.getpriority(os.PRIO_PROCESS, 0)


@pytest.mark.skipif(
    platform.system() != "Linux"
    or platform.machine() not in cpu.SCHED_ATTR_SYSCALLS
    or tuple(int(part) for part in platform.release().split(".")[:2]) < (6, 12),
    reason="Linux honors the slice from 6.12 on",
)
def test_the_scheduler_slice_covers_running_and_later_threads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(cpu.SCHEDULER_SLICE_ENV, "200")
    nice = os.getpriority(os.PRIO_PROCESS, 0)
    context = multiprocessing.get_context("spawn")

    with ProcessPoolExecutor(1, mp_context=context) as pool:
        slices = pool.submit(slices_after_shortening).result(timeout=60)

    assert slices == (200_000, 200_000, nice)


def test_a_zero_scheduler_slice_changes_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(cpu.SCHEDULER_SLICE_ENV, "0")
    monkeypatch.setattr(cpu.ctypes, "CDLL", Mock(side_effect=AssertionError))

    assert not cpu.shorten_scheduler_slice()


def test_a_refused_scheduler_slice_keeps_the_default(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    libc = Mock()
    libc.syscall.side_effect = [0, -1]
    monkeypatch.setattr(cpu.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(cpu.ctypes, "CDLL", lambda *args, **kwargs: libc)

    assert not cpu.shorten_scheduler_slice()
    assert "default scheduler slice" in caplog.text
