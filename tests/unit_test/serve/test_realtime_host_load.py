# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pathlib import Path

import pytest

from sglang_omni.serve.realtime import host_load
from sglang_omni.serve.realtime.host_load import (
    ThreadUse,
    describe_host_load,
    report_host_load,
    sample_threads,
)

SERVER, STAGE, STRANGER = 100, 200, 300


@pytest.fixture
def proc(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(host_load, "PROC", tmp_path / "proc")
    monkeypatch.setattr(host_load, "CPU_DEVICES", tmp_path / "cpu")
    clock = tmp_path / "cpu/cpu7/cpufreq/scaling_cur_freq"
    clock.parent.mkdir(parents=True)
    clock.write_text("800000\n")
    for pid, children in ((SERVER, str(STAGE)), (STAGE, ""), (STRANGER, "")):
        task = tmp_path / f"proc/{pid}/task/{pid}"
        task.mkdir(parents=True)
        (task / "children").write_text(children)
        (task / "schedstat").write_text(f"{pid}000000 5000000 9\n")
        fields = ["S"] + ["0"] * 35 + ["7"] + ["0"] * 10
        (task / "stat").write_text(f"{pid} (lm (1) loop) {' '.join(fields)}\n")
    return tmp_path / "proc"


def test_only_the_servers_own_threads_are_sampled(proc: Path) -> None:
    (proc / f"{SERVER}/task/101").mkdir()

    assert sample_threads(SERVER) == {
        pid: ThreadUse(
            name="lm (1) loop", ran_ns=pid * 1_000_000, waited_ns=5_000_000, last_cpu=7
        )
        for pid in (SERVER, STAGE)
    }


def test_the_report_names_the_busiest_thread_and_its_wait(proc: Path) -> None:
    def threads(ran_ms: int, waited_ms: int) -> dict[int, ThreadUse]:
        return {
            1: ThreadUse(name="idle", ran_ns=9_000_000_000, waited_ns=0, last_cpu=3),
            2: ThreadUse(
                name="lm",
                ran_ns=ran_ms * 1_000_000,
                waited_ns=waited_ms * 1_000_000,
                last_cpu=7,
            ),
        }

    before = threads(1000, 50)
    report = describe_host_load(before, threads(1140, 1250), 2.0)

    assert "busiest thread lm ran 70 ms and waited for a CPU 600 ms" in report
    assert "on CPU 7 at 800 MHz; all threads waited 600 ms" in report
    assert describe_host_load({}, before, 2.0) == "no thread to sample"


@pytest.mark.asyncio
async def test_the_host_is_reported_only_while_the_session_is_behind(
    proc: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(host_load, "SAMPLE_S", 0.0)
    monkeypatch.setattr(host_load, "REPORT_INTERVAL_S", 0.0)
    monkeypatch.setattr(host_load.os, "getpid", lambda: SERVER)
    behind = [True, True, False]

    await report_host_load("call", lambda: behind.pop(0))

    assert behind == []
    messages = [record.getMessage() for record in caplog.records]
    assert len(messages) == 2
    assert all("call host load while behind: busiest" in line for line in messages)
