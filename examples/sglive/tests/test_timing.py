"""Step times stay on this machine, hold no words, and never cost a request anything."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
import test_speculate
from bench.timing_report import by_task, exclusive, report
from gateway import timing
from gateway.session import options
from patching import patched
from test_executor_dialogue import line_executor

FIELDS = {"t", "name", "ms", "task", "step", "action", "kind", "ok", "bytes", "count", "characters"}  # fmt: skip
SECRET = "xylophone"


def rows(folder: Path) -> list[dict]:
    path = folder / "timing.jsonl"
    text = path.read_text("ascii") if path.exists() else ""
    return [json.loads(line) for line in text.splitlines()]


def drain(writer: timing.Writer) -> None:
    deadline = time.monotonic() + 5
    while writer.lines.unfinished_tasks and time.monotonic() < deadline:
        time.sleep(0.005)
    assert not writer.lines.unfinished_tasks


@pytest.fixture
def writer(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> timing.Writer:
    writer = timing.Writer(tmp_path / "logs")
    monkeypatch.setattr(timing, "writer", writer)
    return writer


class Requests(unittest.IsolatedAsyncioTestCase):
    """Requests to a gateway whose first run is speculative, as in test_speculate."""

    __test__ = False
    asyncSetUp = test_speculate.SpeculateTest.asyncSetUp
    make_gateway = test_speculate.SpeculateTest.make_gateway
    route_request = test_speculate.SpeculateTest.route_request
    utterance = test_speculate.SpeculateTest.utterance
    finish = test_speculate.SpeculateTest.finish

    def __init__(self, words: list[str], is_mac: bool) -> None:
        super().__init__()
        self.words, self.is_mac = words, is_mac
        self.desktop = test_speculate.Desktop()

    def fake_deltas(self):
        return timing.timed_reply(test_speculate.SpeculateTest.fake_deltas(self))

    async def runTest(self) -> None:
        async def asr(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"text": self.words[0]})

        await self.make_gateway(reply=f"type {SECRET}")
        self.gateway.http = httpx.AsyncClient(transport=httpx.MockTransport(asr))
        self.route_gate.set()
        with (
            patched("session", "DESKTOP", self.is_mac),
            patched("executor", "DESKTOP", self.is_mac),
            patched("executor", "MACOS", self.is_mac),
        ):
            if self.is_mac:
                self.gateway.tabs = test_speculate.Tabs([self.desktop])
            else:
                pass
            for self.words in [[word] for word in self.words]:
                self.calls.clear()
                self.utterance(b"\0\0" * 1600)
                await self.finish()
        await self.gateway.http.aclose()


def do(words: list[str], is_mac: bool = True) -> Requests:
    requests = Requests(words, is_mac)
    result = requests.run()
    assert result.wasSuccessful(), result.errors + result.failures
    return requests


@pytest.mark.parametrize("is_mac", [True, False])
def test_requests_keep_their_own_ids_and_no_words(
    writer: timing.Writer, is_mac: bool
) -> None:
    requests = do([f"write {SECRET}", f"write {SECRET} again"], is_mac)
    if is_mac:
        assert requests.desktop.injected == [(1, "type"), (1, "type")]
    else:
        pass
    drain(writer)
    text = writer.path.read_text("ascii")
    assert SECRET not in text and "Editor" not in text and "write" not in text
    found = rows(writer.path.parent)
    assert all(set(row) <= FIELDS for row in found)
    tasks = sorted({row["task"] for row in found if "task" in row})
    assert len(tasks) == 2 and tasks[1] == tasks[0] + 1
    for task in tasks:
        own = [row for row in found if row.get("task") == task]
        names = {row["name"] for row in own}
        # The speculative run began before the route was known, in a task of its own.
        assert names >= {"task_begin", "vad_early", "asr", "route", "commit_wait", "step", "foreground", "first_token", "model", "first_action", "guard", "dispatch", "task_end"}  # fmt: skip
        assert [row["step"] for row in own if row["name"] == "step"] == [0, 1]
        [dispatch] = [row for row in own if row["name"] == "dispatch"]
        assert (dispatch["step"], dispatch["action"], dispatch["kind"]) == (0, 1, "type")  # fmt: skip
    assert len(by_task(found)) == 2
    assert "2 requests with steps" in report(found)


def test_a_draft_that_was_right_is_the_first_action(
    monkeypatch: pytest.MonkeyPatch, writer: timing.Writer
) -> None:
    """The action after it was counted from a later start, so the step looked faster than it was."""
    agent, _, _ = line_executor(
        monkeypatch, ["click 500 600 Next\nscroll 3\n", "done Finished.\n"]
    )
    agent.may_act.set()
    monkeypatch.setattr(agent, "snap", AsyncMock())

    async def run() -> None:
        agent.drafted = asyncio.get_running_loop().create_future()
        agent.drafted.set_result(
            {"action": "click", "x": 500, "y": 600, "element": "Next"}
        )
        await agent.run("Go to the next page")

    asyncio.run(run())
    drain(writer)
    firsts = [
        row["kind"]
        for row in rows(writer.path.parent)
        if row["name"] == "first_action" and row["step"] == 0
    ]
    assert firsts == ["click"]


def test_only_listed_names_kinds_and_sizes_are_written(writer: timing.Writer) -> None:
    timing.begin_action(1, SECRET)
    timing.mark(SECRET)
    timing.mark("dispatch", bytes=SECRET, address=3)
    drain(writer)
    [row] = rows(writer.path.parent)
    assert (row["kind"], set(row)) == ("other", {"t", "name", "action", "kind"})


def test_a_cancelled_call_is_marked_as_not_done(writer: timing.Writer) -> None:
    @timing.timed("guard")
    async def wait() -> None:
        await asyncio.sleep(60)

    async def run() -> None:
        call = asyncio.create_task(wait())
        await asyncio.sleep(0)
        call.cancel()
        await asyncio.gather(call, return_exceptions=True)

    asyncio.run(run())
    drain(writer)
    assert [row["ok"] for row in rows(writer.path.parent)] == [False]


def test_a_stop_says_how_long_each_part_took(writer: timing.Writer) -> None:
    class Stopped(Requests):
        async def runTest(self) -> None:
            await self.make_gateway()
            self.route_gate.set()
            self.page.keyboard.type.side_effect = lambda *_, **__: asyncio.sleep(60)
            self.page.keyboard.insert_text.side_effect = (
                self.page.keyboard.type.side_effect
            )
            self.utterance("write")
            await asyncio.wait_for(self.model_called.wait(), timeout=2)
            while self.gateway.task is None:
                await asyncio.sleep(0.005)
            await self.gateway.stop("button", time.perf_counter())

    result = Stopped([], False).run()
    assert result.wasSuccessful(), result.errors + result.failures
    drain(writer)
    found = rows(writer.path.parent)
    stops = [row for row in found if row["name"].startswith("stop")]
    assert [row["name"] for row in stops] == ["stop_received", "stop_blocked", "stopped"]  # fmt: skip
    assert stops[0]["ms"] <= stops[1]["ms"] <= stops[2]["ms"]
    # The request ended before the stop was over.
    assert found.index(stops[2]) > [row["name"] for row in found].index("task_end")


def test_a_failed_write_does_not_break_a_request(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    (tmp_path / SECRET).write_text("a file where the folder should be")
    writer = timing.Writer(tmp_path / SECRET)
    monkeypatch.setattr(timing, "writer", writer)
    assert do(["write"]).desktop.injected == [(1, "type")]
    drain(writer)
    lost = [line for line in caplog.messages if "Step times" in line]
    assert len(lost) == 1 and SECRET not in lost[0]


def test_a_full_queue_does_not_block(monkeypatch: pytest.MonkeyPatch, writer) -> None:
    monkeypatch.setattr(timing, "MAX_WAITING", 1)
    monkeypatch.setattr(timing.Writer, "run", lambda self: None)
    monkeypatch.setattr(timing, "writer", timing.Writer(writer.path.parent))
    for _ in range(3):
        timing.mark("hold")
    assert timing.writer.lines.qsize() == 1


def test_the_files_stay_small(
    monkeypatch: pytest.MonkeyPatch, writer: timing.Writer
) -> None:
    monkeypatch.setattr(timing, "MAX_BYTES", 2000)
    for _ in range(200):
        timing.mark("hold")
    drain(writer)
    sizes = {file.name: file.stat().st_size for file in writer.path.parent.iterdir()}
    assert set(sizes) == {"timing.jsonl", "timing.old.jsonl"}
    assert max(sizes.values()) < 2200


@pytest.mark.parametrize("is_set", [True, False])
def test_a_desktop_writes_step_times_only_into_a_folder_that_was_set(
    tmp_path: Path, is_set: bool
) -> None:
    chosen = {"desktop": True}
    if is_set:
        chosen["session_log_dir"] = str(tmp_path / "logs")
    else:
        pass
    code = (
        "import time\n"
        "from gateway import config\n"
        f"config.settings = config.Settings(**{chosen!r})\n"
        "from gateway import timing\n"
        "timing.mark('hold')\n"
        "while timing.writer and timing.writer.lines.unfinished_tasks:\n"
        "    time.sleep(0.01)\n"
        "print(timing.writer is not None)"
    )
    shown = subprocess.run(
        [sys.executable, "-c", code],
        cwd=options.ROOT,
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    assert shown.stdout.strip() == str(is_set)
    assert [row["name"] for row in rows(tmp_path / "logs")] == ["hold"] * is_set


def test_shares_add_up_and_the_inner_span_counts() -> None:
    spans = [(0, 10, "model"), (2, 4, "dispatch"), (3, 4, "fixed_wait")]
    spent = exclusive(spans, 0, 12)
    assert spent == {"model": 8000, "dispatch": 1000, "fixed_wait": 1000, "other": 2000}


def test_the_time_of_a_click_is_not_the_models(writer: timing.Writer) -> None:
    @timing.timed_reply
    async def reply():
        await asyncio.sleep(0.05)
        yield "click 1 2 Refresh\n"
        await asyncio.sleep(0.05)
        yield "wait\n"

    async def run() -> None:
        async for _ in reply():
            started = time.perf_counter()
            await asyncio.sleep(0.3)
            timing.mark("dispatch", started)

    timing.PLACE.set(timing.Place(1))
    started = time.perf_counter()
    timing.begin_step(0)
    asyncio.run(run())
    timing.mark("task_end", started)
    drain(writer)
    found = rows(writer.path.parent)
    waited = sum(row["ms"] for row in found if row["name"] == "model")
    assert 90 <= waited < 250
    [spent] = by_task(found).values()
    assert spent["model"] < 250 and spent["dispatch"] >= 550


def test_the_time_of_an_input_on_the_mac_is_counted(writer: timing.Writer) -> None:
    requests = Requests(["write it"], True)
    act = requests.desktop.act

    async def slow(*args, **kwargs):
        await asyncio.sleep(0.2)
        return await act(*args, **kwargs)

    requests.desktop.act = slow
    result = requests.run()
    assert result.wasSuccessful(), result.errors + result.failures
    drain(writer)
    [dispatch] = [row for row in rows(writer.path.parent) if row["name"] == "dispatch"]
    assert dispatch["ms"] >= 190


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS capture adapter")
def test_a_native_capture_is_one_screenshot(
    writer: timing.Writer, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gateway.desktop import macos

    page = macos.DesktopPage.__new__(macos.DesktopPage)
    page.screen_stream = SimpleNamespace(generation=0)
    page.action_generation = page.last_dispatch = 0
    page.hidden_process_id, page.dispatching = None, False
    page.leave_system_prompts = lambda: None
    monkeypatch.setattr(macos, "screenshot", lambda *args, **kwargs: "sample")
    capture = page.capture_sample(object(), time.monotonic() + 2)
    assert asyncio.run(capture) == "sample"
    drain(writer)
    assert [row["name"] for row in rows(writer.path.parent)] == ["screenshot"]


def test_only_the_first_action_of_a_step_is_the_first() -> None:
    timing.begin_step(0)
    assert timing.begin_action(1, "click")
    assert not timing.begin_action(2, "wait")
    timing.begin_step(1)
    assert timing.begin_action(3, "click")


def test_the_first_token_counts_from_the_request(writer: timing.Writer) -> None:
    @timing.timed_reply
    async def reply():
        await asyncio.sleep(0.05)
        yield ""
        await asyncio.sleep(0.02)
        yield "done"

    async def run() -> None:
        async for _ in reply():
            await asyncio.sleep(0.01)

    asyncio.run(run())
    drain(writer)
    [first] = [row for row in rows(writer.path.parent) if row["name"] == "first_token"]
    assert first["ms"] >= 75
