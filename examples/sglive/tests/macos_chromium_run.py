"""Opt-in macOS desktop acceptance checks against disposable Chromium and Electron pages."""

from __future__ import annotations

import argparse
import asyncio
import subprocess
import time
from collections.abc import AsyncIterator
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from uuid import uuid4

import httpx
import Quartz as Q
from gateway import config
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import Page, async_playwright

config.settings = config.Settings(desktop=True)
from gateway.desktop.macos import (  # noqa: E402
    DesktopPage,
    InputMonitor,
    Target,
    front_app,
)
from gateway.executor.executor import Executor  # noqa: E402
from gateway.executor.tabs import Tabs  # noqa: E402
from gateway.session.gateway import Gateway  # noqa: E402

HTML = """
<style>
  body { margin: 40px; font: 20px sans-serif }
  button, #blank { display: inline-block; width: 95px; height: 48px; vertical-align: middle }
  textarea, canvas { display: block; margin: 24px 0; width: 300px; height: 90px }
  canvas { background: #def }
</style>
<button id="blue">Blue</button>
<button id="green">Green</button>
<span id="blank"></span>
<button id="board">Whiteboard</button>
<div role="tablist"><div id="requests" role="tab" tabindex="0" onclick=""><span>Requests</span></div></div>
<a id="account" href="#account"><span>Second account</span></a>
<div role="tree"><div id="channel" role="treeitem" tabindex="0" aria-label="general"><div onclick=""><span>general</span></div></div></div>
<output id="count">0</output>
<textarea id="note" aria-label="Note"></textarea>
<canvas id="canvas">Whiteboard content</canvas>
<script>
  window.clicks = [];
  document.addEventListener("click", event => {
    const target = event.target.closest("button, [role=tab], [role=treeitem], a") || event.target;
    clicks.push(target.id);
    if (target.id === "green") document.querySelector("#count").textContent++;
  });
</script>
"""


async def exercise(
    tab: Page, page: DesktopPage, target: Target, by_id: bool, first_click: str
) -> None:
    await page.page_ready(target)
    controls = await page.elements(target)
    boxes = {item["name"]: item["rect"] for item in controls}
    # Anchor the DOM to one listed button, then check the other rectangles independently.
    bounds = await tab.evaluate(
        """() => Object.fromEntries(
        [...document.querySelectorAll("[id]")].map(node => {
          const r = node.getBoundingClientRect();
          return [node.id, [r.left, r.top, r.right, r.bottom]];
        }))"""
    )
    dx = boxes["Blue"][0] - bounds["blue"][0]
    dy = boxes["Blue"][1] - bounds["blue"][1]
    for label, key in [
        ("Blue", "blue"),
        ("Green", "green"),
        ("Note", "note"),
        ("Whiteboard", "board"),
    ]:
        measured = boxes[label]
        expected = [
            v + offset for v, offset in zip(bounds[key], (dx, dy, dx, dy), strict=True)
        ]
        assert all(abs(a - b) <= 2 for a, b in zip(measured, expected, strict=True)), (
            label,
            measured,
            expected,
        )
    print("B: AX controls agree with DOM bounds")

    def point(key: str) -> tuple[int, int]:
        left, top, right, bottom = bounds[key]
        width, height = target.size
        x = round(1000 * (dx + (left + right) / 2) / width)
        y = round(1000 * (dy + (top + bottom) / 2) / height)
        if not (0 < x < 1000 and 0 < y < 1000):
            raise RuntimeError(f"{key} is outside the captured display")
        return x, y

    def click(key: str, label: str) -> str:
        x, y = point(key)
        return f"click {x} {y} {label}".strip()

    async def perform(
        command: str, expected_clicks: list[str], *, miss: bool = False
    ) -> list[dict]:
        page.check(target)
        await tab.evaluate("window.clicks = []")
        events = []

        async def emit(event: dict) -> None:
            if event["type"] in ("action", "action_feedback"):
                events.append(event)

        async def decline(action: dict) -> bool:
            return False

        class Scripted(Executor):
            async def deltas(
                self, client: httpx.AsyncClient, image, text: str
            ) -> AsyncIterator[str]:
                page.check(target)
                if self.metrics:
                    yield "done inspected\n"
                elif command.startswith("click #"):
                    name = command.removeprefix("click #")
                    number = next(
                        i for i, c in enumerate(self.table, 1) if c["name"] == name
                    )
                    yield f"click #{number}\n"
                else:
                    yield f"{command}\n"

        runner = Scripted("", "local", Tabs([page]), emit, decline)
        runner.may_act.set()
        await runner.run("Inspect the local test page")
        actual = await tab.evaluate("window.clicks")
        actions = [event for event in events if event["type"] == "action"]
        assert actual == expected_clicks, (command, actual, expected_clicks, actions)
        assert len(actions) == 1, (command, actions)
        result = actions[0]
        if miss:
            assert (
                result["status"] == "failed" and "Click missed" in result["message"]
            ), result
        else:
            assert result["status"] == "succeeded", result
        print(command, result["status"], result.get("execution_method"), actual)
        return events

    # The first click must run before anything else activates the web content.
    if first_click != "green":
        label = {
            "requests": "Requests",
            "account": "Second account",
            "channel": "general",
        }[first_click]
        print([item for item in controls if item["name"] == label])
        await perform(
            f"click #{label}" if by_id else click(first_click, label), [first_click]
        )
        return
    first = "click #Green" if by_id else click("green", "Green")
    events = await perform(first, ["green"])
    assert await tab.locator("#count").inner_text() == "1"
    assert not any(e["status"] == "no_effect" for e in events)
    await perform(click("blank", "Green"), [], miss=True)
    await perform(click("blue", "the Green button"), [], miss=True)
    await perform(click("note", "Green按钮"), [], miss=True)
    assert not await tab.evaluate("document.activeElement.id === 'note'")
    events = await perform(click("blank", ""), ["blank"])
    assert await tab.locator("#count").inner_text() == "1"
    print("A2: empty click, feedback", [event["status"] for event in events])
    await perform(click("canvas", "Whiteboard"), ["canvas"])
    await perform(click("note", "Note"), ["note"])
    assert await tab.evaluate("document.activeElement.id === 'note'")
    await perform("type Hello Mac", [])
    note = tab.locator("#note")
    assert await note.input_value() == "Hello Mac"

    gateway = Gateway()
    gateway.tabs = Tabs([page])
    try:
        page.check(target)
        if not await tab.evaluate("document.activeElement.id === 'note'"):
            raise RuntimeError("Note lost focus before dictation")
        gateway.start_text("Start dictation. 你好。", time.perf_counter())
        await asyncio.wait_for(gateway.pending, timeout=10)
        assert gateway.dictating
        assert await note.input_value() == "Hello Mac你好。", await note.input_value()
        print("D: dictated text appended once")

        # Queue stop after the real hit test, while the final dispatch check is still running.
        x, y = point("green")
        action = {"action": "click", "x": x, "y": y, "element": "Green"}
        expected = await page.action_hits(target, action)
        check_hits = page.settled_action_hits
        stopped = gateway.executor.stopped
        stop_task = None

        async def stop_after_hits(
            target: Target, action: dict, expected: tuple | None = None
        ) -> tuple:
            nonlocal stop_task
            hits = await check_hits(target, action, expected)
            if stop_task is None:
                stop_task = asyncio.create_task(gateway.stop("voice"))
            return hits

        await tab.evaluate("window.clicks = []")
        with patch.object(page, "settled_action_hits", stop_after_hits):
            try:
                await page.act(
                    target,
                    action,
                    listed_controls=controls,
                    stopped=stopped,
                    expected_hits=expected,
                )
            except PlaywrightError as error:
                assert "interrupted" in str(error), error
            else:
                raise AssertionError("Dispatched while stopped")
        assert stop_task is not None
        await stop_task
        assert stopped.is_set()
        assert await tab.evaluate("window.clicks") == []
        assert await tab.locator("#count").inner_text() == "1"
        print("E: stop during hit testing prevented dispatch")
    finally:
        await gateway.http.aclose()


async def electron_channel(page: DesktopPage, executable: str) -> None:
    """The first click could reach the Electron tree row without opening its channel."""
    fixture = Path(__file__).with_name("electron_channel.cjs")
    with (
        TemporaryDirectory() as profile,
        subprocess.Popen([executable, fixture, profile]) as process,
    ):
        try:
            async with asyncio.timeout(10):
                while front_app().processIdentifier() != process.pid:
                    await asyncio.sleep(0.05)
                rows = []
                while not rows:
                    target = page.foreground()
                    if target.pid != process.pid:
                        raise RuntimeError("Electron test window lost focus")
                    await asyncio.sleep(0.1)
                    if not (target.window and target.display_id):
                        continue
                    if target != page.foreground():
                        continue
                    await page.page_ready(target)
                    rows = [
                        item
                        for item in await page.elements(target)
                        if item["role"] == "row" and item["name"] == "general"
                    ]

            (row,) = rows
            left, top, right, bottom = row["rect"]
            width, height = target.size
            action = {
                "action": "click",
                "element": "general",
                "x": round((left + right) / 2 / width * 1000),
                "y": round((top + bottom) / 2 / height * 1000),
            }
            page.check(target)
            hits = await page.action_hits(target, action)
            await page.act(target, action, row, expected_hits=hits)
            async with asyncio.timeout(5):
                while not (await page.title()).endswith(" / row"):
                    page.check(target)
                    await asyncio.sleep(0.05)
            # Note (Haoechifan): a duplicate press can arrive after the first title update.
            await asyncio.sleep(0.25)
            page.check(target)
            title = await page.title()
            assert title.endswith("SGLive channel / general opened / row"), title
            print(title)
        finally:
            process.terminate()


async def run(
    executable: str | None, by_id: bool, first_click: str, electron: str | None = None
) -> None:
    if not __debug__:
        raise RuntimeError("Run without -O so the acceptance assertions are enabled")
    previous = front_app()
    pointer = Q.CGEventGetLocation(Q.CGEventCreate(None))
    loop = asyncio.get_running_loop()
    task = asyncio.current_task()

    def cancel(escape: bool, bar_input: bool = False) -> None:
        loop.call_soon_threadsafe(task.cancel)

    monitor = InputMonitor(cancel)
    try:
        page = DesktopPage(monitor, None)
        if electron:
            await electron_channel(page, electron)
            return
        async with async_playwright() as playwright:
            browser = await playwright.chromium.launch(
                headless=False, executable_path=executable
            )
            try:
                tab = await browser.new_page(viewport={"width": 800, "height": 500})
                title = f"SGLive {uuid4().hex[:10]}"
                await tab.route(
                    "**/*",
                    lambda route: route.fulfill(
                        content_type="text/html", body=f"<title>{title}</title>" + HTML
                    ),
                )
                await tab.goto("https://sglive.test/")
                if by_id:
                    await tab.locator("#green").evaluate(
                        """button => {
                            button.setAttribute("aria-label", "Green");
                            button.innerHTML = '<span role="group" aria-label="Caption">Green</span>';
                        }"""
                    )
                await tab.bring_to_front()
                async with asyncio.timeout(8):
                    while title not in await page.title():
                        await asyncio.sleep(0.05)
                target = page.foreground()
                if not target.window or title not in await page.title():
                    raise RuntimeError("Chromium test window is not in front")
                print("Chromium", browser.version)
                await exercise(tab, page, target, by_id, first_click)
            finally:
                await browser.close()
    finally:
        monitor.stop()
        if not monitor.generation:
            Q.CGWarpMouseCursorPosition(pointer)
            previous.activateWithOptions_(0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executable", help="Path to a local Chromium executable")
    parser.add_argument(
        "--by-id",
        action="store_true",
        help="Make the first click by control ID instead of coordinates",
    )
    parser.add_argument(
        "--first",
        choices=["green", "requests", "account", "channel"],
        default="green",
        help="The first control to click; any other than green ends the run after it",
    )
    parser.add_argument(
        "--electron",
        help="Run only the nested channel check with a local Electron executable",
    )
    args = parser.parse_args()
    if args.electron and (args.executable or args.by_id or args.first != "green"):
        parser.error("--electron runs a standalone check and takes no Chromium options")
    asyncio.run(run(args.executable, args.by_id, args.first, args.electron))
