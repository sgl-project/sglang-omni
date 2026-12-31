"""A stop in the middle of a key combination or a drag must not leave the key or the mouse button down."""

import asyncio
import time
from unittest.mock import AsyncMock

import pytest
from gateway.executor import browser as executor_browser
from gateway.executor import options
from gateway.executor.executor import Executor
from gateway.executor.tabs import Tabs
from gateway.session.gateway import Gateway
from gateway.session.listen_ahead import Draft, ListenAhead
from patching import patch_all
from playwright.async_api import Keyboard, Mouse, async_playwright

PAGE = """<textarea id=old autofocus>old</textarea><textarea id=next></textarea>
<script>window.buttons = window.ups = 0; onmouseup = () => ups++; onmousemove = event => window.buttons = event.buttons;
onkeydown = event => { window.held = event.ctrlKey || event.shiftKey || event.altKey || event.metaKey; }</script>"""


@pytest.mark.parametrize(
    "line,busy",
    [
        ("type hello", False),
        ("append hello", False),
        ("key Shift+Tab", False),
        ("drag 100 500 600 600 card", False),
        ("drag 100 500 600 600 card", True),
    ],
)
def test_stop_releases_what_an_action_holds(
    monkeypatch: pytest.MonkeyPatch, line: str, busy: bool
) -> None:
    async def deltas(self, client, image: str, text: str):
        yield line + "\n"

    monkeypatch.setattr(Executor, "deltas", deltas)
    monkeypatch.setattr(executor_browser, "SETTLE_S", 0)
    patch_all(monkeypatch, "executor", "STYLE", "line")

    def start(gateway: Gateway):
        gateway.executor.may_act.set()
        return gateway.executor.run("request")

    asyncio.run(stop_midway(monkeypatch, start, busy))


@pytest.mark.parametrize("busy", [False, True])
def test_stop_releases_a_routed_shortcut(
    monkeypatch: pytest.MonkeyPatch, busy: bool
) -> None:
    def start(gateway: Gateway):
        gateway.executor.may_act.set()
        gateway.task_target = None, None
        return gateway.fast({"action": "press_key", "key": "ControlOrMeta+a"}, 0.0)

    asyncio.run(stop_midway(monkeypatch, start, busy))


def test_stop_releases_what_a_listen_ahead_draft_holds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ListenAhead, "live_check", AsyncMock(return_value=""))
    patch_all(monkeypatch, "session", "MACOS", False)

    def start(gateway: Gateway):
        gateway.executor.may_act.set()
        ahead = ListenAhead(gateway)
        draft = Draft("type hello", action={"action": "type", "text": "hello"})
        return ahead.perform(gateway.executor, draft)

    asyncio.run(stop_midway(monkeypatch, start))


def test_a_drag_stopped_before_the_press_sends_no_release(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def deltas(self, client, image: str, text: str):
        yield "drag 100 500 600 600 card\n"

    monkeypatch.setattr(Executor, "deltas", deltas)
    monkeypatch.setattr(executor_browser, "SETTLE_S", 0)
    patch_all(monkeypatch, "executor", "STYLE", "line")

    def start(gateway: Gateway):
        gateway.executor.may_act.set()
        return gateway.executor.run("request")

    asyncio.run(stop_midway(monkeypatch, start, moving=True))


async def stop_midway(
    monkeypatch: pytest.MonkeyPatch, start, busy: bool = False, moving: bool = False
) -> None:
    held = asyncio.Event()
    real_down = Mouse.down

    async def press(self, key: str) -> None:
        await self.down(key.split("+")[0])
        held.set()
        await asyncio.Event().wait()

    async def type(self, *args, **kwargs) -> None:
        await self.press("a")

    async def move(self, *args, **kwargs) -> None:
        held.set()
        await asyncio.Event().wait()

    async def down(self) -> None:
        await real_down(self)
        held.set()
        await asyncio.Event().wait()

    async with async_playwright() as playwright:
        try:
            browser = await playwright.chromium.launch()
        except Exception as exc:
            pytest.skip(f"no Chromium for Playwright: {exc}")
        page = await browser.new_page(viewport=options.VIEWPORT)
        await page.set_content(PAGE)
        gateway = Gateway()
        gateway.tabs, gateway.broadcast = Tabs([page]), AsyncMock()
        gateway.executor = Executor(
            "", "local", gateway.tabs, gateway.broadcast, AsyncMock(return_value=True)
        )
        with monkeypatch.context() as patch:
            patch.setattr(Keyboard, "press", press)
            patch.setattr(Keyboard, "type", type)
            patch.setattr(Mouse, "down", down)
            if moving:
                patch.setattr(Mouse, "move", move)
            gateway.task = asyncio.create_task(start(gateway))
            await asyncio.wait_for(held.wait(), timeout=10)
            if busy:
                script = (
                    "() => {const end = Date.now() + 1500; while (Date.now() < end);}"
                )
                blocked = asyncio.create_task(page.evaluate(script))
                await asyncio.sleep(0.1)
            started = time.perf_counter()
            await asyncio.wait_for(gateway.stop("user"), timeout=5)
            assert time.perf_counter() - started < 1
        if busy:
            await blocked
        await page.focus("#next")
        await page.keyboard.press("a")
        await page.mouse.move(5, 5)
        assert await page.input_value("#next") == "a"
        assert await page.evaluate("[held, buttons]") == [False, 0]
        if moving:
            assert await page.evaluate("ups") == 0
        await gateway.http.aclose()
        await browser.close()
