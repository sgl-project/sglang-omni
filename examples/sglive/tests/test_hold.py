"""Keys held down for a time, alone and together, in a real page."""

import asyncio
import json
import time
from unittest.mock import AsyncMock

import pytest
from gateway.bar.state import describe
from gateway.executor import actions
from gateway.executor import browser as executor_browser
from gateway.executor import options, prompts
from gateway.executor.actions import parse_action
from gateway.executor.executor import Executor
from gateway.executor.tabs import Tabs
from gateway.session.gateway import Gateway
from gateway.tool_calls import ToolCall
from patching import patch_all
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import async_playwright

PAGE = """<form onsubmit="event.preventDefault();document.title='sent'"><input id=text><button id=send>Send</button></form>
<script>window.log = []; window.down = new Set();
onkeydown = event => { down.add(event.key); log.push(["down", event.key, performance.now(), down.size]); };
onkeyup = event => { down.delete(event.key); log.push(["up", event.key, performance.now(), down.size]); };</script>"""


def on_page(check, allow: bool = True) -> None:
    async def run() -> None:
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
                "", "local", gateway.tabs, AsyncMock(), AsyncMock(return_value=allow)
            )
            gateway.executor.may_act.set()
            try:
                await check(page, gateway)
            finally:
                await gateway.http.aclose()
                await browser.close()

    asyncio.run(run())


def script(monkeypatch: pytest.MonkeyPatch, *replies: str) -> list[str]:
    texts: list[str] = []

    async def deltas(self, client, image: str, text: str):
        texts.append(text)
        yield replies[len(texts) - 1]

    monkeypatch.setattr(Executor, "deltas", deltas)
    monkeypatch.setattr(executor_browser, "SETTLE_S", 0)
    patch_all(monkeypatch, "executor", "STYLE", "line")
    return texts


@pytest.mark.parametrize("keys", ["ArrowRight", "ArrowRight+d"])
def test_the_page_sees_the_keys_down_together_for_the_time(
    monkeypatch: pytest.MonkeyPatch, keys: str
) -> None:
    script(monkeypatch, f"hold {keys} 600\n", "done")

    async def check(page, gateway) -> None:
        await gateway.executor.run("request")
        log = await page.evaluate("log")
        names = keys.split("+")
        assert [entry[:2] for entry in log[: len(names)]] == [
            ["down", n] for n in names
        ]
        assert log[len(names) - 1][3] == len(names)
        assert sorted(entry[1] for entry in log[len(names) :]) == sorted(names)
        # The upper bound only tells a hold from a stuck key, as a loaded machine sleeps longer.
        assert 550 < log[len(names)][2] - log[len(names) - 1][2] < 2500
        assert await page.evaluate("down.size") == 0

    on_page(check)


@pytest.mark.parametrize(
    "keys, pressed",
    [
        ("Left", ["ArrowLeft"]),
        ("right+d", ["ArrowRight", "d"]),
        ("Up+Down", ["ArrowUp", "ArrowDown"]),
        ("Shift+Left", ["Shift", "ArrowLeft"]),
        ("space", [" "]),
        ("enter", ["Enter"]),
        ("ctrl+shift", ["Control", "Shift"]),
        ("esc", ["Escape"]),
    ],
)
def test_other_ways_to_write_a_key_hold_it(
    monkeypatch: pytest.MonkeyPatch, keys: str, pressed: list[str]
) -> None:
    script(monkeypatch, f"hold {keys} 100\n", "done")

    async def check(page, gateway) -> None:
        await gateway.executor.run("request")
        log = await page.evaluate("log")
        assert [entry[1] for entry in log if entry[0] == "down"] == pressed
        assert await page.evaluate("down.size") == 0

    on_page(check)


@pytest.mark.parametrize("busy", [False, True])
def test_stop_releases_held_keys(monkeypatch: pytest.MonkeyPatch, busy: bool) -> None:
    script(monkeypatch, "hold ArrowRight+d 3000\n")

    async def check(page, gateway) -> None:
        gateway.task = asyncio.create_task(gateway.executor.run("request"))
        await page.wait_for_function("down.size === 2")
        if busy:
            blocked = asyncio.create_task(
                page.evaluate(
                    "() => {const end = Date.now() + 1500; while (Date.now() < end);}"
                )
            )
            await asyncio.sleep(0.1)
        started = time.perf_counter()
        await gateway.stop("user")
        assert time.perf_counter() - started < 1.2
        if busy:
            await blocked
        await page.wait_for_function("down.size === 0", timeout=1000)
        first, *_, last = await page.evaluate("log")
        assert last[2] - first[2] < 2500

    on_page(check)


def test_a_stop_as_the_hold_ends_releases_the_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def check(page, gateway) -> None:
        real_sleep = asyncio.sleep

        async def sleep(seconds: float) -> None:
            await real_sleep(seconds)
            if seconds == 0.123:
                asyncio.get_running_loop().call_soon(task.cancel)

        with monkeypatch.context() as patch:
            patch.setattr(asyncio, "sleep", sleep)
            task = asyncio.create_task(
                gateway.executor.execute(parse_action("hold ArrowRight 123"))
            )
            with pytest.raises(asyncio.CancelledError):
                await task
        await page.wait_for_function("log.length > 0 && down.size === 0", timeout=2000)

    on_page(check)


@pytest.mark.parametrize(
    "line, pressed, message",
    [
        ("hold ArrowRight+Nope 3000", 1, "Unknown key"),
        ("hold ArrowRight 3001", 0, "hold takes 1 to 3000 milliseconds"),
    ],
)
def test_a_hold_that_fails_leaves_no_key_down(
    monkeypatch: pytest.MonkeyPatch, line: str, pressed: int, message: str
) -> None:
    texts = script(monkeypatch, f"{line}\n", "done")

    async def check(page, gateway) -> None:
        await gateway.executor.run("request")
        log = await page.evaluate("log")
        assert [entry[0] for entry in log] == ["down", "up"] * pressed
        assert "FAILED" in texts[1] and message in texts[1]

    on_page(check)


def test_an_error_during_the_hold_releases_the_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def check(page, gateway) -> None:
        real_sleep = asyncio.sleep

        async def sleep(seconds: float) -> None:
            if seconds == 3:
                raise PlaywrightError("lost")
            await real_sleep(seconds)

        with monkeypatch.context() as patch:
            patch.setattr(asyncio, "sleep", sleep)
            with pytest.raises(PlaywrightError, match="lost"):
                await gateway.executor.execute(parse_action("hold d 3000"))
        await page.wait_for_function("log.length === 2")
        assert await page.evaluate("down.size") == 0

    on_page(check)


@pytest.mark.parametrize(
    "keys, focus, asks",
    [
        ("Space", "#send", True),
        ("space", "#send", True),
        ("ArrowRight+Space", "#send", True),
        ("Enter+d", "#send", True),
        ("Enter+Space", "#text", True),
        ("Delete", None, False),
        ("Shift+Delete", None, True),
        ("ArrowRight+Space", None, False),
        ("ArrowRight+d", "#send", False),
    ],
)
def test_a_risky_hold_asks_first(keys: str, focus: str | None, asks: bool) -> None:
    async def check(page, gateway) -> None:
        await page.evaluate("send.textContent = 'Pay now'")
        if focus:
            await page.focus(focus)
        action = parse_action(f"hold {keys} 500")
        assert await gateway.executor.allowed(action, None) is not asks
        assert await page.evaluate("log") == []

    on_page(check, allow=False)


@pytest.mark.parametrize("keys", ["Space + d", "Space ", " Enter"])
def test_spaces_around_a_held_key_do_not_skip_the_question(keys: str) -> None:
    """A tool call can write the keys with spaces, which the Mac strips before it presses Send."""
    call = ToolCall(
        function={"name": "hold", "arguments": json.dumps({"key": keys, "ms": 500})}
    )

    async def check(page, gateway) -> None:
        await page.evaluate("send.textContent = 'Pay now'")
        await page.focus("#send")
        action = call.action(actions.EXECUTOR_PARAMETERS)
        assert await gateway.executor.allowed(action, None) is False

    on_page(check, allow=False)


def test_the_browser_prompt_explains_hold_last() -> None:
    # In the command list it made Qwen3.8-27B fail ordinary tasks, such as submitting a filled form.
    *commands, last = prompts.BROWSER_LINES.splitlines()
    assert "hold ArrowRight+d 800" in last
    assert not any(line.startswith("hold ") for line in commands)


def test_only_the_exact_form_is_a_command(monkeypatch: pytest.MonkeyPatch) -> None:
    for line in ("hold d 800", "hold ArrowRight+d 800", "hold Shift+ArrowUp 800 ms"):
        assert actions.is_command(line)
    for line in ("hold on 5", "hold the key", "hold ArrowRight 0.8", "hold d"):
        assert not actions.is_command(line)
    # Both Windows and macOS desktop support hold; client-screen mode does not.
    patch_all(monkeypatch, "executor", "DESKTOP", True)
    assert actions.is_command("hold d 800")
    patch_all(monkeypatch, "executor", "MACOS", True)
    assert actions.is_command("hold d 800")
    patch_all(monkeypatch, "executor", "CLIENT", True)
    assert not actions.is_command("hold d 800")


def test_the_tool_call_is_the_same_action() -> None:
    call = ToolCall(
        function={"name": "hold", "arguments": '{"key": "ArrowRight+d", "ms": 800}'}
    )
    text = "<function=hold><parameter=key>ArrowRight+d</parameter><parameter=ms>800</parameter></function>"
    action = parse_action("hold ArrowRight+d 800")
    assert call.action(actions.EXECUTOR_PARAMETERS) == action
    assert actions.parse_tool_call(text, actions.EXECUTOR_PARAMETERS) == action
    assert describe(action) == "hold ArrowRight+d 800 ms"
