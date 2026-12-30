"""Clicks with a key held down, in a real page."""

import asyncio
from unittest.mock import AsyncMock

import pytest
from gateway.bar.state import describe
from gateway.executor.actions import is_command, parse_action
from gateway.executor.executor import Executor
from gateway.executor.options import VIEWPORT
from gateway.executor.tabs import Tabs
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import async_playwright

PAGE = """<div id=box style="position:fixed;inset:0"></div><script>window.log = [];
onclick = event => log.push([event.metaKey || event.ctrlKey, event.shiftKey, event.altKey]);
oncontextmenu = () => log.push("menu");</script>"""


def click_and_read(line: str, fail: bool = False) -> list:
    """The keys the page saw during the click of this line, then during a plain click after it."""

    async def run() -> list:
        async with async_playwright() as playwright:
            try:
                browser = await playwright.chromium.launch()
            except Exception as exc:
                pytest.skip(f"no Chromium for Playwright: {exc}")
            page = await browser.new_page(viewport=VIEWPORT)
            await page.set_content(PAGE)
            agent = Executor("", "local", Tabs([page]), AsyncMock(), AsyncMock())
            if fail:
                click, page.mouse.click = page.mouse.click, AsyncMock(
                    side_effect=PlaywrightError("lost")
                )
                with pytest.raises(PlaywrightError, match="lost"):
                    await agent.execute(parse_action(line))
                page.mouse.click = click
                # The release is sent without waiting for it, as after a stop.
                await asyncio.sleep(0.1)
            else:
                await agent.execute(parse_action(line))
            await page.mouse.click(10, 10)
            log = await page.evaluate("log")
            await browser.close()
            return log

    return asyncio.run(run())


@pytest.mark.parametrize(
    "line,keys",
    [
        ("click Control 500 500 Budget", [True, False, False]),
        ("click command 500 500 Budget", [True, False, False]),
        ("click Shift 500 500 Budget", [False, True, False]),
        ("click Control+Shift 500 500 Budget", [True, True, False]),
        ("click 500 500 Shift", [False, False, False]),
    ],
)
def test_the_page_sees_the_key_during_that_click_only(line: str, keys: list) -> None:
    assert click_and_read(line) == [keys, [False, False, False]]


def test_a_click_that_fails_leaves_no_key_down() -> None:
    assert click_and_read("click Shift 500 500 Budget", fail=True) == [
        [False, False, False]
    ]


@pytest.mark.parametrize(
    "line,action",
    [
        ("click Shift #4", {"action": "click", "id": 4, "modifiers": "Shift"}),
        (
            "click Command 30 40 NAME Budget",
            {
                "action": "click",
                "x": 30,
                "y": 40,
                "element": "Budget",
                "modifiers": "Command",
            },
        ),
        (
            "click 30 40 Shift 5",
            {"action": "click", "x": 30, "y": 40, "element": "Shift 5"},
        ),
    ],
)
def test_the_key_comes_before_the_place(line: str, action: dict) -> None:
    assert parse_action(line) == action


def test_the_user_sees_which_key_is_held() -> None:
    action = parse_action("click Shift 30 40 Budget")
    assert describe(action) == "Shift-click Budget"
    assert describe(action, chinese=True) == "按住 Shift 点击 Budget"


@pytest.mark.parametrize(
    "line, wanted",
    [
        (
            "hold Control 201 495 Report.pdf",
            {"action": "click", "modifiers": "Control"},
        ),
        ("hold Shift 201 495", {"action": "click", "modifiers": "Shift"}),
        ("hold Shift 800", {"action": "hold", "key": "Shift", "ms": 800}),
        ("hold 201 495 800 Record", {"action": "long_press", "ms": 800}),
    ],
)
def test_a_click_with_a_key_held_can_be_written_as_hold(line, wanted) -> None:
    assert is_command(line)
    assert wanted.items() <= parse_action(line).items()
