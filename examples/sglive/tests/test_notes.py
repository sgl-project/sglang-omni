"""Check the note action and the reminder before leaving a page, with scripted replies instead of a model."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
from gateway import executor
from test_desktop import Desktop
from test_frame_prefill import jpeg


def run_replies(
    replies: list[str], *, notes: bool = True
) -> tuple[executor.Executor, list[str]]:
    """Runs the scripted replies on two tabs and returns the executor and the prompt text of each step."""
    pages = []
    for title, shade in (("Rules", 0), ("Form", 255)):
        page = AsyncMock()
        page.title.return_value = title
        page.screenshot.return_value = jpeg(shade)
        pages.append(page)
    prompts = []

    async def deltas(client: httpx.AsyncClient, image: str, text: str):
        prompts.append(text)
        yield replies[len(prompts) - 1]

    runner = executor.Executor(
        "http://unused/v1",
        "unused",
        executor.Tabs(pages),
        AsyncMock(),
        AsyncMock(return_value=True),
    )
    runner.may_act.set()
    with (
        patch.object(executor, "NOTES", notes),
        patch.object(runner, "deltas", deltas),
    ):
        asyncio.run(runner.run("Fill in the form"))
    return runner, prompts


def test_note_and_switch_in_one_reply_keep_the_note_on_the_next_page():
    runner, prompts = run_replies(["note the owner is Hugo\ntab 2\n", "done ok\n"])
    assert runner.tabs.index == 1
    assert "[tab 1: Rules] the owner is Hugo" in prompts[1]
    assert "HELD ONCE" not in prompts[1]


def test_switch_without_a_note_is_held_once():
    runner, prompts = run_replies(["tab 2\n", "tab 2\n", "done ok\n"])
    assert "HELD ONCE" in prompts[1] and "Form (active)" not in prompts[1]
    assert "Form (active)" in prompts[2]


def test_note_does_not_mark_the_action_before_it_as_without_effect():
    _, prompts = run_replies(["note a\ntab 2\n", "note b\n", "done ok\n"])
    assert "NO EFFECT" not in prompts[2]


def test_without_the_switch_a_note_is_prose_and_nothing_is_held():
    runner, prompts = run_replies(["note a\ntab 2\n", "done ok\n"], notes=False)
    assert runner.tabs.index == 1 and not runner.notes
    assert "Notes:" not in prompts[1]


class Windows(Desktop):
    """A Mac with two applications; every click switches to the other one, as a click on the Dock does."""

    def foreground(self) -> SimpleNamespace:
        return SimpleNamespace(window=self.window, image_size=(1000, 1000))

    async def title(self) -> str:
        return "Rules" if self.window == 1 else "Form"

    async def screenshot(self, *, target: object) -> bytes:
        return jpeg(0 if self.window == 1 else 255)

    async def elements(self, target: object) -> list[dict]:
        return []

    async def act(self, target: object, action: dict, control: None) -> None:
        self.actions.append(action["action"])
        if action["action"] != "key":
            self.window = 3 - self.window


def run_desktop(replies: list[str]) -> tuple[Windows, list[str]]:
    desktop, prompts = Windows(), []

    async def deltas(client: httpx.AsyncClient, image: str, text: str):
        prompts.append(text)
        yield replies[len(prompts) - 1]

    runner = executor.Executor(
        "", "unused", executor.Tabs([desktop]), AsyncMock(), AsyncMock()
    )
    runner.may_act.set()
    with (
        patch.multiple(executor, NOTES=True, DESKTOP=True, MACOS=True),
        patch.object(runner, "deltas", deltas),
    ):
        asyncio.run(runner.run("Fill in the form"))
    return desktop, prompts


def test_desktop_note_is_labeled_with_the_window_title():
    _, prompts = run_desktop(["note the owner is Hugo\nopen Form\n", "done ok\n"])
    assert "[Rules] the owner is Hugo" in prompts[1]
    assert "NOT NOTED" not in prompts[1]


def test_desktop_open_without_a_note_is_held_once_after_the_first_step():
    desktop, prompts = run_desktop(
        ["key Escape\n", "open Form\n", "open Form\n", "done ok\n"]
    )
    assert "HELD ONCE" in prompts[2] and "Active window: Rules" in prompts[2]
    assert "Active window: Form" in prompts[3] and "NOT NOTED" not in prompts[3]
    assert desktop.actions == ["key", "open_app"]


def test_desktop_click_that_left_a_window_without_a_note_is_reported_once():
    leave = "click 500 950 Dock\n"
    _, prompts = run_desktop([leave, leave, leave, "done ok\n"])
    assert "left [Rules]   NOT NOTED" in prompts[1]
    assert prompts[3].count("left [Rules]") == 1


def test_desktop_action_without_effect_suggests_open():
    _, prompts = run_desktop(["key Escape\n", "done ok\n"])
    assert "key Escape   NO EFFECT" in prompts[1] and "write open NAME" in prompts[1]
