"""Check the note action and the reminder before leaving a page, with scripted replies instead of a model."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, patch

import httpx
from gateway import executor
from test_executor_lines import run_script
from test_frame_prefill import jpeg
from test_tasks import ScriptedMac, Target


def run_replies(
    replies: list[str], *, notes: bool = True
) -> tuple[executor.Executor, list[str]]:
    """Runs the scripted replies on two tabs and returns the executor and the prompt text of each step."""
    pages = []
    for title, shade in (("Rules", 0), ("Form", 255)):
        page = AsyncMock()
        page.title.return_value = title
        page.url = f"http://site/{title}"
        page.goto.side_effect = lambda url, page=page, **_: setattr(page, "url", url)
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


def test_typed_line_that_starts_with_note_stays_text(monkeypatch):
    text = (
        "Hi Alex,\nnote that tomorrow is a holiday.\nPlease share this with your team."
    )

    async def check(page, runner, answer, texts) -> None:
        assert await page.input_value("textarea") == text
        assert not runner.notes

    monkeypatch.setattr(executor, "NOTES", True)
    run_script(
        monkeypatch, [f"type {text}", "done"], check, "<textarea autofocus></textarea>"
    )


def test_note_after_a_click_keeps_no_effect_and_stuck(monkeypatch):
    async def check(page, runner, answer, texts) -> None:
        assert len(texts) == 3
        assert "click 900 900   NO EFFECT" in texts[1]
        assert events[-1]["status"] == "stuck"

    events: list[dict] = []
    monkeypatch.setattr(executor, "NOTES", True)
    replies = ["click 900 900\nnote the page is unchanged\n"] * 6
    run_script(monkeypatch, replies, check, events=events)


def test_pages_with_one_title_are_held_separately():
    replies = ["note a\ngoto http://site/email\n", "tab 2\n", "tab 2\n", "done ok\n"]
    runner, prompts = run_replies(replies)
    assert "HELD ONCE" in prompts[2]
    assert runner.tabs.index == 1


class Window(Target):
    @property
    def window(self) -> str:
        return self.application


class Windows(ScriptedMac):
    """A Mac with two applications; every click switches to the other one, as a click on the Dock does."""

    CONTROLS = {"Rules": {}, "Form": {}}

    def foreground(self) -> Window:
        return Window(self.application)

    async def screenshot(self, *, target: Window) -> bytes:
        return jpeg(0 if target.application == "Rules" else 255)

    async def act(self, target, action: dict, control: None, **kwargs) -> None:
        self.log.append(action["action"])
        if action["action"] != "key":
            self.application = {"Rules": "Form", "Form": "Rules"}[self.application]


def run_desktop(replies: list[str]) -> tuple[Windows, list[str]]:
    desktop, prompts = Windows("Rules"), []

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
    assert desktop.log == ["key", "open_app"]


def test_desktop_click_that_left_a_window_without_a_note_is_reported_once():
    leave = "click 500 950 Dock\n"
    _, prompts = run_desktop([leave, leave, leave, "done ok\n"])
    assert "left [Rules]   NOT NOTED" in prompts[1]
    assert prompts[3].count("left [Rules]") == 1


def test_desktop_action_without_effect_suggests_open():
    _, prompts = run_desktop(["key Escape\n", "done ok\n"])
    assert "key Escape   NO EFFECT" in prompts[1] and "write open NAME" in prompts[1]


def test_desktop_windows_with_one_title_are_reported_separately():
    leave = "click 500 950 Dock\n"
    with patch.object(Windows, "title", AsyncMock(return_value="Portal")):
        _, prompts = run_desktop([leave, leave, leave, "done ok\n"])
    assert prompts[3].count("left [Portal]   NOT NOTED") == 2
