"""Check the note action and the reminder before leaving a page, with scripted replies instead of a model."""

from __future__ import annotations

import asyncio
import itertools
from unittest.mock import AsyncMock, Mock, patch

import httpx
import pytest
from gateway.executor import executor, tabs
from patching import patch_all, patched, patched_all
from test_executor_lines import run_script
from test_frame_prefill import jpeg
from test_tasks import ScriptedMac, Target


def run_replies(
    replies: list[str], *, notes: bool = True, is_hung: bool = False
) -> tuple[executor.Executor, list[str]]:
    """Runs the scripted replies on two tabs and returns the executor and the prompt text of each step."""
    pages = []
    for title, shade in (("Rules", 0), ("Form", 255)):
        page = AsyncMock(is_closed=Mock(return_value=False))
        page.title.return_value = title
        if is_hung:
            page.title.side_effect = asyncio.Event().wait
        else:
            pass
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
        tabs.Tabs(pages),
        AsyncMock(),
        AsyncMock(return_value=True),
    )
    runner.may_act.set()
    with (
        patched("executor", "NOTES", notes),
        patch.object(runner, "deltas", deltas),
    ):
        asyncio.run(asyncio.wait_for(runner.run("Fill in the form"), timeout=10))
    return runner, prompts


def test_note_and_switch_in_one_reply_keep_the_note_on_the_next_page():
    runner, prompts = run_replies(["note the owner is Hugo\ntab 2\n", "done ok\n"])
    assert runner.tabs.index == 1
    assert "[tab 1: Rules] the owner is Hugo" in prompts[1]
    assert "HELD ONCE" not in prompts[1]


def test_a_page_that_hangs_does_not_hold_up_a_step():
    """The title for the notes was read without a limit, so a busy page stopped the request for good."""
    _, prompts = run_replies(["note 42\nwait\n", "done ok\n"], is_hung=True)
    assert "[tab 1] 42" in prompts[1]


def test_switch_without_a_note_is_held_once():
    runner, prompts = run_replies(["tab 2\n", "tab 2\n", "done ok\n"])
    assert "HELD ONCE" in prompts[1] and "Form (active)" not in prompts[1]
    assert "Form (active)" in prompts[2]
    assert "Notes:\nnone" in prompts[1]
    assert "tab 2   HELD ONCE: you have no note" in prompts[1]


@pytest.mark.parametrize(
    "first_reply, feedback",
    [
        ("tab 1", "tab 1"),
        ("tab 0", "FAILED: no tab 0"),
        ("tab 3", "FAILED: no tab 3"),
        ("note   \ntab 2", "note   FAILED"),
    ],
)
def test_first_real_tab_switch_still_asks_for_a_note(
    first_reply: str, feedback: str
) -> None:
    """A switch to the current or a missing tab, or an empty note, used up the reminder."""
    _, prompts = run_replies([first_reply, "tab 2", "note 42\ntab 2", "done"])
    assert feedback in prompts[1] and "HELD ONCE" not in prompts[1]
    assert "Rules (active)" in prompts[2] and "tab 2   HELD ONCE" in prompts[2]
    assert "Form (active)" in prompts[3] and "[tab 1: Rules] 42" in prompts[3]


def test_note_does_not_mark_the_action_before_it_as_without_effect():
    _, prompts = run_replies(["note a\ntab 2\n", "note b\n", "done ok\n"])
    assert "NO EFFECT" not in prompts[2]


def test_notes_stay_out_of_the_history_unless_repeated():
    notes = "".join(f"note fact {number}\n" for number in range(12))
    _, prompts = run_replies(["wait\n", notes, "note fact 1\n", "done ok\n"])
    history = [text.split("Actions already done")[1] for text in prompts]
    assert "wait" in history[2] and "note" not in history[2]
    assert history[3].count("note   already under Notes") == 1


def test_section_link_on_a_noted_page_is_not_held_again():
    replies = ["note a\ngoto http://site/Rules#prices\n", "tab 2\n", "done ok\n"]
    runner, prompts = run_replies(replies)
    assert "HELD ONCE" not in prompts[2]
    assert runner.tabs.index == 1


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

    patch_all(monkeypatch, "executor", "NOTES", True)
    run_script(
        monkeypatch, [f"type {text}", "done"], check, "<textarea autofocus></textarea>"
    )


def test_note_after_a_click_keeps_no_effect_and_stuck(monkeypatch):
    async def check(page, runner, answer, texts) -> None:
        assert len(texts) == 3
        assert "click 900 900   NO EFFECT" in texts[1]
        assert events[-1]["status"] == "stuck"

    events: list[dict] = []
    patch_all(monkeypatch, "executor", "NOTES", True)
    replies = ["click 900 900\nnote the page is unchanged\n"] * 6
    run_script(monkeypatch, replies, check, events=events)


def test_pages_with_one_title_are_held_separately():
    replies = ["note a\ngoto http://site/email\n", "tab 2\n", "tab 2\n", "done ok\n"]
    runner, prompts = run_replies(replies)
    assert "HELD ONCE" in prompts[2]
    assert runner.tabs.index == 1


class Windows(ScriptedMac):
    """A Mac with two applications; every click switches to the other one, as a click on the Dock does."""

    CONTROLS = {"Rules": {}, "Form": {}}

    def foreground(self) -> Target:
        return Target(self.application)

    async def screenshot(self, *, target: Target) -> bytes:
        return jpeg(0 if target.application == "Rules" else 255)

    async def act(self, target, action: dict, control: None, **kwargs) -> None:
        self.log.append(action["action"])
        if action["action"] != "key":
            self.application = {"Rules": "Form", "Form": "Rules"}[self.application]


def run_desktop(replies: list[str], *, notes: bool = True) -> tuple[Windows, list[str]]:
    desktop, prompts = Windows("Rules"), []

    async def deltas(client: httpx.AsyncClient, image: str, text: str):
        prompts.append(text)
        yield replies[len(prompts) - 1]

    runner = executor.Executor(
        "", "unused", tabs.Tabs([desktop]), AsyncMock(), AsyncMock()
    )
    runner.may_act.set()
    with (
        patched_all("executor", NOTES=notes, DESKTOP=True, MACOS=True),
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


def test_desktop_window_left_by_a_click_is_reported_until_it_has_a_note():
    leave = "click 500 950 Dock\n"
    _, prompts = run_desktop(
        [leave, leave, "note the owner is Hugo\n" + leave, "done ok\n"]
    )
    assert "NOT NOTED: you left [Rules] without" in prompts[1]
    assert "NOT NOTED: you left [Rules], [Form] without" in prompts[2]
    assert "NOT NOTED: you left [Form] without" in prompts[3]


def test_desktop_window_with_a_changing_title_is_held_once_and_not_reported():
    titles = (f"Inbox ({count} unread)" for count in itertools.count())
    with patch.object(Windows, "title", AsyncMock(side_effect=titles)):
        desktop, prompts = run_desktop(["key Tab\n"] + ["open Form\n"] * 2 + ["done\n"])
    assert desktop.log == ["key", "open_app"]
    assert not any("NOT NOTED" in text for text in prompts)


def test_desktop_click_that_opens_another_document_in_the_window_is_reported():
    async def title(desktop: Windows) -> str:
        return f"Mail {len(desktop.log)}"

    with (
        patch.object(Windows, "title", title),
        patch.object(Target, "window", "Mail"),
    ):
        _, prompts = run_desktop(["click 100 200 Second mail\n", "done ok\n"])
    assert "NOT NOTED: you left [Mail 0] without" in prompts[1]


def test_desktop_only_a_click_without_effect_suggests_open():
    with patch.object(Windows, "act", AsyncMock()):
        _, prompts = run_desktop(["key Escape\n", "click 500 950 Dock\n", "done ok\n"])
    assert (
        "key Escape   NO EFFECT" in prompts[1] and "write open NAME" not in prompts[1]
    )
    assert "Dock   NO EFFECT" in prompts[2] and "write open NAME" in prompts[2]


def test_desktop_windows_with_one_title_are_reported_separately():
    with patch.object(Windows, "title", AsyncMock(return_value="Portal")):
        _, prompts = run_desktop(["click 500 950 Dock\n"] * 2 + ["done ok\n"])
    assert "you left [Portal], [Portal] without" in prompts[2]


def test_desktop_names_the_applications_on_another_screen():
    line = (
        "Active window: Rules\nOn another screen, not in the screenshot: Chrome, Mail\n"
    )
    with patch.object(
        Windows, "apps_on_other_screens", lambda desktop: ["Chrome", "Mail"]
    ):
        _, prompts = run_desktop(["done ok\n"])
    assert line in prompts[0]
    _, prompts = run_desktop(["done ok\n"])
    assert "Active window: Rules\n" in prompts[0]
    assert "On another screen" not in prompts[0]


def test_desktop_tab_click_waits_once_for_a_note() -> None:
    tab = {
        "role": "radio",
        "name": "Answer",
        "rect": (30, 20, 90, 40),
        "inactive_tab": True,
    }
    with (
        patch.object(Windows, "elements", AsyncMock(return_value=[tab])),
        patch.dict(Windows.CONTROLS, {"Rules": {"Answer": (60, 30)}}),
    ):
        desktop, prompts = run_desktop(["click #1\n", "click #1\n", "done\n"])
        assert desktop.log == ["click"]
        assert "HELD ONCE: this action did not run." in prompts[1]
        assert "Active window: Rules" in prompts[1]
        assert "Notes:\nThis is your last look" in prompts[1]
        assert "Active window: Form" in prompts[2]
        assert "Notes:\nnone" in prompts[2] and "HELD ONCE" not in prompts[2]

        desktop, prompts = run_desktop(["note 17 + 25 = 42\nclick #1\n", "done\n"])
        assert desktop.log == ["click"]
        assert "[Rules] 17 + 25 = 42" in prompts[1]
        assert "HELD ONCE" not in prompts[1]

        desktop, prompts = run_desktop(["click Shift #1\n", "done\n"])
        assert desktop.log == ["click"]
        assert "HELD ONCE" not in prompts[1]

        desktop, prompts = run_desktop(["click #1\n", "done\n"], notes=False)
        assert desktop.log == ["click"]
        assert "HELD ONCE" not in prompts[1]

        desktop, prompts = run_desktop(["click #1\n", "note 42\nclick #1\n", "done\n"])
        assert desktop.log == ["click"]
        assert "[Rules] 42" in prompts[2]
        assert "NOT NOTED" not in prompts[2]

        desktop, prompts = run_desktop(["click #1", "note 42", "click #1", "done"])
        assert desktop.log == ["click"]
        assert ["This is your last look" in text for text in prompts] == [
            False,
            True,
            False,
            False,
        ]
        assert "[Rules] 42" in prompts[3] and "HELD ONCE" not in prompts[3]


def test_windows_desktop_tab_click_waits_once_for_a_note() -> None:
    """Clicking an unselected tab on Windows desktop holds once for a note before switching."""

    class WindowsDesktopMouse:
        size = (1280, 800)

        def __init__(self, log: list[str], switch_tab: list[str]) -> None:
            self.log = log
            self.switch_tab = switch_tab

        def point(self, x: int, y: int) -> tuple[int, int]:
            return x, y

        async def click(self, x: int, y: int) -> None:
            self.log.append("click")
            self.switch_tab[0] = {"Sum": "Answer", "Answer": "Sum"}[self.switch_tab[0]]

    class WindowsDesktopPage:
        url = "desktop://windows"

        def __init__(self) -> None:
            self.log: list[str] = []
            self.active_tab = ["Sum"]
            self.mouse = WindowsDesktopMouse(self.log, self.active_tab)

        def foreground(self) -> int:
            return 101

        async def title(self) -> str:
            return self.active_tab[0]

        async def screenshot(self, **kwargs) -> bytes:
            return jpeg(0 if self.active_tab[0] == "Sum" else 255)

        async def elements(
            self,
        ) -> list[dict[str, str | bool | tuple[int, int, int, int]]]:
            if self.active_tab[0] == "Sum":
                return [
                    {
                        "role": "tab",
                        "name": "Sum",
                        "state": " [selected]",
                        "rect": (10, 10, 100, 40),
                    },
                    {
                        "role": "tab",
                        "name": "Answer",
                        "state": "",
                        "rect": (110, 10, 220, 40),
                        "inactive_tab": True,
                    },
                ]
            else:
                return [
                    {
                        "role": "tab",
                        "name": "Sum",
                        "state": "",
                        "rect": (10, 10, 100, 40),
                        "inactive_tab": True,
                    },
                    {
                        "role": "tab",
                        "name": "Answer",
                        "state": " [selected]",
                        "rect": (110, 10, 220, 40),
                    },
                ]

        async def focused_label(self) -> str:
            return ""

    def run_windows(
        replies: list[str], *, notes: bool = True
    ) -> tuple[WindowsDesktopPage, list[str]]:
        desktop, prompts = WindowsDesktopPage(), []

        async def deltas(client: httpx.AsyncClient, image: str, text: str):
            prompts.append(text)
            yield replies[len(prompts) - 1]

        runner = executor.Executor(
            "", "unused", tabs.Tabs([desktop]), AsyncMock(), AsyncMock()
        )
        runner.may_act.set()
        with (
            patched_all("executor", NOTES=notes, DESKTOP=True, MACOS=False),
            patch.object(runner, "deltas", deltas),
        ):
            asyncio.run(runner.run("Copy the sum to Answer"))
        return desktop, prompts

    desktop, prompts = run_windows(["click #2\n", "note 42\nclick #2\n", "done\n"])
    assert desktop.log == ["click"]
    assert "HELD ONCE: this action did not run." in prompts[1]
    assert "Active window: Sum" in prompts[1]
    assert "Notes:\nThis is your last look" in prompts[1]
    assert "Active window: Answer" in prompts[2]
    assert "[Sum] 42" in prompts[2]
    assert "NOT NOTED" not in prompts[2]

    _, prompts = run_windows(["click 500 500 OK\nnote 42\n", "done\n"])
    # The clicked control's name used to replace the window's.
    assert "[Sum] 42" in prompts[1]

    desktop, prompts = run_windows(["click #1\n", "done\n"])
    assert desktop.log == ["click"]
    assert "HELD ONCE" not in prompts[1]

    desktop, prompts = run_windows(["click #2\n", "done\n"], notes=False)
    assert desktop.log == ["click"]
    assert "HELD ONCE" not in prompts[1]
