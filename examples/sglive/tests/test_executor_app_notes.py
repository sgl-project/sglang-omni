"""The notes on one application join the desktop prompt only while its window is in front."""

import asyncio

import pytest
from gateway.executor import prompts
from gateway.executor.executor import Executor
from gateway.executor.tabs import Tabs
from patching import patch_all


class Window:
    def __init__(self, title: str) -> None:
        self.shown_title = title

    async def title(self) -> str:
        return self.shown_title


def system_prompt(monkeypatch: pytest.MonkeyPatch, title: str) -> str:
    async def ignore(*_: object) -> bool:
        return False

    patch_all(monkeypatch, "executor", "DESKTOP", True)
    executor = Executor("http://model", "test", Tabs([Window(title)]), ignore, ignore)
    executor.draw_help, executor.hold_help, _ = asyncio.run(executor.offers("play"))
    return executor.line_system_prompt()


@pytest.mark.parametrize(
    ("title", "name"),
    [
        ("Google Chrome — 2048", "2048"),
        ("Slay the Spire 2", "slay the spire"),
        ("SLAY THE SPIRE", "slay the spire"),
    ],
)
def test_the_window_in_front_adds_its_notes(
    monkeypatch: pytest.MonkeyPatch, title: str, name: str
) -> None:
    prompt = system_prompt(monkeypatch, title)
    assert prompt == prompts.SYSTEM_PROMPT + prompts.APP_NOTES[name]


@pytest.mark.parametrize(
    "title", ["Mail — Inbox", "Invoice 12048.pdf", "Slay the Dragon", ""]
)
def test_any_other_window_keeps_the_prompt(
    monkeypatch: pytest.MonkeyPatch, title: str
) -> None:
    assert system_prompt(monkeypatch, title) == prompts.SYSTEM_PROMPT


@pytest.mark.parametrize(
    ("title", "note"),
    [
        ("日历 — 工作", prompts.CALENDAR_NOTE),
        ("Notion Calendar — January", ""),
    ],
)
def test_only_the_calendar_of_the_mac_adds_its_note(
    monkeypatch: pytest.MonkeyPatch, title: str, note: str
) -> None:
    """SGLive said done while the details of a new event were open, and Calendar had not saved the event."""
    patch_all(monkeypatch, "executor", "MACOS", True)
    assert system_prompt(monkeypatch, title) == prompts.SYSTEM_PROMPT + note


def test_the_shared_prompt_names_no_application_with_notes() -> None:
    assert prompts.APP_NOTES
    for name in prompts.APP_NOTES.keys() - {"2048"}:
        assert name not in prompts.SYSTEM_PROMPT.lower()
