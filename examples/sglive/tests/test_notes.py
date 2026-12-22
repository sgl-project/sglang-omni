"""Check the note action and the reminder before leaving a page, with scripted replies instead of a model."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, patch

import httpx
from gateway import executor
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
