"""Clarification barriers and progress updates without model or desktop access."""

from __future__ import annotations

import asyncio
import io
import json
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from gateway.bar.state import Bar
from gateway.executor import actions
from gateway.executor import browser as executor_browser
from gateway.executor import executor, model
from gateway.executor import prompts as executor_prompts
from gateway.executor import wait as executor_wait
from gateway.executor.executor import IGNORED, Ask, Executor
from gateway.executor.screen import ScreenSample, reacted_to_send
from gateway.executor.tabs import Tabs
from gateway.session.tts import speech_text_for_event
from patching import patch_all
from PIL import Image, ImageDraw, ImageFont
from playwright.async_api import Error as PlaywrightError


def test_cli_main_enables_execution_and_asks_free_text_separately_from_confirmation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    page = AsyncMock(on=Mock())
    page.context = Mock()
    browser = AsyncMock()
    browser.new_page.return_value = page
    playwright = Mock()
    playwright.chromium.launch = AsyncMock(return_value=browser)
    entered = Mock()
    read_answer = Mock(return_value="Use Downloads")

    @asynccontextmanager
    async def fake_playwright() -> AsyncIterator[Mock]:
        yield playwright

    async def run(agent: Executor, task: str) -> str:
        entered(task)
        assert agent.may_act.is_set() and agent.ask is not None
        assert await agent.ask("Which folder?") == "Use Downloads"
        assert not await agent.confirm({"action": "click", "target": "Send"})
        return "Finished"

    monkeypatch.setattr(executor, "async_playwright", fake_playwright)
    monkeypatch.setattr(Executor, "run", run)
    monkeypatch.setattr("builtins.input", read_answer)
    monkeypatch.setattr(
        sys,
        "argv",
        ["executor", "Find the report", "--model", "test", "--confirm", "no"],
    )
    asyncio.run(executor.main())
    entered.assert_called_once_with("Find the report")
    read_answer.assert_called_once_with("Which folder?\n> ")
    browser.close.assert_awaited_once()


def line_executor(
    monkeypatch: pytest.MonkeyPatch, replies: list[str], ask: Ask | None = None
) -> tuple[Executor, list[str], list[asyncio.Event]]:
    patch_all(monkeypatch, "executor", "DESKTOP", True)
    patch_all(monkeypatch, "executor", "MACOS", False)
    patch_all(monkeypatch, "executor", "STYLE", "line")
    monkeypatch.setattr(executor_browser, "DRAFT_STEPS", False)
    patch_all(monkeypatch, "executor", "DUMP_DIR", None)
    monkeypatch.setattr(executor, "MAX_STEPS", 30)
    monkeypatch.setattr(executor_browser, "SETTLE_S", 0)
    page = Mock()
    page.foreground.return_value = "window"
    page.elements = AsyncMock(return_value=[])
    page.action_hits = AsyncMock(return_value=())
    page.title = AsyncMock(return_value="Test window")
    agent = Executor(
        "https://example.test/v1",
        "test",
        Tabs([page]),
        AsyncMock(),
        AsyncMock(),
        ask=ask,
    )
    screenshot = io.BytesIO()
    Image.new("RGB", (16, 10)).save(screenshot, "PNG")
    agent.screenshot = AsyncMock(return_value=screenshot.getvalue())
    agent.execute = AsyncMock()
    agent.is_risky = AsyncMock(return_value=False)
    prompts: list[str] = []
    closed = [asyncio.Event() for _ in range(len(replies))]

    async def deltas(
        client: httpx.AsyncClient, image: str, text: str, system: str = ""
    ) -> AsyncIterator[str]:
        index = len(prompts)
        prompts.append(text)
        try:
            yield replies[index]
        finally:
            closed[index].set()

    monkeypatch.setattr(agent, "deltas", deltas)
    return agent, prompts, closed


def fake_browser_executor(
    monkeypatch: pytest.MonkeyPatch, replies: list[str]
) -> tuple[Executor, list[str], list[asyncio.Event]]:
    """A browser-mode run whose adaptive waits never show a visible change."""
    agent, prompts, closed = line_executor(monkeypatch, replies)
    page = agent.page
    page.url = "http://fake.test/calendar"
    page.is_closed = Mock(return_value=False)
    handle = Mock()
    handle.dispose = AsyncMock()
    page.evaluate_handle = AsyncMock(return_value=handle)
    page.evaluate = AsyncMock(return_value=None)
    patch_all(monkeypatch, "executor", "DESKTOP", False)
    patch_all(monkeypatch, "executor", "MACOS", False)
    patch_all(monkeypatch, "executor", "EVENT_DRIVEN", True)
    patch_all(monkeypatch, "executor", "MAX_STEPS", 25)

    async def no_visible_change(self, capture, **kwargs):
        return None

    monkeypatch.setattr(executor_wait.WaitPace, "wait", no_visible_change)
    return agent, prompts, closed


def test_browser_dialogue_rules_stay_on_their_command_lines() -> None:
    # Next to the typing rules, they made Qwen submit a form with its dropdown still on the placeholder.
    for word in ("question", "progress", "clarification"):
        assert word not in executor_prompts.LINE_RULES.lower()
    commands = dict(
        line.split(" ", 1)
        for line in executor_prompts.BROWSER_LINES.splitlines()
        if " " in line
    )
    assert "then continue" in commands["progress"]
    assert "stop until the reply" in commands["question"]
    assert "never replaces the confirmation" in commands["question"]


def test_desktop_rules_say_to_ask_instead_of_guessing() -> None:
    assert executor_prompts.COMMUNICATION_RULES in executor_prompts.DESKTOP_RULES
    assert "instead of guessing" in executor_prompts.COMMUNICATION_RULES


def test_progress_is_not_a_screen_action_or_an_unverified_done(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        agent, prompts, closed = line_executor(
            monkeypatch, ["progress Found the requested report\ndone Report is ready\n"]
        )
        agent.may_act.set()
        assert await agent.run("Find the report") == "Report is ready"
        assert len(prompts) == 1 and closed[0].is_set()
        events = [call.args[0] for call in agent.emit.await_args_list]
        assert events[0] == {
            "type": "assistant_message",
            "kind": "progress",
            "text": "Found the requested report",
        }
        assert events[-1]["type"] == "done"
        assert not agent.metrics
        agent.execute.assert_not_awaited()
        agent.confirm.assert_not_awaited()

    asyncio.run(run())


def test_repeated_request_after_reset_cannot_reuse_a_previous_sent_claim(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The real repro: run 1 sent; run 2's first done had no action at all."""

    async def run() -> None:
        task = "回复这封信，说明天见，然后发出去"
        answer = "已回复“明天见”并发送。"
        agent, prompts, closed = line_executor(
            monkeypatch,
            [
                "type 明天见\nclick 500 600 Send\n",
                f"done {answer}\n",
                # Same session, reset page, same request: this used to be
                # accepted without any action in the second run.
                f"done {answer}\n",
                "click 500 600 Send\n",
                f"done {answer}\n",
                f"done {answer}\n",
            ],
        )
        agent.may_act.set()
        assert await agent.run(task) == answer
        assert agent.execute.await_count == 2

        agent.page.url = "http://fake.test/reset?run=second"
        image = io.BytesIO()
        Image.new("RGB", (16, 10), "white").save(image, "PNG")
        agent.screenshot = AsyncMock(return_value=image.getvalue())
        assert await agent.run(task) == answer
        assert agent.execute.await_count == 3
        assert any("这次请求还没有动作成功" in prompt for prompt in prompts)

    asyncio.run(run())


def test_failed_attempt_does_not_make_a_sent_claim_valid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed click is not a send, so a following claim still needs verification."""

    async def run() -> None:
        task = "回复这封信，说明天见，然后发出去"
        answer = "已回复“明天见”并发送。"
        agent, prompts, closed = line_executor(
            monkeypatch,
            [
                "click 500 600 #5\n",
                "click 500 600 Reply\n",
                f"done {answer}\n",
                "done 这次请求还没有动作成功，所以没有发送。\n",
            ],
        )
        agent.execute = AsyncMock(
            side_effect=[
                PlaywrightError("No control #5 exists"),
                PlaywrightError("Action target changed before dispatch"),
            ]
        )
        agent.may_act.set()
        assert await agent.run(task) == "这次请求还没有动作成功，所以没有发送。"
        assert agent.execute.await_count == 2
        assert any(
            "这次请求还没有动作成功" in prompt
            and "Action target changed before dispatch" in prompt
            for prompt in prompts
        )

    asyncio.run(run())


def test_repeating_a_no_action_sent_claim_is_not_accepted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One warning is not permission to keep claiming a send that never ran."""

    async def run() -> None:
        task = "回复这封信，说明天见，然后发出去"
        answer = "已回复“明天见”并发送。"
        agent, prompts, closed = line_executor(
            monkeypatch,
            [f"done {answer}\n", f"done {answer}\n"],
        )
        agent.chinese = True
        agent.may_act.set()
        expected = "本次没有执行任何操作。" + answer
        assert await agent.run(task) == answer
        agent.execute.assert_not_awaited()
        events = [call.args[0] for call in agent.emit.await_args_list]
        assert events[-1]["status"] == "completed"
        assert events[-1]["answer"] == expected

    asyncio.run(run())


@pytest.mark.parametrize(
    "task,answer",
    [
        ("发出去了吗？", "已经发送了，页面上显示“邮件已发送”。"),
        ("Was it sent?", "Yes, it was already sent."),
        ("Did Kai send the report?", "Yes, Kai sent the report at 9:30."),
        ("快递发货了吗", "已发出，预计明天到。"),
    ],
)
def test_true_status_answers_still_reach_the_user(
    monkeypatch: pytest.MonkeyPatch, task: str, answer: str
) -> None:
    """A read-only true answer gets the no-action note, not a step-limit loop."""
    agent, prompts, closed = line_executor(
        monkeypatch, [f"done {answer}\n", f"done {answer}\n"]
    )
    agent.chinese = not task.isascii()
    agent.may_act.set()
    expected = (
        "本次没有执行任何操作。" + answer
        if not task.isascii()
        else ("No action was performed for this request. " + answer)
    )
    assert asyncio.run(agent.run(task)) == answer
    agent.execute.assert_not_awaited()
    events = [call.args[0] for call in agent.emit.await_args_list]
    assert events[-1]["status"] == "completed"
    assert events[-1]["answer"] == expected


def test_repeating_a_sent_claim_in_english_uses_an_english_prefix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    answer = "Sent the report."
    agent, prompts, closed = line_executor(
        monkeypatch, [f"done {answer}\n", f"done {answer}\n"]
    )
    agent.may_act.set()
    expected = "No action was performed for this request. " + answer
    assert asyncio.run(agent.run("Send the report")) == answer
    events = [call.args[0] for call in agent.emit.await_args_list]
    assert events[-1]["status"] == "completed"


@pytest.mark.parametrize(
    "task",
    ["Send José the report", "Send the report, I’m running late"],
)
def test_an_accent_or_a_curly_apostrophe_keeps_the_english_prefix(
    monkeypatch: pytest.MonkeyPatch, task: str
) -> None:
    """A request with a letter outside ASCII and no Chinese got the Chinese prefix."""
    answer = "Sent the report."
    agent, prompts, closed = line_executor(
        monkeypatch, [f"done {answer}\n", f"done {answer}\n"]
    )
    agent.may_act.set()
    assert asyncio.run(agent.run(task)) == answer
    events = [call.args[0] for call in agent.emit.await_args_list]
    assert events[-1]["answer"] == "No action was performed for this request. " + answer


@pytest.mark.parametrize(
    "chinese,task,note,retry_note",
    [
        (
            False,
            'Session so far:\nUser: "回复这封信，说明天见"\nThe user now says: "Send the report"',
            "No action was performed for this request. ",
            "Trying a different approach (1/2)",
        ),
        (
            True,
            'Session so far:\nUser: "Open the inbox"\nThe user now says: "把报告发出去"',
            "本次没有执行任何操作。",
            "换个办法再试（1/2）",
        ),
    ],
)
def test_notes_are_in_the_language_the_session_gives(
    monkeypatch: pytest.MonkeyPatch,
    chinese: bool,
    task: str,
    note: str,
    retry_note: str,
) -> None:
    """An earlier request of the session in Chinese made the notes of an English request Chinese."""
    answer = "Sent the report."
    agent, prompts, closed = line_executor(
        monkeypatch,
        ["cannot There is no Send button.\n", f"done {answer}\n", f"done {answer}\n"],
    )
    agent.chinese = chinese
    agent.may_act.set()
    assert asyncio.run(agent.run(task)) == answer
    events = [call.args[0] for call in agent.emit.await_args_list]
    assert {
        "type": "assistant_message",
        "kind": "progress",
        "text": retry_note,
    } in events
    assert events[-1]["answer"] == note + answer


def chat_screen(
    sent: bool = False,
    caret: bool = False,
    hover: bool = False,
    draft: bool = False,
    note: str = "",
    note_at: tuple[int, int] = (300, 600),
) -> bytes:
    image = Image.new("RGB", (1280, 800), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle(
        (280, 730, 1170, 780), outline="black" if caret else "silver", width=3
    )
    font = ImageFont.load_default(13)
    draw.text((320, 746), "See you tomorrow at ten" if draft else "", "black", font)
    draw.text(note_at, note, "black", font)
    draw.rectangle((1185, 735, 1255, 775), fill="mediumblue" if hover else "blue")
    if sent:
        draw.rectangle((1190, 100, 1250, 134), fill="palegreen")
    if caret:
        draw.rectangle((300, 745, 301, 765), fill="black")
    output = io.BytesIO()
    image.save(output, "PNG")
    return output.getvalue()


@pytest.mark.parametrize(
    ("after", "expected"),
    [
        (chat_screen(sent=True, draft=True), True),
        (chat_screen(note="Sent: See you tomorrow", draft=True), True),
        (
            chat_screen(note="Sent: See you", note_at=(1130, 712), draft=True),
            True,
        ),
        (chat_screen(), True),
        (chat_screen(hover=True, draft=True), False),
    ],
)
def test_a_short_message_or_a_line_of_text_is_seen_but_a_lost_focus_is_not(
    after: bytes, expected: bool
) -> None:
    """On a Mac every normal send was called unconfirmed: the filter against thin lines dropped the text too."""
    before = ScreenSample(chat_screen(caret=True, draft=True))
    assert reacted_to_send(before, ScreenSample(after), (1220.4, 755.5)) is expected


@pytest.mark.parametrize("method", ["accessibility", "pointer"])
def test_send_without_page_change_is_not_sent(
    monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    """A press that reports success is not proof that Chrome sent the message."""
    answer = "已回复“明天见”并发送。"
    agent, prompts, closed = line_executor(
        monkeypatch,
        [
            "click 500 600 Send\n",
            f"done {answer}\n",
            "done 页面没有变化，没有发送。\n",
        ],
    )
    agent.execute = AsyncMock(return_value={"execution_method": method})
    agent.may_act.set()
    assert (
        asyncio.run(agent.run("回复这封信，说明天见，然后发出去"))
        == "页面没有变化，没有发送。"
    )
    agent.execute.assert_awaited_once()
    events = [call.args[0] for call in agent.emit.await_args_list]
    assert any(event.get("status") == "failed" for event in events)


@pytest.mark.parametrize("element", ["发送", "发 送"])
def test_chinese_send_button_also_requires_a_page_change(
    monkeypatch: pytest.MonkeyPatch, element: str
) -> None:
    agent, prompts, closed = line_executor(
        monkeypatch,
        [
            f"click 500 600 {element}\n",
            "done 已发送。\n",
            "done 没看到发出去，请核对。\n",
        ],
    )
    agent.execute = AsyncMock(return_value={"execution_method": "accessibility"})
    agent.may_act.set()
    assert asyncio.run(agent.run("发送这封邮件")) == "没看到发出去，请核对。"
    agent.execute.assert_awaited_once()
    events = [call.args[0] for call in agent.emit.await_args_list]
    assert any(event.get("status") == "failed" for event in events)


@pytest.mark.parametrize("retry", ["enter\n", "key cmd+Enter\n", "key space\n"])
def test_unconfirmed_send_is_not_retried_or_submitted_again(
    monkeypatch: pytest.MonkeyPatch, retry: str
) -> None:
    """After an accessibility Send has no effect, retrying can send three times."""
    agent, prompts, closed = line_executor(
        monkeypatch,
        [
            "click 500 600 Send\n",
            "click 500 600 Send\n",
            retry,
            "done 页面没有变化，没有发送。\n",
        ],
    )
    agent.execute = AsyncMock(return_value={"execution_method": "accessibility"})
    agent.may_act.set()
    assert (
        asyncio.run(agent.run("回复这封信，说明天见，然后发出去"))
        == "页面没有变化，没有发送。"
    )
    agent.execute.assert_awaited_once()
    events = [call.args[0] for call in agent.emit.await_args_list]
    assert any(event.get("status") == "failed" for event in events)


@pytest.mark.parametrize("closing", ["done 已回复并发送。\n", "done 没有发送成功。\n"])
def test_text_typed_before_an_unseen_send_does_not_vouch_for_it(
    monkeypatch: pytest.MonkeyPatch, closing: str
) -> None:
    """The typing succeeded, so in Chrome the reply was reported as sent on a page that never changed."""
    agent, prompts, closed = line_executor(
        monkeypatch,
        [
            "click 500 300 正文\n",
            "click 500 600 发送\n",
            "key space\n",
            "done 已回复并发送。\n",
            closing,
            closing,
        ],
    )
    agent.execute = AsyncMock(return_value={"execution_method": "accessibility"})
    agent.may_act.set()
    answer = asyncio.run(agent.run("回复这封信，说明天见，然后发出去"))
    assert agent.execute.await_count == 2
    assert answer in ("没看到发出去，请核对", "没有发送成功。")
    done = agent.emit.await_args_list[-1].args[0]
    assert (done["type"], done["answer"]) == ("done", answer)


def test_slow_send_change_releases_the_block_for_other_clicks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A page that changes after 1 s is confirmed; other clicks still run."""
    agent, prompts, closed = line_executor(
        monkeypatch,
        [
            "click 500 600 Send\n",
            "click 500 600 Next\n",
            "done 已完成。\n",
        ],
    )
    agent.execute = AsyncMock(return_value={"execution_method": "accessibility"})
    base = agent.screenshot.return_value
    changed = io.BytesIO()
    Image.new("RGB", (16, 10), "red").save(changed, "PNG")
    shots = [0]

    def shot():
        shots[0] += 1
        return changed.getvalue() if shots[0] >= 3 else base

    agent.screenshot = AsyncMock(side_effect=shot)
    agent.may_act.set()
    assert asyncio.run(agent.run("发送并打开下一页")) == "已完成。"
    assert agent.execute.await_count == 2


def test_a_short_message_that_shows_up_late_confirms_the_send(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The bubble came after the 2 s check and is too small to move the screen's mean."""
    agent, prompts, closed = line_executor(
        monkeypatch, ["click 953 944 发送\n", "done 已回复并发送。\n"]
    )
    agent.execute = AsyncMock(return_value={"execution_method": "pointer"})
    agent.emit = AsyncMock()

    def shot():
        return chat_screen(
            sent=any("没看到发出去" in str(call) for call in agent.emit.await_args_list)
        )

    agent.screenshot = AsyncMock(side_effect=shot)
    agent.may_act.set()
    assert asyncio.run(agent.run("回复好的，然后发出去")) == "已回复并发送。"
    assert agent.execute.await_count == 1


def test_a_draft_typed_in_the_same_reply_is_no_sign_of_a_send(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The step's screenshot was older than the draft, so the draft itself looked like the page's answer."""
    agent, prompts, closed = line_executor(
        monkeypatch,
        [
            "click 500 943 正文\ntype See you tomorrow at ten\nclick 953 944 发送\n",
            "done 已回复并发送。\n",
            "done 没有发送成功。\n",
        ],
    )
    monkeypatch.setattr(executor, "DESKTOP", True)
    typed = []

    async def execute(action: dict) -> dict:
        typed.append(action["action"] == "type")
        return {"execution_method": "accessibility"}

    agent.execute = execute
    agent.emit = AsyncMock()
    agent.screenshot = AsyncMock(side_effect=lambda: chat_screen(draft=any(typed)))
    agent.may_act.set()
    assert asyncio.run(agent.run("回复明天十点见，然后发出去")) == "没有发送成功。"
    assert len(typed) == 3


def test_a_hold_that_begins_at_the_screenshot_before_a_send_drops_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agent, prompts, closed = line_executor(
        monkeypatch,
        ["type See you at ten\nclick 953 944 发送\n", "done 没有发送。\n"],
    )
    monkeypatch.setattr(executor, "DESKTOP", True)
    pressed, held = [], []

    async def execute(action: dict) -> dict:
        pressed.append((action["action"], agent.may_act.is_set()))
        return {"execution_method": "pointer"}

    async def screenshot() -> bytes:
        if pressed and not held:
            held.append(True)
            agent.may_act.clear()
            asyncio.get_running_loop().call_later(0.2, agent.may_act.set)
        else:
            pass
        return chat_screen(draft=bool(pressed))

    agent.execute = execute
    agent.screenshot = screenshot
    agent.may_act.set()
    assert asyncio.run(agent.run("回复十点见，然后发出去")) == "没有发送。"
    assert pressed == [("type", True)]


def test_no_action_done_does_not_resend_when_the_user_only_asks_what_happened(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A status question is not a request to send again."""

    async def run() -> None:
        answer = "这次请求还没有执行过任何动作，所以没有发送。"
        agent, prompts, closed = line_executor(
            monkeypatch, ["done 已回复并发送。\n", f"done {answer}\n"]
        )
        agent.may_act.set()
        assert await agent.run("发出去了吗") == answer
        agent.execute.assert_not_awaited()
        assert any("这次请求还没有动作成功" in prompt for prompt in prompts)

    asyncio.run(run())


def test_no_action_done_remains_valid_for_an_ordinary_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        agent, prompts, closed = line_executor(monkeypatch, ["done 2 + 2 = 4\n"])
        agent.may_act.set()
        assert await agent.run("What is 2+2?") == "2 + 2 = 4"
        agent.execute.assert_not_awaited()

    asyncio.run(run())


def test_question_closes_stream_then_waits_for_adoption_and_refreshes_after_reply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        entered = asyncio.Event()
        reply = asyncio.get_running_loop().create_future()

        async def ask(text: str) -> str:
            assert text == "Which folder?"
            assert closed[0].is_set()
            assert agent.screenshot.await_count == 1
            entered.set()
            return await reply

        agent, prompts, closed = line_executor(
            monkeypatch,
            ["question Which folder?\nkey ArrowRight\n", "done Finished\n"],
            ask,
        )
        task = asyncio.create_task(agent.run("Save the report"))
        try:
            await asyncio.wait_for(closed[0].wait(), 2)
            assert not entered.is_set()
            agent.may_act.set()
            await asyncio.wait_for(entered.wait(), 2)
            assert len(prompts) == 1
            agent.execute.assert_not_awaited()
            reply.set_result("Use Downloads")
            assert await asyncio.wait_for(task, 2) == "Finished"
            assert agent.screenshot.await_count == 2
            assert "Which folder?" in prompts[1] and "Use Downloads" in prompts[1]
            agent.execute.assert_not_awaited()
            agent.confirm.assert_not_awaited()
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(run())


@pytest.mark.parametrize("adopted", [False, True])
def test_cancellation_does_not_resume_an_unanswered_question(
    monkeypatch: pytest.MonkeyPatch, adopted: bool
) -> None:
    async def run() -> None:
        entered = asyncio.Event()
        reply = asyncio.get_running_loop().create_future()

        async def ask(text: str) -> str:
            entered.set()
            return await reply

        agent, prompts, closed = line_executor(
            monkeypatch, ["question Which account?\nkey Enter\n"], ask
        )
        if adopted:
            agent.may_act.set()
        task = asyncio.create_task(agent.run("Open the report"))
        await asyncio.wait_for(closed[0].wait(), 2)
        if adopted:
            await asyncio.wait_for(entered.wait(), 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert len(prompts) == 1 and entered.is_set() is adopted
        agent.execute.assert_not_awaited()
        agent.confirm.assert_not_awaited()
        if adopted:
            assert reply.cancelled()

    asyncio.run(run())


def test_clarification_outlives_the_rolling_action_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        replies = ["question Which account?\n"]
        replies += [f"progress Important checkpoint {index}\n" for index in range(13)]
        replies += ["done Complete\n"]
        ask = AsyncMock(return_value="Personal")
        agent, prompts, closed = line_executor(monkeypatch, replies, ask)
        agent.may_act.set()
        assert await agent.run("Prepare the report") == "Complete"
        assert len(prompts) == len(replies)
        assert "Which account?" in prompts[-1] and "Personal" in prompts[-1]
        ask.assert_awaited_once_with("Which account?")

    asyncio.run(run())


def test_progress_does_not_replace_or_duplicate_a_following_screen_action(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        agent, prompts, closed = line_executor(
            monkeypatch,
            [
                "progress Found the target\nkey ArrowRight\ndone Finished\n",
                "done Finished\n",
            ],
        )
        agent.may_act.set()
        assert await agent.run("Move right") == "Finished"
        agent.execute.assert_awaited_once_with({"action": "key", "key": "ArrowRight"})
        assert len(agent.metrics) == 1 and len(prompts) == 2
        events = [call.args[0] for call in agent.emit.await_args_list]
        assert sum(event["type"] == "assistant_message" for event in events) == 1
        assert sum(event["type"] == "action" for event in events) == 1

    asyncio.run(run())


def test_answering_a_question_does_not_authorize_a_sensitive_action(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        agent, prompts, closed = line_executor(
            monkeypatch,
            ["question Which report?\n", "key Enter\n"],
            AsyncMock(return_value="Yes"),
        )
        agent.is_risky = AsyncMock(return_value=True)
        agent.confirm.return_value = False
        agent.may_act.set()
        assert await agent.run("Send a report") is None
        agent.confirm.assert_awaited_once()
        agent.execute.assert_not_awaited()
        assert not agent.irreversible

    asyncio.run(run())


@pytest.mark.parametrize("action", ["type", "append"])
def test_communication_words_inside_typed_text_remain_literal(
    monkeypatch: pytest.MonkeyPatch, action: str
) -> None:
    async def run() -> None:
        literal = "First line\nA progress update is a document heading\nThe question is a literal word"
        ask = AsyncMock(return_value="Do not ask this")
        agent, prompts, closed = line_executor(
            monkeypatch, [f"{action} {literal}", "done Finished\n"], ask
        )
        agent.may_act.set()
        assert await agent.run("Write the supplied text") == "Finished"
        agent.execute.assert_awaited_once_with({"action": action, "text": literal})
        ask.assert_not_awaited()
        events = [call.args[0] for call in agent.emit.await_args_list]
        assert not any(event["type"] == "assistant_message" for event in events)

    asyncio.run(run())


class ModelStream(httpx.AsyncByteStream):
    def __init__(self, payload: str) -> None:
        self.payload = payload
        self.closed = asyncio.Event()

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield self.payload.encode()

    async def aclose(self) -> None:
        self.closed.set()


def test_native_question_reply_is_paired_with_its_call_id_and_kept_in_task_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        bodies: list[dict] = []
        streams: list[ModelStream] = []

        def respond(request: httpx.Request) -> httpx.Response:
            bodies.append(json.loads(request.content))
            functions = (
                [
                    ("question", {"text": "Which account?"}, "question-id"),
                    ("key", {"key": "Enter"}, "stale-id"),
                ]
                if len(bodies) == 1
                else [("answer", {"content": "Finished"}, "done-id")]
            )
            calls = [
                {
                    "index": index,
                    "id": identifier,
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(arguments)},
                }
                for index, (name, arguments, identifier) in enumerate(functions)
            ]
            event = {
                "choices": [
                    {
                        "index": 0,
                        "delta": {"tool_calls": calls},
                        "finish_reason": "tool_calls",
                    }
                ]
            }
            stream = ModelStream("data: " + json.dumps(event) + "\n\n")
            streams.append(stream)
            return httpx.Response(200, stream=stream)

        async def ask(text: str) -> str:
            assert streams[0].closed.is_set()
            return "Personal account"

        agent, prompts, closed = line_executor(monkeypatch, [], ask)
        patch_all(monkeypatch, "executor", "STYLE", "tools")
        agent.may_act.set()
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            agent.http = client
            assert await agent.run("Find a report") == "Finished"
        messages = bodies[1]["messages"]
        results = [message for message in messages if message["role"] == "tool"]
        assert len(results) == 1 and results[0]["tool_call_id"] == "question-id"
        assert json.loads(results[0]["content"])["answer"] == "Personal account"
        assert "Personal account" in messages[1]["content"]
        calls = next(
            message["tool_calls"] for message in messages if "tool_calls" in message
        )
        assert [call["id"] for call in calls] == ["question-id"]
        agent.execute.assert_not_awaited()
        agent.confirm.assert_not_awaited()

    asyncio.run(run())


def test_xml_question_resumes_with_its_reply_and_discards_later_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        bodies: list[dict] = []
        streams: list[ModelStream] = []

        def respond(request: httpx.Request) -> httpx.Response:
            bodies.append(json.loads(request.content))
            content = (
                "<function=question><parameter=text>Which region?</parameter></function>"
                "<function=key><parameter=key>Enter</parameter></function>"
                if len(bodies) == 1
                else "<function=answer><parameter=content>Finished</parameter></function>"
            )
            event = {"choices": [{"index": 0, "delta": {"content": content}}]}
            stream = ModelStream("data: " + json.dumps(event) + "\n\ndata: [DONE]\n\n")
            streams.append(stream)
            return httpx.Response(200, stream=stream)

        async def ask(text: str) -> str:
            assert streams[0].closed.is_set()
            return "Europe"

        agent, prompts, closed = line_executor(monkeypatch, [], ask)
        patch_all(monkeypatch, "executor", "STYLE", "tools")
        agent.may_act.set()
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            agent.http = client
            assert await agent.run("Find a report") == "Finished"
        messages = bodies[1]["messages"]
        result = next(message for message in messages if message["role"] == "tool")
        assert json.loads(result["content"])["answer"] == "Europe"
        previous_calls = next(
            message["content"] for message in messages if message["role"] == "assistant"
        )
        assert "question" in previous_calls and "<function=key>" not in previous_calls
        assert "Europe" in messages[1]["content"]
        agent.execute.assert_not_awaited()

    asyncio.run(run())


@pytest.mark.parametrize("native_calls", [False, True], ids=["xml", "native"])
def test_progress_after_gui_keeps_screen_feedback_on_its_matching_result(
    monkeypatch: pytest.MonkeyPatch, native_calls: bool
) -> None:
    async def run() -> None:
        bodies: list[dict] = []

        def respond(request: httpx.Request) -> httpx.Response:
            bodies.append(json.loads(request.content))
            functions = (
                [
                    ("key", {"key": "ArrowRight"}, "screen-id"),
                    ("progress", {"text": "Checked the report"}, "progress-id"),
                ]
                if len(bodies) == 1
                else [("answer", {"content": "Finished"}, "done-id")]
            )
            if native_calls:
                delta = {
                    "tool_calls": [
                        {
                            "index": index,
                            "id": identifier,
                            "type": "function",
                            "function": {
                                "name": name,
                                "arguments": json.dumps(arguments),
                            },
                        }
                        for index, (name, arguments, identifier) in enumerate(functions)
                    ]
                }
            else:
                delta = {
                    "content": "".join(
                        f"<function={name}>"
                        + "".join(
                            f"<parameter={name}>{value}</parameter>"
                            for name, value in arguments.items()
                        )
                        + "</function>"
                        for name, arguments, identifier in functions
                    )
                }
            event = {
                "choices": [{"index": 0, "delta": delta, "finish_reason": "tool_calls"}]
            }
            return httpx.Response(
                200, text="data: " + json.dumps(event) + "\n\ndata: [DONE]\n\n"
            )

        agent, prompts, closed = line_executor(monkeypatch, [])
        patch_all(monkeypatch, "executor", "STYLE", "tools")
        agent.may_act.set()
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            agent.http = client
            assert await agent.run("Check the report") == "Finished"
        results = [
            message for message in bodies[1]["messages"] if message["role"] == "tool"
        ]
        if native_calls:
            by_id = {message["tool_call_id"]: message["content"] for message in results}
            assert "NO EFFECT:" in by_id["screen-id"]
            assert "NO EFFECT:" not in by_id["progress-id"]
        else:
            assert (
                "Screen feedback for key ArrowRight: NO EFFECT:"
                in results[0]["content"]
            )
        agent.execute.assert_awaited_once_with({"action": "key", "key": "ArrowRight"})

    asyncio.run(run())


@pytest.mark.parametrize("after_click", [False, True])
def test_progress_cannot_hide_three_repeated_dead_screen_actions(
    monkeypatch: pytest.MonkeyPatch,
    after_click: bool,
) -> None:
    """Interleaved progress previously let a dead click repeat through the step cap."""

    async def run() -> None:
        turn = (
            "click 500 500 Target\nprogress Checking the target\n"
            if after_click
            else "progress Checking the target\nclick 500 500 Target\n"
        )
        agent, prompts, closed = line_executor(monkeypatch, [turn] * 30)
        agent.may_act.set()
        assert await agent.run("Open the target") is None
        assert agent.execute.await_count == 3
        assert len(prompts) == 3
        events = [call.args[0] for call in agent.emit.await_args_list]
        assert events[-1]["status"] == "stuck"
        assert "has no effect" in events[-1]["answer"]

    asyncio.run(run())


def test_observed_wait_repeated_calendar_round_does_not_reach_step_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        reply = "progress Checking whether the event was created\nclick 500 450 Create event\nwait\n"
        agent, prompts, closed = fake_browser_executor(monkeypatch, [reply] * 30)
        agent.may_act.set()
        assert await agent.run("Create a calendar event") is None
        assert len(prompts) < 25
        assert len(agent.metrics) < 50
        events = [call.args[0] for call in agent.emit.await_args_list]
        assert events[-1]["status"] == "stuck"

    asyncio.run(run())


@pytest.mark.parametrize(
    "control,screen_changes,finishes",
    [
        ("Next", True, True),
        ("Refresh rate", False, False),
        # Reloading an order page until it had shipped ended after three rounds.
        ("Reload", False, True),
    ],
)
def test_observed_wait_counts_only_an_unchanged_screen(
    monkeypatch: pytest.MonkeyPatch, control: str, screen_changes: bool, finishes: bool
) -> None:
    """Jiaxin's review: six changing pages finish; a screen that stays put stops."""

    async def run() -> None:
        reply = f"click 500 500 {control}\nwait\n"
        agent, prompts, closed = fake_browser_executor(
            monkeypatch, [reply] * 6 + ["done Finished\n"]
        )
        agent.moved_on = AsyncMock(return_value=False)
        shots = []
        for color in ("red", "green", "blue", "yellow", "white", "black", "purple"):
            image = io.BytesIO()
            Image.new("RGB", (16, 10), color).save(image, "PNG")
            shots.append(image.getvalue())
        agent.screenshot = AsyncMock(
            side_effect=lambda: (
                shots[min(len(prompts), 6)] if screen_changes else shots[0]
            )
        )
        agent.may_act.set()
        answer = await agent.run("Visit all six pages")
        if finishes:
            assert answer == "Finished"
            assert len(agent.metrics) == 12
        else:
            assert answer is None
            events = [call.args[0] for call in agent.emit.await_args_list]
            assert events[-1]["status"] == "stuck"

    asyncio.run(run())


def test_repeated_unopenable_website_does_not_reach_step_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        agent, prompts, closed = fake_browser_executor(
            monkeypatch, ["goto http://127.0.0.1:1/\n"] * 30
        )
        agent.execute = AsyncMock(
            side_effect=PlaywrightError("net::ERR_CONNECTION_REFUSED")
        )
        agent.may_act.set()
        assert await agent.run("Open the website") is None
        assert len(prompts) < 25
        events = [call.args[0] for call in agent.emit.await_args_list]
        assert events[-1]["status"] == "stuck"

    asyncio.run(run())


@pytest.mark.parametrize("screen_changes", [False, True])
def test_progress_between_failed_navigations(
    monkeypatch: pytest.MonkeyPatch, screen_changes: bool
) -> None:
    """A progress update reset the retry count even when the page stayed put."""

    async def run() -> None:
        navigate = "goto https://course.test/guide\n"
        agent, prompts, _ = fake_browser_executor(
            monkeypatch,
            [navigate, "progress The guide has not opened yet.\n"] + [navigate] * 4,
        )
        agent.execute = AsyncMock(side_effect=PlaywrightError("net::ERR_ABORTED"))
        image = io.BytesIO()
        Image.new("RGB", (16, 10), "white").save(image, "PNG")
        first = agent.screenshot.return_value
        agent.screenshot = AsyncMock(
            side_effect=lambda: (
                image.getvalue() if screen_changes and len(prompts) >= 2 else first
            )
        )
        agent.may_act.set()
        assert await agent.run("Open the course guide") is None
        assert agent.execute.await_count == (4 if screen_changes else 3)
        assert agent.emit.await_args.args[0]["status"] == "stuck"

    asyncio.run(run())


def test_rechecking_a_temporary_title_keeps_the_tab_note_reminder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A loading title made the executor report leaving the current window and skip the next note reminder."""

    async def run() -> None:
        patch_all(monkeypatch, "executor", "NOTES", True)
        agent, prompts, _ = line_executor(
            monkeypatch,
            [
                "click #1\n",
                "The catalog is refreshing.",
                "Still waiting.",
                "click #2\n",
                "note Geology is 9 credits\nclick #2\n",
                "done Finished\n",
            ],
        )
        agent.page.title.side_effect = lambda: (
            "Loading" if len(prompts) in (1, 2) else "Catalog"
        )
        agent.page.mouse.size = (1280, 800)
        agent.page.elements.return_value = [
            {"role": "button", "name": "Refresh", "rect": (10, 20, 90, 40)},
            {
                "role": "tab",
                "name": "Reading list",
                "rect": (100, 20, 200, 40),
                "inactive_tab": True,
            },
        ]
        agent.may_act.set()
        assert await agent.run("Refresh, then open Reading list") == "Finished"
        assert "Active window: Catalog" in prompts[3] and "NOT NOTED" not in prompts[3]
        assert "HELD ONCE" in prompts[4] and "This is your last look" in prompts[4]
        assert "[Catalog] Geology is 9 credits" in prompts[5]
        assert agent.execute.await_count == 2

    asyncio.run(run())


def test_looking_again_does_not_repeat_a_navigation_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A fresh look after two replies without actions counted the same failure twice."""
    # Without a note, the last navigation would be held once and not run.
    patch_all(monkeypatch, "executor", "NOTES", False)

    async def run() -> None:
        navigate = "goto https://course.test/guide\n"
        agent, prompts, _ = fake_browser_executor(
            monkeypatch,
            [navigate] * 3
            + ["The guide is loading.", "Still waiting.", navigate, "done Finished\n"],
        )
        agent.execute = AsyncMock(
            side_effect=[PlaywrightError("net::ERR_ABORTED")] * 3 + [None]
        )
        agent.read_page_lines = AsyncMock(
            side_effect=lambda: ["Chapter 1"] if prompts else ["Course catalog"]
        )
        agent.may_act.set()
        assert await agent.run("Open the course guide") == "Finished"
        assert agent.execute.await_count == 4

    asyncio.run(run())


def test_rechecking_a_transient_page_change_keeps_navigation_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A temporary loading notice allowed five navigation attempts instead of three."""

    async def run() -> None:
        navigate = "goto https://course.test/guide\n"
        agent, prompts, _ = fake_browser_executor(
            monkeypatch,
            [navigate] * 2
            + ["The guide is loading.", "Still waiting."]
            + [navigate] * 3,
        )
        agent.execute = AsyncMock(side_effect=PlaywrightError("net::ERR_ABORTED"))
        agent.read_page_lines = AsyncMock(
            side_effect=lambda: ["Loading"] if len(prompts) == 2 else ["Overview"]
        )
        agent.may_act.set()
        assert await agent.run("Open the course guide") is None
        assert agent.execute.await_count == 3
        assert agent.emit.await_args.args[0]["status"] == "stuck"

    asyncio.run(run())


def test_failed_navigation_restarts_count_on_a_changed_screen(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The second navigation changes the screen even though all three raise the same error."""

    async def run() -> None:
        agent, prompts, _ = fake_browser_executor(
            monkeypatch,
            ["note offline\ngoto http://127.0.0.1:1/\n"] * 3 + ["done Finished\n"],
        )
        agent.execute = AsyncMock(
            side_effect=PlaywrightError("net::ERR_CONNECTION_REFUSED")
        )
        image = io.BytesIO()
        Image.new("RGB", (16, 10), "white").save(image, "PNG")
        first = agent.screenshot.return_value
        agent.screenshot = AsyncMock(
            side_effect=lambda: first if len(prompts) < 2 else image.getvalue()
        )
        agent.may_act.set()
        assert await agent.run("Open the website") == "Finished"
        assert agent.execute.await_count == 3

    asyncio.run(run())


@pytest.mark.parametrize("with_progress", [False, True])
@pytest.mark.parametrize("style", ["line", "xml", "native"])
def test_done_after_copy_does_not_claim_the_click_had_no_effect(
    monkeypatch: pytest.MonkeyPatch, style: str, with_progress: bool
) -> None:
    """An unchanged clipboard action followed by done must not invite a second click."""

    async def run() -> None:
        turn = (
            "progress Found the link\n" if with_progress else ""
        ) + "click 500 500 Copy link\ndone Copied\n"
        agent, prompts, closed = line_executor(monkeypatch, [turn, "done Copied\n"])
        bodies: list[dict] = []

        def respond(request: httpx.Request) -> httpx.Response:
            bodies.append(json.loads(request.content))
            functions = (
                [("click", {"x": 500, "y": 500}), ("answer", {"content": "Copied"})]
                if len(bodies) == 1
                else [("answer", {"content": "Copied"})]
            )
            if len(bodies) == 1 and with_progress:
                functions.insert(0, ("progress", {"text": "Found the link"}))
            if style == "native":
                delta = {
                    "tool_calls": [
                        {
                            "index": index,
                            "id": f"call-{len(bodies)}-{index}",
                            "type": "function",
                            "function": {
                                "name": name,
                                "arguments": json.dumps(arguments),
                            },
                        }
                        for index, (name, arguments) in enumerate(functions)
                    ]
                }
            else:
                delta = {
                    "content": "".join(
                        f"<function={name}>"
                        + "".join(
                            f"<parameter={key}>{value}</parameter>"
                            for key, value in arguments.items()
                        )
                        + "</function>"
                        for name, arguments in functions
                    )
                }
            event = {
                "choices": [{"index": 0, "delta": delta, "finish_reason": "tool_calls"}]
            }
            return httpx.Response(
                200, text="data: " + json.dumps(event) + "\n\ndata: [DONE]\n\n"
            )

        agent.may_act.set()
        if style == "line":
            assert await agent.run("Copy the link") == "Copied"
            assert "NO EFFECT:" not in prompts[1]
        else:
            patch_all(monkeypatch, "executor", "STYLE", "tools")
            async with httpx.AsyncClient(
                transport=httpx.MockTransport(respond)
            ) as client:
                agent.http = client
                assert await agent.run("Copy the link") == "Copied"
            assert "NO EFFECT:" not in json.dumps(bodies[1])
        assert agent.execute.await_count == 1
        events = [call.args[0] for call in agent.emit.await_args_list]
        assert not any(
            event["type"] == "action_feedback" and event.get("status") == "no_effect"
            for event in events
        )

    asyncio.run(run())


@pytest.mark.parametrize("newline", ["", "\n"])
@pytest.mark.parametrize("kind", ["progress", "question"])
@pytest.mark.parametrize("action", ["type", "append"])
def test_communication_after_held_text_never_enters_the_user_document(
    monkeypatch: pytest.MonkeyPatch, kind: str, action: str, newline: str
) -> None:
    """A communication command following held typing was inserted into the document."""

    async def run() -> None:
        ask = AsyncMock(return_value="Final report")
        agent, prompts, closed = line_executor(
            monkeypatch,
            [
                f"{action} Written document text\n{kind} Which report?{newline}",
                "done Finished\n",
            ],
            ask,
        )
        agent.may_act.set()
        assert await agent.run("Write the report") == "Finished"
        agent.execute.assert_awaited_once_with(
            {"action": action, "text": "Written document text"}
        )
        if kind == "question":
            ask.assert_awaited_once_with("Which report?")
        else:
            events = [call.args[0] for call in agent.emit.await_args_list]
            assert {
                "type": "assistant_message",
                "kind": "progress",
                "text": "Which report?",
            } in events
            ask.assert_not_awaited()

    asyncio.run(run())


@pytest.mark.parametrize("following_command", ["", "key Enter\n"])
def test_multiline_question_keeps_options_but_discards_following_actions(
    monkeypatch: pytest.MonkeyPatch,
    following_command: str,
) -> None:
    """Only the question's first line reached the user; its answer options were lost."""

    async def run() -> None:
        expected = "Which report?\nA) Draft\n\nB) Final"

        async def ask(text: str) -> str:
            assert closed[0].is_set()
            assert text == expected
            return "B"

        agent, prompts, closed = line_executor(monkeypatch, ["", ""], ask)

        async def deltas(
            client: httpx.AsyncClient, image: str, text: str
        ) -> AsyncIterator[str]:
            index = len(prompts)
            prompts.append(text)
            try:
                if index == 0:
                    yield "question Which report?\n"
                    yield "A) Draft\n\nB) Final\n"
                    yield following_command
                else:
                    yield "done Finished\n"
            finally:
                closed[index].set()

        monkeypatch.setattr(agent, "deltas", deltas)
        agent.may_act.set()
        assert await agent.run("Choose a report") == "Finished"
        assert "A) Draft" in prompts[1] and "B) Final" in prompts[1]
        agent.execute.assert_not_awaited()

    asyncio.run(run())


@pytest.mark.parametrize("barrier", ["unreadable", "skipped"])
def test_progress_does_not_remove_nonexecuted_action_review_barriers(
    monkeypatch: pytest.MonkeyPatch, barrier: str
) -> None:
    """Ignoring communication history must still exclude failed or skipped plans from review."""

    async def run() -> None:
        last = (
            "click no coordinates" if barrier == "unreadable" else "click 750 500 Right"
        )
        agent, prompts, closed = line_executor(
            monkeypatch,
            [
                f"click 500 500 Left\nprogress Checked the target\n{last}\n",
                "click 500 500 Left\n",
                "done Finished\n",
            ],
        )
        monkeypatch.setattr(executor, "REVIEW_REPEAT", True)
        if barrier == "skipped":
            agent.allowed = AsyncMock(
                side_effect=[True, executor.PlaywrightError("Focus moved"), True]
            )
        agent.may_act.set()
        assert await agent.run("Check the target") == "Finished"
        assert agent.execute.await_count == 2
        assert len(prompts) == 3 and "NOT been executed" not in prompts[-1]

    asyncio.run(run())


@pytest.mark.parametrize("group_width", [1, 2])
def test_progress_keeps_explicit_click_totals_and_ordered_proposal_review(
    monkeypatch: pytest.MonkeyPatch, group_width: int
) -> None:
    """Progress must not disable repeat review or consume a requested click dispatch."""

    async def run() -> None:
        single = "progress Checked the target\nclick 250 500 Left\n"
        pair = (
            "click 250 500 Left\nprogress Checked both targets\nclick 750 500 Right\n"
        )
        replies = (
            [single] * 3
            if group_width == 1
            else [pair, "progress Checked the target\nclick 750 500 Right\n", pair]
        )
        agent, prompts, closed = line_executor(monkeypatch, replies)
        monkeypatch.setattr(executor, "REVIEW_REPEAT", True)
        rounds = 3 if group_width == 1 else 2
        agent.click_count = rounds, group_width
        agent.may_act.set()
        expected = rounds * group_width
        assert (
            await agent.run("Click the requested number of rounds")
            == f"Dispatched {expected} clicks."
        )
        assert agent.execute.await_count == expected
        assert len(agent.metrics) == expected and not agent.expected_clicks
        assert ("NOT been executed" in prompts[-1]) is (group_width == 2)
        assert [call.args[0]["element"] for call in agent.execute.await_args_list] == (
            ["Left"] * 3 if group_width == 1 else ["Left", "Right"] * 2
        )

    asyncio.run(run())


@pytest.mark.parametrize("kind", ["type", "append"])
@pytest.mark.parametrize("newline", ["", "\n"])
def test_encoded_text_preserves_literal_command_lines_and_unicode(
    monkeypatch: pytest.MonkeyPatch, kind: str, newline: str
) -> None:
    async def run() -> None:
        literal = '  Quiz   heading\nquestion 1 of 5\nprogress report\n"quotes" `ticks` \\path\t中文 e\u0301 👨‍👩‍👧‍👦\u2028next\u2029last\n  '
        wire = f"\t\u00a0{kind}_json {json.dumps(literal, ensure_ascii=False)}{newline}"
        ask = AsyncMock(return_value="Should not be asked")
        agent, prompts, closed = line_executor(
            monkeypatch, [wire, "done Finished\n"], ask
        )
        agent.may_act.set()
        assert await agent.run("Enter the supplied document") == "Finished"
        agent.execute.assert_awaited_once_with({"action": kind, "text": literal})
        history_line = next(
            line for line in prompts[1].splitlines() if line.startswith(f"{kind}_json ")
        )
        _, _, history_payload = history_line.partition(" ")
        _, end = json.JSONDecoder().raw_decode(history_payload)
        assert actions.parse_action(f"{kind}_json {history_payload[:end]}") == {
            "action": kind,
            "text": literal,
        }
        assert "Quiz   heading" in history_line and "\\u0020" not in history_line
        ask.assert_not_awaited()
        assert not [
            call
            for call in agent.emit.await_args_list
            if call.args[0]["type"] == "assistant_message"
        ]

    asyncio.run(run())


def test_encoded_text_waits_for_complete_chunks_then_keeps_real_message_boundaries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        first = "Quiz\nquestion 1 of 5\nprogress report"
        last = "\nappendix\nquestion 2 of 5\n"
        ask = AsyncMock(return_value="Blue")
        agent, prompts, closed = line_executor(
            monkeypatch, ["", "done Finished\n"], ask
        )
        encoded = "type_json " + json.dumps(first)

        async def deltas(
            client: httpx.AsyncClient, image: str, text: str
        ) -> AsyncIterator[str]:
            index = len(prompts)
            prompts.append(text)
            try:
                if index == 0:
                    for fragment in (encoded[:7], encoded[7:19], encoded[19:-1]):
                        yield fragment
                        agent.execute.assert_not_awaited()
                    yield encoded[-1:] + "\nappend_json " + json.dumps(last)
                    yield "\nprogress Document is ready\nquestion Which color?\nkey Enter\n"
                else:
                    yield "done Finished\n"
            finally:
                closed[index].set()

        async def answer(question: str) -> str:
            assert closed[0].is_set()
            assert question == "Which color?"
            assert [call.args[0] for call in agent.execute.await_args_list] == [
                {"action": "type", "text": first},
                {"action": "append", "text": last},
            ]
            return "Blue"

        ask.side_effect = answer
        monkeypatch.setattr(agent, "deltas", deltas)
        agent.may_act.set()
        assert (
            await agent.run("Enter the document, then choose its color") == "Finished"
        )
        ask.assert_awaited_once_with("Which color?")
        assert agent.execute.await_count == 2
        assert [
            call.args[0]
            for call in agent.emit.await_args_list
            if call.args[0]["type"] == "assistant_message"
        ] == [
            {
                "type": "assistant_message",
                "kind": "progress",
                "text": "Document is ready",
            }
        ]

    asyncio.run(run())


@pytest.mark.parametrize(
    "payload",
    [
        '"Quiz\\nquestion 1 of 5',
        '"Quiz\\qprogress report"',
        '"Quiz" "question 1 of 5"',
        '"Quiz" key Enter',
        "null",
        "false",
        "123",
        "[]",
        "{}",
        '"Quiz\nquestion Which color?\nkey Enter\n',
    ],
)
@pytest.mark.parametrize("kind", ["type_json", "append_json"])
def test_invalid_encoded_text_never_types_or_executes_its_suffix(
    monkeypatch: pytest.MonkeyPatch, payload: str, kind: str
) -> None:
    async def run() -> None:
        ask = AsyncMock(return_value="Blue")
        agent, prompts, closed = line_executor(
            monkeypatch, [f"{kind} {payload}", "done Recovered\n"], ask
        )
        agent.may_act.set()
        assert await agent.run("Enter a document") == "Recovered"
        agent.execute.assert_not_awaited()
        ask.assert_not_awaited()
        assert "FAILED:" in prompts[1]

    asyncio.run(run())


def test_encoded_multiline_text_counts_as_one_action_at_the_line_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        literal = "Quiz\nquestion 1 of 5\nprogress report\nclick 500 500 Submit"
        agent, prompts, closed = line_executor(
            monkeypatch,
            ["type_json " + json.dumps(literal) + "\nkey Enter\n", "done Finished\n"],
        )
        monkeypatch.setattr(model, "MAX_LINES", 1)
        agent.may_act.set()
        assert await agent.run("Enter the document") == "Finished"
        agent.execute.assert_awaited_once_with({"action": "type", "text": literal})

    asyncio.run(run())


@pytest.mark.parametrize("reply", ["ignore", "progress Checking the page\nignore"])
def test_an_unaccepted_follow_up_ignores_without_adopting_or_emitting_progress(
    monkeypatch: pytest.MonkeyPatch, reply: str
) -> None:
    async def run() -> None:
        agent, prompts, closed = line_executor(monkeypatch, [reply])
        accept = AsyncMock()
        agent.accept_request = accept
        assert (
            await asyncio.wait_for(agent.run("Background conversation"), 2) is IGNORED
        )
        accept.assert_not_awaited()
        agent.execute.assert_not_awaited()
        agent.confirm.assert_not_awaited()
        assert not [
            event.args[0]
            for event in agent.emit.await_args_list
            if event.args[0]["type"] == "assistant_message"
        ]

    asyncio.run(run())


def test_a_follow_up_is_adopted_before_its_progress_and_action(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        agent, prompts, closed = line_executor(
            monkeypatch, ["progress Opening the report\nkey Enter", "done Opened"]
        )

        async def accept() -> None:
            agent.execute.assert_not_awaited()
            agent.confirm.assert_not_awaited()
            agent.may_act.set()

        adoption = AsyncMock(side_effect=accept)
        agent.accept_request = adoption
        assert await asyncio.wait_for(agent.run("Open the report"), 2) == "Opened"
        adoption.assert_awaited_once()
        agent.execute.assert_awaited_once()
        assert [
            event.args[0]["kind"]
            for event in agent.emit.await_args_list
            if event.args[0]["type"] == "assistant_message"
        ] == ["progress"]

    asyncio.run(run())


def test_a_candidate_screenshot_cannot_stop_the_previous_tasks_loading(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        patch_all(monkeypatch, "executor", "DESKTOP", False)
        patch_all(monkeypatch, "executor", "MACOS", False)
        page = AsyncMock()
        page.is_closed = Mock(return_value=False)
        page.screenshot.return_value = b"view"
        agent = Executor(
            "http://model/v1", "test", Tabs([page]), AsyncMock(), AsyncMock()
        )
        agent.accept_request = AsyncMock()
        agent.capture = AsyncMock(side_effect=PlaywrightError("Page is loading"))
        agent.stop_loading = AsyncMock(return_value=True)
        monkeypatch.setattr(executor_browser.asyncio, "sleep", AsyncMock())
        assert await agent.screenshot() == b"view"
        agent.stop_loading.assert_not_awaited()
        agent.accept_request.assert_not_awaited()

    asyncio.run(run())


def test_a_give_up_is_retried_with_a_new_screenshot_then_succeeds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agent, prompts, closed = line_executor(
        monkeypatch,
        ["cannot I cannot finish this task.", "done Finished."],
    )
    agent.may_act.set()
    assert asyncio.run(agent.run("Do it")) == "Finished."
    assert any("previous attempt failed" in prompt for prompt in prompts)
    assert len(agent.metrics) == 0


def test_a_give_up_stops_after_two_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    agent, prompts, closed = line_executor(
        monkeypatch,
        [
            "cannot I cannot finish this task.",
            "cannot I cannot finish this task.",
            "cannot I cannot finish this task.",
        ],
    )
    agent.may_act.set()
    assert asyncio.run(agent.run("Do it")) is None
    events = [call.args[0] for call in agent.emit.await_args_list]
    assert events[-1] == {
        "type": "done",
        "status": "failed",
        "answer": "I cannot finish this task.",
        "reason": "cannot",
    }
    assert sum("previous attempt failed" in prompt for prompt in prompts) >= 1
    assert len(agent.metrics) == 0


@pytest.mark.parametrize("case", ["stopped", "refused", "irreversible", "step_cap"])
def test_a_give_up_is_not_retried_when_it_must_not_be(
    monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    agent, prompts, closed = line_executor(monkeypatch, ["ignore"])
    if case == "stopped":
        agent.stopped.set()
    elif case == "refused":
        agent.has_refused = True
    elif case == "irreversible":
        agent.irreversible.append({"action": "click"})
    elif case == "step_cap":
        patch_all(monkeypatch, "executor", "MAX_STEPS", 0)
    agent.may_act.set()
    asyncio.run(agent.run("Do it"))
    assert not any("Retrying" in prompt for prompt in prompts)


def test_a_model_question_is_not_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    ask = AsyncMock(return_value="One")
    agent, prompts, closed = line_executor(
        monkeypatch, ["question Which one?", "done Finished."], ask
    )
    agent.may_act.set()
    assert asyncio.run(agent.run("Do it")) == "Finished."
    ask.assert_awaited_once()
    assert not any("Retrying" in prompt for prompt in prompts)


def test_a_plain_cannot_answer_is_not_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    agent, prompts, closed = line_executor(monkeypatch, ["done 页面写着不能退货"])
    agent.may_act.set()
    assert asyncio.run(agent.run("Do it")) == "页面写着不能退货"
    assert not any("Retrying" in prompt for prompt in prompts)


def test_a_user_decline_is_not_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    agent, prompts, closed = line_executor(
        monkeypatch, ["click 500 500 Delete", "ignore"]
    )
    agent.is_risky = AsyncMock(return_value=True)
    agent.confirm = AsyncMock(return_value=False)
    agent.may_act.set()
    asyncio.run(agent.run("Do it"))
    assert agent.declined
    assert not any("Retrying" in prompt for prompt in prompts)


@pytest.mark.parametrize("answer", ["Bob 周五来不了", "小明没有完成作业", "下雪停运"])
def test_a_normal_answer_is_not_retried(
    monkeypatch: pytest.MonkeyPatch, answer: str
) -> None:
    agent, prompts, closed = line_executor(monkeypatch, [f"done {answer}"])
    agent.may_act.set()
    assert asyncio.run(agent.run("Do it")) == answer
    assert len(prompts) == 1
    assert not any("Retrying" in prompt for prompt in prompts)


def test_cannot_is_an_independent_line_and_tool_action() -> None:
    assert actions.parse_action("cannot 找不到按钮") == {
        "action": "cannot",
        "text": "找不到按钮",
    }
    assert actions.parse_tool_call(
        "<function=cannot><parameter=text>找不到按钮</parameter></function>",
        actions.EXECUTOR_PARAMETERS,
    ) == {"action": "cannot", "text": "找不到按钮"}


def test_cannot_is_retried_twice_and_then_fails_with_the_model_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agent, prompts, closed = line_executor(monkeypatch, ["cannot 找不到按钮"] * 3)
    agent.may_act.set()

    assert asyncio.run(agent.run("继续")) is None
    assert len(prompts) == 3
    events = [call.args[0] for call in agent.emit.await_args_list]
    assert events[-1] == {
        "type": "done",
        "status": "failed",
        "answer": "找不到按钮",
        "reason": "cannot",
    }


def test_a_normal_done_does_not_ask_the_model_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agent, prompts, closed = line_executor(monkeypatch, ["done 已完成"])
    agent.may_act.set()

    assert asyncio.run(agent.run("继续")) == "已完成"
    assert len(prompts) == 1


def test_ignore_is_not_retried_and_ends_like_main(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agent, prompts, closed = line_executor(monkeypatch, ["ignore"])
    agent.may_act.set()

    assert asyncio.run(agent.run("继续")) is IGNORED
    assert len(prompts) == 1


def test_cannot_failure_shows_the_model_reason_in_the_bar(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agent, prompts, closed = line_executor(monkeypatch, ["cannot 找不到按钮"] * 3)
    agent.may_act.set()

    assert asyncio.run(agent.run("继续")) is None
    events = [call.args[0] for call in agent.emit.await_args_list]
    bar = Bar(chinese=True)
    bar.apply({"type": "task", "text": "继续", "route": "look"})
    view = bar.apply(events[-1])
    assert "找不到按钮" in view.notice
    assert "The model stopped without completing the task." not in view.notice


def test_cannot_is_in_every_line_format_and_not_copied_from_the_placeholder() -> None:
    assert "cannot WHY" in executor_prompts.BROWSER_LINES
    assert "cannot WHY" in executor_prompts.DESKTOP_LINES
    assert "cannot WHY" in executor_prompts.CLIENT_LINES
    assert "REASON" not in executor_prompts.BROWSER_LINES
    assert "REASON" not in executor_prompts.DESKTOP_LINES
    assert "REASON" not in executor_prompts.CLIENT_LINES


def test_cannot_plus_click_does_not_execute_the_click(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agent, prompts, closed = line_executor(
        monkeypatch,
        [
            "cannot 找不到按钮\nclick 500 500 Continue",
            "cannot 找不到按钮",
            "cannot 找不到按钮",
        ],
    )
    agent.may_act.set()

    assert asyncio.run(agent.run("继续")) is None
    assert len(prompts) == 3
    agent.execute.assert_not_awaited()


def test_cannot_plus_done_does_not_execute_done(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agent, prompts, closed = line_executor(
        monkeypatch,
        ["cannot 找不到按钮\ndone 已完成", "cannot 找不到按钮", "cannot 找不到按钮"],
    )
    agent.may_act.set()

    assert asyncio.run(agent.run("继续")) is None
    assert len(prompts) == 3
    events = [call.args[0] for call in agent.emit.await_args_list]
    assert events[-1]["status"] == "failed"
    assert events[-1]["answer"] == "找不到按钮"


def test_cannot_inside_typed_text_is_not_a_command(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agent, prompts, closed = line_executor(
        monkeypatch,
        ["type first line\ncannot this is text\ndone Finished", "done Finished"],
    )
    agent.may_act.set()

    assert asyncio.run(agent.run("Write the document")) == "Finished"
    agent.execute.assert_awaited_once_with(
        {"action": "type", "text": "first line\ncannot this is text"}
    )


def test_retry_progress_and_failure_are_visible_and_spoken(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agent, prompts, closed = line_executor(monkeypatch, ["cannot 找不到按钮"] * 3)
    agent.chinese = True
    agent.may_act.set()

    assert asyncio.run(agent.run("继续")) is None
    events = [call.args[0] for call in agent.emit.await_args_list]
    progress = [event for event in events if event.get("kind") == "progress"]
    assert progress
    assert not any("progress 正在重试" in event["text"] for event in progress)
    assert any("换个办法" in event["text"] for event in progress)
    assert speech_text_for_event(events[-1]) == ("done", "找不到按钮")


@pytest.mark.parametrize("max_steps,expected_prompts", [(1, 1), (2, 2), (3, 3)])
def test_no_steps_left_does_not_retry(
    monkeypatch: pytest.MonkeyPatch, max_steps: int, expected_prompts: int
) -> None:
    agent, prompts, closed = line_executor(monkeypatch, ["cannot 找不到按钮"] * 3)
    patch_all(monkeypatch, "executor", "MAX_STEPS", max_steps)
    agent.may_act.set()

    assert asyncio.run(agent.run("继续")) is None
    assert len(prompts) == expected_prompts
    events = [call.args[0] for call in agent.emit.await_args_list]
    assert [event for event in events if event["type"] == "done"][-1] == {
        "type": "done",
        "status": "failed",
        "answer": "找不到按钮",
        "reason": "cannot",
    }


def test_retry_prompt_says_to_say_not_found_instead_of_substituting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agent, prompts, closed = line_executor(monkeypatch, ["cannot 找不到按钮"] * 3)
    agent.chinese = True
    agent.may_act.set()

    assert asyncio.run(agent.run("继续")) is None
    assert any("找不到就说找不到" in prompt for prompt in prompts)
    assert any("不要拿相近的代替" in prompt for prompt in prompts)


def test_native_and_xml_cannot_tools_fail_with_the_model_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for native in (True, False):
        agent, prompts, closed = line_executor(monkeypatch, [])
        patch_all(monkeypatch, "executor", "STYLE", "tools")
        agent.may_act.set()

        def respond(request: httpx.Request) -> httpx.Response:
            if native:
                delta = {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "cannot-id",
                            "type": "function",
                            "function": {
                                "name": "cannot",
                                "arguments": json.dumps({"text": "找不到按钮"}),
                            },
                        }
                    ]
                }
            else:
                delta = {
                    "content": "<function=cannot><parameter=text>找不到按钮</parameter></function>"
                }
            event = {
                "choices": [{"index": 0, "delta": delta, "finish_reason": "tool_calls"}]
            }
            return httpx.Response(
                200, text="data: " + json.dumps(event) + "\n\ndata: [DONE]\n\n"
            )

        async def run() -> None:
            async with httpx.AsyncClient(
                transport=httpx.MockTransport(respond)
            ) as client:
                agent.http = client
                assert await agent.run("继续") is None

        asyncio.run(run())
        events = [call.args[0] for call in agent.emit.await_args_list]
        assert [event for event in events if event["type"] == "done"][-1] == {
            "type": "done",
            "status": "failed",
            "answer": "找不到按钮",
            "reason": "cannot",
        }


@pytest.mark.parametrize("native", [False, True], ids=["tools", "native"])
def test_a_cannot_retry_result_is_paired_with_the_tool_call(
    monkeypatch: pytest.MonkeyPatch, native: bool
) -> None:
    agent, prompts, closed = line_executor(monkeypatch, [])
    patch_all(monkeypatch, "executor", "STYLE", "tools")
    agent.may_act.set()
    requests = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        if native:
            delta = {
                "tool_calls": [
                    {
                        "index": 0,
                        "id": "cannot-id",
                        "type": "function",
                        "function": {
                            "name": "cannot",
                            "arguments": json.dumps({"text": "cannot find the button"}),
                        },
                    }
                ]
            }
        else:
            delta = {
                "content": "<function=cannot><parameter=text>cannot find the button</parameter></function>"
            }
        event = {
            "choices": [{"index": 0, "delta": delta, "finish_reason": "tool_calls"}]
        }
        return httpx.Response(
            200, text="data: " + json.dumps(event) + "\n\ndata: [DONE]\n\n"
        )

    async def run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            agent.http = client
            assert await agent.run("Do it") is None

    asyncio.run(run())
    assert len(requests) >= 2
    assert any(
        "previous attempt failed" in json.dumps(body, ensure_ascii=False)
        for body in requests[1:]
    )
