"""Confirmation of keyboard presses that send, and of a second send, on a local page."""

import asyncio
import html
import sys
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Literal
from unittest.mock import AsyncMock

import httpx
import pytest
from gateway.executor import browser as executor_browser
from gateway.executor import options
from gateway.executor.actions import (
    SENDS,
    is_checkout,
    is_command,
    is_deletion_key,
    is_harmless_button,
    is_risky_key,
    parse_action,
    presses_enter,
    presses_focused,
    risky_control,
)
from gateway.executor.executor import (
    SAYS_NOT_SENT,
    SAYS_SENT,
    ActionPermission,
    Executor,
    may_have_sent,
)
from gateway.executor.tabs import Tabs
from gateway.executor.task_speech import TaskSpeech
from gateway.session.first_words import record_transcript
from patching import patch_all
from playwright.async_api import ElementHandle
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import JSHandle, Page, async_playwright

MAIL = """<form onsubmit="event.preventDefault();document.title='sent '+(++window.n)">
<input id=to value=a@b.c><button id=send>Send</button></form><script>window.n=0</script>"""


@pytest.mark.parametrize(
    ("name", "is_harmless"),
    [
        *(
            (name, True)
            for name in (
                "Reply",
                "Reply all",
                "Next page",
                "Back to results",
                "Search mail",
                "Open report.pdf",
                "View details",
                "Show more",
                "Settings",
                "首页",
                "回复",
                "下一步",
                "返 回",
                "查看详情",
            )
        ),
        *(
            (name, False)
            for name in (
                "Approve",
                "批准",
                "Don't Save",
                "不保存",
                "格式化",
                "Unsubscribe",
                "Merge",
                "Log out",
                "Move to Trash",
                "Overwrite",
                "Clear all",
                "Send",
                "Delete",
                "Pay",
                "OK",
                "Item 3",
                "View and approve",
                "Next: Merge",
                "查看并批准",
                "Back without saving",
                "Back up now",
                "设置为默认",
                "编辑后发布",
                "Home delivery order",
                "Settings reset",
                "Open and delete",
                "×",
                "",
            )
        ),
    ],
)
def test_only_a_button_that_opens_or_moves_around_is_harmless(
    name: str, is_harmless: bool
) -> None:
    assert is_harmless_button([name], "") is is_harmless


def test_every_label_and_the_words_of_the_model_count() -> None:
    assert is_harmless_button(["Reply", "Reply to Ann", "×"], "the reply button")
    assert not is_harmless_button(["Reply", "Approve"], "")
    assert not is_harmless_button(["Reply"], "Delete")


@pytest.fixture(autouse=True)
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    async def reject(*args, **kwargs) -> None:
        pytest.fail("Unit tests must not contact model services")

    monkeypatch.setattr(httpx.AsyncClient, "send", reject)


def run_on_page(content: str, check) -> None:
    async def run() -> None:
        async with async_playwright() as playwright:
            try:
                browser = await playwright.chromium.launch()
            except Exception as exc:
                pytest.skip(f"no Chromium for Playwright: {exc}")
            page = await browser.new_page(viewport=options.VIEWPORT)
            await page.set_content(content)
            try:
                await check(page)
            finally:
                await browser.close()

    asyncio.run(run())


@pytest.mark.parametrize(
    "action",
    [
        {"action": "enter"},
        {"action": "key", "key": "Enter"},
        {"action": "key", "key": "Space"},
    ],
)
def test_key_on_marked_send_asks_first(action: dict) -> None:
    async def check(page) -> None:
        await page.focus("#send")
        runner = Executor("", "", Tabs([page]), no_events, decline)
        runner.may_act.set()
        assert not await runner.allowed({**action, "ask": True}, None)
        assert await page.title() == ""

    run_on_page(MAIL, check)


def test_enter_after_clicking_send_is_flagged() -> None:
    async def check(page) -> None:
        asked: list[dict] = []

        async def confirm(action: dict) -> bool:
            asked.append(action)
            return True

        runner = Executor("", "", Tabs([page]), no_events, confirm)
        runner.may_act.set()
        box = await page.locator("#send").bounding_box()
        click = {
            "action": "click",
            "element": "Send message",
            "x": round(
                (box["x"] + box["width"] / 2) / options.VIEWPORT["width"] * 1000
            ),
            "y": round(
                (box["y"] + box["height"] / 2) / options.VIEWPORT["height"] * 1000
            ),
        }
        assert await runner.allowed({**click, "ask": True}, None)
        await page.focus("#send")
        assert await runner.allowed({"action": "enter", "ask": True}, None)
        assert [action.get("again", False) for action in asked] == [False, True]

    run_on_page(MAIL, check)


# Ant Design draws a space inside a button of two Chinese characters. A dictated newline must not send either.
@pytest.mark.parametrize(
    "label,dictating",
    [("Pay", False), ("支 付", False), ("Send", True), ("发 送", True)],
)
def test_windows_enter_on_focused_payment_asks_first(
    monkeypatch: pytest.MonkeyPatch, label: str, dictating: bool
) -> None:
    class Desktop:
        def foreground(self) -> int:
            return 1

        async def focused_label(self) -> str:
            return label

    patch_all(monkeypatch, "executor", "DESKTOP", True)
    patch_all(monkeypatch, "executor", "MACOS", False)

    async def run() -> None:
        runner = Executor("", "", Tabs([Desktop()]), no_events, decline)
        runner.may_act.set()
        enter, left = ({"action": "key", "key": key} for key in ("enter", "ArrowLeft"))
        assert not await runner.allowed(enter, 1, dictating=dictating)
        assert await runner.allowed(left, 1, dictating=dictating)

    asyncio.run(run())


async def no_events(event: dict) -> None:
    pass


async def decline(action: dict) -> bool:
    return False


@pytest.mark.parametrize("key", ["Enter", "Space"])
def test_keys_in_a_message_box_are_text(key: str) -> None:
    async def check(page) -> None:
        await page.focus("textarea")
        runner = Executor("", "", Tabs([page]), no_events, decline)
        runner.may_act.set()
        assert await runner.allowed({"action": "key", "key": key}, None)

    run_on_page(
        '<form method="post"><textarea></textarea><button>Send</button></form>', check
    )


def test_repeat_is_judged_by_the_control_pressed() -> None:
    async def check(page) -> None:
        asked: list[dict] = []

        async def confirm(action: dict) -> bool:
            asked.append(action)
            return True

        runner = Executor("", "", Tabs([page]), no_events, confirm)
        runner.may_act.set()
        for selector in ("#send", "#send", "#delete"):
            await page.focus(selector)
            assert await runner.allowed(
                {"action": "key", "key": "Enter", "ask": True}, None
            )
        assert [action.get("again", False) for action in asked] == [False, True, False]

    run_on_page(MAIL + "<button id=delete>Delete</button>", check)


@pytest.mark.parametrize(
    "fields,asked",
    [
        ("<input value='nora@example.com'>", "Send (nora@example.com)"),
        ("<input value='Nora <a@x.org>, b@x.org'>", "Send (a@x.org, b@x.org)"),
        ("<input value='a@x b@x c@x d@x e@x'>", "Send (a@x, b@x, c@x +2)"),
        ("<input value=Nora>", "Send"),
        ("<input type=password value=me@x.org><input>", "Send"),
    ],
    ids=["one", "with a name", "many", "no address", "password"],
)
def test_the_question_before_send_shows_the_address(fields: str, asked: str) -> None:
    async def check(page) -> None:
        questions: list[dict] = []

        async def confirm(question: dict) -> bool:
            questions.append(question)
            return True

        runner = Executor("", "", Tabs([page]), no_events, confirm)
        runner.may_act.set()
        action = {"action": "click", "x": 40, "y": 40, "element": "Send", "ask": True}
        assert await runner.allowed(action, None)
        assert [question["target"] for question in questions] == [asked]
        assert action["target"] == "Send"

    run_on_page(
        f'<main>{fields}<div><button style="{PLACE}">Send</button></div></main>'
        "<footer><input value=other@x.org></footer>",
        check,
    )


@pytest.mark.parametrize("enter", [False, True])
def test_send_asks_about_the_recipient_of_its_form(enter: bool) -> None:
    """Send showed a search address while the actual recipient changed."""

    async def check(page: Page) -> None:
        async def confirm(question: dict[str, str]) -> bool:
            assert question["target"] == "Send (nora@example.org)"
            await page.fill("#to", "other@example.org")
            return True

        runner = Executor("", "", Tabs([page]), no_events, confirm)
        runner.may_act.set()
        if enter:
            await page.focus("#subject")
            action = {"action": "enter", "ask": True}
        else:
            action = {"action": "click", "x": 40, "y": 40, "ask": True}
        with pytest.raises(PlaywrightError, match="confirmation target changed"):
            await runner.allowed(action, None)

    run_on_page(
        "<input id=to type=email form=mail value=nora@example.org>"
        "<form id=mail><input id=subject value=Plans><input name=elements>"
        "<div><input form=search value=find@example.org>"
        f'<button style="{PLACE}">Send</button></div></form>'
        "<form id=search></form>",
        check,
    )


@pytest.mark.parametrize("recipient", ["a@b.c", ""])
def test_send_rechecks_the_address_after_confirmation(recipient: str) -> None:
    """A recipient added or replaced during confirmation could receive the message."""

    async def check(page: Page) -> None:
        async def confirm(question: dict[str, str]) -> bool:
            assert question["target"] == (
                f"Send ({recipient})" if recipient else "Send"
            )
            await page.eval_on_selector("#to", "e => e.value = 'other@example.org'")
            return True

        runner = Executor("", "", Tabs([page]), no_events, confirm)
        runner.may_act.set()
        await page.fill("#to", recipient)
        await page.focus("#send")
        with pytest.raises(PlaywrightError, match="confirmation target changed"):
            await runner.allowed({"action": "enter", "ask": True}, None)

    run_on_page(MAIL, check)


@pytest.mark.parametrize(
    "change",
    [
        "document.querySelector('textarea').value = 'Blue'",
        "document.querySelector('button').setAttribute('form', 'other')",
    ],
)
def test_confirmation_cannot_send_a_changed_message(change: str) -> None:
    """A change while the user answered sent a different message under the old approval."""

    async def check(page) -> None:
        async def confirm(action: dict) -> bool:
            assert action["again"]
            await page.evaluate(change)
            return True

        runner = Executor("", "", Tabs([page]), no_events, confirm)
        runner.may_act.set()
        await page.focus("button")
        async with runner.reading():
            assert await runner.allowed({"action": "enter"}, None)
            with pytest.raises(PlaywrightError, match="confirmation target changed"):
                await runner.allowed({"action": "enter"}, None)
            assert await runner.allowed({"action": "enter"}, None)

    run_on_page(
        "<form><textarea>Red</textarea><button>Send</button></form><form id=other></form>",
        check,
    )


@pytest.mark.parametrize(
    "edited,extra",
    [
        ("subject", ""),
        ("message", ""),
        ("recipient", ""),
        ("message", "<input name=elements disabled>"),
        ("subject", "<input id=elements><input name=elements disabled>"),
        ("recipient", "<input id=querySelectorAll>"),
    ],
)
def test_send_rechecks_a_form_with_several_text_fields(edited: str, extra: str) -> None:
    """Edits went out under the old approval when several fields or a field named elements were present."""
    content = f"""
    <form id=lookup></form>
    <input name=recipient value=Nora form=mail>
    <form id=mail onsubmit="event.preventDefault();window.sent.push(Object.fromEntries(new FormData(this)))">
      {extra}
      <input id=search form=lookup>
      <input name=subject value=Plans>
      <textarea name=message>Friday</textarea>
      <button>Send</button>
    </form>
    <script>window.sent=[]</script>"""

    async def check(page: Page) -> None:
        selectors = iter((f"[name={edited}]", "#search"))

        async def confirm(question: dict[str, str]) -> bool:
            assert question["target"] == "Send"
            await page.eval_on_selector(
                next(selectors), "field => field.value = 'Changed'"
            )
            return True

        runner = Executor("", "", Tabs([page]), no_events, confirm)
        runner.may_act.set()
        await page.focus("button")
        async with runner.reading():
            with pytest.raises(PlaywrightError, match="confirmation target changed"):
                await runner.allowed({"action": "enter", "ask": True}, None)
            action = {"action": "enter", "ask": True}
            assert await runner.allowed(action, None)
            await runner.execute(action)
        expected = {"recipient": "Nora", "subject": "Plans", "message": "Friday"}
        expected[edited] = "Changed"
        assert await page.evaluate("sent") == [expected]

    run_on_page(content, check)


@pytest.mark.parametrize(
    "action", [{"action": "click", "x": 40, "y": 40}, {"action": "enter"}]
)
def test_send_rechecks_an_external_email_recipient(
    action: dict[str, str | int]
) -> None:
    """A recipient outside the form could change while the user approved the message."""
    content = f"""
    <form id=lookup><input type=email id=search></form>
    <input form=mail type=email name=recipient value=a@example.org>
    <form id=mail onsubmit="event.preventDefault();window.sent.push(new FormData(this).get('recipient'))">
      <input name=subject value=Plans>
      <textarea>Friday</textarea>
      <button style="{PLACE}">Send</button>
    </form>
    <script>window.sent=[]</script>"""

    async def check(page: Page) -> None:
        selectors = iter(("[name=recipient]", "#search"))

        async def confirm(question: dict[str, str]) -> bool:
            assert "Send" in question["target"]
            await page.eval_on_selector(
                next(selectors), "field => field.value = 'b@example.org'"
            )
            return True

        runner = Executor("", "", Tabs([page]), no_events, confirm)
        runner.may_act.set()
        await page.focus("button")
        async with runner.reading():
            with pytest.raises(PlaywrightError, match="confirmation target changed"):
                await runner.allowed({**action, "ask": True}, None)
            retry = {**action, "ask": True}
            assert await runner.allowed(retry, None)
            await runner.execute(retry)
        assert await page.evaluate("sent") == ["b@example.org"]

    run_on_page(content, check)


def test_changing_only_the_email_address_still_requires_repeat_confirmation() -> None:
    """A different recipient alone cannot identify a new chat message."""

    async def check(page: Page) -> None:
        runner = Executor("", "", Tabs([page]), no_events, decline)
        runner.may_act.set()
        await page.focus("button")
        async with runner.reading():
            assert await runner.allowed({"action": "enter"}, None)
            await page.eval_on_selector(
                "input", "field => field.value = 'b@example.org'"
            )
            assert not await runner.allowed({"action": "enter"}, None)

    run_on_page(
        "<form><input type=email value=a@example.org><button>Send</button></form>",
        check,
    )


def test_a_new_message_in_a_contenteditable_textarea_is_not_a_repeat() -> None:
    """A second message in one editable textarea was mistaken for a duplicate."""

    async def check(page: Page) -> None:
        runner = Executor("", "", Tabs([page]), no_events, decline)
        runner.may_act.set()
        await page.focus("button")
        async with runner.reading():
            assert await runner.allowed({"action": "enter"}, None)
            await page.eval_on_selector("textarea", "field => field.value = 'Blue'")
            assert await runner.allowed({"action": "enter"}, None)
            assert not await runner.allowed({"action": "enter"}, None)

    run_on_page(
        "<form><textarea contenteditable=true>Red</textarea><button>Send</button></form>",
        check,
    )


@pytest.mark.parametrize(
    "case",
    ["testpage_subject", "testpage_body", "toolbar_subject", "toolbar_body"],
)
def test_send_rechecks_standalone_mail_composer_without_form(case: str) -> None:
    """Edits to a non-form mail composer or toolbar-wrapped Send must invalidate confirmation."""
    if case.startswith("testpage_"):
        content = (
            Path(__file__).resolve().parents[1] / "testpage" / "mail.html"
        ).read_text(encoding="utf-8")
        edited = "#subject" if case == "testpage_subject" else "#body"
        unrelated = None
    else:
        content = (
            "<header><input id=search value=query></header>"
            "<section id=compose>"
            "<div class=line><input id=to type=email value=a@example.org></div>"
            "<div class=line><input id=subject value=Plans></div>"
            "<textarea id=msg>Red</textarea>"
            "<div class=actions><button id=send type=button "
            'onclick="window.sent.push([to.value,subject.value,msg.value])">Send</button></div>'
            "</section><script>window.sent=[]</script>"
        )
        edited = "#subject" if case == "toolbar_subject" else "#msg"
        unrelated = "#search"

    async def check(page: Page) -> None:
        if case.startswith("testpage_"):
            await page.fill("#to", "a@example.org")
            await page.fill("#subject", "Plans")
            await page.fill("#body", "Red")
        edits = iter(
            (
                (edited, "Blue"),
                *((unrelated, "other") for _ in [0] if unrelated),
            )
        )

        async def confirm(question: dict[str, str]) -> bool:
            assert "Send" in question["target"]
            next_edit = next(edits, None)
            if next_edit is not None:
                selector, value = next_edit
                await page.eval_on_selector(
                    selector, "(field, value) => { field.value = value }", value
                )
            return True

        runner = Executor("", "", Tabs([page]), no_events, confirm)
        runner.may_act.set()
        await page.focus("#send")
        async with runner.reading():
            with pytest.raises(PlaywrightError, match="confirmation target changed"):
                await runner.allowed({"action": "enter", "ask": True}, None)
            retry = {"action": "enter", "ask": True}
            assert await runner.allowed(retry, None)
            await runner.execute(retry)
        if case.startswith("testpage_"):
            result = await page.locator("#result").inner_text()
            assert "Blue" in result
        else:
            expected = (
                ["a@example.org", "Blue", "Red"]
                if case == "toolbar_subject"
                else ["a@example.org", "Plans", "Blue"]
            )
            assert await page.evaluate("window.sent") == [expected]

    run_on_page(content, check)


@pytest.mark.parametrize(
    "attr", ["contenteditable", 'contenteditable="plaintext-only"']
)
def test_send_rechecks_and_distinguishes_shorthand_contenteditable(attr: str) -> None:
    """Standalone contenteditable composers without =true must recheck edits and track new drafts."""
    content = (
        f"<section><div id=msg {attr}>Red</div>"
        "<div class=actions><button id=send type=button>Send</button></div></section>"
    )

    async def check(page: Page) -> None:
        async def confirm(question: dict[str, str]) -> bool:
            await page.eval_on_selector("#msg", "e => e.textContent = 'Edited'")
            return True

        runner = Executor("", "", Tabs([page]), no_events, confirm)
        runner.may_act.set()
        await page.focus("#send")
        async with runner.reading():
            with pytest.raises(PlaywrightError, match="confirmation target changed"):
                await runner.allowed({"action": "enter", "ask": True}, None)
            runner.confirm = decline
            assert await runner.allowed({"action": "enter"}, None)
            await page.eval_on_selector("#msg", "e => e.textContent = 'Blue'")
            assert await runner.allowed({"action": "enter"}, None)
            assert not await runner.allowed({"action": "enter"}, None)

    run_on_page(content, check)


@pytest.mark.parametrize(
    "content",
    [
        "<header><input id=search value=first></header>"
        "<main><button id=send type=button>Send</button></main>",
        "<div id=root><header><input id=search value=first></header>"
        "<main><button id=send type=button>Send</button></main></div>",
    ],
)
def test_standalone_send_without_composer_ignores_unrelated_header_input(
    content: str,
) -> None:
    """An unrelated header search field must not bypass repeat-send confirmation."""

    async def check(page: Page) -> None:
        runner = Executor("", "", Tabs([page]), no_events, decline)
        runner.may_act.set()
        await page.focus("#send")
        async with runner.reading():
            assert await runner.allowed({"action": "enter"}, None)
            await page.eval_on_selector("#search", "e => e.value = 'second'")
            assert not await runner.allowed({"action": "enter"}, None)

    run_on_page(content, check)


def test_an_approved_repeat_on_a_row_goes_through() -> None:
    """A row named Send is no button, so the check of the draft refused every approval."""

    async def check(page) -> None:
        confirm = AsyncMock(return_value=True)
        runner = Executor("", "", Tabs([page]), no_events, confirm)
        runner.may_act.set()
        action = {"action": "click", "x": 40, "y": 40}
        async with runner.reading():
            assert await runner.allowed(dict(action), None)
            assert await runner.allowed(dict(action), None)
        assert confirm.await_args.args[0]["again"]

    run_on_page(f'<ul><li style="{PLACE}">Send</li></ul>', check)


def test_a_risky_key_that_presses_no_button_still_asks() -> None:
    async def check(page) -> None:
        confirm = AsyncMock(return_value=False)
        runner = Executor("", "", Tabs([page]), no_events, confirm)
        runner.may_act.set()
        action = {"action": "press_key", "key": "Command+Shift+Backspace"}
        assert not await runner.allowed(action, None)
        assert confirm.await_args.args[0].get("target") is None

    run_on_page("<input value=me@x.org autofocus>", check)


def test_a_press_armed_during_speech_stays_blocked_when_the_task_resumes() -> None:
    permission = ActionPermission()
    permission.speech = TaskSpeech()
    permission.set()
    permission.user_speaks()
    press = permission.press_guard()
    assert press is not None and not press.is_set()
    permission.set()
    assert permission.is_set() and not press.is_set()


@pytest.mark.parametrize(
    "action",
    [
        {"action": "drag", "x": 500, "y": 500, "to_x": 600, "to_y": 600},
        {"action": "long_press", "x": 500, "y": 500, "ms": 30},
        {"action": "scroll", "x": 500, "y": 500, "dy": 300},
        {"action": "select", "x": 500, "y": 500, "option": "Second"},
        {"action": "key", "key": "Escape"},
        {"action": "key", "key": "Control+f"},
    ],
)
def test_speech_during_dispatch_cancels_the_old_action(
    monkeypatch: pytest.MonkeyPatch, action: dict[str, int | str]
) -> None:
    async def check(page: Page) -> None:
        runner = Executor("", "local", Tabs([page]), no_events, decline)
        runner.may_act.speech = TaskSpeech()
        runner.may_act.set()
        runner.dispatch_permission = runner.may_act.press_guard()

        def speak() -> None:
            runner.may_act.user_speaks()
            runner.may_act.set()

        if action["action"] == "select":
            innermost = runner.innermost

            async def find_select(x: int, y: int) -> ElementHandle | None:
                speak()
                return await innermost(x, y)

            monkeypatch.setattr(runner, "innermost", find_select)
        elif action.get("key") == "Control+f":
            watch = page.main_frame.evaluate_handle

            async def watch_keys(script: str) -> JSHandle:
                speak()
                return await watch(script)

            monkeypatch.setattr(page.main_frame, "evaluate_handle", watch_keys)
        elif action["action"] == "key":
            monkeypatch.setattr(
                executor_browser,
                "find_open_select",
                AsyncMock(side_effect=lambda page: speak()),
            )
        else:
            monkeypatch.setattr(
                page.mouse,
                "move",
                AsyncMock(side_effect=lambda *args, **kwargs: speak()),
            )
        with pytest.raises(PlaywrightError, match="interrupted"):
            await runner.execute(action)
        assert await page.title() == "Draft"
        assert await page.locator("select").input_value() == "First"

    run_on_page(
        '<title>Draft</title><select style="position:fixed;inset:0"><option>First</option><option>Second</option></select>'
        "<script>onmousedown=onkeydown=()=>document.title='Dispatched'</script>",
        check,
    )


@pytest.mark.parametrize("proposal", ["click 500 800 Like", "done All liked"])
@pytest.mark.parametrize("after", ["1", "123"])
def test_dismissed_speech_does_not_skip_a_post_in_the_browser(
    monkeypatch: pytest.MonkeyPatch, proposal: str, after: str
) -> None:
    monkeypatch.setattr(executor_browser, "DRAFT_STEPS", False)
    monkeypatch.setattr(executor_browser, "SETTLE_S", 0)
    patch_all(monkeypatch, "executor", "MAX_STEPS", 3)

    async def check(page: Page) -> None:
        words = "Lunch is ready."

        async def emit(event: dict[str, object]) -> None:
            if event["type"] == "action" and await page.title() == after:
                record_transcript(speech, words)
            else:
                pass

        runner = Executor("", "local", Tabs([page]), emit, decline)
        speech = runner.may_act.speech = TaskSpeech()
        runner.may_act.set()
        replies = [
            ("", "click 500 200 Like"),
            ("1", "click 500 500 Like"),
            ("12", "click 500 800 Like"),
            ("123", "done Checked"),
        ]
        replies.insert(len(after), (after, f"retain none\n{proposal}"))

        async def reply(
            client: httpx.AsyncClient, image: str, text: str, system: str = ""
        ) -> AsyncIterator[str]:
            assert not system, "The extra look exhausted the action limit"
            clicked, answer = replies.pop(0)
            assert await page.title() == clicked
            assert (words in text) == answer.startswith("retain")
            yield answer + "\n"

        monkeypatch.setattr(runner, "deltas", reply)
        assert await runner.run("Like the three posts in order.") == "Checked"
        assert not replies and await page.title() == "123"

    run_on_page(
        "<style>button{display:block;width:100%;height:33vh}</style>"
        + "".join(
            f'<button onclick="document.title+={i}">Like</button>' for i in (1, 2, 3)
        ),
        check,
    )


@pytest.mark.parametrize(
    ("command", "when"),
    [
        ("click 500 500 Pay", "before"),
        ("click 500 500 Open", "retry"),
        ("key Enter", "retry"),
        ("click 500 500 Pay", "after"),
        ("click 500 500 Pay", "dispatch"),
        ("click 500 500 Open", "recheck"),
        ("key Enter", "recheck"),
    ],
)
def test_speech_while_checking_a_press(
    monkeypatch: pytest.MonkeyPatch,
    command: str,
    when: Literal["before", "retry", "after", "dispatch", "recheck"],
) -> None:
    monkeypatch.setattr(executor_browser, "DRAFT_STEPS", False)

    async def check(page: Page) -> None:
        await page.locator("button").focus()
        confirm = AsyncMock(return_value=True)
        runner = Executor("", "local", Tabs([page]), no_events, confirm)
        speech = runner.may_act.speech = TaskSpeech()
        runner.may_act.set()
        prompts: list[str] = []
        retry_click = when == "retry" and command.startswith("click ")

        async def reply(
            client: httpx.AsyncClient, image: str, text: str
        ) -> AsyncIterator[str]:
            prompts.append(text)
            if len(prompts) == 1 or (retry_click and len(prompts) == 3):
                assert "Do not submit" not in text
                yield f"{command}\n"
            elif when == "retry":
                assert len(prompts) == 2 and "Do not submit" in text
                yield f"retain none\n{command}\n"
            else:
                assert len(prompts) == 2 and "The order is wrong" in text
                yield 'retain ["The order is wrong"]\ndone Left the order unchanged.\n'

        def speak() -> None:
            runner.may_act.user_speaks()
            words = "Do not submit" if when == "retry" else "The order is wrong"
            record_transcript(speech, words)
            runner.may_act.set()

        if when in ("before", "retry"):
            addresses = runner.addresses

            async def during_check(action: dict[str, str | int]) -> list[str]:
                speak()
                return await addresses(action)

            monkeypatch.setattr(runner, "addresses", during_check)
        elif when == "after":

            async def approve(action: dict[str, str | int]) -> bool:
                speak()
                return True

            confirm.side_effect = approve
        elif when == "dispatch":
            monkeypatch.setattr(executor_browser, "CLICK_MARK", True)
            monkeypatch.setattr(
                runner, "mark", AsyncMock(side_effect=lambda point: speak())
            )
        else:
            monkeypatch.setattr(
                runner,
                "moved_on",
                AsyncMock(side_effect=lambda *args, **kwargs: speak()),
            )

        monkeypatch.setattr(runner, "deltas", reply)
        await runner.run("Place the order")
        assert await page.title() == "Draft"
        assert not runner.irreversible and len(prompts) == (3 if retry_click else 2)
        assert confirm.await_count == int(when not in ("before", "retry"))

    run_on_page(
        '<title>Draft</title><form method="post" onsubmit="event.preventDefault();document.title=\'Submitted\'">'
        '<button style="position:fixed;inset:0">Pay</button></form>',
        check,
    )


@pytest.mark.parametrize(
    ("field", "expected"),
    [
        ("<input>", "draft"),
        ("<textarea></textarea>", "draft"),
        ("<input value=original>", "original"),
        (
            """<input onkeydown="if(event.key=='a'&&(event.metaKey||event.ctrlKey)) this.value='new text'">""",
            "new text",
        ),
        ("<input type=password>", ""),
        ("<input autocomplete=one-time-code>", ""),
        ("<input maxlength=6>", ""),
        ("<input inputmode=numeric>", ""),
        ("<input pattern='[0-9]+'>", ""),
    ],
)
def test_only_an_empty_draft_can_be_typed_during_speech(
    monkeypatch: pytest.MonkeyPatch, field: str, expected: str
) -> None:
    monkeypatch.setattr(executor_browser, "DRAFT_STEPS", False)

    async def check(page: Page) -> None:
        editor = page.locator("input,textarea")
        await editor.focus()
        runner = Executor(
            "", "local", Tabs([page]), no_events, AsyncMock(return_value=False)
        )
        speech = runner.may_act.speech = TaskSpeech()
        runner.may_act.set()
        prompts: list[str] = []

        async def reply(
            client: httpx.AsyncClient, image: str, text: str
        ) -> AsyncIterator[str]:
            prompts.append(text)
            if len(prompts) == 1:
                speech.pending.append("Lunch is ready")
                yield "type draft\n"
            elif len(prompts) == 2:
                assert "Lunch is ready" in text
                assert await editor.input_value() == expected
                yield "retain none\ndone Checked\n"
            else:
                assert len(prompts) == 3 and "Lunch is ready" not in text
                yield "done Checked\n"

        monkeypatch.setattr(runner, "deltas", reply)
        assert await runner.run("Write a draft") == "Checked"
        assert await editor.input_value() == expected

    run_on_page(field, check)


def test_send_then_bare_done_keeps_the_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    replies = ["click 500 500 Send\ndone the mail is sent\n", "done"]

    async def deltas(self, client, image: str, text: str):
        yield replies.pop(0)

    monkeypatch.setattr(Executor, "deltas", deltas)
    monkeypatch.setattr(executor_browser, "SETTLE_S", 0)

    async def check(page) -> None:
        async def approve(action: dict) -> bool:
            return True

        runner = Executor("", "local", Tabs([page]), no_events, approve)
        runner.may_act.set()
        assert await runner.run("send it") == "the mail is sent"

    run_on_page('<button style="position:fixed;inset:0">Send</button>', check)


@pytest.mark.parametrize(
    "label, spoken",
    [
        ("Send", ""),
        ("Send", "Send message"),
        ("Send (⌘Enter)", ""),
        ("Send reply", ""),
        ("Submit review", ""),
        ("发送邮件", ""),
        ("发送消息", ""),
    ],
)
def test_a_send_that_was_not_asked_about_is_noted(
    monkeypatch: pytest.MonkeyPatch, label: str, spoken: str
) -> None:
    texts: list[str] = []
    replies = [f"click 500 500 {label}\n", "done"]

    async def deltas(self, client, image: str, text: str):
        texts.append(text)
        yield replies.pop(0)

    monkeypatch.setattr(Executor, "deltas", deltas)
    monkeypatch.setattr(executor_browser, "SETTLE_S", 0)

    async def check(page) -> None:
        confirm = AsyncMock(return_value=False)
        runner = Executor("", "local", Tabs([page]), no_events, confirm)
        runner.may_act.set()
        await runner.run("send it")
        confirm.assert_not_awaited()
        assert "cannot be undone" in texts[1]

    run_on_page(
        f'<button aria-label="{spoken}" style="position:fixed;inset:0">{label}</button>',
        check,
    )


@pytest.mark.parametrize(
    "name",
    [
        "Send me the file",
        "Reply",
        "Remove send button",
        "Sender",
        "发送记录",
        "Submissions",
    ],
)
def test_a_subject_or_a_draft_is_no_send(name: str) -> None:
    assert not SENDS.fullmatch(name)


@pytest.mark.parametrize(
    "replies, answer, held",
    [
        (
            ["click 500 50 Reply\ntype hello\n", "done It has been sent."],
            None,
            True,
        ),
        (["click 500 50 Reply\ntype hello\n", "done 已发送"], None, True),
        (["click 500 50 Reply\ntype hello\n", "done Typed."], "Typed.", False),
        (
            ["click 500 50 Reply\ntype hello\n", "done It has not been sent."],
            "It has not been sent.",
            False,
        ),
        (
            ["click 500 50 Reply\ntype hello\n", "done The reply isn't sent yet."],
            "The reply isn't sent yet.",
            False,
        ),
        (
            ["click 500 50 Reply\ntype hello\n", "done 草稿已写好，没有发送成功。"],
            "草稿已写好，没有发送成功。",
            False,
        ),
        (
            ["done The invoice was sent.", "done The invoice was not sent."],
            "The invoice was not sent.",
            False,
        ),
        # Note (Jiaxin Deng): a sent claim without any action is questioned once, so a true answer comes twice.
        (["done The invoice was sent."] * 2, "The invoice was sent.", False),
    ],
)
def test_typing_is_not_reported_as_sent(
    monkeypatch: pytest.MonkeyPatch, replies: list[str], answer: str | None, held: bool
) -> None:
    texts: list[str] = []
    replies = replies + ["click 500 500 Send\n", "done Sent."] * held

    async def deltas(self, client, image: str, text: str):
        texts.append(text)
        yield replies.pop(0)

    monkeypatch.setattr(Executor, "deltas", deltas)
    monkeypatch.setattr(executor_browser, "SETTLE_S", 0)

    async def check(page) -> None:
        runner = Executor("", "local", Tabs([page]), no_events, AsyncMock())
        runner.may_act.set()
        assert await runner.run("reply hello") == (answer or "Sent.")
        assert any("NOT SENT YET" in text for text in texts) is held
        assert await page.title() == ("sent" if held else "")

    run_on_page(
        '<input style="position:fixed;top:0;left:0;width:100%;height:20%">'
        '<button style="position:fixed;top:30%;left:0;width:100%;height:60%" '
        "onclick=\"document.title='sent'\">Send</button>",
        check,
    )


@pytest.mark.parametrize("skipped_send", [True, False])
@pytest.mark.parametrize(
    "claim",
    ["Archived, and the report was sent.", "已归档，并点击 Send report 发送给 Bob。"],
)
def test_a_list_is_not_reported_as_sent_before_send_is_pressed(
    monkeypatch: pytest.MonkeyPatch, skipped_send: bool, claim: str
) -> None:
    texts: list[str] = []
    send = ["click 500 800 Send\n"]
    replies = (
        ["click 250 150 Archive\n"]
        + send * (not skipped_send)
        + [f"done {claim}"]
        + (send + ["done The report was sent."]) * skipped_send
        + ["done The report was sent."] * 2
    )

    async def deltas(self, client, image: str, text: str):
        texts.append(text)
        yield replies.pop(0)

    monkeypatch.setattr(Executor, "deltas", deltas)
    monkeypatch.setattr(executor_browser, "SETTLE_S", 0)

    async def check(page) -> None:
        runner = Executor("", "local", Tabs([page]), no_events, AsyncMock())
        runner.may_act.set()
        answer = await runner.run("archive it and send the report")
        assert answer == ("The report was sent." if skipped_send else claim)
        assert any("NOT CONFIRMED" in text for text in texts) is skipped_send
        assert await page.title() == "sent 1"

    run_on_page(
        "<script>let sent=0</script>"
        '<button style="position:fixed;top:0;left:0;width:50%;height:30%" '
        'onclick="this.hidden=true">Archive</button>'
        '<button style="position:fixed;top:60%;left:0;width:100%;height:40%" '
        "onclick=\"document.title='sent '+ ++sent\">Send</button>",
        check,
    )


@pytest.mark.parametrize("breaks_off", [False, True])
def test_a_send_that_failed_is_no_send(
    monkeypatch: pytest.MonkeyPatch, breaks_off: bool
) -> None:
    texts: list[str] = []
    replies = ["click 500 800 Send report\n", "click 250 150 Archive\n"]
    replies += [""] * breaks_off + ["done The report was sent."] * 2

    async def deltas(self, client, image: str, text: str):
        texts.append(text)
        reply = replies.pop(0)
        if not reply:
            raise RuntimeError("The model went away")
        else:
            yield reply

    act = Executor.execute

    async def fail_to_send(self, action: dict):
        if action.get("element") == "Send report":
            raise PlaywrightError("The button did not take the click")
        else:
            return await act(self, action)

    monkeypatch.setattr(Executor, "deltas", deltas)
    monkeypatch.setattr(Executor, "execute", fail_to_send)
    monkeypatch.setattr(executor_browser, "SETTLE_S", 0)

    async def check(page) -> None:
        runner = Executor("", "local", Tabs([page]), no_events, AsyncMock())
        runner.may_act.set()
        if breaks_off:
            with pytest.raises(RuntimeError, match="went away"):
                await runner.run("send the report and archive it")
            assert runner.can_resume()
            await runner.resume()
        else:
            await runner.run("send the report and archive it")
        assert 'pressed only "Send report" (failed), "Archive"' in texts[-1]
        assert await page.title() == ""

    run_on_page(
        '<button style="position:fixed;top:0;left:0;width:50%;height:30%" '
        'onclick="this.hidden=true">Archive</button>'
        '<button style="position:fixed;top:60%;left:0;width:100%;height:40%" '
        "onclick=\"document.title='sent'\">Send report</button>",
        check,
    )


def test_a_list_is_questioned_after_an_idle_done(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    texts: list[str] = []
    claim = "done The report was sent."
    replies = [claim, "click 500 500 Archive\n", claim, claim]

    async def deltas(self, client, image: str, text: str):
        texts.append(text)
        yield replies.pop(0)

    monkeypatch.setattr(Executor, "deltas", deltas)
    monkeypatch.setattr(executor_browser, "SETTLE_S", 0)

    async def check(page) -> None:
        runner = Executor("", "local", Tabs([page]), no_events, AsyncMock())
        runner.may_act.set()
        await runner.run("archive the report and send it")
        assert "这次请求还没有动作成功" in texts[1]
        assert 'NOT CONFIRMED: you pressed only "Archive"' in texts[-1]
        assert not replies

    run_on_page(
        '<button style="position:fixed;inset:0" '
        "onclick=\"this.textContent='Archived'\">Archive</button>",
        check,
    )


@pytest.mark.parametrize("repeats", [True, False])
def test_a_question_about_an_earlier_message_is_answered_from_the_screen(
    monkeypatch: pytest.MonkeyPatch, repeats: bool
) -> None:
    """Also when the model confirms its answer with a bare done."""
    texts: list[str] = []
    answer = "Yes, the report was sent to Bob yesterday."
    replies = ["click 500 500 Outbox\n", f"done {answer}"]
    replies.append(f"done {answer}" if repeats else "done\n")

    async def deltas(self, client, image: str, text: str):
        texts.append(text)
        yield replies.pop(0)

    monkeypatch.setattr(Executor, "deltas", deltas)
    monkeypatch.setattr(executor_browser, "SETTLE_S", 0)

    async def check(page) -> None:
        runner = Executor("", "local", Tabs([page]), no_events, AsyncMock())
        runner.may_act.set()
        assert await runner.run("was the report sent to Bob?") == answer
        assert "only asks whether it was sent or answered" in texts[-1]

    run_on_page(
        '<button style="position:fixed;inset:0" '
        "onclick=\"this.textContent='Report, to Bob, sent yesterday'\">Outbox</button>",
        check,
    )


def test_the_question_names_all_that_was_pressed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Alt+s sends in some mail apps, so the model has to see that it pressed it."""
    texts: list[str] = []
    replies = ["click 500 500 Archive\n", "key Alt+s\n"]
    replies += ["done The report was sent."] * 2

    async def deltas(self, client, image: str, text: str):
        texts.append(text)
        yield replies.pop(0)

    monkeypatch.setattr(Executor, "deltas", deltas)
    monkeypatch.setattr(executor_browser, "SETTLE_S", 0)

    async def check(page) -> None:
        runner = Executor("", "local", Tabs([page]), no_events, AsyncMock())
        runner.may_act.set()
        assert await runner.run("archive it and send it") == "The report was sent."
        assert 'pressed only "Archive", "Alt+s".' in texts[-1]
        assert "somebody else did it, answer from the screen" in texts[-1]

    run_on_page(
        '<button style="position:fixed;inset:0" '
        "onclick=\"this.textContent='Archived'\">Archive</button>",
        check,
    )


@pytest.mark.parametrize(
    "actions, sends",
    [
        ([{"action": "click", "element": "Archive row 3"}], False),
        ([{"action": "click", "element": "Send report"}], False),
        ([{"action": "click", "element": "Send message"}], True),
        ([{"action": "click", "element": "发 送"}], True),
        ([{"action": "click", "element": "Send", "disabled": True}], False),
        ([{"action": "click", "element": "发送记录"}], False),
        ([{"action": "click", "element": ""}], True),
        ([{"action": "enter"}], True),
        ([{"action": "hold", "key": "Enter"}], True),
        ([{"action": "key", "key": "Control+Enter"}], True),
        ([{"action": "key", "key": "Shift+Enter"}], False),
        ([{"action": "key", "key": "Space"}], False),
        ([{"action": "key", "key": "Backspace"}], False),
        ([{"action": "type", "text": "hi\n"}], True),
        ([{"action": "type", "text": "hi"}], False),
    ],
)
def test_what_may_have_sent(actions: list[dict], sends: bool) -> None:
    assert may_have_sent(actions) is sends


def test_a_send_that_is_greyed_out_is_no_send(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    texts: list[str] = []
    replies = ["click 500 500 Send\n"] + ["done The report was sent."] * 2

    async def deltas(self, client, image: str, text: str):
        texts.append(text)
        yield replies.pop(0)

    monkeypatch.setattr(Executor, "deltas", deltas)
    monkeypatch.setattr(executor_browser, "SETTLE_S", 0)

    async def check(page) -> None:
        runner = Executor("", "local", Tabs([page]), no_events, AsyncMock())
        runner.may_act.set()
        await runner.run("send the report")
        assert 'pressed only "Send" (greyed out)' in texts[-1]

    run_on_page('<button disabled style="position:fixed;inset:0">Send</button>', check)


@pytest.mark.parametrize(
    "answer, claims",
    [
        ("没有把报告发送给 Bob。", False),
        ("没有点击“Send report”发送给 Bob。", False),
        ("发送按钮是灰色的，无法发送给 Bob。", False),
        ("报告没有发送给 Bob。", False),
        ("未读邮件已发送给 Bob。", True),
        ("没有问题，报告发送给了 Bob。", True),
        ("第 4 行已跳过，报告也已发给 Bob。", True),
        ("已归档，并点击了 Send report 发给 Bob。", True),
        ("报告还没有发给 Bob。", False),
        ("草稿已保存，不会发送给 Bob。", False),
        ("草稿已保存，不发送给 Bob。", False),
        ("按你说的不要发送给 Bob，草稿已保存。", False),
        ("不会把报告发给 Bob。", False),
        ("先别发给 Bob，草稿已保存。", False),
        ("已取消发送给 Bob。", False),
        ("无法直接发送，已发送。", True),
        ("不能直接发送，改用网页版发送给了 Bob。", True),
        ("不用回复，已发给 Bob。", True),
        ("不小心发给了 Bob。", True),
        ("已分别发给 Bob 和 Ann。", True),
        ("不仅保存了，还发给了 Bob。", True),
        ("不需要回复的邮件已发送给 Bob。", True),
        ("草稿不再保留，报告已发送给 Bob。", True),
    ],
)
def test_an_answer_that_it_was_not_sent_is_no_claim(answer: str, claims: bool) -> None:
    assert bool(SAYS_SENT.search(SAYS_NOT_SENT.sub("", answer))) is claims


@pytest.mark.parametrize("button", ["key Enter", "click 500 800 Done"])
def test_what_was_sent_goes_out_once(
    monkeypatch: pytest.MonkeyPatch, button: str
) -> None:
    texts: list[str] = []
    replies = ["click 500 150 Message\ntype hi\n", f"{button}\n"]
    replies += ["done It was submitted."] * 2

    async def deltas(self, client, image: str, text: str):
        texts.append(text)
        yield replies.pop(0)

    monkeypatch.setattr(Executor, "deltas", deltas)
    monkeypatch.setattr(executor_browser, "SETTLE_S", 0)

    async def check(page) -> None:
        runner = Executor("", "local", Tabs([page]), no_events, AsyncMock())
        runner.may_act.set()
        assert await runner.run("submit hi") == "It was submitted."
        assert await page.title() == "sent 1"
        assert not any("NOT SENT YET" in text for text in texts)
        assert any("NOT CONFIRMED" in text for text in texts) is (button != "key Enter")

    run_on_page(
        "<script>let sent=0;const go=()=>{document.title='sent '+ ++sent}</script>"
        '<input style="position:fixed;top:0;left:0;width:100%;height:30%" '
        "onkeydown=\"if(event.key==='Enter')go()\">"
        '<button style="position:fixed;top:60%;left:0;width:100%;height:40%" '
        'onclick="go()">Done</button>',
        check,
    )


def test_send_that_changed_nothing_is_not_marked_sent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    texts: list[str] = []
    replies = ["click 500 500 Send\n", "done"]

    async def deltas(self, client, image: str, text: str):
        texts.append(text)
        yield replies.pop(0)

    monkeypatch.setattr(Executor, "deltas", deltas)
    monkeypatch.setattr(executor_browser, "SETTLE_S", 0)

    async def check(page) -> None:
        async def approve(action: dict) -> bool:
            return True

        runner = Executor("", "local", Tabs([page]), no_events, approve)
        runner.may_act.set()
        await runner.run("send it")
        assert "NO EFFECT" in texts[1] and "cannot be undone" not in texts[1]
        assert runner.irreversible == []

    run_on_page('<button disabled style="position:fixed;inset:0">Send</button>', check)


def test_enter_on_a_focused_payment_of_a_post_form_asks_first() -> None:
    async def check(page) -> None:
        await page.focus("button")
        runner = Executor("", "", Tabs([page]), no_events, decline)
        runner.may_act.set()
        assert not await runner.allowed({"action": "key", "key": "Enter"}, None)

    run_on_page('<form method="post"><input><button>Pay</button></form>', check)


@pytest.mark.parametrize(
    "submitter,method,asks",
    [
        ("<button id=go form=order>Pay</button>", "get", True),
        ("<input id=go form=order type=image alt=Pay>", "get", True),
        ("<button id=go form=order formmethod=post></button>", "get", True),
        ("<button id=go form=order formmethod=get></button>", "post", False),
    ],
)
def test_enter_uses_the_actual_submitter(
    submitter: str, method: str, asks: bool
) -> None:
    """Enter missed a payment or used the wrong method when the first submit button was outside the form."""
    content = (
        f'{submitter}<form id=order method={method} onsubmit="event.preventDefault();document.title=event.submitter.id">'
        "<input id=field><button id=other></button></form>"
    )

    async def check(page: Page) -> None:
        await page.focus("#field")
        runner = Executor("", "", Tabs([page]), no_events, decline)
        runner.may_act.set()
        assert await runner.allowed({"action": "enter"}, None) != asks
        await page.keyboard.press("Enter")
        assert await page.title() == "go"

    run_on_page(content, check)


def test_enter_does_not_skip_a_disabled_external_submitter() -> None:
    """Enter cannot submit through Preview when the first associated button is disabled."""

    async def check(page: Page) -> None:
        await page.focus("input")
        runner = Executor("", "", Tabs([page]), no_events, decline)
        runner.may_act.set()
        action = {"action": "enter"}
        await runner.allowed(action, None)
        assert action["target"] == "Pay" and action["disabled"]
        await page.keyboard.press("Enter")
        assert await page.title() == "Draft"

    run_on_page(
        "<title>Draft</title><button form=order disabled>Pay</button>"
        "<form id=order onsubmit=\"event.preventDefault();document.title='Submitted'\">"
        "<input><button>Preview</button></form>",
        check,
    )


def test_space_uses_the_focused_submitters_method() -> None:
    """Space submitted an unlabeled POST without asking when the form itself used GET."""

    async def check(page: Page) -> None:
        await page.focus("button")
        runner = Executor("", "", Tabs([page]), no_events, decline)
        runner.may_act.set()
        assert not await runner.allowed({"action": "key", "key": "Space"}, None)

    run_on_page("<form method=get><button formmethod=post></button></form>", check)


@pytest.mark.parametrize("enter_first", [False, True])
def test_click_and_enter_recheck_the_same_external_submitter(enter_first: bool) -> None:
    """Switching between a click and Enter submitted the same registration twice without asking."""

    async def check(page: Page) -> None:
        confirm = AsyncMock(return_value=False)
        runner = Executor("", "", Tabs([page]), no_events, confirm)
        runner.may_act.set()
        click = {"action": "click", "x": 40, "y": 40}
        enter = {"action": "enter"}
        async with runner.reading():
            for action in (enter, click) if enter_first else (click, enter):
                await page.focus("#field")
                if await runner.allowed(action, None):
                    await runner.execute(action)
                else:
                    pass
        assert await page.evaluate("window.submitted") == ["register"]
        confirm.assert_awaited_once()
        assert confirm.await_args.args[0]["again"]

    run_on_page(
        f'<button id=register form=signup style="{PLACE}">Submit registration</button>'
        '<form id=signup onsubmit="event.preventDefault();window.submitted.push(event.submitter.id)">'
        "<input id=field><button>Preview</button></form><script>window.submitted=[]</script>",
        check,
    )


def test_a_clicked_field_value_is_never_its_label() -> None:
    async def check(page) -> None:
        box = await page.locator("input").bounding_box()
        click = {
            "action": "click",
            "x": round((box["x"] + 5) / options.VIEWPORT["width"] * 1000),
            "y": round((box["y"] + 5) / options.VIEWPORT["height"] * 1000),
        }
        runner = Executor("", "", Tabs([page]), no_events, decline)
        runner.may_act.set()
        assert await runner.allowed(click, None)
        assert "hunter2" not in str(click)

    run_on_page('<input type=password value="send hunter2" style="width:400px">', check)


def test_a_send_that_only_adds_a_line_still_counts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Live run: Tab, Enter sent the mail, the screenshot looked the same, and the model clicked Send a second time.
    asked: list[dict] = []
    # The first marked send goes back to the model, and the second one asks.
    replies = [*["ask key Enter\n"] * 2, "ask click 500 500 Send\n", "done"]

    async def deltas(self, client, image: str, text: str):
        yield replies.pop(0)

    monkeypatch.setattr(Executor, "deltas", deltas)
    monkeypatch.setattr(executor_browser, "SETTLE_S", 0)

    async def check(page) -> None:
        async def confirm(action: dict) -> bool:
            asked.append(action)
            return True

        await page.focus("button")
        runner = Executor("", "local", Tabs([page]), no_events, confirm)
        runner.may_act.set()
        await runner.run("send it")
        assert [action.get("again", False) for action in asked] == [False, True]

    run_on_page(
        '<button style="position:fixed;inset:0" onclick="this.after(\'sent\')">Send</button>',
        check,
    )


def test_enter_with_a_disabled_send_is_not_marked_sent() -> None:
    async def check(page) -> None:
        async def approve(action: dict) -> bool:
            return True

        await page.focus("input")
        runner = Executor("", "", Tabs([page]), no_events, approve)
        runner.may_act.set()
        assert await runner.allowed({"action": "key", "key": "Enter"}, None)
        assert runner.irreversible == []

    run_on_page(
        '<form method="post"><input><button disabled>Send</button></form>', check
    )


PLACE = "position:absolute;left:0;top:0;width:200px;height:60px"
PLAIN = f'<button style="{PLACE}">LABEL</button>'


def shadow(host: str, inside: str) -> str:
    return f"{host}<script>document.querySelector('#host').attachShadow({{mode:'open'}}).innerHTML={inside!r}</script>"


def frame(content: str, sandbox: str = "") -> str:
    return f'<iframe {sandbox} style="{PLACE};width:400px;height:300px;border:0" srcdoc="{html.escape(content)}"></iframe>'


@pytest.mark.parametrize(
    "content",
    [
        frame("<textarea></textarea>", "sandbox=allow-scripts"),
        shadow("<div id=host></div>", "<textarea></textarea>"),
    ],
)
def test_alt_arrow_edits_nested_text_without_navigating(content: str) -> None:
    """Alt+Left took the browser back instead of reaching the focused editor."""

    async def check(page: Page) -> None:
        await page.evaluate(
            "history.replaceState(null, '', '#start'); history.pushState(null, '', '#editing')"
        )
        editor = page.frames[-1].locator("textarea")
        await editor.focus()
        await editor.evaluate("e => e.onkeydown = event => e.value = event.key")
        runner = Executor("", "", Tabs([page]), no_events, decline)
        await runner.execute({"action": "key", "key": "Alt+ArrowLeft"})
        assert page.url.endswith("#editing")
        assert await editor.input_value() == "ArrowLeft"
        await editor.blur()
        await runner.execute({"action": "key", "key": "Alt+ArrowLeft"})
        assert not page.url.endswith("#editing")

    run_on_page(content, check)


@pytest.mark.parametrize("interruption", ["pause", "pause and resume", "stop", "tab"])
def test_an_interruption_before_a_double_click_presses_nothing(
    monkeypatch: pytest.MonkeyPatch, interruption: str
) -> None:
    """Reading the icon can take a second, and a pause in that time did not stop the first click."""

    async def check(page: Page) -> None:
        other = await page.context.browser.new_page()
        await other.set_content(await page.content())
        runner = Executor("", "", Tabs([page, other]), no_events, decline)
        runner.may_act.set()
        read_icon = runner.read_icon

        async def interrupt(action: dict) -> JSHandle | None:
            icon = await read_icon(action)
            if interruption == "stop":
                runner.stopped.set()
            elif interruption == "tab":
                runner.tabs.select(1)
            else:
                runner.may_act.clear()
            if interruption == "pause and resume":
                runner.may_act.set()
            return icon

        monkeypatch.setattr(runner, "read_icon", interrupt)
        with pytest.raises(PlaywrightError, match="Nothing was clicked"):
            await runner.execute({"action": "double_click", "x": 500, "y": 500})
        for tab in (page, other):
            assert await tab.evaluate("clicks") == 0

    run_on_page(
        """<button style="position:fixed;inset:0"><svg></svg></button>
<script>let clicks = 0; document.onclick = () => clicks++</script>""",
        check,
    )


NESTED = {
    "frame": frame(PLAIN),
    # Without allow-same-origin a frame is another site to the page around it.
    "frame of another site": frame(PLAIN, "sandbox=allow-scripts"),
    "shadow root": shadow("<div id=host></div>", PLAIN),
    "shadow root in a frame": frame(shadow("<div id=host></div>", PLAIN)),
    # How component libraries draw a button: the label stays outside, in the page.
    "button component": shadow(
        "<x-button id=host>LABEL</x-button>",
        f'<button style="{PLACE}"><slot></slot></button>',
    ),
    "icon component in a button": shadow(
        f'<button aria-label="LABEL" style="{PLACE}"><x-icon id=host></x-icon></button>',
        "<svg style='position:absolute;inset:0;width:100%;height:100%'><rect width=200 height=60 /></svg>",
    ),
}


@pytest.mark.parametrize("scale", [0.5, 2])
@pytest.mark.parametrize("label,asks", [("Delete", False), ("Delete forever", True)])
def test_click_checks_the_button_at_the_scaled_frame_coordinates(
    scale: float, label: str, asks: bool
) -> None:
    """The executor read Open where the browser actually clicked Delete in a scaled frame."""
    content = frame(
        "<style>body{margin:0}button{width:100px;height:90px}</style>"
        f"<button>Open</button><button onclick=\"document.title='deleted'\">{label}</button>"
        "<button>Open</button>",
        "sandbox=allow-scripts",
    ).replace(
        "border:0", f"border:4px solid;transform-origin:0 0;transform:scale({scale})"
    )

    async def check(page: Page) -> None:
        runner = Executor("", "", Tabs([page]), no_events, decline)
        runner.may_act.set()
        action = {"action": "click", "x": round(110 * scale), "y": round(45 * scale)}
        await runner.execute(action)
        assert await page.frames[1].title() == "deleted"
        assert await runner.allowed(action, None) != asks
        assert action["target"] == label

    run_on_page(content, check)


@pytest.mark.parametrize("label,asks", [("Pay", True), ("Open", False)])
@pytest.mark.parametrize(
    "action", [{"action": "click", "x": 40, "y": 40}, {"action": "enter"}]
)
@pytest.mark.parametrize("where", NESTED)
def test_a_button_in_a_frame_or_a_shadow_root_is_asked_about_too(
    where: str, action: dict, label: str, asks: bool
) -> None:
    async def check(page) -> None:
        # The model named nothing, so only the page can tell what the button does.
        if action["action"] == "enter":
            await page.keyboard.press("Tab")
        runner = Executor("", "", Tabs([page]), no_events, decline)
        runner.may_act.set()
        assert await runner.allowed(dict(action), None) != asks

    run_on_page(NESTED[where].replace("LABEL", label), check)


@pytest.mark.parametrize("sandbox", ["", "sandbox=allow-scripts"])
def test_enter_in_a_field_of_a_form_in_a_frame_asks_first(sandbox: str) -> None:
    async def check(page) -> None:
        await page.keyboard.press("Tab")
        runner = Executor("", "", Tabs([page]), no_events, decline)
        runner.may_act.set()
        assert not await runner.allowed({"action": "enter"}, None)

    run_on_page(frame('<form method="post"><input></form>', sandbox), check)


ICON = "<svg width=20 height=20><rect width=20 height=20 /></svg>"
# Ways to draw a button whose visible text does not say what it does, or that is not a button element.
DRAWN = {
    "title on an icon button": f'<button style="{PLACE}" title="LABEL">{ICON}</button>',
    "title in the svg": f'<button style="{PLACE}"><svg width=20 height=20><title>LABEL</title><rect width=20 height=20 /></svg></button>',
    "alt of an image": f'<button style="{PLACE}"><img alt="LABEL" width=20 height=20 src="data:image/gif;base64,R0lGODlhAQABAAAAACw="></button>',
    "aria-labelledby": f'<span id=l hidden>LABEL</span><button style="{PLACE}" aria-labelledby=l>{ICON}</button>',
    "a cross with an aria-label": f'<button style="{PLACE}" aria-label="LABEL">\u00d7</button>',
    "a cross with a title": f'<button style="{PLACE}" title="LABEL">\u00d7</button>',
    "image input": f'<input type=image alt="LABEL" style="{PLACE}">',
    "reset input": f'<input type=reset value="LABEL" style="{PLACE}">',
    "menu item": f'<div role=menuitem tabindex=0 style="{PLACE}">LABEL</div>',
    "role link": f'<span role=link tabindex=0 style="{PLACE}">LABEL</span>',
    "role option": f'<div role=option tabindex=0 style="{PLACE}">LABEL</div>',
    "role tab": f'<div role=tab tabindex=0 style="{PLACE}">LABEL</div>',
    "role switch": f'<div role=switch tabindex=0 style="{PLACE}">LABEL</div>',
    "summary": f'<details style="{PLACE}"><summary style="{PLACE}">LABEL</summary></details>',
    "div with onclick": f'<div onclick="1" tabindex=0 style="{PLACE}">LABEL</div>',
    "div that takes the focus": f'<div tabindex=0 style="{PLACE}">LABEL</div>',
    "div with a pointer cursor": f'<div tabindex=0 style="{PLACE};cursor:pointer"><b>LABEL</b></div>',
    "title on a div around an icon": f'<div tabindex=0 style="{PLACE};cursor:pointer" title="LABEL">{ICON}</div>',
    "title on a div around an i": f'<div tabindex=0 style="{PLACE};cursor:pointer" title="LABEL"><i style="{PLACE}"></i></div>',
    "title on a div around a cross": f'<div tabindex=0 style="{PLACE};cursor:pointer" title="LABEL"><b>\u00d7</b></div>',
}


@pytest.mark.parametrize("label,asks", [("Pay", True), ("Open", False)])
@pytest.mark.parametrize(
    "action", [{"action": "click", "x": 40, "y": 40}, {"action": "enter"}]
)
@pytest.mark.parametrize("drawn", DRAWN)
def test_a_button_named_only_for_a_screen_reader_or_made_of_a_div_is_asked_about(
    drawn: str, action: dict, label: str, asks: bool
) -> None:
    async def check(page) -> None:
        if action["action"] == "enter":
            await page.keyboard.press("Tab")
        runner = Executor("", "", Tabs([page]), no_events, decline)
        runner.may_act.set()
        assert await runner.allowed(dict(action), None) != asks

    run_on_page(DRAWN[drawn].replace("LABEL", label), check)


@pytest.mark.parametrize(
    "content",
    [
        # What the user typed is not a label, whatever the field looks like.
        f'<input tabindex=0 value="delete the old draft" style="{PLACE};cursor:pointer">',
        f'<div contenteditable style="{PLACE};cursor:pointer">delete this</div>',
        # A row of a list that opens on a click: its text is content, not a label.
        f'<div style="{PLACE};cursor:pointer">Re: please send the invoice to the supplier</div>',
        # An icon in a harmless button; an svg element has no innerText.
        f'<div style="{PLACE};cursor:pointer" title="Open">{ICON}</div>',
        # A field in a small dialog is not the Send button next to it, and neither is the dialog.
        f'<div role=dialog tabindex=-1 style="{PLACE}"><textarea style="{PLACE}"></textarea><button>Send</button></div>',
        f'<div role=dialog tabindex=-1 style="{PLACE}">New message <button style="margin-top:60px">Send</button></div>',
        # A script that listens on the whole page or on a wrapper does not make their text a label.
        f'<body onclick="1"><p style="{PLACE}">Contact</p><button style="margin-top:99px">Delete</button></body>',
        f'<div onclick="1"><p style="{PLACE}">Contact information</p></div>',
        f'<div onclick="1"><p style="{PLACE}">Contact</p>Delete old drafts, or send them later</div>',
        f'<div role=option style="{PLACE}">Re: please send the invoice to the supplier</div>',
        *(
            f'<div role={role} style="{PLACE}">Re: please send the invoice to the supplier</div>'
            for role in ("link", "tab", "menuitem", "switch")
        ),
        f'<details><summary style="{PLACE}">Re: please send the invoice to the supplier</summary></details>',
        # Another button inside the element is pressed by a click of its own, also when it only shows on hover.
        f'<a href="#" style="{PLACE}">My chat <button aria-label="Delete chat" style="margin-left:99px">\u00d7</button></a>',
        f'<a href="#" style="{PLACE}">My chat <button aria-label="Delete chat" style="visibility:hidden">\u00d7</button></a>',
        f'<div tabindex=0 style="{PLACE}">My chat <span role=menuitem style="margin-left:99px"><i title="Delete chat">\u00d7</i></span></div>',
        # The value of these is a number.
        f'<progress value=0.5 style="{PLACE};cursor:pointer"></progress>',
        f'<ul style="margin:0"><li value=3 onclick="1" style="{PLACE}"></li></ul>',
    ],
)
def test_text_that_is_not_a_label_is_not_asked_about(content: str) -> None:
    async def check(page) -> None:
        runner = Executor("", "", Tabs([page]), no_events, decline)
        runner.may_act.set()
        assert await runner.allowed({"action": "click", "x": 40, "y": 40}, None)

    run_on_page(content, check)


@pytest.mark.parametrize(
    "around", ["role=dialog tabindex=-1", "tabindex=0", "onclick=1"]
)
@pytest.mark.parametrize("label,asks", [("Pay", True), ("Search", False)])
def test_enter_in_a_field_is_judged_by_its_submit_button_not_by_what_is_around_it(
    around: str, label: str, asks: bool
) -> None:
    async def check(page) -> None:
        await page.locator("[name=text]").focus()
        runner = Executor("", "", Tabs([page]), no_events, decline)
        runner.may_act.set()
        assert await runner.allowed({"action": "enter"}, None) != asks

    run_on_page(
        f"<div {around}>New message<form><input name=text><input type=submit value={label}></form></div>",
        check,
    )


ORDER_FORM = (
    "<title>Draft</title><form onsubmit=\"event.preventDefault();document.title='by '+event.submitter.value\">"
    "{}</form>"
)
ORDER = ORDER_FORM.format("{}<input type=submit value='{}'>")


@pytest.mark.parametrize(
    "control",
    [
        "<label><input id=at type=checkbox>I agree to the terms</label>",
        "<label><input id=at type=radio>Express</label>",
        "<select id=at><option>US<option>DE</select>",
        "<select id=at multiple><option>US<option>DE</select>",
        "<input id=at type=range>",
        "<input id=at type=date>",
    ],
)
@pytest.mark.parametrize(
    "label,marked,asks",
    [
        ("Pay", False, True),
        # A send is asked about when the model marks it, and the question names the button.
        ("Send", True, True),
        ("Delete forever", False, True),
        ("Search", False, False),
        ("Next", False, False),
    ],
)
def test_enter_on_a_box_or_a_dropdown_is_judged_by_the_submit_button_of_its_form(
    control: str, label: str, marked: bool, asks: bool
) -> None:
    """Enter after ticking the terms placed the order with no question: the box is no text field, but submits too."""

    async def check(page: Page) -> None:
        await page.focus("#at")
        questions: list[dict] = []

        async def confirm(question: dict) -> bool:
            questions.append(question)
            return False

        runner = Executor("", "", Tabs([page]), no_events, confirm)
        runner.may_act.set()
        action = {"action": "enter", "ask": marked}
        assert await runner.allowed(action, None) != asks
        assert [q["target"] for q in questions] == [label] * asks
        assert action["target"] == label
        # A select that shows one line submits on macOS only; elsewhere Enter opens its list.
        if sys.platform == "darwin" or "<select id=at>" not in control:
            await page.keyboard.press("Enter")
            assert await page.title() == f"by {label}"

    run_on_page(ORDER.format(control, label), check)


COUPON = "<input type=submit disabled value='Apply coupon'>"
PAY = "<input type=submit value=Pay>"
BOX = "<input id=at type=checkbox>"


@pytest.mark.parametrize(
    "content,pressed,asked",
    [
        # Only a field that takes text stops at a first submit button that is disabled.
        *(
            (f"{box}{COUPON}{PAY}", "Pay", "Pay")
            for box in (
                BOX,
                "<input id=at type=radio>",
                "<select id=at multiple><option>US<option>DE</select>",
                "<input id=at type=date>",
            )
        ),
        *(
            (f"<input id=at {kind}>{COUPON}{PAY}", "", "")
            for kind in (
                "",
                "type=search",
                "type=email",
                "type=url",
                "type=tel",
                "type=password",
                "type=number",
            )
        ),
        (
            f"{BOX}<fieldset disabled><input type=submit value=Search></fieldset>{PAY}",
            "Pay",
            "Pay",
        ),
        (
            f"{BOX}<input type=submit disabled value=Pay><input type=submit value=Search>",
            "Search",
            "",
        ),
        # A submit button of another form is passed over too.
        (f"<input type=submit form=other value=Search>{BOX}{PAY}", "Pay", "Pay"),
        # With no submit button to press, the box is judged as outside a form: by the button it is in.
        (f"<div role=button>Delete account {BOX}</div>", "", "Delete account"),
    ],
)
def test_enter_on_a_box_presses_the_first_submit_button_that_is_not_disabled(
    content: str, pressed: str, asked: str
) -> None:
    """The question named the disabled first button, and the order went out through the second one."""

    async def check(page: Page) -> None:
        await page.focus("#at")
        questions: list[dict] = []

        async def confirm(question: dict) -> bool:
            questions.append(question)
            return False

        runner = Executor("", "", Tabs([page]), no_events, confirm)
        runner.may_act.set()
        assert await runner.allowed({"action": "enter"}, None) != bool(asked)
        assert [q["target"] for q in questions] == [asked] * bool(asked)
        await page.keyboard.press("Enter")
        assert await page.title() == (f"by {pressed}" if pressed else "Draft")

    run_on_page(ORDER_FORM.format(content), check)


@pytest.mark.parametrize(
    "control",
    [
        "<input id=at type=color>",
        "<input id=at type=file>",
        "<input id=at type=button value=Open>",
        "<input id=at type=reset value=Open>",
        "<textarea id=at></textarea>",
        "<a id=at href='#top'>Terms</a>",
    ],
)
def test_enter_on_a_control_that_does_not_submit_is_not_judged_by_the_submit_button(
    control: str,
) -> None:
    async def check(page: Page) -> None:
        await page.focus("#at")
        runner = Executor("", "", Tabs([page]), no_events, decline)
        runner.may_act.set()
        assert await runner.allowed({"action": "enter"}, None)
        await page.keyboard.press("Enter")
        assert await page.title() == "Draft"

    run_on_page(ORDER.format(control, "Pay"), check)


@pytest.mark.parametrize("sandbox", ["", "sandbox=allow-scripts"])
def test_reload_asks_before_losing_an_embedded_draft(sandbox: str) -> None:
    """A reload discarded a draft even though its editor asked before unloading."""

    async def check(page: Page) -> None:
        editor = page.frame_locator("iframe").locator("textarea")
        runner = Executor("", "", Tabs([page]), no_events, decline)
        runner.may_act.set()
        assert await runner.allowed({"action": "key", "key": "F5"}, None)
        await editor.fill("draft")
        assert not await runner.allowed({"action": "key", "key": "F5"}, None)

    run_on_page(
        frame(
            "<textarea></textarea><script>onbeforeunload = event => {"
            "if (document.querySelector('textarea').value) event.preventDefault()"
            "}</script>",
            sandbox,
        ),
        check,
    )


@pytest.mark.parametrize(
    "dropdown,greyed",
    [
        ("<select disabled {}><option>A<option>B</select>", "the dropdown"),
        (
            "<fieldset disabled><select {}><option>A<option>B</select></fieldset>",
            "the dropdown",
        ),
        ("<select aria-disabled=true {}><option>A<option>B</select>", "the dropdown"),
        ("<select {}><option>A<option disabled>B</select>", "the option 'B'"),
        (
            "<select {}><option>A<optgroup label=C disabled><option>B</optgroup></select>",
            "the option 'B'",
        ),
    ],
)
def test_select_of_something_greyed_out_fails_at_once(
    dropdown: str, greyed: str
) -> None:
    """Playwright waited 30 s for it, and the model read only that the time was over."""

    async def check(page) -> None:
        runner = Executor("", "", Tabs([page]), no_events, decline)
        action = {"action": "select", "x": 40, "y": 40, "option": "B"}
        with pytest.raises(PlaywrightError, match=f"^{greyed} is greyed out"):
            await asyncio.wait_for(runner.execute(action), timeout=3)
        assert await page.locator("select").input_value() == "A"

    run_on_page(dropdown.format(f'style="{PLACE}"'), check)


@pytest.mark.parametrize(
    "dropdown",
    [
        "<select {}><option disabled>A<option>B</select>",
        "<div aria-disabled=true><select aria-disabled=false {}><option>A<option>B</select></div>",
    ],
)
def test_select_next_to_something_greyed_out_still_chooses(dropdown: str) -> None:
    async def check(page) -> None:
        runner = Executor("", "", Tabs([page]), no_events, decline)
        await runner.execute({"action": "select", "x": 40, "y": 40, "option": "B"})
        assert await page.locator("select").input_value() == "B"

    run_on_page(dropdown.format(f'style="{PLACE}"'), check)


@pytest.mark.parametrize(
    "choices,option,chosen",
    [
        ("<option>All<option value=b>&nbsp;&nbsp;Laptops", "Laptops", "b"),
        ("<option>Choose<option value=b>New&nbsp;York", "New York", "b"),
        ("<option>Choose<option value=b>10&#8201;kg", "10 kg.", "b"),
        ("<option>Choose<option value=b>東京&#12288;都", "東京 都", "b"),
        ("<option>Choose<option value=b label='  New   York '>", "new york", "b"),
        ("<option>Choose<option value=b>New York", "New \xa0York", "b"),
        ("<option>All<option value=b>&nbsp;Laptops", "Kind: Laptops", "b"),
        ("<option>Choose<option value=a>Mb<option value=b>MB", "MB", "b"),
        ("<option>Choose<option value=a>&nbsp;m<option value=b>&nbsp;M", "M", "b"),
        (
            "<option>Choose<option value=a>&nbsp;Inc<option value=b>&nbsp;Inc.",
            "inc.",
            "b",
        ),
        # The last two chose the first label before the change as well, and must go on doing so.
        ("<option>Choose<option value=a>Mb<option value=b>MB", "mb", "a"),
        (
            "<option>Choose<option value=a>New York<option value=b>New&nbsp;York",
            "New York",
            "a",
        ),
    ],
    ids=[
        "indented",
        "no-break space",
        "thin space and a full stop",
        "ideographic space",
        "spaces in a label attribute",
        "spaces written by the model",
        "name of the dropdown",
        "capitals as written",
        "capitals as written, indented",
        "full stop kept, indented",
        "no label written this way",
        "same label twice",
    ],
)
def test_select_reads_a_label_as_it_is_shown(
    choices: str, option: str, chosen: str
) -> None:
    """A label with a no-break space could not be chosen, and of two labels that differ in capitals only the first could."""

    async def check(page) -> None:
        runner = Executor("", "", Tabs([page]), no_events, decline)
        action = {"action": "select", "x": 40, "y": 40, "option": option}
        await runner.execute(action)
        assert await page.locator("select").input_value() == chosen

    run_on_page(f'Kind <select style="{PLACE}">{choices}</select>', check)


@pytest.mark.parametrize("option", ["missing", "NewYork", "New-York", "B"])
def test_select_lists_the_labels_as_they_can_be_written(option: str) -> None:
    """The list showed a no-break space as \\xa0, which the model cannot copy into the next line."""

    async def check(page) -> None:
        runner = Executor("", "", Tabs([page]), no_events, decline)
        action = {"action": "select", "x": 40, "y": 40, "option": option}
        failure = (
            "the option '\\xa0B' is greyed out"
            if option == "B"
            else f"no option '{option}'; the options are ['A', 'New York', 'B']"
        )
        with pytest.raises(PlaywrightError) as error:
            await asyncio.wait_for(runner.execute(action), timeout=3)
        assert str(error.value).startswith(failure)
        assert await page.locator("select").input_value() == "A"

    run_on_page(
        f'<select style="{PLACE}"><option>A<option>&nbsp;New&nbsp;York<option disabled>&nbsp;B</select>',
        check,
    )


def test_select_does_not_choose_another_label_for_a_greyed_one() -> None:
    """With Mb and a greyed-out MB, select MB chose Mb."""

    async def check(page) -> None:
        runner = Executor("", "", Tabs([page]), no_events, decline)
        action = {"action": "select", "x": 40, "y": 40, "option": "MB"}
        with pytest.raises(PlaywrightError, match="the option 'MB' is greyed out"):
            await asyncio.wait_for(runner.execute(action), timeout=3)
        assert await page.locator("select").input_value() == "A"

    run_on_page(
        f'<select style="{PLACE}"><option>A<option>Mb<option disabled>MB</select>',
        check,
    )


def test_select_does_not_wait_long_for_a_dropdown_that_cannot_be_used() -> None:
    async def check(page) -> None:
        # The page greys the dropdown out after the gateway has looked at it.
        await page.evaluate(
            "() => { const options = Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, 'options').get;"
            "const select = document.querySelector('select');"
            "Object.defineProperty(select, 'options', {get() { setTimeout(() => { select.disabled = true });"
            "return options.call(this) }}) }"
        )
        runner = Executor("", "", Tabs([page]), no_events, decline)
        action = {"action": "select", "x": 40, "y": 40, "option": "B"}
        with pytest.raises(PlaywrightError, match="Timeout 5000ms"):
            await asyncio.wait_for(runner.execute(action), timeout=8)

    run_on_page(f'<select style="{PLACE}"><option>A<option>B</select>', check)


@pytest.mark.parametrize("option", ["B", "missing", "C", "greyed dropdown"])
def test_select_closes_a_native_picker_even_on_a_misheard_option(option: str) -> None:
    """The open picker covered the next checkbox when the model retried a selection."""

    async def check(page) -> None:
        if not await page.evaluate("CSS.supports('selector(:open)')"):
            pytest.skip("Chromium cannot report an open picker")
        else:
            pass
        dropdown = page.locator("select")
        await dropdown.click()
        assert await dropdown.evaluate("e=>e.matches(':open')")
        runner = Executor("", "", Tabs([page]), no_events, decline)
        action = {"action": "select", "x": 40, "y": 40, "option": option}
        if option == "missing":
            with pytest.raises(PlaywrightError, match="no option"):
                await runner.execute(action)
            assert await dropdown.input_value() == "A"
        elif option == "C":
            with pytest.raises(PlaywrightError, match="greyed out"):
                await runner.execute(action)
            assert await dropdown.input_value() == "A"
        elif option == "greyed dropdown":
            await dropdown.evaluate("e=>e.setAttribute('aria-disabled','true')")
            with pytest.raises(PlaywrightError, match="the dropdown is greyed out"):
                await runner.execute(action | {"option": "B"})
            assert await dropdown.input_value() == "A"
        else:
            await runner.execute(action)
            assert await dropdown.input_value() == option
        assert not await dropdown.evaluate("e=>e.matches(':open')")

    run_on_page(
        f'<select style="{PLACE}"><option>A<option>B<option disabled>C</select>',
        check,
    )


@pytest.mark.parametrize("closes", ["popup.hidden = true", "popup.remove()"])
def test_select_in_a_popup_that_closes_when_the_focus_leaves(closes: str) -> None:
    """Closing the picker takes the focus away for a moment, and such a popup was gone before the option was chosen."""

    async def check(page) -> None:
        if not await page.evaluate("CSS.supports('selector(:open)')"):
            pytest.skip("Chromium cannot report an open picker")
        else:
            pass
        dropdown = page.locator("select")
        await dropdown.click()
        assert await dropdown.evaluate("e=>e.matches(':open')")
        runner = Executor("", "", Tabs([page]), no_events, decline)
        await runner.execute({"action": "select", "x": 40, "y": 40, "option": "B"})
        assert await page.title() == "B"

    run_on_page(
        f'<div id=popup><select style="{PLACE}"><option>A<option>B</select></div>'
        "<script>popup.onchange = event => document.title = event.target.value;"
        f"popup.addEventListener('focusout', () => {{ {closes} }})</script>",
        check,
    )


def test_select_of_an_option_that_opens_another_page() -> None:
    """The page that had the picker is gone by then, and there is nothing left to close."""

    async def check(page) -> None:
        if not await page.evaluate("CSS.supports('selector(:open)')"):
            pytest.skip("Chromium cannot report an open picker")
        else:
            pass
        await page.route(
            "http://jump.test/*",
            lambda route: route.fulfill(
                content_type="text/html", body="<title>there</title>"
            ),
        )
        dropdown = page.locator("select")
        await dropdown.click()
        assert await dropdown.evaluate("e=>e.matches(':open')")
        runner = Executor("", "", Tabs([page]), no_events, decline)
        await runner.execute({"action": "select", "x": 40, "y": 40, "option": "B"})
        await page.wait_for_url("http://jump.test/b")

    run_on_page(
        f'<select style="{PLACE}" onchange="location=this.value">'
        "<option value=http://jump.test/a>A<option value=http://jump.test/b>B</select>",
        check,
    )


def test_select_leaves_a_closed_picker_alone() -> None:
    async def check(page) -> None:
        await page.focus("select")
        runner = Executor("", "", Tabs([page]), no_events, decline)
        await runner.execute({"action": "select", "x": 40, "y": 40, "option": "B"})
        assert await page.locator("select").input_value() == "B"
        assert await page.title() == ""

    run_on_page(
        f'<select style="{PLACE}"><option>A<option>B</select>'
        "<script>onkeydown = event => document.title = event.key</script>",
        check,
    )


def test_a_dropdown_on_a_busy_page_is_waited_for() -> None:
    async def check(page) -> None:
        await page.evaluate(
            "()=>{setTimeout(()=>{const end=Date.now()+1500;while(Date.now()<end);},0)}"
        )
        runner = Executor("", "", Tabs([page]), no_events, decline)
        await runner.execute({"action": "select", "x": 40, "y": 40, "option": "B"})
        assert await page.evaluate("document.querySelector('select').value") == "B"

    run_on_page(f'<select style="{PLACE}"><option>A<option>B</select>', check)


@pytest.mark.parametrize(
    "shadow, text, asks",
    [
        (f'<button style="{PLACE}"><i>X</i><slot></slot></button>', "Pay", True),
        (f'<button style="{PLACE}"><i>X</i><slot></slot></button>', "Open", False),
        (
            f'<div onclick="1" style="{PLACE}"><i>X</i><slot></slot></div>',
            "Re: please send the invoice to the supplier",
            False,
        ),
    ],
)
def test_the_text_in_a_slot_is_read_beside_an_icon(
    shadow: str, text: str, asks: bool
) -> None:
    async def check(page) -> None:
        await page.evaluate(
            "html=>{document.querySelector('x-button').attachShadow({mode:'open'}).innerHTML=html}",
            shadow,
        )
        runner = Executor("", "", Tabs([page]), no_events, decline)
        runner.may_act.set()
        click = {"action": "click", "x": 40, "y": 40}
        assert await runner.allowed(click, None) is not asks

    run_on_page(f"<x-button>{text}</x-button>", check)


def test_a_frame_that_does_not_answer_is_asked_about() -> None:
    async def check(page) -> None:
        async def hang(reader, writer) -> None:
            await asyncio.sleep(60)

        web = await asyncio.start_server(hang, "127.0.0.1", 0)
        src = f"http://127.0.0.1:{web.sockets[0].getsockname()[1]}/"
        await page.evaluate(
            "([src,style])=>{const f=document.createElement('iframe');f.style=style;f.src=src;document.body.append(f)}",
            [src, PLACE],
        )
        runner = Executor("", "", Tabs([page]), no_events, decline)
        runner.may_act.set()
        click = runner.allowed({"action": "click", "x": 40, "y": 40}, None)
        assert not await asyncio.wait_for(click, timeout=5)
        select = runner.execute({"action": "select", "x": 40, "y": 40, "option": "A"})
        with pytest.raises(PlaywrightError):
            await asyncio.wait_for(select, timeout=5)

    run_on_page("", check)


@pytest.mark.parametrize(
    "url",
    [
        "https://checkout.stubhub.com/secure/start?id=1",
        "https://pay.example.com/",
        "https://www.shop.com/checkout",
        "https://www.shop.com/en/Checkout.html",
        "https://www.shop.com/checkouts/c/a1/information",
        "https://www.shop.com/check-out/shipping",
        "https://www.shop.com/secure-checkout",
        "https://www.paypal.com/checkoutnow?token=1",
        "https://www.shop.com/checkout-step-one.html",
        "https://www.shop.com/order/payment?step=2",
        "https://www.shop.com/payments/1",
        "https://www.shop.com/place_order",
        "https://www.shop.com/placeOrder",
        "https://www.shop.com/#/checkout?step=1",
        "https://www.shop.com/#!/payment",
        "https://www.shop.com/checkout-external",
        "https://www.shop.com/checkout;jsessionid=1A2B",
        "https://www.shop.com/checkout.jsp;jsessionid=1A2B",
        "https://buy.stripe.com/test_1a2b",
        "https://donate.stripe.com/test_1a2b",
        "https://book.stripe.com/test_1a2b",
        "https://cashier.alipay.com/standard/lightpay.htm",
        "https://www.travel.com/packages/paris/checkout",
        "https://www.charity.org/support/payment",
    ],
)
def test_a_checkout_page_is_known_by_its_address(url: str) -> None:
    assert is_checkout(url)


@pytest.mark.parametrize(
    "url",
    [
        "https://www.stubhub.com/denver-nuggets-tickets/event/1?sort=price",
        "https://www.shop.com/cart",
        "https://www.shop.com/search?q=checkout&next=/checkout",
        "https://www.shop.com/faq#payment",
        "https://www.shop.com/docs/payments",
        "https://docs.stripe.com/payments/checkout",
        "https://en.wikipedia.org/wiki/Payment",
        "https://github.com/actions/checkout",
        "https://gitee.com/actions/checkout",
        "https://support.google.com/pay/answer/1",
        "https://stackoverflow.com/questions/tagged/payment",
        "https://www.npmjs.com/package/checkout",
        "https://github.com/orgs/shop/packages/container/checkout",
        "https://support.shop.com/checkout",
        "https://buy.shop.com/phones",
        "https://git-scm.com/docs/git-checkout",
        "https://www.atlassian.com/git/tutorials/git-checkout",
        "https://www.paypal.com/myaccount",
        "https://news.site.com/how-payments-work",
        "http://127.0.0.1:8900/testpage/form.html",
        "file:///Users/me/checkout/index.html",
        "about:blank",
        "",
    ],
)
def test_a_page_that_only_mentions_a_checkout_is_not_one(url: str) -> None:
    assert not is_checkout(url)


SHOP, TICKETS = "https://checkout.shop.test/start", "https://www.shop.test/tickets"
START = f'<button type=button style="{PLACE}"><b>Start</b></button>'


def on_shop(pages: dict[str, str], check) -> None:
    """Runs check on the first of these pages, each at its address; nothing leaves the machine."""

    async def opened(page) -> None:
        async def answer(route) -> None:
            await route.fulfill(
                content_type="text/html; charset=utf-8",
                body=pages[route.request.url],
            )

        await page.route("**/*", answer)
        await page.goto(next(iter(pages)))
        await check(page)

    run_on_page("", opened)


@pytest.mark.parametrize(
    "action",
    [
        {"action": "click", "x": 40, "y": 40, "element": "Start"},
        {"action": "double_click", "x": 40, "y": 40},
        {"action": "enter"},
        {"action": "key", "key": "Space"},
        {"action": "hold", "key": "Enter", "ms": 100},
    ],
)
@pytest.mark.parametrize("url,asks", [(SHOP, True), (TICKETS, False)])
def test_any_button_of_a_checkout_page_asks_first(
    url: str, asks: bool, action: dict
) -> None:
    async def check(page) -> None:
        questions: list[dict] = []

        async def confirm(question: dict) -> bool:
            questions.append(question)
            return False

        if "x" not in action:
            await page.keyboard.press("Tab")
        runner = Executor("", "", Tabs([page]), no_events, confirm)
        runner.may_act.set()
        assert await runner.allowed(dict(action), None) != asks
        assert [(q["target"], q["checkout"]) for q in questions] == (
            [("Start", True)] if asks else []
        )

    on_shop({url: START}, check)


FRAME = f'<iframe style="{PLACE};border:0" src="URL"></iframe>'


@pytest.mark.parametrize(
    "pages,asks",
    [
        ({SHOP: FRAME.replace("URL", TICKETS), TICKETS: START}, True),
        ({TICKETS: FRAME.replace("URL", SHOP), SHOP: START}, True),
        # The checkout is in a frame of the page, but the button is not in that frame.
        (
            {
                TICKETS: START + f'<iframe src="{SHOP}" style="margin-top:99px">',
                SHOP: "",
            },
            False,
        ),
    ],
)
def test_a_button_in_a_frame_is_judged_by_the_pages_it_is_in(
    pages: dict[str, str], asks: bool
) -> None:
    async def check(page) -> None:
        runner = Executor("", "", Tabs([page]), no_events, decline)
        runner.may_act.set()
        click = {"action": "click", "x": 40, "y": 40}
        assert await runner.allowed(click, None) != asks

    on_shop(pages, check)


@pytest.mark.parametrize(
    "content,asks",
    [
        (f'<input type=submit value="Continue" style="{PLACE}">', True),
        (f'<div role=button style="{PLACE}">Continue</div>', True),
        (f'<a href="#" role=button style="{PLACE}">Continue</a>', True),
        (f'<button style="{PLACE}">Cancel order</button>', True),
        (f'<button style="{PLACE}">Back</button>', False),
        (f'<button style="{PLACE}">Back to cart</button>', False),
        (f'<button style="{PLACE}">Cancel</button>', False),
        (f'<button style="{PLACE}" aria-label="Close">\u00d7</button>', False),
        *(
            (f'<button style="{PLACE}">{label}</button>', False)
            for label in ("返回", "取消", "关闭")
        ),
        (f'<a href="#" style="{PLACE}">Terms</a>', False),
        (f'<input style="{PLACE}">', False),
        (f'<textarea style="{PLACE}"></textarea>', False),
        (f'<input type=radio style="{PLACE}">', False),
        (f'<label style="{PLACE}"><input type=radio>Express</label>', False),
        (f'<select style="{PLACE}"><option>1</select>', False),
        (f'<button role=tab style="{PLACE}">Card</button>', False),
        (f'<button role=radio style="{PLACE}">Card</button>', False),
        (f'<button role=combobox style="{PLACE}">Country</button>', False),
        (f'<button aria-haspopup=listbox style="{PLACE}">Country</button>', False),
        (f'<p style="{PLACE}">You have 10 minutes</p>', False),
    ],
)
def test_only_a_button_that_goes_on_asks_on_a_checkout_page(
    content: str, asks: bool
) -> None:
    async def check(page) -> None:
        runner = Executor("", "", Tabs([page]), no_events, decline)
        runner.may_act.set()
        click = {"action": "click", "x": 40, "y": 40}
        assert await runner.allowed(click, None) != asks
        assert await runner.allowed({"action": "scroll", "dy": 300}, None)

    on_shop({SHOP: content}, check)


@pytest.mark.parametrize(
    "content,key,asks",
    [
        ("<input>", "Enter", True),
        ("<input type=tel>", "Return", True),
        ("<form><input><button>Continue</button></form>", "Enter", True),
        ("<input>", "Space", False),
        ("<input>", "Tab", False),
        ("<textarea></textarea>", "Enter", False),
        ("<input type=radio>", "Enter", False),
        ("<form><input type=radio></form>", "Enter", False),
        ('<form><a href="#">Terms</a><button>Continue</button></form>', "Enter", False),
        *(
            (f"<form>{box}<button>Continue</button></form>", "Enter", True)
            for box in (
                "<input type=checkbox>",
                "<input type=radio>",
                "<select><option>US</select>",
            )
        ),
        ("<form><input type=checkbox><button>Continue</button></form>", "Space", False),
        (
            "<form><input type=checkbox><button disabled>Continue</button></form>",
            "Enter",
            False,
        ),
        # A button that opens a tab is one for Enter as little as for Space.
        (
            "<form><button role=tab>Card</button><button>Continue</button></form>",
            "Enter",
            False,
        ),
    ],
)
@pytest.mark.parametrize("url", [SHOP, TICKETS])
def test_enter_in_a_field_of_a_checkout_page_asks_first(
    url: str, content: str, key: str, asks: bool
) -> None:
    async def check(page) -> None:
        await page.keyboard.press("Tab")
        runner = Executor("", "", Tabs([page]), no_events, decline)
        runner.may_act.set()
        press = {"action": "key", "key": key}
        assert await runner.allowed(press, None) != (asks and url == SHOP)

    on_shop({url: content}, check)


@pytest.mark.parametrize(
    "markup,change",
    [
        (
            "<button id=first>Pay $20</button><button id=second>Pay $200</button>",
            "document.querySelector('#second').focus()",
        ),
        (
            "<button id=first>Pay for the full order including shipping and applicable sales tax: $20</button>",
            "document.querySelector('#first').textContent += '0'",
        ),
        (
            "<form><input id=first><button disabled>Send</button></form>",
            "document.querySelector('button').disabled = false",
        ),
    ],
)
def test_checkout_key_rejects_a_target_change_before_the_question(
    monkeypatch: pytest.MonkeyPatch,
    markup: str,
    change: str,
) -> None:
    """Enter could activate a different button, a new amount or a newly enabled Send."""

    async def check(page: Page) -> None:
        await page.focus("#first")
        confirm = AsyncMock(return_value=True)
        runner = Executor("", "", Tabs([page]), no_events, confirm)
        runner.may_act.set()
        presses_checkout = runner.presses_checkout

        async def change_target(action: dict[str, str], activates: bool) -> bool:
            checkout = await presses_checkout(action, activates)
            await page.evaluate(change)
            return checkout

        monkeypatch.setattr(runner, "presses_checkout", change_target)
        async with runner.reading():
            with pytest.raises(PlaywrightError, match="confirmation target changed"):
                await runner.allowed({"action": "key", "key": "Enter"}, None)
        confirm.assert_not_awaited()
        assert not runner.handles

    on_shop({SHOP: markup}, check)


def test_the_next_step_of_a_checkout_is_not_called_a_repeat() -> None:
    async def check(page) -> None:
        asked: list[dict] = []

        async def confirm(action: dict) -> bool:
            asked.append(action)
            return True

        runner = Executor("", "", Tabs([page]), no_events, confirm)
        runner.may_act.set()
        for _ in range(2):
            click = {"action": "click", "x": 40, "y": 40, "element": "Continue"}
            assert await runner.allowed(click, None)
        assert len(asked) == 2 and not any("again" in action for action in asked)

    on_shop({SHOP: START.replace("Start", "Continue")}, check)


@pytest.mark.parametrize(
    "line,asks",
    [
        ("ask click 500 500 Subscribe", True),
        ("ask enter", True),
        ("click 500 500 Subscribe", False),
        # Without the mark, the word list still counts.
        ("click 500 500 Send", False),
        ("ask click 500 500 Send", True),
        ("click 500 500 Pay", True),
    ],
)
def test_the_mark_of_the_model_adds_a_question(
    monkeypatch: pytest.MonkeyPatch, line: str, asks: bool
) -> None:
    replies = [f"{line}\n", "done"]
    asked: list[dict] = []

    async def deltas(self, client, image: str, text: str):
        yield replies.pop(0)

    monkeypatch.setattr(Executor, "deltas", deltas)
    monkeypatch.setattr(executor_browser, "SETTLE_S", 0)

    async def check(page) -> None:
        async def refuse(action: dict) -> bool:
            asked.append(action)
            return False

        await page.focus("button")
        runner = Executor("", "local", Tabs([page]), no_events, refuse)
        runner.may_act.set()
        await runner.run("subscribe me")
        assert bool(asked) == asks
        # Refused, so not pressed.
        assert await page.title() == ("" if asks else "pressed")

    run_on_page(
        "<button onclick=\"document.title='pressed'\" "
        'style="position:fixed;inset:0">Subscribe</button>',
        check,
    )


@pytest.mark.parametrize(
    "text,asks", [("Welcome", 0), ("You are about to delete 3 repositories.", 1)]
)
def test_a_marked_enter_is_judged_by_the_button_and_the_page(text, asks) -> None:
    async def check(page) -> None:
        confirm = AsyncMock(return_value=False)
        runner = Executor("", "", Tabs([page]), no_events, confirm)
        runner.may_act.set()
        await page.focus("button")
        await runner.allowed({"action": "enter", "ask": True}, None)
        assert confirm.await_count == asks

    run_on_page(f"<p>{text}</p><button>Continue</button>", check)


@pytest.mark.parametrize(
    "lines,approve_all,asked,sent",
    [
        # The model decides again before the user is asked: the user wanted it, or only the page did.
        (["ask click 500 500 Send message", "click 500 500 Send message"], False, 0, 1),
        (["ask click 500 500 Send message"], False, 0, 0),
        (
            ["ask click 500 500 Send message", "ask click 500 500 Send message"],
            False,
            1,
            0,
        ),
        (["ask click 500 500 Send message"], True, 0, 1),
    ],
)
def test_a_marked_send_goes_back_to_the_model_first(
    monkeypatch, lines, approve_all, asked, sent
) -> None:
    replies = [*lines, "done"]

    async def deltas(self, client, image: str, text: str):
        yield replies.pop(0)

    monkeypatch.setattr(Executor, "deltas", deltas)
    monkeypatch.setattr(executor_browser, "SETTLE_S", 0)

    async def check(page) -> None:
        confirm = AsyncMock(return_value=False)
        runner = Executor("", "local", Tabs([page]), no_events, confirm)
        runner.may_act.set()
        runner.approves_all = approve_all
        await runner.run("Tell Kai yes.")
        assert (confirm.await_count, await page.evaluate("sends")) == (asked, sent)

    run_on_page(
        '<button style="position:fixed;inset:0" onclick="sends++">Send</button><script>window.sends=0</script>',
        check,
    )


@pytest.mark.parametrize("label", ["Pay now", "Delete forever", "Place order"])
def test_approving_everything_still_asks_before_a_loss(label) -> None:
    async def check(page) -> None:
        confirm = AsyncMock(return_value=False)
        runner = Executor("", "", Tabs([page]), no_events, confirm)
        runner.may_act.set()
        runner.approves_all = True
        assert not await runner.allowed({"action": "click", "x": 500, "y": 500}, None)
        assert confirm.await_count == 1

    run_on_page(f'<button style="position:fixed;inset:0">{label}</button>', check)


@pytest.mark.parametrize(
    "label,text,is_extra",
    [
        ("Send", "", True),
        ("Pay now", "", False),
        ("Delete forever", "", False),
        ("Subscribe", "$9.99 per month", False),
    ],
)
def test_only_a_question_without_a_loss_is_an_extra_one(label, text, is_extra) -> None:
    async def check(page) -> None:
        confirm = AsyncMock(return_value=False)
        runner = Executor("", "", Tabs([page]), no_events, confirm)
        runner.may_act.set()
        action = {"action": "click", "x": 500, "y": 500, "element": label, "ask": True}
        assert not await runner.allowed(action, None)
        assert confirm.await_args.args[0].get("extra", False) is is_extra
        assert not runner.approves_all

    run_on_page(
        f'<button style="position:fixed;inset:0">{label}</button><p>{text}</p>', check
    )


@pytest.mark.parametrize("line", ["ask type hello", "ask done", "ask question Which?"])
def test_a_mark_on_a_line_that_presses_nothing_is_refused(line: str) -> None:
    # As a command that cannot be read, the model gets it back; as prose it would be dropped without a word.
    assert is_command(line)
    with pytest.raises(ValueError):
        parse_action(line)


def test_a_marked_action_ends_a_typed_text_but_a_sentence_does_not() -> None:
    assert is_command("ask click 640 400 Send", in_text=True)
    for line in ("ask enter", "ask enter."):
        assert is_command(line, in_text=True)
    for line in ("ask key customers for feedback", "ask open questions first"):
        assert not is_command(line, in_text=True)


@pytest.mark.parametrize(
    "action, expected_focused, expected_enter",
    [
        ({"action": "enter"}, True, True),
        ({"action": "key", "key": "Shift+Space"}, True, False),
        ({"action": "key", "key": "Control+Space"}, True, False),
        ({"action": "key", "key": "Alt+Space"}, True, False),
        ({"action": "key", "key": "Meta+Space"}, True, False),
        ({"action": "key", "key": "Command+Space"}, True, False),
        ({"action": "key", "key": "ControlOrMeta+Space"}, True, False),
        ({"action": "key", "key": "Shift + Space"}, True, False),
        ({"action": "key", "key": "Shift+ "}, True, False),
        ({"action": "key", "key": "Shift + "}, True, False),
        ({"action": "key", "key": " "}, True, False),
        ({"action": "key", "key": "++ "}, True, False),
        ({"action": "key", "key": " + + "}, True, False),
        ({"action": "key", "key": "Shift+++ "}, True, False),
        ({"action": "key", "key": "Shift+ + + "}, True, False),
        ({"action": "key", "key": "Control+++ "}, True, False),
        ({"action": "key", "key": "Space+Shift"}, True, False),
        ({"action": "key", "key": "Space+a"}, True, False),
        ({"action": "key", "key": "Shift+Space+a"}, True, False),
        ({"action": "press_key", "key": "Shift+Space"}, True, False),
        ({"action": "press_key", "key": "++ "}, True, False),
        ({"action": "key", "key": "Shift+Enter"}, True, True),
        ({"action": "key", "key": "Control+Return"}, True, True),
        ({"action": "key", "key": "Command+NumpadEnter"}, True, True),
        ({"action": "key", "key": "\n"}, True, True),
        ({"action": "key", "key": "\r"}, True, True),
        ({"action": "key", "key": "Shift+\n"}, True, True),
        ({"action": "key", "key": "Control+\n"}, True, True),
        ({"action": "key", "key": "Control+\r"}, True, True),
        ({"action": "key", "key": "Meta+\r"}, True, True),
        ({"action": "key", "key": "++\n"}, True, True),
        ({"action": "key", "key": "++\r"}, True, True),
        ({"action": "key", "key": "Shift+++\n"}, True, True),
        ({"action": "press_key", "key": "\n"}, True, True),
        ({"action": "press_key", "key": "Shift+\n"}, True, True),
        ({"action": "key", "key": "+"}, False, False),
        ({"action": "key", "key": "Command++"}, False, False),
        ({"action": "key", "key": "Command++ "}, False, False),
        ({"action": "key", "key": "Shift++"}, False, False),
        ({"action": "key", "key": "Command + +"}, False, False),
        ({"action": "key", "key": " + a"}, False, False),
        ({"action": "key", "key": "Shift + + a"}, False, False),
        ({"action": "key", "key": "Shift+a"}, False, False),
        ({"action": "key", "key": ""}, False, False),
        ({"action": "key", "key": "\t"}, False, False),
        ({"action": "hold", "key": "+", "ms": 100}, False, False),
        ({"action": "hold", "key": "Shift++", "ms": 100}, False, False),
        ({"action": "hold", "key": "Shift+Space", "ms": 100}, True, False),
        ({"action": "hold", "key": "\n", "ms": 100}, True, True),
        ({"action": "hold", "key": "\r", "ms": 100}, True, True),
        ({"action": "hold", "key": "Shift+\n", "ms": 100}, True, True),
        ({"action": "hold", "key": "Shift+\r", "ms": 100}, True, True),
        ({"action": "click", "x": 10, "y": 10}, False, False),
    ],
)
def test_presses_focused_and_enter_recognize_modified_activation_shortcuts(
    action: dict[str, object], expected_focused: bool, expected_enter: bool
) -> None:
    """Modified Space and Enter shortcuts must classify as activating without matching literal plus."""
    assert presses_focused(action) is expected_focused
    assert presses_enter(action) is expected_enter


@pytest.mark.parametrize(
    "shortcut, expected_deletion",
    [
        ("Delete", True),
        ("Backspace", True),
        ("ForwardDelete", True),
        ("NumpadDecimal", True),
        ("Shift+ForwardDelete", True),
        ("Command+NumpadDecimal", True),
        ("++NumpadDecimal", True),
        ("++ForwardDelete", True),
        ("Control+ForwardDelete", True),
        ("Numpad0", False),
        ("NumpadAdd", False),
        ("NumpadEnter", False),
        ("Enter", False),
        ("Escape", False),
        ("KeyW", False),
        ("Space", False),
        ("+", False),
        ("", False),
    ],
)
def test_is_deletion_key_recognizes_forward_delete_and_numpad_decimal(
    shortcut: str, expected_deletion: bool
) -> None:
    """ForwardDelete and Playwright NumpadDecimal count as deletion keys alongside Delete and Backspace."""
    assert is_deletion_key(shortcut) is expected_deletion


@pytest.mark.parametrize(
    "shortcut, expected_risky",
    [
        ("Shift+ForwardDelete", True),
        ("ShiftLeft+Delete", True),
        ("ShiftRight+Delete", True),
        ("ShiftLeft+ForwardDelete", True),
        ("ShiftRight+ForwardDelete", True),
        ("Shift+NumpadDecimal", True),
        ("ShiftLeft+NumpadDecimal", True),
        ("ShiftRight+NumpadDecimal", True),
        ("ShiftLeft+++Delete", True),
        ("++ShiftLeft+Delete", True),
        ("Command+Shift+ForwardDelete", True),
        ("Command+Shift+NumpadDecimal", True),
        ("Command+ShiftLeft+Backspace", True),
        ("Command+ShiftRight+Delete", True),
        ("ControlOrMeta+ShiftLeft+Backspace", True),
        ("ControlOrMeta+ShiftRight+NumpadDecimal", True),
        ("MetaLeft+Shift+Backspace", True),
        ("MetaRight+Shift+Delete", True),
        ("MetaLeft+ShiftLeft+Backspace", True),
        ("MetaRight+ShiftRight+Delete", True),
        ("MetaLeft+ShiftLeft+ForwardDelete", True),
        ("MetaRight+ShiftRight+NumpadDecimal", True),
        ("Command+Option+ForwardDelete", True),
        ("Command+Option+NumpadDecimal", True),
        ("Command+AltLeft+Backspace", True),
        ("Command+AltRight+Delete", True),
        ("ControlOrMeta+AltLeft+Backspace", True),
        ("ControlOrMeta+AltRight+NumpadDecimal", True),
        ("MetaLeft+Option+Backspace", True),
        ("MetaRight+Alt+Delete", True),
        ("MetaLeft+AltLeft+Backspace", True),
        ("MetaRight+AltRight+Delete", True),
        ("MetaLeft+AltLeft+ForwardDelete", True),
        ("MetaRight+AltRight+NumpadDecimal", True),
        ("MetaLeft+++AltLeft+++Backspace", True),
        ("Delete", False),
        ("ForwardDelete", False),
        ("NumpadDecimal", False),
        ("Backspace", False),
        ("Shift+Backspace", False),
        ("ShiftLeft+Backspace", False),
        ("ShiftRight+Backspace", False),
        ("AltLeft+Backspace", False),
        ("AltRight+Backspace", False),
        ("AltLeft+Delete", False),
        ("AltRight+NumpadDecimal", False),
        ("Control+Delete", False),
        ("ControlLeft+Delete", False),
        ("ControlRight+Backspace", False),
        ("ControlLeft+NumpadDecimal", False),
        ("MetaLeft+Backspace", False),
        ("MetaRight+Delete", False),
        ("MetaLeft+NumpadDecimal", False),
        ("MetaLeft+ShiftLeft+Escape", False),
        ("MetaLeft+AltLeft+Escape", False),
        ("MetaLeft+KeyW", False),
        ("AltLeft+F4", False),
        ("ShiftLeft+Numpad0", False),
        ("MetaLeft+ShiftLeft+a", False),
        ("", False),
    ],
)
def test_is_risky_key_recognizes_permanent_deletion_codes_and_sided_modifiers(
    shortcut: str, expected_risky: bool
) -> None:
    """Permanent deletion shortcuts using ForwardDelete, NumpadDecimal, or sided modifiers must ask."""
    assert is_risky_key(shortcut) is expected_risky


@pytest.mark.parametrize(
    "shortcut, expected_asks",
    [
        ("NumpadDecimal", True),
        ("ForwardDelete", True),
        ("Numpad0", False),
    ],
)
def test_marked_forward_delete_and_numpad_decimal_keep_ask_confirmation(
    shortcut: str, expected_asks: bool
) -> None:
    """An explicit ask mark on ForwardDelete or NumpadDecimal must not be dropped as needless."""
    page_html = "<input id=box value=hello>"

    async def check(page: Page) -> None:
        await page.focus("#box")
        await page.eval_on_selector("#box", "e=>e.setSelectionRange(1,1)")
        confirm = AsyncMock(return_value=False)
        runner = Executor("", "", Tabs([page]), no_events, confirm)
        runner.may_act.set()
        allowed = await runner.allowed(
            {"action": "key", "key": shortcut, "ask": True}, None
        )
        assert allowed is (not expected_asks)
        assert confirm.await_count == int(expected_asks)
        if shortcut == "NumpadDecimal":
            await executor_browser.press_shortcut(page, shortcut)
            assert await page.eval_on_selector("#box", "e=>e.value") == "hllo"
        else:
            pass

    run_on_page(page_html, check)


@pytest.mark.parametrize(
    "shortcut, expected_key, expected_code, expected_meta, expected_alt, expected_shift",
    [
        ("ShiftLeft+Delete", "Delete", "Delete", False, False, True),
        ("ShiftRight+Delete", "Delete", "Delete", False, False, True),
        ("ShiftLeft+++Delete", "Delete", "Delete", False, False, True),
        ("MetaLeft+ShiftLeft+Backspace", "Backspace", "Backspace", True, False, True),
        ("MetaRight+ShiftRight+Delete", "Delete", "Delete", True, False, True),
        ("MetaLeft+AltLeft+Backspace", "Backspace", "Backspace", True, True, False),
        (
            "MetaRight+AltRight+NumpadDecimal",
            "Delete",
            "NumpadDecimal",
            True,
            True,
            False,
        ),
    ],
)
def test_playwright_permanent_deletion_shortcuts_ask_before_dispatch(
    shortcut: str,
    expected_key: str,
    expected_code: str,
    expected_meta: bool,
    expected_alt: bool,
    expected_shift: bool,
) -> None:
    """Sided-modifier and NumpadDecimal permanent deletion shortcuts ask first and dispatch matching browser events."""
    page_html = (
        "<input id=box value=hello>"
        "<script>window.events=[];addEventListener('keydown',e=>window.events.push("
        "{key:e.key,code:e.code,meta:e.metaKey,alt:e.altKey,shift:e.shiftKey}));</script>"
    )

    async def check(page: Page) -> None:
        await page.focus("#box")
        await page.eval_on_selector("#box", "e=>e.setSelectionRange(1,1)")
        confirm = AsyncMock(return_value=False)
        runner = Executor("", "", Tabs([page]), no_events, confirm)
        runner.may_act.set()
        assert not await runner.allowed({"action": "key", "key": shortcut}, None)
        assert confirm.await_count == 1
        assert await page.eval_on_selector("#box", "e=>e.value") == "hello"

        await executor_browser.press_shortcut(page, shortcut)
        events = await page.evaluate("window.events")
        assert events[-1] == {
            "key": expected_key,
            "code": expected_code,
            "meta": expected_meta,
            "alt": expected_alt,
            "shift": expected_shift,
        }

    run_on_page(page_html, check)


@pytest.mark.parametrize(
    "action",
    [
        {"action": "key", "key": "Shift+Space"},
        {"action": "key", "key": "Control+Space"},
        {"action": "key", "key": "Alt+Space"},
        {"action": "key", "key": "Meta+Space"},
        {"action": "key", "key": "Command+Space"},
        {"action": "key", "key": "Shift+ "},
        {"action": "key", "key": "Space+Shift"},
        {"action": "key", "key": "++ "},
        {"action": "key", "key": " + + "},
        {"action": "key", "key": "Shift+++ "},
        {"action": "key", "key": "Shift+ + + "},
        {"action": "key", "key": "Control+++ "},
        {"action": "key", "key": "\n"},
        {"action": "key", "key": "\r"},
        {"action": "key", "key": "Shift+\n"},
        {"action": "key", "key": "++\n"},
        {"action": "key", "key": "Shift+++\n"},
        {"action": "press_key", "key": "Shift+Space"},
        {"action": "press_key", "key": "++ "},
        {"action": "press_key", "key": "\n"},
    ],
)
def test_activation_shortcuts_on_focused_payment_ask_first(
    action: dict[str, str],
) -> None:
    """Modified Space and Enter-alias shortcuts activate focused Chromium buttons and must ask first."""

    async def check(page) -> None:
        await page.focus("#send")
        confirm = AsyncMock(return_value=False)
        runner = Executor("", "", Tabs([page]), no_events, confirm)
        runner.may_act.set()
        assert not await runner.allowed(dict(action), None)
        assert confirm.await_count == 1
        assert await page.title() == ""

        # Confirm that the same activation shortcut actually triggers the focused button when approved.
        approved_confirm = AsyncMock(return_value=True)
        approved_runner = Executor("", "", Tabs([page]), no_events, approved_confirm)
        approved_runner.may_act.set()
        assert await approved_runner.allowed(dict(action), None)
        assert approved_confirm.await_count == 1
        await executor_browser.press_shortcut(page, action["key"])
        assert await page.title() == "sent 1"

    run_on_page(MAIL.replace(">Send<", ">Pay<"), check)


@pytest.mark.parametrize("key", ["Shift+Space", "Control+Space", "Shift+ "])
def test_modified_space_in_text_fields_and_checkout_buttons(key: str) -> None:
    """Modified Space must ask on checkout buttons while staying allowed inside text fields."""

    async def check_form(page) -> None:
        await page.focus("textarea")
        confirm = AsyncMock(return_value=False)
        runner = Executor("", "", Tabs([page]), no_events, confirm)
        runner.may_act.set()
        assert await runner.allowed({"action": "key", "key": key}, None)
        assert confirm.await_count == 0

    run_on_page(
        '<form method="post"><textarea></textarea><button>Send</button></form>',
        check_form,
    )

    async def check_checkout_button(page) -> None:
        await page.keyboard.press("Tab")
        confirm = AsyncMock(return_value=False)
        runner = Executor("", "", Tabs([page]), no_events, confirm)
        runner.may_act.set()
        assert not await runner.allowed({"action": "key", "key": key}, None)
        assert confirm.await_count == 1

    on_shop({SHOP: START}, check_checkout_button)

    async def check_checkout_input(page) -> None:
        await page.keyboard.press("Tab")
        confirm = AsyncMock(return_value=False)
        runner = Executor("", "", Tabs([page]), no_events, confirm)
        runner.may_act.set()
        assert await runner.allowed({"action": "key", "key": key}, None)
        assert confirm.await_count == 0

    on_shop({SHOP: "<input>"}, check_checkout_input)


@pytest.mark.parametrize("key", ["\n", "\r", "Shift+\n"])
def test_enter_aliases_in_inputs_and_holds_ask_first(key: str) -> None:
    """Playwright Enter aliases in text inputs, checkout inputs, and holds must ask before submitting."""

    async def check_form_input(page) -> None:
        await page.focus("#to")
        confirm = AsyncMock(return_value=False)
        runner = Executor("", "", Tabs([page]), no_events, confirm)
        runner.may_act.set()
        assert not await runner.allowed({"action": "key", "key": key}, None)
        assert not await runner.allowed({"action": "hold", "key": key, "ms": 100}, None)
        assert confirm.await_count == 2
        assert await page.title() == ""

        await executor_browser.press_shortcut(page, key)
        assert await page.title() == "sent 1"

    run_on_page(MAIL.replace(">Send<", ">Pay<"), check_form_input)

    async def check_checkout_input(page) -> None:
        await page.keyboard.press("Tab")
        confirm = AsyncMock(return_value=False)
        runner = Executor("", "", Tabs([page]), no_events, confirm)
        runner.may_act.set()
        assert not await runner.allowed({"action": "key", "key": key}, None)
        assert confirm.await_count == 1

    on_shop({SHOP: "<input>"}, check_checkout_input)


def test_windows_desktop_modified_space_on_focused_risky_control_asks_first(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Windows desktop confirmation checks must inspect focused controls on modified Space."""

    class WindowsDesktop:
        def foreground(self) -> int:
            return 1

        async def focused_label(self) -> str:
            return "Delete forever"

    patch_all(monkeypatch, "executor", "DESKTOP", True)
    patch_all(monkeypatch, "executor", "MACOS", False)

    async def run_windows() -> None:
        confirm = AsyncMock(return_value=False)
        runner = Executor("", "", Tabs([WindowsDesktop()]), no_events, confirm)
        runner.may_act.set()
        assert not await runner.allowed({"action": "key", "key": "Shift+Space"}, 1)
        assert not await runner.allowed(
            {"action": "press_key", "key": "Control+Space"}, 1
        )
        assert confirm.await_count == 2

    asyncio.run(run_windows())


def test_no_question_opens_while_the_user_speaks() -> None:
    """A stop said while the risk was judged became the answer to a question that the user had not seen."""

    async def check(page) -> None:
        confirm = AsyncMock(return_value=True)
        runner = Executor("", "", Tabs([page]), no_events, confirm)
        runner.may_act.set()

        async def addresses(action: dict) -> list[str]:
            runner.may_act.clear()
            return []

        runner.addresses = addresses
        await page.focus("#send")
        asking = asyncio.create_task(runner.allowed({"action": "enter"}, None))
        await asyncio.sleep(0.3)
        assert not asking.done() and confirm.await_count == 0
        runner.stopped.set()
        runner.may_act.set()
        assert not await asking and confirm.await_count == 0

    run_on_page(MAIL.replace(">Send<", ">Pay<"), check)


@pytest.mark.parametrize(
    "name",
    [
        "永久删除交易记录",
        "永久删除付款记录",
        "立即付款并查看交易记录",
        "确认付款通知，立即支付 ¥500",
    ],
)
def test_the_name_of_a_record_does_not_hide_a_payment_or_deletion(name: str) -> None:
    assert risky_control(name)


@pytest.mark.parametrize(
    "name,is_risky",
    [
        ("Format", True),
        ("Format…", True),
        ("Reformat", True),
        ("Format disk", True),
        ("Format disks", True),
        ("Format this drive", True),
        ("Format volume", True),
        ("Format partition", True),
        ("Format SD card", True),
        ("Format USB", True),
        ("Format storage", True),
        ("Format device", True),
        ("Format D:", True),
        ("Format (D:)", True),
        ("Reformat disk", True),
        ("Format painter", False),
        ("Format cells", False),
        ("Format as table", False),
        ("Format selection", False),
        ("Format document", False),
        ("Format: Plain text", False),
        ("Reformat code", False),
    ],
)
def test_only_formatting_storage_asks_first(name: str, is_risky: bool) -> None:
    """Formatting cells or text asked for confirmation as if it erased a disk."""
    assert risky_control(name) == is_risky


@pytest.mark.parametrize(
    "name,is_risky",
    [
        ("Close window", False),
        ("退出应用", False),
        ("退出應用", False),
        ("結束應用", False),
        ("Close account", True),
        ("Shut down", True),
        ("关机", True),
        ("Uninstall", True),
    ],
)
def test_closing_a_window_or_an_app_does_not_ask(name: str, is_risky: bool) -> None:
    """The close button asked for confirmation, although Command+W and Command+Q did not."""
    assert risky_control(name) == is_risky


@pytest.mark.parametrize(
    "name",
    [
        "Payment history",
        "Sender profile",
        "Submitter",
        "Buyer guide",
        "Remove filter",
        "Send settings",
        "交易记录",
        "付款记录",
        "付款通知：12 月账单",
        "Transfer ownership",
        "Publish",
    ],
)
def test_read_only_navigation_is_not_a_transaction(name: str) -> None:
    async def check(page):
        runner = Executor("", "", Tabs([page]), no_events, decline)
        runner.may_act.set()
        assert await runner.allowed(
            {"action": "click", "x": 40, "y": 40, "element": name}, None
        )

    run_on_page(f'<button type=button style="{PLACE}">{name}</button>', check)


@pytest.mark.parametrize(
    "markup",
    [
        '<a href="https://inbox.test/mail/42">Inbox: Your payment was received</a>',
        '<a href="https://code.test/acme/site/pull/77">Remove an old option</a>',
        '<a href="https://code.test/acme/site/pull/78">Fix Send in the composer</a>',
        '<div role="row">Inbox: 付款记录与发送状态</div>',
        "<li>Inbox: How to delete or remove an old draft</li>",
        '<div role="row">A sample invoice that says Pay now</div>',
        '<div role="row">The notice says Delete forever</div>',
        '<a href="#note">回收站不等于永久删除</a>',
        '<a href="#note">旧样张上印有立即付款</a>',
        '<div role="listitem">Re: submit an idea and buy tickets</div>',
        '<a href="https://inbox.test/mail/43">付款通知</a>',
        '<a href="https://news.test/articles/4">How to pay online</a>',
    ],
)
def test_reading_a_title_does_not_act_on_its_words(markup: str) -> None:
    """Opening a message or code review asked to carry out an action mentioned in its title."""

    async def check(page):
        label = await page.locator("body").inner_text()
        runner = Executor("", "", Tabs([page]), no_events, decline)
        runner.may_act.set()
        action = {"action": "click", "x": 40, "y": 40, "element": label}
        assert await runner.allowed(action, None)

    run_on_page(f"<style>a,li,div{{{PLACE}}}</style>" + markup, check)


@pytest.mark.parametrize(
    "markup",
    [
        *(
            f"<button>{label}</button>"
            for label in [
                "Pay",
                "Pay now",
                "Transfer",
                "Send money",
                "Place order",
                "Submit order",
                "Buy now",
                "Sell",
                "Delete forever",
                "Permanently delete",
                "Empty trash",
                "立即付款",
                "转账",
                "提交订单",
                "永久删除",
                "清空废纸篓",
                "出售",
                "确认交易",
                "付款",
            ]
        ),
        '<button aria-label="Pay now"><span>→</span></button>',
        "<button><span>Pay now</span></button>",
        "<button>Open the next page and pay now for all selected items in the cart</button>",
        '<a href="https://example.test/pay">Pay now</a>',
        '<a href="https://example.test/mail/42">Pay now</a>',
        '<a href="https://example.test/mail/42" role="button">Inbox: pay now from your wallet</a>',
        '<a href="https://example.test/mail/42" aria-label="Pay now">Open invoice</a>',
        '<a href="https://example.test/mail/42" aria-label="Pay">Invoice</a>',
        '<a href="https://example.test/mail/42">Continue here to complete your payment now</a>',
        '<a href="https://example.test/mail/42">请点击这里立即付款并完成订单</a>',
        '<a href="https://example.test/mail/42"><img alt="Pay" src="data:,">Invoice</a>',
        '<a href="https://example.test/mail/42" onclick="return false">Press here to pay this invoice</a>',
        '<a href="https://example.test/checkout" aria-label="Pay now">Go</a>',
        '<button title="Transfer"><span>→</span></button>',
        '<button aria-label="Delete forever">Review</button>',
        '<button aria-label="Details">Place order</button>',
        '<button><img alt="Sell" src="data:,"></button>',
        '<div role="row"><button>Delete forever</button></div>',
    ],
)
def test_a_real_action_still_asks_inside_a_list(markup: str) -> None:
    async def check(page):
        runner = Executor("", "", Tabs([page]), no_events, decline)
        runner.may_act.set()
        assert not await runner.allowed(
            {"action": "click", "x": 40, "y": 40, "element": "Details"}, None
        )

    run_on_page(f"<style>button,a,span{{{PLACE}}}</style>" + markup, check)


@pytest.mark.parametrize(
    "markup,pressed",
    [
        (
            "<label for=order><span>Continue</span></label><button id=order>Pay</button>",
            True,
        ),
        (
            "<label for=order><span id=host></span></label><button id=order>Pay</button>"
            "<script>host.attachShadow({mode:'open'}).innerHTML="
            "'<div style=\"position:fixed;inset:0\">Continue</div>'</script>",
            True,
        ),
        (
            '<label>Proceed<input type=submit id=order value="Place order"></label>',
            True,
        ),
        (
            "<label for=order role=button>Pay</label><button id=order>Continue</button>",
            True,
        ),
        (
            '<label for=order><a href="#help">Help</a></label><button id=order>Pay</button>',
            False,
        ),
    ],
)
def test_click_checks_the_button_activated_by_a_label(
    markup: str, pressed: bool
) -> None:
    """Clicking a label activated a payment button without asking."""
    content = (
        f"<style>label,span,a{{{PLACE}}}#order{{display:none}}</style>{markup}"
        "<script>order.onclick = () => document.title = 'ordered'</script>"
    )

    async def check(page: Page) -> None:
        runner = Executor("", "", Tabs([page]), no_events, decline)
        runner.may_act.set()
        action = {"action": "click", "x": 40, "y": 40}
        allowed = await runner.allowed(action, None)
        await runner.execute(action)
        assert (await page.title() == "ordered") == pressed
        assert allowed != pressed

    run_on_page(content, check)


@pytest.mark.parametrize(
    "markup,waits",
    [
        ("<label for=go>Next</label><button id=go>Next</button>", False),
        ("<label for=go>Next</label><button id=go>Save</button>", True),
        ("<label for=go>Save</label><button id=go>Next</button>", True),
        ("<label for=go>Save</label><input id=go type=checkbox>", False),
        (
            "<label for=go>Next</label><form method=post><button id=go>Next</button></form>",
            True,
        ),
        (
            "<label for=go>Next</label><form method=post><input id=go type=image alt=Next></form>",
            True,
        ),
        (
            "<label for=go>Next</label><form method=post><input id=go type=image alt=Next formmethod=get></form>",
            False,
        ),
    ],
)
def test_a_label_waits_for_the_words_as_its_button_does(
    markup: str, waits: bool
) -> None:
    """A label could submit an image button's POST before a spoken stop was heard."""

    async def check(page: Page) -> None:
        runner = Executor("", "", Tabs([page]), no_events, decline)
        action = {"action": "click", "x": 40, "y": 40}
        assert await runner.may_lose(action, ()) is waits

    run_on_page(f"<style>label{{{PLACE}}}#go{{display:none}}</style>{markup}", check)


@pytest.mark.parametrize(
    "change",
    [
        "document.querySelector('label').htmlFor = 'other'",
        "step.value = 'Pay'",
    ],
)
def test_label_confirmation_rechecks_the_button(
    monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    """A label could activate a different button or action after confirmation."""
    patch_all(monkeypatch, "executor", "STYLE", "tick")

    async def check(page: Page) -> None:
        async def confirm(question: dict) -> bool:
            assert question["target"] == "Send"
            await page.evaluate(change)
            return True

        runner = Executor("", "", Tabs([page]), no_events, confirm)
        runner.may_act.set()
        with pytest.raises(PlaywrightError, match="confirmation target changed"):
            await runner.allowed({"action": "click", "x": 40, "y": 40}, None)

    run_on_page(
        f'<label for=step style="{PLACE}">Next</label>'
        '<input hidden type=submit id=step value="Send">'
        '<input hidden type=submit id=other value="Send">',
        check,
    )


def test_send_after_clicking_its_label_is_a_repeat() -> None:
    """The executor counted a Send label and its button as separate sends."""

    async def check(page: Page) -> None:
        confirm = AsyncMock(return_value=False)
        runner = Executor("", "", Tabs([page]), no_events, confirm)
        runner.may_act.set()
        async with runner.reading():
            assert await runner.allowed({"action": "click", "x": 250, "y": 500}, None)
            assert not await runner.allowed(
                {"action": "click", "x": 750, "y": 500}, None
            )
        assert confirm.await_args.args[0]["again"]

    run_on_page(
        '<label for=submit role=button style="position:fixed;inset:0 50% 0 0">Next</label>'
        '<button id=submit style="position:fixed;inset:0 0 0 50%">Send</button>',
        check,
    )


def test_click_on_a_checkout_label_asks_about_the_associated_button() -> None:
    """A checkout step reached through its label ran without a confirmation."""

    async def check(page: Page) -> None:
        runner = Executor("", "", Tabs([page]), no_events, decline)
        runner.may_act.set()
        action = {"action": "click", "x": 40, "y": 40}
        assert not await runner.allowed(action, None)
        assert action["target"] == "Continue"

    on_shop(
        {
            SHOP: f'<label for=step style="{PLACE}">Next</label><button hidden id=step>Continue</button>'
        },
        check,
    )


def test_a_confirmation_ends_at_a_whole_word() -> None:
    async def check(page):
        confirm = AsyncMock(return_value=False)
        runner = Executor("", "", Tabs([page]), no_events, confirm)
        runner.may_act.set()
        assert not await runner.allowed(
            {"action": "click", "x": 40, "y": 40, "element": "Pay"}, None
        )
        assert (
            confirm.await_args.args[0]["target"]
            == "Send a detailed receipt for the monthly membership to…"
        )

    run_on_page(
        f'<button style="{PLACE}">Send a detailed receipt for the monthly membership to Christopher in accounting</button>',
        check,
    )


@pytest.mark.parametrize(
    "label, count",
    [
        ("Details", 0),
        ("Upgrade", 1),
        ("Pay now", 2),
        ("Delete forever", 2),
        ("Send", 2),
        ("Send message", 2),
    ],
)
def test_unchanged_retry_reuses_only_an_ordinary_model_question(
    monkeypatch, label, count
):
    # A marked send first goes back to the model.
    times = 3 if label.startswith("Send") else 2
    replies = [f"ask click 500 500 {label}\n"] * times + ["done"]

    async def deltas(self, client, image: str, text: str):
        yield replies.pop(0)

    monkeypatch.setattr(Executor, "deltas", deltas)
    monkeypatch.setattr(executor_browser, "SETTLE_S", 0)

    async def check(page):
        confirm = AsyncMock(return_value=True)
        runner = Executor("", "local", Tabs([page]), no_events, confirm)
        runner.may_act.set()
        await runner.run("show me the page")
        assert await page.evaluate("window.clicks") == 2
        assert confirm.await_count == count

    run_on_page(
        f'<style>button,button:focus,button:hover{{position:fixed;inset:0;outline:none;background:white;border:none}}</style><button onclick="window.clicks++">{label}</button><script>window.clicks=0</script>',
        check,
    )


@pytest.mark.parametrize(
    "words, label",
    [
        ("把这五个 PR 都批准了", "Submit review"),
        ("打开 GitHub，把等我 review 的 PR 都批准", "Submit review"),
        ("去 GitHub 批准这几个 PR", "Submit review"),
        ("批准这五个 PR", "Submit review"),
        ("Open GitHub and approve the five PRs", "Submit review"),
        ("approve the five PRs", "Submit review"),
        ("Can you approve these PRs for me", "Submit review"),
        ("帮我回复 Wilson 说明天见，然后发送", "Send"),
        ("给 Wilson 发一封邮件说明天见", "Send"),
        ("回复这封邮件说好的", "Send"),
        ("Reply to Wilson and send it", "Send"),
        ("Email Wilson that I will be late", "Send"),
        ("把这封邮件删了", "Delete"),
        ("删除这封邮件", "Delete"),
        ("delete this email", "Delete"),
        ("批准那条修复付款页面的 PR", "Submit review"),
        ("先读完草稿，再代我发出去", "Send"),
        ("麻烦把最后一条挪到废纸篓", "Move to trash"),
        ("这三条改动没问题，审核通过吧", "Submit review"),
        ("帮我在下面留一句谢谢", "发表评论"),
        ("这张反馈表填好以后交上去", "提交"),
        ("我想把周四的邀请函回给所有人", "Send"),
        ("Please leave a note on the patch", "Post comment"),
        ("Could you file my completed response?", "Submit"),
        ("Bin the two selected drafts", "Delete"),
        ("Let the group know I made it", "Send"),
        ("Sign off on both patches, please", "Submit review"),
        ("Post my response when you finish editing", "Comment"),
    ],
)
def test_requested_ordinary_actions_run_without_a_prompt(monkeypatch, words, label):
    replies = [f"click 500 500 {label}\n", "done"]

    async def deltas(self, client, image: str, text: str):
        yield replies.pop(0)

    monkeypatch.setattr(Executor, "deltas", deltas)
    monkeypatch.setattr(executor_browser, "SETTLE_S", 0)

    async def check(page):
        confirm = AsyncMock(return_value=False)
        runner = Executor("", "local", Tabs([page]), no_events, confirm)
        runner.may_act.set()
        await runner.run(words)
        assert await page.evaluate("window.pressed") is True
        confirm.assert_not_awaited()

    run_on_page(
        f'<button style="position:fixed;inset:0" onclick="window.pressed=true">{label}</button>',
        check,
    )


@pytest.mark.parametrize(
    "label",
    [
        "Pay now",
        "Place order",
        "Buy now",
        "Transfer",
        "Delete forever",
        "立即付款",
        "提交订单",
        "永久删除",
        "Subscribe",
        "Book now",
        "Reserve",
        "Confirm booking",
        "Place bid",
        "Donate",
        "Top up",
        "Withdraw",
        "Send $50",
        "Send 0.1 BTC",
        "充值",
        "续费",
        "立即预订",
        "确认转出",
        "提现",
        "立即订阅",
        "打赏",
        "彻底删除",
        "Empty Trash",
        "Delete account",
        "注销账号",
        "Order now",
        "Renew",
        "Start free trial",
        "Upgrade plan",
    ],
)
def test_paid_or_permanent_action_requires_confirmation(label):
    async def check(page):
        runner = Executor("", "local", Tabs([page]), no_events, decline)
        runner.may_act.set()
        assert not await runner.allowed(
            {"action": "click", "x": 500, "y": 500, "element": "Continue"}, None
        )

    run_on_page(
        f'<div><p>Plan: $12/month</p><button style="position:fixed;inset:0">{label}</button></div>',
        check,
    )


@pytest.mark.parametrize(
    "context,label,asks",
    [
        ("Inbox", "Delete", False),
        ("Trash", "Pay", True),
        ("回收站", "删除", True),
        ("回收站", "删 除", True),
        ("This cannot be undone", "Pay", True),
        ("Weekly updates", "Subscribe", False),
        ("Billing", "Upgrade plan", True),
        ("Free newsletter", "Subscribe", False),
        ("每月 18 元", "立即订阅", True),
        ("新用户 1 元起", "立即订阅", True),
        ("Premium 9,99 €", "Subscribe", True),
        ("Pull requests", "升级 Vue 3 元件库", False),
        ("A free letter, sent every month", "Subscribe", False),
        ("Renews each month until cancelled", "Subscribe", True),
        ("到期自动续费", "订阅", True),
        ("Start here", "Start free trial", False),
    ],
)
def test_the_same_control_depends_on_its_context(context, label, asks):
    async def check(page):
        runner = Executor("", "local", Tabs([page]), no_events, decline)
        runner.may_act.set()
        action = {"action": "click", "x": 500, "y": 500, "element": label}
        assert await runner.allowed(dict(action), None) is not asks
        assert not await runner.allowed({**action, "ask": True}, None)

    run_on_page(
        f'<h1>{context}</h1><button style="position:fixed;inset:0">{label}</button>',
        check,
    )


@pytest.mark.parametrize(
    "page_text,label,asks",
    [
        ("Open pull requests", "Send no temperature to Kimi K3 #101", False),
        ("Open pull requests", "Remove the old browser client #103", False),
        ("Files changed", "Review changes", False),
        # The model marked these for a reason that the page or the name confirms.
        ("Amount due $36.00", "Continue", True),
        ("This cannot be undone", "OK", True),
        ("Noch 20\xa0$", "Weiter", True),
        ("Renews each month", "Confirm", True),
        ("Inbox", "Delete", True),
        ("Inbox", "Send", True),
        ("Start", "Book now", True),
    ],
)
def test_a_mark_without_a_reason_does_not_ask(page_text, label, asks):
    async def check(page):
        runner = Executor("", "local", Tabs([page]), no_events, decline)
        runner.may_act.set()
        action = {"action": "click", "x": 500, "y": 500, "element": label, "ask": True}
        assert await runner.allowed(action, None) is not asks

    run_on_page(
        f'<p>{page_text}</p><button style="position:fixed;inset:0">{label}</button>',
        check,
    )


@pytest.mark.parametrize(
    "checkout",
    [
        "<iframe srcdoc='<p>Amount due $36.00</p>'></iframe>",
        "<div id=h></div><script>h.attachShadow({mode:'open'}).innerHTML='<p>Amount due $36.00</p>'</script>",
        "<input value='$36.00' readonly>",
        "<title>Checkout</title>",
    ],
)
def test_a_mark_counts_when_the_cost_is_not_in_the_page_text(checkout: str) -> None:
    async def check(page):
        runner = Executor("", "local", Tabs([page]), no_events, decline)
        runner.may_act.set()
        action = {"action": "click", "x": 500, "y": 800, "element": "Continue"}
        assert await runner.allowed(dict(action), None)
        assert not await runner.allowed({**action, "ask": True}, None)

    run_on_page(
        f'<p>Order</p>{checkout}<button style="position:fixed;inset:50% 0 0 0">Continue</button>',
        check,
    )


def test_a_mark_counts_on_a_windows_desktop(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_all(monkeypatch, "executor", "DESKTOP", True)
    patch_all(monkeypatch, "executor", "MACOS", False)
    runner = Executor("", "local", Tabs([object()]), no_events, decline)
    runner.table = [{"name": "Continue"}]
    action = {"action": "click", "x": 1, "y": 1, "element": "Continue", "ask": True}
    assert not asyncio.run(runner.is_mark_needless(action))


def test_a_send_drawn_with_a_space_is_a_send_on_a_windows_desktop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Desktop:
        def foreground(self) -> int:
            return 1

    patch_all(monkeypatch, "executor", "DESKTOP", True)
    patch_all(monkeypatch, "executor", "MACOS", False)

    async def run() -> None:
        runner = Executor("", "local", Tabs([Desktop()]), no_events, decline)
        runner.may_act.set()
        runner.table = [{"name": "发 送"}]
        click = {"action": "click", "x": 1, "y": 1, "element": "发 送"}
        assert not await runner.allowed({**click, "ask": True}, 1)
        assert await runner.allowed(click, 1)
        assert runner.irreversible == [click]

    asyncio.run(run())


@pytest.mark.parametrize("ask", [True, False])
@pytest.mark.parametrize("spoken", ["", "Send message", "发送消息"])
def test_a_marked_send_asks_whatever_the_model_calls_it(spoken: str, ask: bool) -> None:
    async def check(page):
        runner = Executor("", "local", Tabs([page]), no_events, decline)
        runner.may_act.set()
        action = {"action": "click", "x": 500, "y": 500, "element": "Send to Kai"}
        assert await runner.allowed({**action, "ask": ask}, None) is not ask

    run_on_page(
        f'<p>Draft to Kai</p><button aria-label="{spoken}" style="position:fixed;inset:0">Send</button>',
        check,
    )


@pytest.mark.parametrize(
    "label,second",
    [
        ("Send", "click 620 500 Send"),
        ("Send", "enter"),
        ("Send", "key Space"),
        ("Submit claim", "click 620 500 Submit claim"),
        ("Submit registration", "enter"),
        ("提交申请", "key Space"),
        ("確認送出申請", "click 620 500 確認送出申請"),
    ],
)
@pytest.mark.parametrize("first", ["click", "ask click", "double"])
def test_a_second_send_asks_even_without_a_mark(monkeypatch, first, label, second):
    # A marked Send goes back to the model once.
    is_asked = first == "ask click" and label == "Send"
    replies = [*[f"{first} 380 500 {label}\n"] * (1 + is_asked), second, "done"]

    async def deltas(self, client, image: str, text: str):
        yield replies.pop(0)

    monkeypatch.setattr(Executor, "deltas", deltas)
    monkeypatch.setattr(executor_browser, "SETTLE_S", 0)

    async def check(page):
        asked = []

        async def confirm(action):
            asked.append(action.get("again", False))
            return not await page.evaluate("window.sends")

        runner = Executor("", "local", Tabs([page]), no_events, confirm)
        runner.may_act.set()
        await runner.run("Send it once.")
        assert await page.evaluate("window.sends") == 1
        assert not runner.send_buttons
        assert asked == ([False, True] if is_asked else [True])

    run_on_page(
        f'<button style="position:fixed;inset:0" onclick="window.sends++;this.focus()">{label}</button>'
        "<script>window.sends=0</script>",
        check,
    )


@pytest.mark.parametrize("label", ["Submit claim", "Send"])
def test_a_failed_press_does_not_count_as_a_send(monkeypatch, label):
    replies = [f"click 500 500 {label}", f"click 500 500 {label}", "done"]

    async def deltas(self, client, image, text):
        yield replies.pop(0)

    monkeypatch.setattr(Executor, "deltas", deltas)
    monkeypatch.setattr(executor_browser, "SETTLE_S", 0)

    async def check(page):
        confirm = AsyncMock(return_value=False)
        runner = Executor("", "local", Tabs([page]), no_events, confirm)
        runner.may_act.set()
        runner.execute = AsyncMock(side_effect=[PlaywrightError("missed"), None])
        await runner.run("Send it once.")
        assert runner.execute.await_count == 2
        confirm.assert_not_awaited()
        assert not runner.send_buttons

    run_on_page(f'<button style="position:fixed;inset:0">{label}</button>', check)


@pytest.mark.parametrize("ask", [False, True])
def test_separate_send_buttons_are_not_repeats(ask):
    async def check(page):
        confirm = AsyncMock(return_value=True)
        runner = Executor("", "local", Tabs([page]), no_events, confirm)
        runner.may_act.set()
        async with runner.reading():
            for x in (250, 750):
                assert await runner.allowed(
                    {"action": "click", "x": x, "y": 500, "ask": ask}, None
                )
        assert confirm.await_count == (2 if ask else 0)
        assert all("again" not in call.args[0] for call in confirm.await_args_list)

    run_on_page(
        '<button style="position:fixed;inset:0 50% 0 0">Send</button>'
        '<button style="position:fixed;inset:0 0 0 50%">Send</button>',
        check,
    )


PULL_REQUEST = (
    "<title>Reviews - Atlas</title><script>function draw(t){document.body.innerHTML="
    "`<h2>${t}</h2><h3>running</h3><button style='position:fixed;inset:20% 0 0'>Submit review</button>`}</script>"
)


@pytest.mark.parametrize("is_loaded", [False, True])
@pytest.mark.parametrize(
    "heading,change,asks",
    [
        ("Pull request 2", "", 0),
        ("Pull request 1", "", 1),
        ("Pull request 1", "location.hash='comments'", 1),
        ("Pull request 1", "document.title='(2) Reviews - Atlas'", 1),
        ("Pull request 1", "document.title='Reviews (1) - Atlas'", 1),
        ("Pull request 1", "document.title='Reviews(1)- Atlas'", 1),
        ("Pull request 1", "document.querySelector('h3').innerText='passed'", 1),
        ("Pull request 1", "location.hash='pull/2'", 0),
    ],
)
@pytest.mark.parametrize("label", ["Submit review", "Submit claim"])
def test_a_button_drawn_anew_is_no_repeat_on_another_item(
    heading, change, asks, is_loaded, label
):
    content = PULL_REQUEST.replace("Submit review", label)

    async def check(page):
        confirm = AsyncMock(return_value=True)
        runner = Executor("", "local", Tabs([page]), no_events, confirm)
        runner.may_act.set()
        await page.route(
            "http://review.test/**",
            lambda route: route.fulfill(content_type="text/html", body=content),
        )
        async with runner.reading():
            for shown, then in (("Pull request 1", ""), (heading, change)):
                if is_loaded:
                    # Another view of the same address names the same item.
                    await page.goto(
                        f"http://review.test/1{'?tab=comments' if then else ''}"
                    )
                else:
                    pass
                await page.evaluate("draw", shown)
                await page.evaluate(then)
                action = {"action": "click", "x": 500, "y": 500}
                assert await runner.allowed(action, None)
                # A submit verb alone must not tell the model that a write succeeded.
                assert (action in runner.irreversible) == (
                    label == "Submit review" or confirm.await_count > 0
                )
        assert confirm.await_count == asks

    run_on_page(content, check)


@pytest.mark.parametrize(
    "text,second,again",
    [
        ("Blue", "click 500 750 Send", []),
        ("Blue", "ask click 500 750 Send", [False]),
        ("Blue", "enter", []),
        ("Red", "click 500 750 Send", [True]),
        ("", "click 500 750 Send", [True]),
    ],
)
def test_a_new_message_can_use_the_same_send_button(monkeypatch, text, second, again):
    edit = (
        f"click 500 375 Message\ntype {text}"
        if text
        else "click 500 125 Search\ntype Blue"
    )
    times = 2 if second.startswith("ask") else 1
    replies = ["click 500 750 Send", edit, *[second] * times, "done"]

    async def deltas(self, client, image: str, text: str):
        yield replies.pop(0)

    monkeypatch.setattr(Executor, "deltas", deltas)
    monkeypatch.setattr(executor_browser, "SETTLE_S", 0)

    async def check(page):
        asked = []

        async def confirm(action):
            asked.append(action.get("again", False))
            return not asked[-1]

        runner = Executor("", "local", Tabs([page]), no_events, confirm)
        runner.may_act.set()
        await runner.run("Send Red, then Blue.")
        assert asked == again
        assert await page.evaluate("sent") == (
            ["Red", "Blue"] if text == "Blue" else ["Red"]
        )

    run_on_page(
        '<input placeholder="Search" style="position:fixed;inset:0 0 75%">'
        "<form onsubmit=\"sent.push(message.value);message.value='';return false\">"
        '<input id=message placeholder="Message" value=Red style="position:fixed;inset:25% 0 50%">'
        '<button style="position:fixed;inset:50% 0 0">Send</button></form>'
        "<script>window.sent=[]</script>",
        check,
    )


@pytest.mark.parametrize(
    "around,needless",
    [
        (("Continue", "Pull requests\nOpen"), True),
        (("OK", "Your changes were saved"), True),
        (("确定", "已保存"), True),
        (("Continue", "You are about to delete 3 repositories."), False),
        (("I agree", "This removes all members from the team."), False),
        (("Proceed", "Transfer ownership to bob"), False),
        (("继续", "即将删除 3 个仓库"), False),
        (("确 定", "即将删除 3 个仓库"), False),
        (("确 定", "编 辑删 除"), False),
        (("Continue", "This will cancel your subscription"), False),
        (("OK", "This will reset all settings"), False),
        (("Continue", "Step 2 of 2\nCancel"), True),
        (("Next", "You can remove filters here"), True),
        (("Continue", "Amount due $36.00"), False),
        (("Cancel", "Amount due $36.00"), True),
        (("Cancel subscription", "Amount due $36.00"), False),
        # Prices as plan pages in several countries write them.
        (("Get started", "11,99 €/Monat"), False),
        (("Get started", "11,99 $/mois"), False),
        (("Get started", "9,50 $US par place"), False),
        (("Get started", "₩6,600/월"), False),
        (("Get started", "￦7,900 / 월"), False),
        (("Get started", "฿149 ต่อเดือน"), False),
        (("Get started", "RMB 12/月"), False),
        (("Get started", "18元每月"), False),
        (("Get started", "9.99美元起"), False),
        (("Get started", "月額1,180円で楽しめます"), False),
        (("Get started", "2,980\n円 / 月"), False),
        (("Get started", "월 14,900원부터"), False),
        (("Get started", "4,900\n원"), False),
        # A tuple, New Year's Day, two circles and shell sessions are not prices.
        (("Get started", "返回一个 3 元组"), True),
        (("Get started", "2027元旦放假安排"), True),
        (("Get started", "2円の位置関係"), True),
        (("Get started", "bash-3.2$\nkill -9 $PID"), True),
        (("Get started", "v24.14.0\n$\nnvm use 22\nv24.14.0 $ nvm use 22"), True),
        (("确定", "此操作无法撤销"), False),
        (("Send", "Draft to Kai"), True),
        (("Yes, delete", "Delete your account? All data will be removed."), False),
        (("Confirm", "删除账号？"), False),
        (("Confirm", "Are you sure?"), False),
        (("Charge card", ""), False),
        (("Continue", "Your card will be charged."), False),
        (("Continue", "Delete your account?"), False),
        (("Next", "All your files will be deleted."), False),
        (("继续", "所有数据将被清除"), False),
        (("继续", "将从你的卡扣款"), False),
        (("Approve", "Files changed\nConfirm the data was removed"), True),
        (("Confirmed bugs", "Issues"), True),
        (("Approve", "Files changed", False), True),
        # A native window may draw the amount itself.
        (("Continue", "Welcome", False), False),
        (("Next", "Welcome", False), False),
        (("确 定", "Welcome", False), False),
        (("", "Welcome", False), True),
        (None, False),
    ],
)
def test_a_mark_on_a_mac_depends_on_the_text_around_the_click(
    monkeypatch: pytest.MonkeyPatch, around: tuple | None, needless: bool
) -> None:
    class Page:
        async def surrounding_text(self, action: dict) -> tuple | None:
            return around and (*around, True)[:3]

    patch_all(monkeypatch, "executor", "DESKTOP", True)
    patch_all(monkeypatch, "executor", "MACOS", True)
    runner = Executor("", "local", Tabs([Page()]), no_events, decline)
    action = {"action": "click", "x": 1, "y": 1, "element": "To Kai", "ask": True}
    assert asyncio.run(runner.is_mark_needless(action)) is needless


def test_a_long_label_is_judged_at_once() -> None:
    begun = time.perf_counter()
    assert not SENDS.fullmatch("Send (⌘Enter) " * 200 + "x")
    assert SENDS.fullmatch("Send (⌘Enter) 发送消息")
    assert time.perf_counter() - begun < 1
