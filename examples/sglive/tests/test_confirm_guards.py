"""Confirmation of keyboard presses that send, and of a second send, on a local page."""

import asyncio
import html
import sys
from unittest.mock import AsyncMock

import httpx
import pytest
from gateway.executor import browser as executor_browser
from gateway.executor import options
from gateway.executor.actions import (
    is_checkout,
    is_command,
    is_risky_key,
    parse_action,
    presses_enter,
    presses_focused,
)
from gateway.executor.executor import Executor
from gateway.executor.tabs import Tabs
from patching import patch_all
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import Page, async_playwright

MAIL = """<form onsubmit="event.preventDefault();document.title='sent '+(++window.n)">
<input id=to value=a@b.c><button id=send>Send</button></form><script>window.n=0</script>"""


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
def test_key_on_focused_send_asks_first(action: dict) -> None:
    async def check(page) -> None:
        await page.focus("#send")
        runner = Executor("", "", Tabs([page]), no_events, decline)
        runner.may_act.set()
        assert not await runner.allowed(dict(action), None)
        assert await page.title() == ""

    run_on_page(MAIL, check)


@pytest.mark.parametrize(
    "selector, asks",
    [
        ("#row", True),
        ("body", True),
        ("#check", True),
        ("#line", False),
        ("#area", False),
        ("#rich", False),
        ("#shadow", False),
        ("iframe", False),
    ],
)
def test_backspace_asks_unless_it_edits_a_text(selector: str, asks: bool) -> None:
    content = """<div id=row tabindex=0>A message</div><input type=checkbox id=check>
    <input id=line><textarea id=area></textarea><div id=rich contenteditable>x</div><div id=shadow></div>
    <iframe srcdoc="<body contenteditable>x</body>"></iframe>
    <script>shadow.attachShadow({mode:'open',delegatesFocus:true}).innerHTML='<input>'</script>"""

    async def check(page) -> None:
        if selector == "iframe":
            await page.frame_locator("iframe").locator("body").focus()
        elif selector != "body":
            await page.focus(selector)
        confirm = AsyncMock(return_value=False)
        runner = Executor("", "", Tabs([page]), no_events, confirm)
        runner.may_act.set()
        allowed = await runner.allowed({"action": "key", "key": "Backspace"}, None)
        assert (allowed, confirm.await_count) == (not asks, int(asks))

    run_on_page(content, check)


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
        assert await runner.allowed(dict(click), None)
        await page.focus("#send")
        assert await runner.allowed({"action": "enter"}, None)
        assert [action.get("again", False) for action in asked] == [False, True]

    run_on_page(MAIL, check)


def test_windows_enter_on_focused_send_asks_first(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Desktop:
        def foreground(self) -> int:
            return 1

        async def focused_label(self) -> str:
            return "Send"

    patch_all(monkeypatch, "executor", "DESKTOP", True)
    patch_all(monkeypatch, "executor", "MACOS", False)

    async def run() -> None:
        runner = Executor("", "", Tabs([Desktop()]), no_events, decline)
        runner.may_act.set()
        assert not await runner.allowed({"action": "key", "key": "enter"}, 1)
        assert await runner.allowed({"action": "key", "key": "ArrowLeft"}, 1)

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
            assert await runner.allowed({"action": "key", "key": "Enter"}, None)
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
        action = {"action": "click", "x": 40, "y": 40, "element": "Send"}
        assert await runner.allowed(action, None)
        assert [question["target"] for question in questions] == [asked]
        assert action["target"] == "Send"

    run_on_page(
        f'<main>{fields}<div><button style="{PLACE}">Send</button></div></main>'
        "<footer><input value=other@x.org></footer>",
        check,
    )


def test_send_rechecks_the_address_after_confirmation() -> None:
    """A confirmation for the original recipient allowed sending to a different one."""

    async def check(page) -> None:
        async def confirm(question: dict) -> bool:
            assert "a@b.c" in question["target"]
            await page.eval_on_selector("#to", "e => e.value = 'other@example.org'")
            return True

        runner = Executor("", "", Tabs([page]), no_events, confirm)
        runner.may_act.set()
        await page.focus("#send")
        with pytest.raises(PlaywrightError, match="confirmation target changed"):
            await runner.allowed({"action": "enter"}, None)

    run_on_page(MAIL, check)


def test_a_risky_key_that_presses_no_button_still_asks() -> None:
    async def check(page) -> None:
        confirm = AsyncMock(return_value=False)
        runner = Executor("", "", Tabs([page]), no_events, confirm)
        runner.may_act.set()
        action = {"action": "press_key", "key": "Command+w"}
        assert not await runner.allowed(action, None)
        assert confirm.await_args.args[0].get("target") is None

    run_on_page("<input value=me@x.org autofocus>", check)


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


def test_enter_on_a_focused_submit_button_of_a_post_form_asks_first() -> None:
    async def check(page) -> None:
        await page.focus("button")
        runner = Executor("", "", Tabs([page]), no_events, decline)
        runner.may_act.set()
        assert not await runner.allowed({"action": "key", "key": "Enter"}, None)

    run_on_page('<form method="post"><input><button>Continue</button></form>', check)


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
    replies = ["key Enter\n", "click 500 500 Send\n", "done"]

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


@pytest.mark.parametrize("label,asks", [("Delete", True), ("Open", False)])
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


@pytest.mark.parametrize("label,asks", [("Delete", True), ("Open", False)])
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
@pytest.mark.parametrize("label,asks", [("Send", True), ("Search", False)])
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
        (f'<button style="{PLACE}"><i>X</i><slot></slot></button>', "Delete", True),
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
        ("click 500 500 Send", True),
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
    "shortcut, expected_risky",
    [
        ("\n", False),
        ("\r", False),
        ("Command++", False),
        ("Command++ ", False),
        ("Control+\n", True),
        ("Meta+\r", True),
        ("Shift+\n", True),
        ("Shift+++\n", True),
        ("Control+++\n", True),
    ],
)
def test_is_risky_key_recognizes_modified_enter_aliases(
    shortcut: str, expected_risky: bool
) -> None:
    """Modified Playwright Enter aliases must be classified as risky while bare aliases stay focused-checked."""
    assert is_risky_key(shortcut) is expected_risky


@pytest.mark.parametrize(
    "shortcut, expected_risky",
    [
        ("NumpadDecimal", True),
        ("Control+NumpadDecimal", True),
        ("Shift+NumpadDecimal", True),
        ("++NumpadDecimal", True),
        ("MetaLeft+w", True),
        ("MetaRight+w", True),
        ("MetaLeft+q", True),
        ("MetaRight+q", True),
        ("Meta+KeyW", True),
        ("Meta+KeyQ", True),
        ("Command+KeyW", True),
        ("Command+KeyQ", True),
        ("ControlOrMeta+KeyW", True),
        ("ControlOrMeta+KeyQ", True),
        ("MetaLeft+KeyW", True),
        ("MetaRight+KeyQ", True),
        ("Shift+MetaLeft+KeyW", True),
        ("MetaLeft+++KeyW", True),
        ("MetaLeft+ + +KeyW", True),
        ("MetaLeft+KeyW+Tab", True),
        ("NumpadDecimal+Tab", True),
        ("NumpadDecimal+Shift", True),
        ("AltLeft+F4", True),
        ("AltRight+F4", True),
        ("AltLeft+F4+Tab", True),
        ("MetaLeft+Backspace", True),
        ("MetaRight+Backspace", True),
        ("MetaLeft+Backspace+Tab", True),
        ("MetaLeft+AltLeft+Escape", True),
        ("MetaRight+AltRight+Esc", True),
        ("MetaLeft+AltLeft+Escape+Tab", True),
        ("Command+AltLeft+Escape", True),
        ("MetaLeft+Option+Escape", True),
        ("KeyW", False),
        ("KeyQ", False),
        ("KeyW+MetaLeft", False),
        ("F4+AltLeft", False),
        ("Shift+KeyW", False),
        ("ShiftLeft+KeyW", False),
        ("AltLeft+Backspace", False),
        ("AltRight+Backspace", False),
        ("ControlLeft+Backspace", False),
        ("ShiftLeft+Backspace", False),
        ("MetaLeft+c", False),
        ("MetaLeft+KeyC", False),
        ("MetaLeft+Escape", False),
        ("AltLeft+Escape", False),
        ("Numpad0", False),
        ("NumpadAdd", False),
    ],
)
def test_is_risky_key_recognizes_playwright_key_codes_and_sided_modifiers(
    shortcut: str, expected_risky: bool
) -> None:
    """Playwright physical key codes and sided modifiers must trigger the same confirmation guards as logical names."""
    assert is_risky_key(shortcut) is expected_risky


@pytest.mark.parametrize(
    "platform, shortcut, expected_risky",
    [
        ("darwin", "ControlOrMeta+AltLeft+Escape", True),
        ("win32", "ControlOrMeta+AltLeft+Escape", False),
        ("linux", "ControlOrMeta+AltRight+Escape", False),
        ("win32", "ControlOrMeta+KeyW", True),
        ("linux", "ControlOrMeta+KeyQ", True),
        ("win32", "MetaLeft+Backspace", True),
        ("linux", "MetaRight+Backspace", True),
        ("win32", "Control+w", True),
        ("win32", "Ctrl+w", True),
        ("win32", "Control+Shift+w", True),
        ("win32", "Control+KeyW", True),
        ("win32", "ControlLeft+KeyW", True),
        ("win32", "ControlRight+KeyW", True),
        ("win32", "ControlLeft+KeyW+Tab", True),
        ("win32", "ControlLeft+++KeyW", True),
        ("win32", "Control+q", True),
        ("linux", "Ctrl+q", True),
        ("linux", "ControlLeft+KeyQ", True),
        ("linux", "ControlRight+KeyQ", True),
        ("win32", "Control+F4", True),
        ("win32", "Ctrl+F4", True),
        ("win32", "ControlLeft+F4", True),
        ("linux", "ControlRight+F4", True),
        ("win32", "ControlOrMeta+F4", True),
        ("win32", "ControlLeft+F4+Tab", True),
        ("win32", "KeyW+ControlLeft", False),
        ("win32", "F4+ControlLeft", False),
        ("win32", "ControlLeft+Backspace", False),
        ("linux", "ControlRight+Backspace", False),
        ("darwin", "Control+w", False),
        ("darwin", "Ctrl+w", False),
        ("darwin", "ControlLeft+KeyW", False),
        ("darwin", "Control+q", False),
        ("darwin", "ControlRight+KeyQ", False),
        ("darwin", "Control+F4", False),
        ("darwin", "ControlLeft+F4", False),
        ("darwin", "ControlOrMeta+F4", False),
    ],
)
def test_is_risky_key_sided_modifiers_respect_platform_control_or_meta(
    monkeypatch: pytest.MonkeyPatch,
    platform: str,
    shortcut: str,
    expected_risky: bool,
) -> None:
    """Platform-specific Control and ControlOrMeta close shortcuts follow host platform semantics."""
    monkeypatch.setattr(sys, "platform", platform)
    assert is_risky_key(shortcut) is expected_risky


@pytest.mark.parametrize(
    "platform, shortcut, expected_key, expected_meta, expected_alt, expected_ctrl",
    [
        (None, "NumpadDecimal", "Delete", False, False, False),
        (None, "MetaLeft+KeyW", "w", True, False, False),
        (None, "MetaLeft+++KeyW", "w", True, False, False),
        (None, "MetaRight+KeyQ", "q", True, False, False),
        (None, "AltLeft+F4", "F4", False, True, False),
        (None, "MetaLeft+Backspace", "Backspace", True, False, False),
        (None, "MetaLeft+AltLeft+Escape", "Escape", True, True, False),
        ("win32", "ControlLeft+KeyW", "w", False, False, True),
        ("linux", "ControlLeft+F4", "F4", False, False, True),
    ],
)
def test_playwright_physical_and_sided_risky_shortcuts_ask_before_dispatch(
    monkeypatch: pytest.MonkeyPatch,
    platform: str | None,
    shortcut: str,
    expected_key: str,
    expected_meta: bool,
    expected_alt: bool,
    expected_ctrl: bool,
) -> None:
    """Risky Playwright physical codes and sided modifiers ask first and dispatch the matching browser key events."""
    page_html = (
        "<input id=box value=hello>"
        "<script>window.events=[];addEventListener('keydown',e=>window.events.push("
        "{key:e.key,meta:e.metaKey,alt:e.altKey,ctrl:e.ctrlKey}));</script>"
    )

    async def check(page: Page) -> None:
        await page.focus("#box")
        await page.eval_on_selector("#box", "e=>e.setSelectionRange(1,1)")
        confirm = AsyncMock(return_value=False)
        runner = Executor("", "", Tabs([page]), no_events, confirm)
        runner.may_act.set()
        with monkeypatch.context() as platform_patch:
            if platform is not None:
                platform_patch.setattr(sys, "platform", platform)
            else:
                pass
            assert not await runner.allowed({"action": "key", "key": shortcut}, None)
        assert confirm.await_count == 1
        assert await page.eval_on_selector("#box", "e=>e.value") == "hello"

        await executor_browser.press_shortcut(page, shortcut)
        events = await page.evaluate("window.events")
        assert events[-1] == {
            "key": expected_key,
            "meta": expected_meta,
            "alt": expected_alt,
            "ctrl": expected_ctrl,
        }
        if shortcut == "NumpadDecimal":
            assert await page.eval_on_selector("#box", "e=>e.value") == "hllo"
        else:
            pass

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
def test_activation_shortcuts_on_focused_send_ask_first(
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

    run_on_page(MAIL, check)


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

    run_on_page(MAIL, check_form_input)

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
            return "Delete"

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

    run_on_page(MAIL, check)
