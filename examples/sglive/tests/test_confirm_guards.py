"""Confirmation of keyboard presses that send, and of a second send, on a local page."""

import asyncio
import html

import httpx
import pytest
from gateway.executor import browser as executor_browser
from gateway.executor import options
from gateway.executor.executor import Executor
from gateway.executor.tabs import Tabs
from patching import patch_all
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import async_playwright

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
