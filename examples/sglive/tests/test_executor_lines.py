"""The screenshot executor's line commands, run against a local page with scripted model replies."""

import asyncio
import html
import io
import json
import logging
import subprocess
import sys
from collections.abc import AsyncIterator
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from gateway.executor import actions as executor_actions
from gateway.executor import browser as executor_browser
from gateway.executor import checks, executor, model, options
from gateway.executor import prompts as executor_prompts
from gateway.executor import screen, targets
from gateway.executor.executor import Executor
from gateway.executor.tabs import Tabs
from patching import FakeObservation, patch_all
from PIL import Image, ImageDraw
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import JSHandle, Page, async_playwright

HTTP_SEND = httpx.AsyncClient.send

PAGE = """<ul><li style="padding:8px 8px 8px 100px"><a href="javascript:void(0)" onclick="document.title='pricing'">Pricing</a></li></ul>
<select id=size><option>Small</option><option>Large</option></select><p id=text>Hello</p>"""


@pytest.fixture(autouse=True)
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    async def reject(*args, **kwargs) -> None:
        pytest.fail("Unit tests must not contact model services")

    monkeypatch.setattr(httpx.AsyncClient, "send", reject)


def run_script(
    monkeypatch: pytest.MonkeyPatch,
    replies: list[str],
    check,
    content: str = PAGE,
    reply_s: float = 0,
    events: list[dict] | None = None,
    *,
    settle_s: float = 0,
    requested_clicks: int | None = None,
    group_width: int = 1,
    on_request=None,
    start_url: str | None = None,
) -> None:
    """Runs one request whose model turns are replies, then check(page, runner, answer, texts)."""
    texts: list[str] = []

    async def deltas(self, client, image: str, text: str):
        texts.append(text)
        if on_request:
            on_request(self, len(texts))
        await asyncio.sleep(reply_s)
        yield replies[len(texts) - 1] if len(texts) <= len(replies) else "done"

    monkeypatch.setattr(Executor, "deltas", deltas)
    monkeypatch.setattr(executor_browser, "SETTLE_S", settle_s)
    # Some tests change the page at every look, and a draft looks once more.
    monkeypatch.setattr(executor_browser, "DRAFT_STEPS", False)

    async def run() -> None:
        async with async_playwright() as playwright:
            try:
                browser = await playwright.chromium.launch()
            except Exception as exc:
                pytest.skip(f"no Chromium for Playwright: {exc}")
            page = await browser.new_page(viewport=options.VIEWPORT)
            if start_url is None:
                await page.set_content(content)
            else:
                await page.goto(start_url)

            async def emit(event: dict) -> None:
                if events is not None:
                    events.append(event)

            runner = Executor(
                "", "local", Tabs([page]), emit, AsyncMock(return_value=True)
            )
            runner.click_count = (
                (requested_clicks, group_width) if requested_clicks else None
            )
            runner.may_act.set()
            try:
                answer = await asyncio.wait_for(runner.run("request"), timeout=30)
                await check(page, runner, answer, texts)
            finally:
                await browser.close()

    asyncio.run(run())


@pytest.mark.parametrize(
    "line,feedback",
    [
        ("scroll DY", "not a valid command"),
        (
            "click the Send button",
            "find the target on this screen and write click X Y NAME",
        ),
        ("select 10 20", "not a valid command"),
    ],
)
def test_malformed_line_is_a_failed_step(
    monkeypatch: pytest.MonkeyPatch, line: str, feedback: str
) -> None:
    async def check(page, runner, answer, texts) -> None:
        assert answer == "fixed"
        assert feedback in texts[1]

    run_script(monkeypatch, [line + "\n", "done fixed"], check)


@pytest.mark.parametrize(
    "invalid",
    [
        "click [324, 522] Open review",
        "click 1160 224 Chart",
        "drag 173 299 1107 299 Card",
        "scroll DY",
        "tab two",
        "select 10 20",
        "progress",
        "question",
    ],
)
def test_invalid_click_retries_keep_the_previous_click(
    monkeypatch: pytest.MonkeyPatch,
    invalid: str,
) -> None:
    """A run of rejected lines pushed the last executed click out of the model history."""
    valid = "click 500 500 Target"
    events: list[dict] = []

    async def check(page, runner, answer, texts) -> None:
        assert answer == "Finished"
        assert await page.title() == "1"
        assert valid in texts[-1]
        assert texts[-1].count(invalid) == 1
        if invalid in ("click 1160 224 Chart", "drag 173 299 1107 299 Card"):
            assert "Outside the 0-1000 grid" in texts[-1]
            assert "rejected 12 times" in texts[-1]
            assert "click X Y NAME" not in texts[-1]
        elif invalid.startswith("click "):
            assert "rejected 12 times without clicking" in texts[-1]
            assert "click X Y NAME" in texts[-1]
        else:
            assert "not a valid command" in texts[-1]
            assert "rejected 12 times" in texts[-1]
        assert len(set(texts)) == len(texts)

    run_script(
        monkeypatch,
        [valid + "\n"] + [invalid + "\n"] * 12 + ["done Finished"],
        check,
        "<button style='position:absolute;inset:0' onclick='document.title=String(++n)'>Target</button><script>let n=0</script>",
        events=events,
    )
    assert (
        sum(e["type"] == "action_feedback" and e["status"] == "failed" for e in events)
        == 12
    )


def test_repeated_actions_and_partial_output_keep_their_feedback() -> None:
    runner = Executor("", "local", Tabs([AsyncMock()]), None, None)
    failure = (
        "   FAILED: not a valid command, write it exactly in one of the forms above"
    )
    partial, command = model.last_part(
        "part", {"action": "unreadable"}, 'append_json "part'
    )
    for line in (
        "scroll 200" + failure,
        "progress" + failure,
        "select 10 20" + failure,
        "click 1 2 Label" + failure,
        f"{command}   FAILED: {partial['message']}",
    ):
        text = asyncio.run(runner.step_text("request", [line, line]))
        assert text.endswith(f"{line}\n{line}")


def test_a_progress_message_can_match_a_rejected_line(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    valid = f"progress   FAILED: {model.COMMAND_FORMAT}"

    async def check(page, runner, answer, texts) -> None:
        assert texts[-1].splitlines().count(valid) == 2
        assert texts[-1].count("rejected 2 times") == 2

    run_script(
        monkeypatch,
        [
            "progress\n",
            "progress\n",
            f"{valid}\n{valid}\nprogress\n",
            "progress\n",
            "done Finished",
        ],
        check,
    )


@pytest.mark.parametrize(
    "invalid,separator",
    [
        ("click [324, 522] Open review", "wait"),
        ("click 1160 224 Chart", "wait"),
        ("click 1160 224 Chart", "click 1161 224 Chart"),
    ],
)
def test_separate_runs_of_identical_click_errors(
    monkeypatch: pytest.MonkeyPatch, invalid: str, separator: str
) -> None:
    async def check(page, runner, answer, texts) -> None:
        assert texts[-1].count(invalid) == 2
        assert texts[-1].count("rejected 2 times") == 2
        assert separator in texts[-1]
        assert answer == "Finished"

    misses = [invalid + "\n"] * 2
    run_script(
        monkeypatch, [*misses, separator + "\n", *misses, "done Finished"], check
    )


def test_only_adjacent_rejected_clicks_are_grouped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    invalid = "click [324, 522] Open review"

    async def check(page, runner, answer, texts) -> None:
        failure = texts[1].splitlines()[-1]
        other = failure.replace("324", "420")
        skipped = "SKIPPED: click"
        # A real button name can contain the same feedback as a rejected command.
        valid = failure.replace("[324, 522]", "324 522")
        lines = [failure, skipped, failure, other, valid, valid, skipped]
        text = await runner.step_text("request", lines)
        assert text.endswith(
            "\n".join([failure, failure, other, valid, valid, skipped])
        )
        monkeypatch.setattr(model, "DESKTOP", True)
        runner.offers = AsyncMock(return_value=("", "", ""))
        text = await runner.step_text("request", [failure, failure])
        assert text.endswith(f"{failure}\n{failure}")

    run_script(monkeypatch, [invalid + "\n", "done Finished"], check)


def test_an_open_line_in_the_browser_fails_the_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The browser prompt has no open, yet the line was accepted, and the error it ran into ended the task."""

    async def check(page, runner, answer, texts) -> None:
        assert answer == "fixed"
        assert "open Gmail   FAILED: there is no open in the browser" in texts[1]

    run_script(monkeypatch, ["open Gmail\n", "done fixed"], check)


FORM = (
    "<form onsubmit=\"top.document.title+='sent';return false\">"
    '<input value=Ann style="position:fixed;left:0;top:0;width:400px;height:100px"></form>'
)
FORM_IN = {
    "page": FORM,
    "frame": f'<iframe style="position:fixed;left:0;top:0;border:0;width:600px;height:300px" srcdoc="{html.escape(FORM)}"></iframe>',
    "shadow root": f"<div id=host></div><script>host.attachShadow({{mode:'open'}}).innerHTML={json.dumps(FORM)}</script>",
}


@pytest.mark.parametrize(
    "key,place",
    [
        *(("Control+f", place) for place in FORM_IN),
        *((key, "page") for key in ("ctrl+F", "F3", "Meta+l", "Alt+d", "Meta+t")),
    ],
)
def test_typing_after_a_browser_shortcut_stays_out_of_the_form(
    monkeypatch: pytest.MonkeyPatch, key: str, place: str
) -> None:
    """The browser has no find bar here, so the search text replaced the name and Enter sent the form."""

    async def check(page, runner, answer, texts) -> None:
        assert answer == "not found"
        assert f"key {key}   FAILED: there is no find bar" in texts[2]
        assert await page.title() == ""
        assert [
            await field.input_value()
            for frame in page.frames
            for field in await frame.locator("form input").all()
        ] == ["Ann"]

    run_script(
        monkeypatch,
        [
            "click 100 60 Name\n",
            f"key {key}\ntype Export\nkey Enter\n",
            "done not found",
        ],
        check,
        FORM_IN[place],
    )


@pytest.mark.parametrize("place", ["page", "frame"])
@pytest.mark.parametrize("listens", ["last", "first and alone"])
def test_find_of_the_page_itself_takes_the_typing(
    monkeypatch: pytest.MonkeyPatch, place: str, listens: str
) -> None:
    """An online document opens its own find box on Control+f."""
    listen = (
        "onkeydown=open"
        if listens == "last"
        else "addEventListener('keydown',e=>{open(e);if(e.key==='f')e.stopImmediatePropagation()},true)"
    )
    content = (
        f"<input id=box style='position:fixed;top:400px' onkeydown=\"if(event.key==='Enter')document.title='found '+value\">{FORM_IN[place]}"
        "<script>const open=e=>{if(e.ctrlKey&&e.key==='f'){e.preventDefault();box.focus()}};"
        f"{listen};const frame=document.querySelector('iframe');if(frame)frame.onload=()=>frame.contentWindow.{listen}</script>"
    )

    async def check(page, runner, answer, texts) -> None:
        assert await page.title() == "found Export"
        assert "FAILED" not in texts[2]

    run_script(
        monkeypatch,
        ["click 100 60 Name\n", "key Control+f\ntype Export\nkey Enter\n", "done"],
        check,
        content,
    )


def test_other_shortcuts_the_page_does_not_handle_still_succeed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def check(page, runner, answer, texts) -> None:
        assert "FAILED" not in texts[2]
        assert await page.locator("form input").input_value() == "Bob"

    run_script(
        monkeypatch,
        [
            "click 100 60 Name\n",
            "key Control+s\nkey Control+a\nkey Backspace\nkey Control+z\nkey Control+a\ntype Bob\n",
            "done",
        ],
        check,
        FORM,
    )


def test_done_answer_keeps_every_line(monkeypatch: pytest.MonkeyPatch) -> None:
    async def check(page, runner, answer, texts) -> None:
        assert answer == "first line\nsecond line"

    run_script(monkeypatch, ["done first line\nsecond line\n"], check)


def test_done_with_a_full_stop_keeps_the_answer_on_the_next_line(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def check(page, runner, answer, texts) -> None:
        assert answer == "second line"

    run_script(monkeypatch, ["done.\nsecond line\n"], check)


NO_ACTION = "I will press the key now."


@pytest.mark.parametrize(
    "empty",
    [
        "",
        NO_ACTION,
        "<tool_call><function=tool>\n<parameter=call>\nkey b\n</parameter>",
    ],
)
def test_reply_without_an_action_is_asked_again(
    monkeypatch: pytest.MonkeyPatch, empty: str
) -> None:
    async def check(page, runner, answer, texts) -> None:
        assert answer == "finished"
        assert len(texts) == 3
        assert texts[1].startswith(texts[0] + "\nYour last reply ")
        assert texts[1].endswith(executor_prompts.NO_ACTION_NOTE)
        assert executor_prompts.NO_ACTION_NOTE not in texts[2]

    events: list[dict] = []
    run_script(monkeypatch, [empty, "key a\n", "done finished"], check, events=events)
    assert [e["status"] for e in events if e["type"] == "done"] == ["completed"]


def test_text_that_shows_late_is_not_typed_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The text shows after two replies without a command. The model types again as long as it reads of no effect."""
    told: list[str] = []
    replies = ["append hello\n", NO_ACTION, NO_ACTION, "", "done Typed"]
    step_text = Executor.step_text

    async def read_step(self, task: str, history: list[str]) -> str:
        told.append(await step_text(self, task, history))
        return told[-1]

    def answer(runner: Executor, count: int) -> None:
        if count == 3:
            show = "document.querySelector('textarea').style.opacity = 1"
            shown.append(asyncio.create_task(runner.page.evaluate(show)))
        elif count == 4:
            has_text = "NO EFFECT" not in told[-1]
            replies[3] = "done Typed" if has_text else "append hello\n"

    async def check(page, runner, answer, texts) -> None:
        assert "NO EFFECT" in texts[1] and "NO EFFECT" in texts[2]
        assert answer == "Typed" and len(texts) == 4
        assert await page.input_value("textarea") == "hello"

    shown: list[asyncio.Task] = []
    monkeypatch.setattr(Executor, "step_text", read_step)
    content = "<textarea autofocus style='opacity:0'></textarea>"
    run_script(monkeypatch, replies, check, content, on_request=answer, reply_s=0.3)


def test_fourth_reply_in_a_row_without_an_action_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    patch_all(monkeypatch, "executor", "DUMP_DIR", str(tmp_path))

    async def check(page, runner, answer, texts) -> None:
        assert answer is None
        assert len(texts) == 4

    events: list[dict] = []
    run_script(monkeypatch, [*[NO_ACTION] * 4, "key a\n"], check, events=events)
    assert [e for e in events if e["type"] in ("action", "done")] == [
        {
            "type": "done",
            "status": "failed",
            "reason": "no_command",
            "answer": "The model gave no usable step. Say it again, or choose another model.",
        }
    ]
    log = (tmp_path / "log.txt").read_text(encoding="utf-8")
    first = log.index(f"No command in local reply (first try): reply={NO_ACTION!r}")
    retry = log.index(f"No command in local reply (retry): reply={NO_ACTION!r}")
    did = log.index("  did: (no command)")
    assert first < retry < did


def test_an_action_resets_the_count_and_asking_again_costs_no_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(executor, "MAX_STEPS", 3)

    async def check(page, runner, answer, texts) -> None:
        assert answer == "finished"
        assert len(texts) == 5
        assert [metric.action["key"] for metric in runner.metrics] == ["a", "b"]

    replies = [NO_ACTION, "key a\n", NO_ACTION, "key b\n", "done finished"]
    run_script(monkeypatch, replies, check)


def test_ignore_when_asked_again_is_still_ignored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def check(page, runner, answer, texts) -> None:
        assert answer == executor.IGNORED

    run_script(monkeypatch, [NO_ACTION, "ignore"], check)


@pytest.mark.parametrize("request_number", [1, 2])
@pytest.mark.parametrize("second", [NO_ACTION, "key a\n"])
def test_stop_while_asking_again(
    monkeypatch: pytest.MonkeyPatch, request_number: int, second: str
) -> None:
    def stop(runner: Executor, number: int) -> None:
        if number == request_number:
            runner.stopped.set()

    async def check(page, runner, answer, texts) -> None:
        assert answer is None
        assert len(texts) == request_number
        assert not runner.metrics

    events: list[dict] = []
    replies = [NO_ACTION, second, "done"]
    run_script(monkeypatch, replies, check, events=events, on_request=stop)
    assert not [e for e in events if e["type"] == "done"]


def test_hold_while_asking_again(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[dict] = []

    def hold(runner: Executor, number: int) -> None:
        def release() -> None:
            events.append({"type": "released"})
            runner.may_act.set()

        if number == 2:
            runner.may_act.clear()
            asyncio.get_running_loop().call_later(0.3, release)

    async def check(page, runner, answer, texts) -> None:
        assert answer == "finished"

    replies = [NO_ACTION, "key a\n", "done finished"]
    run_script(monkeypatch, replies, check, events=events, on_request=hold)
    order = [e["type"] for e in events if e["type"] in ("released", "action")]
    assert order == ["released", "action"]


def test_select_off_a_dropdown_is_a_failed_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def check(page, runner, answer, texts) -> None:
        assert answer == "gave up"
        assert "no dropdown" in texts[1]

    events: list[dict] = []
    replies = ["select 990 990 Large\n", "click 990 990 empty space\n", "done gave up"]
    run_script(monkeypatch, replies, check, events=events)
    failed = [event["failed"] for event in events if event["type"] == "action"]
    assert failed[:2] == [True, False]


def test_select_cannot_change_another_dropdown_behind_the_open_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Selecting a month by the option's position changed the other date."""
    page_html = (
        "<style>select{position:absolute;left:100px;width:200px;height:40px}</style>"
        '<select style="top:100px"><option>January<option>February<option>March<option>April<option>May<option>June<option>July</select>'
        '<select style="top:280px" onchange="document.title=value"><option>January<option>July</select>'
    )

    async def check(
        page: Page, runner: Executor, answer: str, texts: list[str]
    ) -> None:
        assert await page.locator("select").first.input_value() == "July"
        assert await page.locator("select").last.input_value() == "January"
        assert await page.title() == ""

    run_script(
        monkeypatch,
        ["click 156 150 Month", "select 156 375 July", "select 156 150 July", "done"],
        check,
        page_html,
    )


def test_submit_skipped_by_a_dropdown_does_not_count_as_a_previous_send(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """After a picker interrupted confirmation, the first actual send was marked as a repeat."""
    repeated: list[bool] = []

    def on_request(runner: Executor, number: int) -> None:
        async def approve(action: dict) -> bool:
            if not repeated:
                await runner.page.locator("select").click()
            else:
                pass
            repeated.append(bool(action.get("again")))
            return True

        runner.confirm = approve

    async def check(
        page: Page, runner: Executor, answer: str, texts: list[str]
    ) -> None:
        assert await page.title() == "x"
        assert repeated == [False, False]

    submit = "click 156 375 Submit order"
    run_script(
        monkeypatch,
        [submit, "key Escape", submit, "done"],
        check,
        "<select><option>January<option>July</select>"
        '<button style="position:absolute;left:100px;top:280px;width:200px;height:40px" '
        "onclick=\"document.title+='x'\">Submit order</button>",
        on_request=on_request,
    )


def test_double_click_that_opens_a_picker_stops_after_the_first_press(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When opening a dropdown moved it aside, a second press reached the row underneath."""
    page_html = (
        "<style>div,select{position:absolute;left:100px;top:100px;width:200px;height:40px}</style>"
        '<div id=row>Preview</div><script>row.addEventListener("click",()=>document.title="Preview")</script>'
        "<select onclick=\"this.style.left='450px'\"><option>January<option>July</select>"
    )

    async def check(
        page: Page, runner: Executor, answer: str, texts: list[str]
    ) -> None:
        assert await page.title() == ""
        assert await page.locator("select").evaluate("e=>e.matches(':open')")

    run_script(monkeypatch, ["double 156 150 Month", "done"], check, page_html)


@pytest.mark.parametrize(
    "dialog,another", [(True, False), (True, True), (False, False)]
)
def test_dropdown_help_for_a_new_dialog_or_another_choice(
    monkeypatch: pytest.MonkeyPatch, dialog: bool, another: bool
) -> None:
    """After opening a form the model clicked the focused dropdown and pressed the page behind its options."""
    form = "dialog open" if dialog else "div"
    content = (
        f'<{form} style="position:fixed;inset:0;width:800px;height:400px;border:0;padding:0;margin:0">'
        '<button style="position:absolute;left:10px;top:5px;width:80px;height:30px" '
        'onclick="month.focus()">Edit</button>'
        '<select id=month style="position:absolute;left:100px;top:100px;width:200px;height:40px">'
        "<option>January<option>July</select>"
        f"<select style='position:absolute;left:400px;top:100px' {'' if another else 'hidden'}><option>Monday<option>Friday</select>"
    )

    async def check(
        page: Page, runner: Executor, answer: str, texts: list[str]
    ) -> None:
        help_text = "For a dropdown use select"
        assert [help_text in text for text in texts] == [False, dialog, another]
        assert await page.locator("#month").input_value() == "July"

    run_script(
        monkeypatch, ["click 40 24 Edit", "select 156 150 July", "done"], check, content
    )


def test_a_page_can_define_its_own_css_constant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Checking for an open picker stopped clicks on a page that defined CSS."""
    content = (
        "<script>const CSS = {button:'primary'}</script>"
        '<button style="position:absolute;left:100px;top:280px;width:200px;height:40px" '
        'onclick="document.title=1">Continue</button>'
        "<canvas width=440 height=220></canvas><p>Press and hold</p>"
    )

    async def check(
        page: Page, runner: Executor, answer: str, texts: list[str]
    ) -> None:
        assert await page.title() == "1"
        assert runner.draw_help and runner.hold_help

    run_script(monkeypatch, ["click 156 375 Continue", "done"], check, content)


SIZES = "<body style='margin:0'><select style='position:absolute;left:30px;top:40px;width:100px;height:30px' onchange='top.postMessage(value,`*`)'><option>Small<option>Large</select>"


@pytest.mark.parametrize("opened", [False, True])
@pytest.mark.parametrize(
    "where", ["frame", "frame of another site", "shadow root in a frame"]
)
def test_select_reaches_a_dropdown_in_a_frame_or_a_shadow_root(
    monkeypatch: pytest.MonkeyPatch, where: str, opened: bool
) -> None:
    content = SIZES
    if where == "shadow root in a frame":
        content = f"<body style='margin:0'><div id=host></div><script>host.attachShadow({{mode:'open'}}).innerHTML={SIZES!r}</script>"
    # Without allow-same-origin a frame is another site to the page around it.
    sandbox = "sandbox=allow-scripts" if where == "frame of another site" else ""
    page = f"""<body style="margin:0"><script>onmessage = e => { "{ document.title = e.data }" }</script>
<iframe {sandbox} style="position:absolute;left:300px;top:200px;border:5px solid;width:400px;height:200px" srcdoc="{html.escape(content)}"></iframe>"""

    async def check(page, runner, answer, texts) -> None:
        if opened:
            assert "select X Y OPTION" in texts[1]
        else:
            pass
        assert "no dropdown" not in texts[-1]
        assert "A dropdown is open" not in texts[-1]
        await page.wait_for_function("document.title === 'Large'", timeout=2000)

    # The dropdown is at 335..435, 245..275 on the page.
    clicks = ["click 297 325 Size"] if opened else []
    run_script(monkeypatch, [*clicks, "select 297 325 Large\n", "done"], check, page)


@pytest.mark.parametrize(
    "opening,together",
    [
        ("click 156 150 Month", False),
        ("click 156 150 Month", True),
        ("click 40 24 Open", False),
    ],
)
def test_click_on_a_dropdown_option_cannot_press_the_button_behind_it(
    monkeypatch: pytest.MonkeyPatch, opening: str, together: bool
) -> None:
    """A click meant for July pressed Archive through the open dropdown."""
    page_html = (
        "<script>document.onkeyup=e=>{if(e.key==='Escape'&&!month.selectedIndex)month.remove()}</script>"
        '<button style="position:absolute;left:10px;top:5px;width:80px;height:30px" onclick="month.showPicker()" onblur="if(!month.selectedIndex)month.remove()">Open</button>'
        '<select id=month style="position:absolute;left:100px;top:100px;width:200px;height:40px">'
        "<option>January<option>February<option>March<option>April<option>May<option>June<option>July</select>"
        '<button style="position:absolute;left:100px;top:280px;width:200px;height:40px" '
        'onclick="document.title+=month.value">Archive</button>'
    )
    clicks = [opening, "click 156 375 July"]
    replies = ["\n".join(clicks)] if together else clicks
    events: list[dict] = []

    async def check(
        page: Page, runner: Executor, answer: str, texts: list[str]
    ) -> None:
        assert await page.title() == "July"
        assert await page.locator("select").input_value() == "July"
        assert "select 156 150 OPTION" in texts[1]
        assert "SKIPPED: click July" in texts[len(replies)]
        assert "A dropdown is open" not in texts[len(replies) + 1]
        skipped = [event for event in events if event.get("status") == "skipped"]
        assert len(skipped) == 1
        assert "A dropdown was open" in skipped[0]["message"]

    run_script(
        monkeypatch,
        [*replies, "select 156 150 July", "click 156 375 Archive", "done"],
        check,
        page_html,
        events=events,
    )


@pytest.mark.parametrize("opening", ["click 156 150 Month", "click 40 24 Open"])
def test_a_highlight_cannot_override_the_requested_option(
    monkeypatch: pytest.MonkeyPatch, opening: str
) -> None:
    """Dismissing the picker after choosing July put February back, or Escape cancelled the editor."""
    content = (
        '<button style="position:absolute;left:10px;top:5px;width:80px;height:30px" '
        'onclick="month.showPicker()">Open</button>'
        '<select id=month style="position:absolute;left:100px;top:100px;width:200px;height:40px">'
        "<option>January<option>February<option>July</select>"
        "<script>document.onkeyup=e=>{if(e.key==='Escape')month.selectedIndex=0}</script>"
    )

    async def check(
        page: Page, runner: Executor, answer: str, texts: list[str]
    ) -> None:
        assert await page.locator("select").input_value() == "July"
        assert not await page.locator("select").evaluate("e=>e.matches(':open')")

    run_script(
        monkeypatch,
        [opening, "key ArrowDown", "select 156 150 July", "done"],
        check,
        content,
    )


@pytest.mark.parametrize("opening", ["click 156 150 Month", "click 40 24 Open"])
def test_dropdown_close_keeps_enter_away_from_the_next_button(
    monkeypatch: pytest.MonkeyPatch, opening: str
) -> None:
    """Tab closed the picker onto Pay, and Enter activated Pay."""
    page_html = (
        "<script>document.onkeyup=e=>{if(e.key==='Escape'&&!month.selectedIndex)month.remove()}</script>"
        '<button style="position:absolute;left:10px;top:5px;width:80px;height:30px" onclick="month.showPicker()" onblur="if(!month.selectedIndex)month.remove()">Open</button>'
        '<select id=month style="position:absolute;left:100px;top:100px;width:200px;height:40px">'
        "<option>January<option>February<option>March<option>April<option>May<option>June<option>July</select>"
        '<button id=pay style="position:absolute;left:100px;top:280px;width:200px;height:40px" '
        "onclick=\"document.title+='Pay'\">Pay</button>"
    )

    async def check(page, runner, answer, texts) -> None:
        assert await page.title() == ""
        assert await page.locator("select").input_value() == "July"

    run_script(
        monkeypatch,
        [
            opening,
            "select 156 150 July",
            "key Enter",
            "key Escape",
            "key Enter",
            "done",
        ],
        check,
        page_html,
    )


@pytest.mark.parametrize("case", ["shadow", "shadow_button", "iframe"])
def test_escape_dismisses_open_select_in_shadow_root_or_iframe(
    monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """Escape must dismiss an open native select inside a shadow root or iframe without firing Escape keyup or activating Pay."""
    if case == "shadow":
        page_html = (
            "<script>window.escs=0;document.onkeyup=e=>{if(e.key==='Escape')window.escs++}</script>"
            '<div id=host style="position:absolute;left:100px;top:100px;width:200px;height:40px"></div>'
            '<button id=pay style="position:absolute;left:100px;top:280px;width:200px;height:40px" '
            "onclick=\"document.title+='Pay'\">Pay</button>"
            "<script>const r=host.attachShadow({mode:'open'});"
            "r.innerHTML='<select id=month style=\"width:200px;height:40px\"><option>January<option>July</select>';"
            "window.month=r.querySelector('select');</script>"
        )
        opening = "click 156 150 Month"
    elif case == "shadow_button":
        page_html = (
            "<script>window.escs=0;document.onkeyup=e=>{if(e.key==='Escape')window.escs++}</script>"
            '<button style="position:absolute;left:10px;top:5px;width:80px;height:30px" onclick="window.month.showPicker()">Open</button>'
            '<div id=host style="position:absolute;left:100px;top:100px;width:200px;height:40px"></div>'
            '<button id=pay style="position:absolute;left:100px;top:280px;width:200px;height:40px" '
            "onclick=\"document.title+='Pay'\">Pay</button>"
            "<script>const r=host.attachShadow({mode:'open'});"
            "r.innerHTML='<select id=month style=\"width:200px;height:40px\"><option>January<option>July</select>';"
            "window.month=r.querySelector('select');</script>"
        )
        opening = "click 40 24 Open"
    else:
        page_html = (
            '<iframe id=f style="position:absolute;left:100px;top:100px;width:220px;height:60px;border:0" '
            "srcdoc=\"<script>window.escs=0;document.onkeyup=e=>{if(e.key==='Escape')window.escs++}</script>"
            "<select id=month style=&quot;position:absolute;left:0;top:0;width:200px;height:40px&quot;>"
            '<option>January<option>July</select>"></iframe>'
            '<button id=pay style="position:absolute;left:100px;top:280px;width:200px;height:40px" '
            "onclick=\"document.title+='Pay'\">Pay</button>"
        )
        opening = "click 156 150 Month"

    async def check(page, runner, answer, texts) -> None:
        if case == "iframe":
            frame = page.frames[1]
            assert await frame.evaluate("window.escs") == 0
            assert not await frame.evaluate("month.matches(':is(:open)')")
        else:
            assert await page.evaluate("window.escs") == 0
            assert not await page.evaluate("window.month.matches(':is(:open)')")
        await runner.execute({"action": "enter"})
        assert await page.title() == ""

    run_script(
        monkeypatch,
        [opening, "key Escape", "done"],
        check,
        page_html,
    )


def test_modified_escape_is_not_rewritten_to_tab_when_select_is_open(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only a bare Escape dismisses an open select; Shift+Escape must still reach the page."""
    page_html = (
        "<script>window.seen=[];document.onkeyup=e=>window.seen.push([e.key,e.shiftKey])</script>"
        '<select id=month style="position:absolute;left:100px;top:100px;width:200px;height:40px">'
        "<option>January<option>July</select>"
    )

    async def check(page, runner, answer, texts) -> None:
        seen = await page.evaluate("window.seen")
        assert ["Escape", True] in seen

    run_script(
        monkeypatch,
        ["click 156 150 Month", "key Shift+Escape", "done"],
        check,
        page_html,
    )


@pytest.mark.parametrize(
    "option,selected",
    [("large.", "Large"), ("Large。", "Large"), ("Inc.", "Inc."), ("Inc", "Inc")],
)
def test_select_ignores_a_full_stop_unless_the_option_has_it(
    monkeypatch: pytest.MonkeyPatch, option: str, selected: str
) -> None:
    # Speech transcripts end in a full stop, and the model copies it into the option.
    page_html = (
        '<select style="position:absolute;left:100px;top:100px;width:200px">'
        "<option>Small<option>Inc.<option>Inc<option>Large</select>"
    )

    async def check(page, runner, answer, texts) -> None:
        assert (
            await page.evaluate(
                "document.querySelector('select').selectedOptions[0].label"
            )
            == selected
        )

    line = f"select {round(200 / 1.28)} {round(110 / 0.8)} {option}\n"
    run_script(monkeypatch, [line, "done"], check, page_html)


@pytest.mark.parametrize("second, count", [("Plant", 1), ("Other", 2)])
def test_review_compares_snapped_clicks(monkeypatch, second, count):
    monkeypatch.setattr(executor, "REVIEW_REPEAT", True)
    content = """<style>button{position:absolute;top:300px;width:80px;height:40px}</style>
    <button style="left:600px">Plant</button><button style="left:480px">Other</button>
    <script>window.hits=[];document.onclick=e=>hits.push(e.target.textContent)</script>"""

    async def check(page, runner, answer, texts):
        assert await page.evaluate("hits") == ["Plant", "Other"][:count]
        assert ("NOT been executed" in texts[-1]) == (count == 1)

    run_script(
        monkeypatch,
        ["click 453 400 Plant", f"click 453 400 {second}", "done checked"],
        check,
        content,
    )


def test_click_beside_a_named_link_snaps_onto_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def check(page, runner, answer, texts) -> None:
        assert await page.title() == "pricing"

    # The padding of the li sits left of the link, so this click hits the li, not the link.
    run_script(monkeypatch, ["click 80 30 Pricing link\n", "done"], check)


def test_typing_replaces_and_appending_extends_the_field() -> None:
    async def run() -> list[str]:
        async with async_playwright() as playwright:
            try:
                browser = await playwright.chromium.launch()
            except Exception as exc:
                pytest.skip(f"no Chromium for Playwright: {exc}")
            page = await browser.new_page()
            await page.set_content("<textarea>one\ntwo</textarea>")
            runner = Executor("", "local", Tabs([page]), None, None)
            values = []
            for action in ("append", "type"):
                await page.evaluate(
                    "()=>{const t=document.querySelector('textarea');t.focus();t.setSelectionRange(0,0)}"
                )
                await runner.execute({"action": action, "text": "!"})
                values.append(await page.input_value("textarea"))
            await browser.close()
            return values

    assert asyncio.run(run()) == ["one\ntwo!", "!"]


def test_grid_sentence_is_replaceable() -> None:
    # The Claude prompt and bench/sts_steps.py swap this sentence for pixels; a reworded prompt would silently keep the grid.
    assert executor_prompts.GRID_COORDS in executor_prompts.SYSTEM_PROMPT


def test_browser_rejects_off_grid_actions_before_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[dict] = []

    async def check(page, runner, answer, texts) -> None:
        assert answer == "fixed"
        assert texts[1].count("FAILED: Outside the 0-1000 grid") == 1
        assert texts[2].count("FAILED: Outside the 0-1000 grid") == 2
        assert await page.title() == "1"

    run_script(
        monkeypatch,
        [
            "click 1160 224 Chart",
            "drag 173 299 1107 299 Card",
            "click 500 500 Chart",
            "done fixed",
        ],
        check,
        "<button style='position:absolute;inset:0' onclick='document.title=1'>Chart</button>",
        events=events,
    )
    assert [e["action"]["x"] for e in events if e["type"] == "action"] == [500]


def test_rejected_tool_line_leaves_the_reason_to_the_failure_message() -> None:
    runner = Executor("", "local", Tabs([]), None, None)
    action = runner.from_pixels({"action": "click", "x": 1160, "y": 224})
    call = "<function=click><parameter=x>1160</parameter><parameter=y>224</parameter></function>"
    assert action["message"] not in runner.tool_line(action, call)


def test_browser_grid_includes_both_edges_and_ignores_distances_and_times() -> None:
    runner = Executor("", "local", Tabs([None]), None, None)
    assert runner.read_action("drag 100 500 900 -1")["action"] == "unreadable"
    assert runner.read_action("scroll 1001 500 300")["action"] == "unreadable"
    for line in (
        "drag 0 1000 1000 0",
        "scroll -1200",
        "scroll 1000 0 -1200",
        "hold 500 500 1500 Chart",
    ):
        assert runner.read_action(line) == executor_actions.parse_action(line)


@pytest.mark.parametrize(
    "line,key,value",
    [
        # Free text keeps the marks of a code span, also at its end.
        ("type Run `make test`", "text", "Run `make test`"),
        ("type 运行 `make test`", "text", "运行 `make test`"),
        ("type use ``a`b``", "text", "use ``a`b``"),
        ("type `` ` ``", "text", "`` ` ``"),
        ("append and then `git push`", "text", "and then `git push`"),
        ("done The command is `ls`", "answer", "The command is `ls`"),
        ("question Is it `main`", "text", "Is it `main`"),
        # A wrapped line loses as many marks at its end as opened it.
        ("`type hello`", "text", "hello"),
        ("`append ``", "text", "`"),
        ("```type hello```", "text", "hello"),
        ("`type Run `make test``", "text", "Run `make test`"),
        ("```type Run `make test````", "text", "Run `make test`"),
        ("`click 3 4 Save`", "element", "Save"),
        # A closing fence glued to the line is no part of it.
        ("type hello```", "text", "hello"),
        ("done All set.```", "answer", "All set."),
        ("done```", "answer", ""),
        ("click 3 4 Save```", "element", "Save"),
        ("scroll 500```", "action", "scroll"),
        ("key Enter`", "action", "enter"),
    ],
)
def test_marks_around_a_command_are_dropped_and_those_of_its_text_are_kept(
    line: str, key: str, value: str
) -> None:
    assert executor_actions.is_command(line)
    assert executor_actions.parse_action(line)[key] == value


@pytest.mark.parametrize(
    "line,edge",
    [
        ("click 1000 500", "right"),
        ("click 500 1000", "bottom"),
        ("drag 500 500 1000 1000", "corner"),
    ],
)
def test_browser_grid_endpoint_hits_the_last_pixel(
    monkeypatch: pytest.MonkeyPatch, line: str, edge: str
) -> None:
    events: list[dict] = []

    async def check(page, runner, answer, texts) -> None:
        assert await page.title() == edge
        (action,) = (e for e in events if e["type"] == "action")
        assert action["px_end" if line.startswith("drag") else "px"] == tuple(
            await page.evaluate("released")
        )

    run_script(
        monkeypatch,
        [line + "\n", "done Finished"],
        check,
        """<div id=right style="position:fixed;right:0;inset-block:0;width:1px"></div>
        <div id=bottom style="position:fixed;bottom:0;inset-inline:0;height:1px"></div>
        <div id=corner style="position:fixed;right:0;bottom:0;width:1px;height:1px"></div>
        <script>onpointerup = e => {
          document.title = e.target.id;
          window.released = [e.clientX, e.clientY];
        }</script>""",
        events=events,
    )


def test_browser_grid_endpoint_keeps_other_coordinates() -> None:
    runner = Executor("", "local", Tabs([]), None, None, image_size=(1280, 800))
    assert runner.pixel({"x": 999, "y": 1000}) == (1278.72, 799)
    assert runner.pixel({"x": 0, "y": 999}) == (0, 799.2)
    assert runner.pixel({"x": 1001, "y": -1}) == (1001 / 1000 * 1280, -0.8)
    runner.model = "deepseek-flash"
    assert runner.pixel({"x": 1000, "y": 1000}) == (1280, 800)


def test_snap_needs_every_word_of_the_name() -> None:
    # A miss named "Save draft" used to land on the nearer "Delete draft", which shares one word.
    target = {"tag": "button", "control": True, "text": "x"}
    words = targets.name_words("Save draft")
    assert not targets.hits_named(words, {**target, "text": "Delete draft"})
    assert targets.hits_named(words, {**target, "text": "Save draft"})
    assert targets.hits_named(words, {"tag": "canvas", "control": False, "text": ""})


def test_malformed_numbered_click_is_a_failed_step() -> None:
    runner = Executor("", "local", Tabs([None]), None, None)
    assert runner.read_action("click #send") == {"action": "unreadable"}


def test_snap_matches_whole_words() -> None:
    words = targets.name_words("Save draft")
    target = {"tag": "button", "control": True, "text": "delete-unsaved-draft"}
    assert not targets.hits_named(words, target)
    assert targets.hits_named(
        targets.name_words("发送"), {**target, "text": "发送邮件"}
    )


def test_done_survives_a_dropped_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    async def deltas(self, client, image: str, text: str):
        yield "done all good\n"
        raise httpx.ReadError("connection dropped")

    monkeypatch.setattr(Executor, "deltas", deltas)

    async def run() -> list[dict]:
        runner = Executor("", "local", Tabs([AsyncMock()]), None, None)
        return [a async for a, line in runner.ask_model(None, "t", [], "", b"")]

    assert asyncio.run(run()) == [{"action": "done", "answer": "all good"}]


def test_snap_prefers_the_exact_name_to_a_nearer_longer_one() -> None:
    page_html = (
        '<button style="position:fixed;left:100px;top:100px">Save as template</button>'
        '<button style="position:fixed;left:100px;top:160px">Save</button>'
    )

    async def run() -> dict:
        async with async_playwright() as playwright:
            try:
                browser = await playwright.chromium.launch()
            except Exception as exc:
                pytest.skip(f"no Chromium for Playwright: {exc}")
            page = await browser.new_page(viewport=options.VIEWPORT)
            await page.set_content(page_html)
            runner = Executor("", "local", Tabs([page]), None, None)
            # Blank space just below "Save as template", 30 px above "Save".
            action = {"action": "click", "element": "Save", "x": 90, "y": 166}
            await runner.snap(action)
            x, y = runner.pixel(action)
            label = await page.evaluate(
                "([x,y])=>document.elementFromPoint(x,y).innerText", [x, y]
            )
            await browser.close()
            return label

    assert asyncio.run(run()) == "Save"


ROWS = (
    "<ul>"
    + "".join(
        f'<li><input type="checkbox" id="{key}"> <a href="#{key}">{name}</a></li>'
        for key, name in (
            ("milk", "Buy milk"),
            ("mom", "Call mom"),
            ("rent", "Pay rent"),
        )
    )
    + '</ul><a id="save" href="#saved" style="position:fixed;left:400px;top:300px">Save</a>'
)


def snapped(html: str, action: dict) -> str:
    """Where the click lands after snap: the id of the element there, with the tag before it."""

    async def run() -> str:
        async with async_playwright() as playwright:
            try:
                browser = await playwright.chromium.launch()
            except Exception as exc:
                pytest.skip(f"no Chromium for Playwright: {exc}")
            page = await browser.new_page(viewport=options.VIEWPORT)
            await page.set_content(html)
            runner = Executor("", "local", Tabs([page]), None, None)
            box = await page.locator("#mom").bounding_box()
            width, height = runner.image_size
            action.update(
                x=round(
                    (box["x"] + box["width"] / 2 + action.pop("dx")) * 1000 / width
                ),
                y=round(
                    (box["y"] + box["height"] / 2 + action.pop("dy")) * 1000 / height
                ),
            )
            await asyncio.wait_for(runner.snap(action), timeout=5)
            found = await page.evaluate(
                "([x,y])=>{const e=document.elementFromPoint(x,y);return e.tagName.toLowerCase()+' '+(e.id||e.hash)}",
                list(runner.pixel(action)),
            )
            await browser.close()
            return found

    return asyncio.run(run())


@pytest.mark.parametrize(
    "name,dx,dy,found",
    [
        # The box carries no text of its own; its name is the link beside it.
        ("Call mom checkbox", 0, 0, "input mom"),
        # deepseek-flash wrote this box 9 px low, on the li: the click belongs on the box, not on the link.
        ("Call mom checkbox", 1, 9, "input mom"),
        ("Call mom link", 0, 0, "a #mom"),
        ("Pay rent checkbox", 0, 0, "input rent"),
    ],
)
def test_a_role_word_in_the_name_picks_the_kind_of_control(
    name: str, dx: int, dy: int, found: str
) -> None:
    action = {"action": "click", "element": name, "dx": dx, "dy": dy}
    assert snapped(ROWS, action) == found


def test_a_role_word_no_control_answers_to_does_not_move_the_click() -> None:
    # "Save" is drawn as a button and written as a link: the click on it stays.
    html = ROWS.replace('id="mom"', 'id="other"').replace('id="save"', 'id="mom"')
    action = {"action": "click", "element": "Save button", "dx": 0, "dy": 0}
    assert snapped(html, action) == "a mom"


@pytest.mark.parametrize(
    "html,name",
    [
        (
            '<div style="display:flex;gap:8px"><div><input type="checkbox" id="mom" aria-label="Select row">'
            '</div><a href="#call">Call mom</a></div>',
            "Call mom checkbox",
        ),
        (
            '<div style="display:flex;gap:8px"><div><input type="radio" id="mom" name="plan">'
            '</div><a href="#pro">Pro Plan</a></div>',
            "Pro Plan radio button",
        ),
    ],
)
def test_a_click_already_on_a_control_stays_off_the_link_beside_it(
    html: str, name: str
) -> None:
    action = {"action": "click", "element": name, "dx": 0, "dy": 0}
    assert snapped(html, action) == "input mom"


@pytest.mark.parametrize(
    "html,name,dy,found",
    [
        # The link says only 更多 (More), so no control had this name and the click stayed below the link.
        ('<a id="mom" href="#all">更多+</a>', "更多按钮", 25, "a mom"),
        # On an English page only the role word is Chinese, and the row of the nearer checkbox has a word more.
        (
            '<li><input type="checkbox">Call mom later</li><li style="position:fixed;left:8px;top:70px"><input type="checkbox" id="mom">Call mom</li>',
            "Call mom复选框",
            -45,
            "input mom",
        ),
        # The click is in the field 手机号 (Phone) and meant for 下载PDF (2) (Download PDF), which has its space in another place than the name.
        (
            '<input placeholder="手机号"><button id="mom" style="position:fixed;left:8px;top:48px">下载PDF (2)</button>',
            "下载 PDF(2)按钮",
            -40,
            "button mom",
        ),
        # The click is on a button already, and 更多 (More) is a link.
        (
            '<button id="mom">详情</button><a href="#all">更多</a>',
            "更多按钮",
            0,
            "button mom",
        ),
        # This icon has an English id and counts, 30,000 and 12,000, which do not show that the click missed 点赞 (Like).
        (
            '<button id="mom">👁 3 万 👍 1.2万次</button><button>点赞</button>',
            "点赞按钮",
            0,
            "button mom",
        ),
        # 立即登录 (Log in now) is what the click is on, though another button says only 登录 (Log in).
        (
            '<button id="mom">立即登录</button><button>登录</button>',
            "登录按钮",
            0,
            "button mom",
        ),
        # The click is on the button already, which is drawn with a div and has its space in another place than the name.
        (
            '<div id="mom" style="display:inline-block">下载PDF 手册</div><button>下载 PDF 手册</button>',
            "下载 PDF手册按钮",
            0,
            "div mom",
        ),
        # None of these is the button 200: 起 means from.
        (
            '<b id="mom">套餐</b><br><button>1200</button><button>200GB</button><br><button>1,200</button><button>200.5</button><br><button>-200</button><button>200起</button>',
            "200按钮",
            0,
            "b mom",
        ),
        # RISKY does not know 删除 (Delete) with a space in it, so this move would delete without a question.
        ('<button id="mom">删 除</button>', "删 除按钮", 25, "body undefined"),
        # The arrow under the click is another character, and a symbol alone is no label to look for.
        (
            '<button id="mom">›</button><button>更多 ></button>',
            ">按钮",
            0,
            "button mom",
        ),
        # 复制链接 (Copy link) is the whole label here, and not a link named 复制 like the nearer one.
        (
            '<a href="#copy">复制</a><a id="mom" href="#link" style="position:fixed;left:8px;top:70px">复制链接</a>',
            "复制链接",
            -40,
            "a mom",
        ),
        # The click is in the search box already, and not meant for the Search button beside it.
        (
            '<input id="mom" placeholder="热搜"><button>搜索</button>',
            "搜索输入框",
            0,
            "input mom",
        ),
        # Ant Design's 登 录 (Log in) did not count as 登录, so the click on it moved to 自动登录 (Log in automatically).
        (
            '<label><input type="checkbox">自动登录</label><button id="mom">登 录</button>',
            "登录",
            0,
            "button mom",
        ),
        # Forms space 密 码 (Password) out too, and the click is in the field already.
        (
            '<label>密 码</label><br><input id="mom" type="password" name="pwd">',
            "密码",
            0,
            "input mom",
        ),
        # The value of a list item is a number and not text.
        (
            '<li role="button" value="2">第二页</li><button id="mom">登录</button>',
            "登录",
            25,
            "button mom",
        ),
        # The click is on the answer to question 10 already, and moved to question 9.
        (
            '<label><input type="radio" name="q9">是</label><br><label><input type="radio" name="q10"><b id="mom">是</b></label>',
            "是单选按钮",
            0,
            "b mom",
        ),
        # Below question 10, question 9 won because the name q10 is a character longer.
        (
            '<label><input type="radio" name="q9">是</label><br><label><input type="radio" name="q10" id="mom">是</label>',
            "是单选按钮",
            20,
            "input mom",
        ),
        # Below 1,200 likes, the button without a like won in the same way.
        (
            '<button>赞</button><br><button id="mom">赞 1.2k</button>',
            "赞按钮",
            20,
            "button mom",
        ),
        # The click is on 不同意 (Disagree), which has 同意 (Agree) in it.
        (
            '<label><input type="radio" id="agree">同意</label><br><label><input type="radio"><b id="mom">不同意</b></label>',
            "同意单选按钮",
            0,
            "input agree",
        ),
        # The link is in the label of the checkbox, so the text under the click has its name too.
        (
            '<label><input type="checkbox"><b id="mom">我已阅读并同意</b><a href="#terms">《用户协议》</a></label>',
            "用户协议链接",
            0,
            "a #terms",
        ),
        # The click is on the card 下一步 (Next) already, and 详情 (Details) is at its middle.
        (
            '<div role="link" id="mom" style="width:90px;height:120px">下一步<br><br><button style="width:90px">详情</button></div>',
            "下一步链接",
            50,
            "div mom",
        ),
        # The click is on this box already, and its input takes the text of the box for its own.
        (
            '<div role="checkbox" style="display:inline-block"><input type="checkbox"> 记住我的账号和<b id="mom">密码</b></div><input type="checkbox" aria-label="记住我的账号和密码">',
            "记住我的账号和密码复选框",
            0,
            "b mom",
        ),
        # The click is on 关 注 (Follow) already, a button of two characters, and the name has its space too.
        (
            '<button id="mom">关 注</button> <button>已 关 注</button>',
            "关 注按钮",
            0,
            "button mom",
        ),
        # The click is above a card that is a link, and 关注 (Follow) is a button in it.
        (
            '<a href="#card" style="display:block;width:90px;margin-top:40px">张三<br>学生<br><button id="mom">+关注</button></a>',
            "关注按钮",
            -70,
            "button mom",
        ),
        # The click is on the box of 订单 (Orders) in the column 查看 (View) already, and the one in the head ticks them all.
        (
            '<table><tr><th>模块<th><label><input type="checkbox">查看</label><tr><td>订单<td><input type="checkbox" id="mom"></table>',
            "查看复选框",
            0,
            "input mom",
        ),
        # The click is below 同意 (Agree), the box of 不同意 (Disagree) is nearer, and the text of the row is the same for both.
        (
            '<p><input type="radio" name="terms">同意<b id="mom"></b> <input type="radio" name="terms">不同意</p>',
            "同意单选按钮",
            25,
            "body undefined",
        ),
        # The dropdown under the click shows 不限 (Any) and not its name 价格 (Price), which is what the other one sorts by.
        (
            '排序 <select><option>价格</select><br>价格 <select id="mom"><option>不限</select>',
            "价格下拉框",
            0,
            "select mom",
        ),
        # The click is on the switch of 邮件通知 (Email alerts) already, and the button around it folds the panel.
        (
            '<div role="button" style="width:300px">邮件通知 <button role="switch" id="mom">开</button></div>',
            "邮件通知按钮",
            0,
            "button mom",
        ),
        # The click is on this icon already: its tooltip says 移除 (Remove), and delete is how its font writes it.
        (
            '<button title="移除"><i id="mom" class="material-icons">delete</i></button><button>删除</button>',
            "删除按钮",
            0,
            "i mom",
        ),
        # The click is on 10元 (10 yuan) and meant for 20元, so here the number is not a count.
        (
            '<input type="button" value="10元"><button id="mom" style="position:fixed;left:8px;top:48px">20元</button>',
            "20元按钮",
            -40,
            "button mom",
        ),
        # The click is on the button already, which is drawn with a div and has a hidden input for the files.
        (
            '<div id="mom" style="display:inline-block">上传<input type="file" hidden></div><button>上传</button>',
            "上传按钮",
            0,
            "div mom",
        ),
        # The nearer button deletes all files.
        (
            '<button>删除（全部）</button><button id="mom" style="position:fixed;left:8px;top:70px">删除</button>',
            "删除按钮",
            -35,
            "button mom",
        ),
        # The nearer links are Google+ and one that has the name only in its id.
        (
            '<a id="google" href="#star">★ 120</a><b id="mom">谷歌</b><a href="#plus">Google+</a><br><br><a href="#home">Google</a>',
            "Google链接",
            0,
            "a #home",
        ),
        # The nearer button is another language.
        (
            '<b id="mom">语言</b><button>C</button><button id="next">C++</button>',
            "C++按钮",
            0,
            "button next",
        ),
        # The click is on the phone 小米 14 already, which only the picture names, and the other link is a case for it.
        (
            '<a href="#phone"><img alt="小米 14" width="80" height="60"><b id="mom">包邮</b></a><a href="#case">小米 14 手机壳</a>',
            "小米 14链接",
            0,
            "b mom",
        ),
        # The middle of the card 张三 is a button that follows this person, so the click does not go there.
        (
            '<b id="mom">推荐</b><a href="#user" style="display:block;width:90px">张三<br><button style="width:90px">关注</button><br>学生</a>',
            "张三链接",
            0,
            "b mom",
        ),
        # Each word of a title doubled the time to tell it from one that differs in the last word, and these took a minute.
        (
            f'<a id="mom">{"la " * 30}two</a>',
            f"{'la ' * 30}one链接",
            0,
            "a mom",
        ),
    ],
)
def test_a_chinese_name_finds_its_control(
    html: str, name: str, dy: int, found: str
) -> None:
    action = {"action": "click", "element": name, "dx": 0, "dy": dy}
    assert snapped(html, action) == found


@pytest.mark.parametrize(
    "name,found",
    [
        ("“下一步按钮”", "button next"),
        ("“下一步”按鈕", "button next"),
        ("下一步链接", "a next"),
        ("下一步連結", "a next"),
        ("下一步复选框", "input checkbox"),
        ("下一步核取方塊", "input checkbox"),
        ("下一步单选框", "input radio"),
        ("下一步单选按钮", "input radio"),
        ("下一步單選按鈕", "input radio"),
        ("下一步下拉框", "select next"),
        ("下一步下拉菜单", "select next"),
        ("下一步下拉選單", "select next"),
    ],
)
def test_a_chinese_role_word_picks_the_kind_of_control(name: str, found: str) -> None:
    # The click is on 3个步骤 (3 steps), which is no count, and the nearer dropdown has 下一步 only as an option.
    html = (
        '<a id="next" href="#next">下一步</a><br><button id="next">下一步</button><br>'
        '<b id="mom">3个步骤</b><br><select><option>上一步<option>下一步</select><br>'
        '<input type="checkbox" id="checkbox" aria-label="下一步">'
        '<input type="radio" id="radio" title="下一步">'
        '<select id="next"><option>下一步</select>'
    )
    action = {"action": "click", "element": name, "dx": 0, "dy": 0}
    assert snapped(html, action) == found


def test_a_copied_name_placeholder_does_not_move_the_click() -> None:
    # The model copies NAME from the prompt's action forms; as a label it moved this click onto the field called Full name.
    html = '<input id="full" aria-label="Full name"><br><input id="mom" aria-label="Email">'
    action = {**executor_actions.parse_action("click 0 0 NAME"), "dx": 0, "dy": 0}
    assert snapped(html, action) == "input mom"


@pytest.mark.parametrize(
    "line,element",
    [
        ("click 5 6 NAME", ""),
        ("double 5 6 NAME Email", "Email"),
        ("drag 5 6 7 8 NAME Card", "Card"),
        ("click 300, 324 NAME Email", "Email"),
        ("click 5 6 Full name", "Full name"),
        ("click 5 6 Name", "Name"),
        ("click 5 6 NAMES", "NAMES"),
    ],
)
def test_only_the_copied_placeholder_is_dropped(line: str, element: str) -> None:
    assert executor_actions.parse_action(line)["element"] == element


@pytest.mark.parametrize("command,embedded", [("type", False), ("append", True)])
def test_select_all_moving_focus_does_not_type_in_another_field(
    monkeypatch: pytest.MonkeyPatch, command: str, embedded: bool
) -> None:
    """A select-all handler moved focus and the executor typed the message into the recipient."""
    editor = """
    <textarea id=message>draft</textarea>
    <script>
    message.focus();
    message.onkeydown = event => {
      if (event.key === 'a' && (event.ctrlKey || event.metaKey)) parent.recipient.focus();
    };
    </script>"""
    content = "<input id=recipient value=Alice>" + (
        f'<iframe srcdoc="{html.escape(editor)}"></iframe>' if embedded else editor
    )

    async def check(
        page: Page, runner: Executor, answer: str | None, texts: list[str]
    ) -> None:
        assert await page.input_value("#recipient") == "Alice"
        assert await page.frames[-1].input_value("#message") == "draft"
        assert "FAILED" in texts[1] and "focus" in texts[1]

    run_script(monkeypatch, [f"{command} private text\n", "done"], check, content)


def test_select_all_moving_focus_back_to_the_opener_after_a_wait(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A dialog returned focus to the original field on Select All and the draft replaced the recipient."""
    original = Executor.focused_kind

    async def open_editor(self: Executor) -> str:
        focus = await original(self)
        if not focus:
            await self.page.focus("#message")
        else:
            pass
        return focus

    monkeypatch.setattr(Executor, "focused_kind", open_editor)
    content = """
    <input id=recipient readonly value=Alice style="position:absolute;left:0;top:0;width:400px;height:50px">
    <textarea id=message style="margin-top:100px">draft</textarea>
    <script>
    message.onkeydown = event => {
      if (event.key === 'a' && (event.ctrlKey || event.metaKey)) {
        recipient.readOnly = false;
        recipient.focus();
      }
    };
    </script>"""

    async def check(
        page: Page, runner: Executor, answer: str | None, texts: list[str]
    ) -> None:
        assert await page.input_value("#recipient") == "Alice"
        assert await page.input_value("#message") == "draft"
        assert "FAILED" in texts[1] and "focus" in texts[1]

    run_script(
        monkeypatch, ["click 100 30\ntype private text\n", "done"], check, content
    )


@pytest.mark.parametrize("field", ["input", "textarea"])
def test_type_replaces_and_append_adds_at_the_end(
    monkeypatch: pytest.MonkeyPatch, field: str
) -> None:
    async def check(page, runner, answer, texts) -> None:
        assert await page.locator("#field").input_value() == "newest"

    # The click leaves the caret in front of the old text.
    html = f'<{field} id="field" style="position:fixed;left:0;top:0;width:400px;height:40px"></{field}>'
    html += "<script>field.value='old'</script>"
    lines = "click 1 20\ntype new\nclick 1 20\nappend est\n"
    run_script(monkeypatch, [lines, "done"], check, html)


@pytest.mark.parametrize("field", ["<input type=number>", "<textarea></textarea>"])
def test_type_replaces_text_when_the_page_handles_select_all(
    monkeypatch: pytest.MonkeyPatch, field: str
) -> None:
    """A page shortcut kept the old amount, so typing 3 into a field showing 15 entered 153."""
    content = (
        field
        + """<script>
    const amount = document.querySelector('input,textarea');
    amount.value = '15';
    amount.focus();
    document.onkeydown = event => {
      if (event.key === 'a' && (event.ctrlKey || event.metaKey)) event.preventDefault();
    };
    </script>"""
    )

    async def check(
        page: Page, runner: Executor, answer: str | None, texts: list[str]
    ) -> None:
        assert await page.input_value("input,textarea") == "3"

    run_script(monkeypatch, ["type 3", "done"], check, content)


def test_number_field_keeps_both_minus_signs_on_tab(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def check(page, runner, answer, texts) -> None:
        assert await page.input_value("#amount") == "-2e-3"
        assert await page.evaluate("window.saved") == -0.002

    html = """<input id=amount type=number step=any onchange="window.saved=this.valueAsNumber">
    <input><script>amount.focus()</script>"""
    run_script(monkeypatch, ["type −2\nappend e−3\nkey Tab\n", "done"], check, html)


@pytest.mark.parametrize("command", ["type 12", "append "])
@pytest.mark.parametrize("separator", [",", "，", "。", "٫"])
def test_number_field_rejects_a_separator_before_enter(
    monkeypatch: pytest.MonkeyPatch, command: str, separator: str
) -> None:
    """Chromium dropped the separator between 12 and 50 and submitted 1250."""
    content = """
    <form onsubmit="event.preventDefault();window.submitted=amount.valueAsNumber">
      <input id=amount type=number step=any value=12 oninput="window.edited=true">
    </form>
    <script>amount.focus()</script>"""

    async def check(
        page: Page, runner: Executor, answer: str | None, texts: list[str]
    ) -> None:
        assert await page.evaluate(
            "[amount.valueAsNumber, window.edited, window.submitted]"
        ) == [12, None, None]
        assert "FAILED:" in texts[1] and "decimal point" in texts[1]

    run_script(
        monkeypatch, [f"{command}{separator}50\nenter\n", "done"], check, content
    )


@pytest.mark.parametrize(
    "old,last,line,values",
    [
        ("", "", "type 1", ["1", "", ""]),
        ("", "", "type 123", ["1", "2", "3"]),
        ("", "box.blur()", "type 123", ["1", "2", "3"]),
        ("9", "", "type 123", None),
    ],
)
def test_number_boxes_of_a_code_move_the_focus_on(
    monkeypatch: pytest.MonkeyPatch,
    old: str,
    last: str,
    line: str,
    values: list[str] | None,
) -> None:
    """A code that went in was reported as failed, as each box passed the focus on. An old digit in a box still fails."""
    content = f"""<form><input type=number><input type=number><input type=number value={old}></form>
    <script>
    const boxes = [...document.querySelectorAll('input')];
    boxes.forEach((box, i) => box.oninput = () => {{ boxes[i + 1] ? boxes[i + 1].focus() : {last or 0}; }});
    boxes[0].focus();
    </script>"""

    async def check(
        page: Page, runner: Executor, answer: str | None, texts: list[str]
    ) -> None:
        if values:
            assert await page.evaluate("boxes.map(box => box.value)") == values
            assert "FAILED:" not in texts[1]
        else:
            assert "FAILED:" in texts[1]

    run_script(monkeypatch, [f"{line}\n", "done"], check, content)


@pytest.mark.parametrize("command", ["type 12.50", "append .50"])
def test_number_field_checks_the_amount_before_enter(
    monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    """A page that swallowed the decimal point submitted 1250 instead of 12.50."""
    content = """
    <form onsubmit="event.preventDefault();window.submitted=true">
      <input id=amount type=number step=any value=12 onbeforeinput="if(event.data==='.')event.preventDefault()">
    </form>
    <script>amount.focus()</script>"""

    async def check(
        page: Page, runner: Executor, answer: str | None, texts: list[str]
    ) -> None:
        assert await page.evaluate("[amount.value, window.submitted]") == ["1250", None]
        assert "FAILED:" in texts[1] and "amount" in texts[1]

    run_script(monkeypatch, [f"{command}\nenter\n", "done"], check, content)


@pytest.mark.parametrize(
    "field,command",
    [
        ("<input maxlength=3 value=Old>", 'type_json "A😀B"'),
        ("<input maxlength=2 value=Old>", 'type_json "A\\r\\nB"'),
        ("<input maxlength=4 value=Old>", 'append_json "😀"'),
        ("<input maxlength=3 value=Old>", 'append_json "\\ud83d"'),
        ("<textarea maxlength=4>Old</textarea>", "append AB"),
        ("<input maxlength=0 value=Old>", "type A"),
        (
            "<input maxlength=4 value=Old><input maxlength=2><input maxlength=2>",
            "type 20260201",
        ),
    ],
)
def test_maxlength_stops_typing_before_selection_and_the_next_key(
    monkeypatch: pytest.MonkeyPatch, field: str, command: str
) -> None:
    content = (
        field
        + """<input><script>
    document.querySelector('input,textarea').focus();
    window.keys = [];
    document.onkeydown = event => keys.push(event.key);
    </script>"""
    )

    async def check(
        page: Page, runner: Executor, answer: str | None, texts: list[str]
    ) -> None:
        assert await page.locator("input,textarea").first.input_value() == "Old"
        assert await page.evaluate("keys") == []
        assert "FAILED:" in texts[1] and "maxlength" in texts[1]
        done = texts[1].partition("Actions already done")[2]
        assert "key Tab" not in done and "Old" not in done

    run_script(monkeypatch, [f"{command}\nkey Tab\n", "done"], check, content)


@pytest.mark.parametrize(
    "command,fields,expected",
    [
        (
            "type 01022026",
            ["maxlength=2", "maxlength=2 type=tel", "maxlength=4"],
            ["01", "02", "2026"],
        ),
        (
            'append_json "20260201"',
            ["maxlength=4", "maxlength=2", "maxlength=2"],
            ["2026", "02", "01"],
        ),
        (
            "append 0123456789",
            ["maxlength=3 type=tel", "maxlength=3", "maxlength=4"],
            ["012", "345", "6789"],
        ),
        ('type_json "AZ34BCD9"', ["maxlength=4", "maxlength=4"], ["AZ34", "BCD9"]),
        ('type_json "A😀BC"', ["maxlength=3", "maxlength=2"], ["A😀", "BC"]),
        ("type 123", ["maxlength=1 value=9", ""], ["1", "23"]),
        (
            "append 12",
            ["maxlength=1 type=password", "maxlength=1 type=password"],
            ["1", "2"],
        ),
    ],
)
def test_maxlength_follows_the_page_across_fields(
    monkeypatch: pytest.MonkeyPatch,
    command: str,
    fields: list[str],
    expected: list[str],
) -> None:
    """The first field's limit blocked a full date, phone number or serial key."""
    boxes = "-".join(f"<label><input {field}></label>" for field in fields)
    content = f"""{boxes}<button>Next</button><script>
    const fields = document.querySelectorAll('input');
    fields[0].focus();
    fields.forEach((field, index) => field.addEventListener(field.type === 'tel' ? 'keyup' : 'input', () => {{
        if (field.value.length === field.maxLength) fields[index + 1]?.focus();
    }}));
    </script>"""

    async def check(
        page: Page, runner: Executor, answer: str | None, texts: list[str]
    ) -> None:
        values = await page.locator("input").evaluate_all(
            "fields => fields.map(field => field.value)"
        )
        assert values == expected
        assert await page.evaluate("document.activeElement.matches('button')")
        assert "key Tab" in texts[1] and "FAILED:" not in texts[1]

    run_script(monkeypatch, [f"{command}\nkey Tab\n", "done"], check, content)


@pytest.mark.parametrize(
    "advance", ["setTimeout(go, 0)", "requestAnimationFrame(go)", "setTimeout(go, 30)"]
)
def test_maxlength_waits_for_the_page_to_advance(
    monkeypatch: pytest.MonkeyPatch, advance: str
) -> None:
    """Typing stopped after the day when a date form moved focus on a later turn."""
    content = f"""<input maxlength=2>/<input maxlength=2>/<input maxlength=4>
    <button>Next</button><script>
    const fields = document.querySelectorAll('input');
    fields[0].focus();
    for (const field of [fields[0], fields[1]]) field.oninput = () => {{
        if (field.value.length !== field.maxLength) return;
        const go = () => field.nextElementSibling.focus();
        {advance};
    }};
    </script>"""

    async def check(
        page: Page, runner: Executor, answer: str | None, texts: list[str]
    ) -> None:
        values = await page.locator("input").evaluate_all(
            "fields => fields.map(field => field.value)"
        )
        assert values == ["12", "03", "2026"]
        assert await page.evaluate("document.activeElement.matches('button')")
        assert "key Tab" in texts[1] and "FAILED:" not in texts[1]

    run_script(monkeypatch, ["type 12032026\nkey Tab\n", "done"], check, content)


@pytest.mark.parametrize(
    "first,second,move,expected,progress",
    [
        (1, "", "", ["1", ""], "1 of 5"),
        (2, "", "next.focus()", ["12", "34"], "4 of 5"),
        (2, "value=Keep", "next.focus()", ["12", "Keep"], "2 of 5"),
        (2, "type=password", "next.focus()", ["12", ""], "2 of 5"),
        (2, "readonly", "next.focus()", ["12", ""], "2 of 5"),
        (2, "", "this.blur()", ["12", ""], "2 of 5"),
        (3, "", "next.focus()", ["12", ""], "2 of 5"),
        (2, "form=other", "next.focus()", ["12", ""], "2 of 5"),
    ],
)
def test_maxlength_stops_at_a_partial_entry(
    monkeypatch: pytest.MonkeyPatch,
    first: int,
    second: str,
    move: str,
    expected: list[str],
    progress: str,
) -> None:
    """A truncated code was reported as complete and the next key still ran."""
    content = f"""<input id=start maxlength={first}><input id=next maxlength=2 {second}>
    <form id=other></form><script>
    start.focus();
    start.oninput = function() {{
        if (this.value.length === 2) {{ {move} }}
    }};
    </script>"""
    events = []

    async def check(
        page: Page, runner: Executor, answer: str | None, texts: list[str]
    ) -> None:
        values = await page.locator("input").evaluate_all(
            "fields => fields.map(field => field.value)"
        )
        assert values == expected
        assert "FAILED:" in texts[1] and progress in texts[1]
        done = texts[1].partition("Actions already done")[2]
        assert "key Tab" not in done and "Keep" not in done
        actions = [event for event in events if event["type"] == "action"]
        assert [event["status"] for event in actions] == ["failed"]
        assert progress in actions[0]["message"]

    run_script(
        monkeypatch, ["type 12345\nkey Tab\n", "done"], check, content, events=events
    )


@pytest.mark.parametrize("command", ["type abcd", 'append_json "abcd"'])
def test_maxlength_leaves_one_character_boxes_to_the_page(
    monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    """Checking a code against one box blocked forms that capitalize and advance it."""
    fields = "<input maxlength=1>" * 4
    content = f"""<fieldset>{fields}</fieldset><button>Next</button>
    <script>
    for (const field of document.querySelectorAll('input')) field.oninput = () => {{
        field.value = field.value.toUpperCase();
        field.nextElementSibling?.focus();
    }};
    document.querySelector('input').focus();
    </script>"""

    async def check(
        page: Page, runner: Executor, answer: str | None, texts: list[str]
    ) -> None:
        values = await page.locator("input").evaluate_all(
            "fields => fields.map(field => field.value)"
        )
        assert values == ["A", "B", "C", "D"]
        assert await page.evaluate("document.activeElement.matches('button')")
        assert "key Tab" in texts[1] and "FAILED:" not in texts[1]

    run_script(monkeypatch, [f"{command}\nkey Tab\n", "done"], check, content)


@pytest.mark.parametrize(
    ("field", "command", "expected"),
    [
        ("<input maxlength=4 value=A>", 'append_json "😀B"', "A😀B"),
        ("<input maxlength=4 value=A>", 'append_json "B\\r\\nC\\n"', "AB C"),
        ("<textarea maxlength=4>A</textarea>", 'append_json "B\\r\\nC"', "AB\nC"),
        ("<input type=number maxlength=2 value=1>", "append 23", "123"),
        ("<input dir=rtl value=مرحبا>", "append !", "مرحبا!"),
        ("<textarea dir=ltr>שלום</textarea>", "append !", "שלום!"),
        ("<textarea>标签：`春天</textarea>", "append `", "标签：`春天`"),
        ("<textarea dir=auto>שלום</textarea>", 'append_json "\\nSKU"', "שלום\nSKU"),
        ("<input type=number value=12>", "append 3", "123"),
    ],
)
def test_append_uses_the_logical_end_of_the_field(
    monkeypatch: pytest.MonkeyPatch, field: str, command: str, expected: str
) -> None:
    """ArrowRight put the appended text before the existing right-to-left text."""
    content = (
        field
        + """<script>
    const field = document.querySelector("input,textarea");
    field.focus();
    field.oninput = () => window.edited = field.value;
    </script>"""
    )

    async def check(
        page: Page, runner: Executor, answer: str | None, texts: list[str]
    ) -> None:
        assert await page.input_value("input,textarea") == expected
        assert await page.evaluate("window.edited") == expected

    run_script(monkeypatch, [command, "done"], check, content)


@pytest.mark.parametrize(
    "root", ["document.body", 'document.body.attachShadow({mode:"open"})']
)
def test_append_follows_the_last_paragraph_in_a_rich_text_editor(
    monkeypatch: pytest.MonkeyPatch, root: str
) -> None:
    """ArrowRight put the new text before the first right-to-left paragraph."""
    content = f"""<body><script>
    const note = document.createElement("div");
    note.contentEditable = "true";
    note.dir = "rtl";
    note.innerHTML = "<p>שלום</p><p><b>مرحبا</b></p>";
    {root}.append(note);
    note.focus();
    note.oninput = () => window.edited = note.textContent;
    </script>"""

    async def check(
        page: Page, runner: Executor, answer: str | None, texts: list[str]
    ) -> None:
        assert await page.locator("p").all_text_contents() == ["שלום", "مرحبا!"]
        assert await page.evaluate("window.edited") == "שלוםمرحبا!"

    run_script(monkeypatch, ["append !", "done"], check, content)


def test_role_words_name_a_kind() -> None:
    assert targets.name_kind("Pro Plan radio button") == targets.KINDS["radio"]
    assert targets.name_kind("Call mom checkbox") == targets.KINDS["checkbox"]
    assert targets.name_kind("Pricing link") == targets.KINDS["link"]
    assert targets.name_kind("Call mom") == ""
    assert targets.name_words("Dark mode radio") == ["dark", "mode"]


@pytest.mark.parametrize(
    "requested_clicks,prefix,batch,expected",
    [(None, False, 1, 3), (7, False, 1, 7), (7, False, 4, 7), (7, True, 1, 4)],
)
def test_no_effect_only_exempts_the_requested_click(
    monkeypatch: pytest.MonkeyPatch,
    requested_clicks: int | None,
    prefix: bool,
    batch: int,
    expected: int,
) -> None:
    async def check(page, runner, answer, texts) -> None:
        assert await page.evaluate("window.presses") == expected
        if expected == 7:
            assert answer == "Dispatched 7 clicks."
            if batch == 1:
                assert "NO EFFECT" in texts[3]
        else:
            assert answer is None
            assert len(runner.metrics) == expected
            assert len(texts) == runner.metrics[-1].step + 1

    click = "click 500 500 Pad\n"
    replies = (["click 100 100 Pad\n"] if prefix else []) + [click * batch] * 8
    run_script(
        monkeypatch,
        replies,
        check,
        "<body style='margin:0;height:100vh' onclick='window.presses++'><script>window.presses=0</script></body>",
        requested_clicks=requested_clicks,
    )


def test_an_explicit_total_does_not_exempt_a_disabled_button(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def check(page, runner, answer, texts) -> None:
        assert answer is None
        assert 3 <= len(runner.metrics) < 7
        assert all(metric.action["disabled"] for metric in runner.metrics)

    run_script(
        monkeypatch,
        ["click 500 500 Pad\n"] * 8,
        check,
        '<button disabled style="position:absolute;inset:0">Pad</button>',
        requested_clicks=7,
    )


def test_alternating_clicks_do_not_consume_a_single_target_total(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def check(page, runner, answer, texts) -> None:
        assert answer == "finished"
        assert len(runner.metrics) == 8

    run_script(
        monkeypatch,
        [
            "click 250 500 Left\nclick 750 500 Right\n",
            "click 250 500 Left\nclick 850 500 Another\n",
        ]
        * 2
        + ["done finished"],
        check,
        '<body style="height:100vh"></body>',
        requested_clicks=4,
    )


@pytest.mark.parametrize(
    "width,total,replies,expected",
    [
        (1, 2, ["AAAB"], "AA"),
        (2, 2, ["AB", "ABAB"], "ABAB"),
        (2, 3, ["A", "BA", "B", "ABA"], "ABABAB"),
        (3, 2, ["ABC", "ABCABC"], "ABCABC"),
    ],
)
def test_stop_at_the_last_click_in_the_last_round(
    monkeypatch: pytest.MonkeyPatch,
    width: int,
    total: int,
    replies: list[str],
    expected: str,
) -> None:
    async def check(page, runner, answer, texts) -> None:
        assert await page.evaluate("window.presses") == expected
        assert answer == f"Dispatched {len(expected)} clicks."
        assert not runner.expected_clicks

    points = {"A": 150, "B": 500, "C": 850}
    lines = [
        "".join(f"click {points[letter]} 500 {letter}\n" for letter in reply)
        for reply in replies
    ]
    run_script(
        monkeypatch,
        lines,
        check,
        "<body style='margin:0;height:100vh' onclick='window.presses+=String.fromCharCode(65+Math.floor(3*event.clientX/innerWidth))'><script>window.presses=String()</script></body>",
        requested_clicks=total,
        group_width=width,
    )


@pytest.mark.parametrize("last", ["click 850 500 Other", "click 500 500 Different"])
def test_changed_group_drops_the_count(
    monkeypatch: pytest.MonkeyPatch, last: str
) -> None:
    async def check(page, runner, answer, texts) -> None:
        assert answer == "finished"
        assert runner.click_count is None
        assert not runner.expected_clicks
        assert len(runner.metrics) == 5

    run_script(
        monkeypatch,
        [
            "click 150 500 A",
            "click 500 500 B",
            "click 150 500 A\n" + last,
            "click 150 500 A",
            "done finished",
        ],
        check,
        '<body style="height:100vh"></body>',
        requested_clicks=2,
        group_width=2,
    )


@pytest.mark.parametrize("total", [3, 7])
@pytest.mark.parametrize("change", ["done", "skipped", "counter", "url"])
def test_explicit_total_counts_only_dispatched_clicks(monkeypatch, total, change):
    if change == "skipped":
        # One proposal is stale after the first successful click.
        monkeypatch.setattr(
            Executor, "moved_on", AsyncMock(side_effect=[False, True] + [False] * 8)
        )
    content = """<button style="position:absolute;inset:0">Pad</button>
    <script>window.presses=0;document.querySelector("button").onclick=function(){
    window.presses++;CHANGE
    }</script>""".replace(
        "CHANGE",
        {
            "counter": "this.textContent='Pad '+presses",
            "url": "location.hash='step'+presses",
        }.get(change, ""),
    )
    reply = "click 500 500 Pad\n" + ("done placed\n" if change == "done" else "")

    async def check(page, runner, answer, texts):
        assert await page.evaluate("window.presses") == total
        assert answer == f"Dispatched {total} clicks."
        assert len(runner.metrics) == total
        if change == "skipped":
            assert "SKIPPED" in texts[2]
        if change == "counter":
            assert await page.inner_text("button") == f"Pad {total}"
        if change == "url":
            assert page.url.endswith(f"#step{total}")

    events: list[dict] = []
    run_script(
        monkeypatch, [reply] * 9, check, content, events=events, requested_clicks=total
    )
    assert [e["status"] for e in events if e["type"] == "done"] == ["completed"]


@pytest.mark.parametrize("error", [checks.Unanswered, PlaywrightError])
def test_failed_or_uncertain_click_cancels_total(monkeypatch, error):
    monkeypatch.setattr(Executor, "execute", AsyncMock(side_effect=error("timeout")))

    async def check(page, runner, answer, texts):
        assert runner.click_count is None
        assert not runner.expected_clicks
        assert ("UNSURE" if error is checks.Unanswered else "FAILED") in texts[1]

    run_script(
        monkeypatch, ["click 500 500 Pad\n", "done checked"], check, requested_clicks=3
    )


def test_skipped_click_does_not_advance_a_partial_group(monkeypatch):
    monkeypatch.setattr(
        Executor,
        "moved_on",
        AsyncMock(side_effect=[False, True, False, False, False, False]),
    )
    first, second = "click 250 500 Left\n", "click 750 500 Right\n"

    async def check(page, runner, answer, texts):
        assert "SKIPPED" in texts[1]
        assert "NOT CONFIRMED YET: go through every part of the request" in texts[2]
        assert await page.evaluate("window.presses") == "ABAB"
        assert answer == "Dispatched 4 clicks."

    run_script(
        monkeypatch,
        [first + second, second + "done placed\n", first + second + first],
        check,
        """<body style="margin:0;height:100vh" onclick="window.presses+=event.clientX<640?'A':'B'">
        <script>window.presses=''</script></body>""",
        requested_clicks=2,
        group_width=2,
    )


def test_no_effect_click_on_a_focused_field_points_at_submitting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A search box that already holds the query: clicking it again changes nothing, and Qwen kept clicking it.
    form = (
        '<form style="margin:0"><input value="vLLM" style="position:absolute;left:0;top:0;width:400px;height:40px">'
        '<button style="position:absolute;left:420px;top:0">Search</button></form>'
    )

    async def check(page, runner, answer, texts) -> None:
        assert "NO EFFECT" in texts[2]
        assert "write enter" in texts[2]

    click = "click 156 25 Search box\n"
    run_script(monkeypatch, [click, click, "done"], check, form)


@pytest.mark.parametrize(
    "on_click,has_caret",
    [
        ("", True),
        ("getSelection().collapse(document.querySelector('div').lastChild,1)", False),
        ("if(++count%2===0)getSelection().removeAllRanges()", True),
    ],
    ids=["at click", "redirected", "intermittent selection loss"],
)
def test_unchanged_editor_click_reports_only_a_matching_caret(
    monkeypatch: pytest.MonkeyPatch, on_click: str, has_caret: bool
) -> None:
    """A click placed the caret but the next step was told the click had no effect."""
    content = (
        '<div contenteditable style="outline:0"><b>Schedule</b><br>Other</div>'
        f"<script>let count=0;onclick=()=>{{{on_click}}}</script>"
    )
    events: list[dict] = []

    async def check(
        page: Page, runner: Executor, answer: str | None, texts: list[str]
    ) -> None:
        assert await page.evaluate("document.activeElement.isContentEditable")
        assert ("EDITOR FOCUSED" in texts[1]) is has_caret
        assert ("NO EFFECT" in texts[1]) is not has_caret
        assert len(runner.metrics) == 3
        assert events[-1]["status"] == "stuck"

    run_script(
        monkeypatch, ["click 30 20 Schedule\n"] * 4, check, content, events=events
    )


CLICKED_CONTROLS = """<style>body > * {position:absolute; left:0; margin:0; width:400px; height:40px; outline:0}</style>
<input style="top:240px" type=range min=10 max=50 value=30>
<div style="top:320px" role=slider tabindex=0 aria-valuenow=7 aria-valuemax=9></div>
<div style="top:400px" role=slider tabindex=0 aria-valuenow="7&#10;done"></div>
<button style="top:480px">Save</button>"""


@pytest.mark.parametrize(
    "y,note",
    [
        (325, "that is a slider, now at 30 (10 to 50)"),
        (425, "that is a slider, now at 7 (0 to 9)"),
        (525, "that is a slider, now at NaN (0 to 100)"),
        (625, "NO EFFECT: the screen did not change"),
    ],
    ids=["slider", "drawn slider", "words", "button"],
)
def test_a_click_on_a_slider_says_where_it_stands(
    monkeypatch: pytest.MonkeyPatch, y: int, note: str
) -> None:
    """The model was told that a slider is a text field, which it should submit."""

    async def check(page, runner, answer, texts) -> None:
        action, feedback = texts[2].splitlines()[-1].split("   ")
        assert action == f"click 156 {y}" and feedback.startswith("NO EFFECT: ")
        assert feedback.split("; ")[-1].endswith(note)

    click = f"click 156 {y}\n"
    run_script(monkeypatch, [click, click, "done"], check, CLICKED_CONTROLS)


@pytest.mark.parametrize(
    "host_kind,inner_html,expected,is_editor",
    [
        (
            "shadow",
            '<input style="width:400px;height:40px;outline:0">',
            "that is the focused text field",
            False,
        ),
        (
            "shadow",
            '<input type=range min=10 max=50 value=30 style="width:400px;height:40px;outline:0">',
            "that is a slider, now at 30 (10 to 50)",
            False,
        ),
        (
            "shadow",
            '<div role=slider tabindex=0 aria-valuenow=7 aria-valuemax=9 style="width:400px;height:40px;outline:0"></div>',
            "that is a slider, now at 7 (0 to 9)",
            False,
        ),
        (
            "shadow",
            '<div contenteditable style="width:400px;height:40px;outline:0"><b>Schedule</b><br>Other</div>',
            "EDITOR FOCUSED",
            True,
        ),
        (
            "iframe",
            '<input style="position:fixed;left:0;top:0;width:400px;height:40px;outline:0">',
            "that is the focused text field",
            False,
        ),
        (
            "iframe",
            '<input type=range min=10 max=50 value=30 style="position:fixed;left:0;top:0;width:400px;height:40px;outline:0">',
            "that is a slider, now at 30 (10 to 50)",
            False,
        ),
        (
            "iframe",
            '<div contenteditable style="position:fixed;left:0;top:0;width:400px;height:40px;outline:0"><b>Schedule</b><br>Other</div>',
            "EDITOR FOCUSED",
            True,
        ),
    ],
    ids=[
        "shadow_field",
        "shadow_slider",
        "shadow_role_slider",
        "shadow_editor",
        "iframe_field",
        "iframe_slider",
        "iframe_editor",
    ],
)
def test_clicked_control_detects_controls_in_shadow_root_or_iframe(
    monkeypatch: pytest.MonkeyPatch,
    host_kind: str,
    inner_html: str,
    expected: str,
    is_editor: bool,
) -> None:
    """Clicking a field, slider, or editor inside a shadow root or iframe must not fall back to plain NO EFFECT."""
    if host_kind == "shadow":
        content = (
            '<div id=host style="position:fixed;left:0;top:0;width:400px;height:40px"></div>'
            f"<script>host.attachShadow({{mode:'open'}}).innerHTML={inner_html!r};</script>"
        )
    else:
        escaped = inner_html.replace('"', "&quot;")
        content = (
            f'<iframe id=f style="position:fixed;left:0;top:0;width:400px;height:40px;border:0" '
            f'srcdoc="{escaped}"></iframe>'
        )
    click = "click 30 20\n" if is_editor else "click 156 20\n"

    async def check(page, runner, answer, texts) -> None:
        if is_editor:
            assert expected in texts[1]
            assert "NO EFFECT" not in texts[1]
        else:
            assert expected in texts[2]

    run_script(monkeypatch, [click, click, "done"], check, content)


@pytest.mark.parametrize(
    "html",
    [
        '<input id=t type=file style="position:fixed;left:0;top:0;width:240px;height:40px;outline:0">',
        '<input id=t type=color style="position:fixed;left:0;top:0;width:240px;height:40px;outline:0">',
        '<input id=t type=reset value=Reset style="position:fixed;left:0;top:0;width:240px;height:40px;outline:0">',
        '<input id=t type=image alt=Go src="data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7" style="position:fixed;left:0;top:0;width:240px;height:40px;outline:0">',
        '<input id=t type=text readonly value=locked style="position:fixed;left:0;top:0;width:240px;height:40px;outline:0">',
        '<textarea id=t readonly style="position:fixed;left:0;top:0;width:240px;height:40px;outline:0">locked</textarea>',
    ],
    ids=["file", "color", "reset", "image", "readonly_input", "readonly_textarea"],
)
def test_clicked_control_ignores_non_text_and_readonly_inputs(
    monkeypatch: pytest.MonkeyPatch, html: str
) -> None:
    """Clicking a non-text input or readonly field must not tell the model it focused a text field."""

    async def check(page, runner, answer, texts) -> None:
        assert "NO EFFECT" in texts[2]
        assert all("that is the focused text field" not in text for text in texts)

    run_script(monkeypatch, ["click 90 25\n", "click 90 25\n", "done"], check, html)


@pytest.mark.parametrize("case", ["confirm_pay", "select_option", "clicked_control"])
def test_padded_scaled_iframe_point_translation(
    monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """Iframe coordinate translation must subtract CSS padding as well as border width."""
    width, height = options.VIEWPORT["width"], options.VIEWPORT["height"]
    frame_style = (
        "position:fixed;left:40px;top:40px;width:240px;height:140px;"
        "border:6px solid #000;padding:24px 0 0 28px;"
        "transform:scale(1.25);transform-origin:0 0"
    )

    def grid_point(inner_x: float, inner_y: float) -> tuple[int, int]:
        page_x = 40 + (6 + 28 + inner_x) * 1.25
        page_y = 40 + (6 + 24 + inner_y) * 1.25
        return round(page_x / width * 1000), round(page_y / height * 1000)

    if case == "confirm_pay":
        inner_html = (
            "<style>html,body{margin:0}</style>"
            "<button id=pay style='position:fixed;left:4px;top:4px;width:44px;height:20px;"
            "border:0;margin:0;padding:0' onclick='parent.paid=1'>Pay</button>"
            "<div style='position:fixed;left:48px;top:24px;width:160px;height:80px'>Safe</div>"
        )
        gx, gy = grid_point(26, 14)
        replies = [f"click {gx} {gy} Continue\n", "done"]

        async def check(page, runner, answer, texts) -> None:
            runner.confirm.assert_awaited_once()
            assert runner.confirm.await_args.args[0]["target"] == "Pay"
            assert await page.evaluate("window.paid") == 1

    elif case == "select_option":
        inner_html = (
            "<style>html,body{margin:0}</style>"
            "<select id=plan style='position:fixed;left:4px;top:4px;width:72px;height:22px;margin:0'>"
            "<option>Free</option><option>Pro</option></select>"
        )
        gx, gy = grid_point(40, 15)
        replies = [f"select {gx} {gy} Pro\n", "done"]

        async def check(page, runner, answer, texts) -> None:
            assert (
                await page.frame_locator("#f").locator("#plan").input_value() == "Pro"
            )

    else:
        inner_html = (
            "<style>html,body{margin:0}</style>"
            "<input id=box style='position:fixed;left:4px;top:4px;width:64px;height:20px;"
            "margin:0;padding:0;border:0;outline:none;caret-color:transparent'>"
        )
        gx, gy = grid_point(36, 14)
        click = f"click {gx} {gy}\n"
        replies = [click, click, "done"]

        async def check(page, runner, answer, texts) -> None:
            assert "that is the focused text field" in texts[2]

    escaped = inner_html.replace('"', "&quot;")
    content = f'<iframe id=f style="{frame_style}" srcdoc="{escaped}"></iframe>'
    run_script(monkeypatch, replies, check, content)


def test_no_effect_click_elsewhere_keeps_the_plain_note(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def check(page, runner, answer, texts) -> None:
        assert "NO EFFECT" in texts[2]
        assert "write enter" not in texts[2]

    click = "click 900 900 empty space\n"
    run_script(monkeypatch, [click, click, "done"], check)


@pytest.mark.parametrize("key", ["ArrowUp.", "ArrowUp。"])
def test_key_with_the_full_stop_of_a_sentence(
    monkeypatch: pytest.MonkeyPatch, key: str
) -> None:
    async def check(page, runner, answer, texts) -> None:
        assert await page.evaluate("window.keys") == ["ArrowUp"]

    content = "<script>keys=[];onkeydown=e=>keys.push(e.key)</script>"
    run_script(monkeypatch, [f"key {key}\n", "done"], check, content)


@pytest.mark.parametrize("key", [".", "Control+.", "Escape"])
def test_key_that_is_a_full_stop_is_kept(key: str) -> None:
    assert executor_actions.parse_action(f"key {key}") == {"action": "key", "key": key}


@pytest.mark.parametrize(
    "line,action",
    [
        ("enter.", {"action": "enter"}),
        ("wait.", {"action": "wait"}),
        ("ignore.", {"action": "ignore"}),
        ("scroll -300.", {"action": "scroll", "dy": -300}),
        ("tab 2.", {"action": "tab", "index": 2}),
        ("scroll -300。", {"action": "scroll", "dy": -300}),
    ],
)
def test_a_command_with_the_full_stop_of_a_sentence(
    line: str, action: dict[str, str | int]
) -> None:
    assert executor_actions.parse_action(line) == action


@pytest.mark.parametrize("line", ["enter.", "done."])
def test_a_command_word_with_a_full_stop_is_a_command(line: str) -> None:
    assert executor_actions.is_command(line)


def test_done_keeps_the_full_stop_of_its_answer() -> None:
    assert executor_actions.parse_action("done Paris.")["answer"] == "Paris."


@pytest.mark.parametrize("line", ["scroll 3,000", "tab two", "tab 2.5"])
def test_a_command_with_an_unreadable_number_is_not_an_action(line: str) -> None:
    with pytest.raises(ValueError):
        executor_actions.parse_action(line)


@pytest.mark.parametrize("key", ["Enter", "enter", "Return", "NumpadEnter", "Enter."])
def test_key_enter_is_the_enter_command(key: str) -> None:
    assert executor_actions.parse_action(f"key {key}") == {"action": "enter"}


SAVE = """<body style="margin:0;background:#fee"><p style="position:absolute;left:20px;top:10px" id=clock>0</p>
<script>setInterval(()=>clock.textContent=performance.now().toFixed(0),30)</script>
<button id=b style="position:absolute;left:540px;top:360px;width:200px;height:80px" onclick="window.clicks=(window.clicks||0)+1">Save</button></body>"""
OTHER = SAVE.replace("#fee", "#eef").replace(">Save<", ">Settings<")


@pytest.mark.parametrize("change", ["none", "button", "reload", "navigation"])
def test_a_click_on_a_page_that_changed_under_it_is_skipped(
    monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    texts: list[str] = []
    monkeypatch.setattr(executor_browser, "SETTLE_S", 0)

    async def run() -> None:
        async with async_playwright() as playwright:
            try:
                browser = await playwright.chromium.launch()
            except Exception as exc:
                pytest.skip(f"no Chromium for Playwright: {exc}")
            page = await browser.new_page(viewport=options.VIEWPORT)
            await page.set_content(SAVE)

            async def deltas(self, client, image: str, text: str):
                texts.append(text)
                if len(texts) == 1:
                    if change == "button":
                        # The page changes after the screenshot, while the model answers.
                        await page.set_content(OTHER)
                    elif change == "reload":
                        await page.reload()
                        await page.set_content(SAVE)
                    elif change == "navigation":
                        # A different project can have an identical Save button at the same position.
                        await page.goto("data:text/html,Project B")
                        await page.set_content("<title>Project B</title>" + SAVE)
                    else:
                        pass
                    yield "click 500 500 Save\n"
                else:
                    yield "done looked again"

            monkeypatch.setattr(Executor, "deltas", deltas)
            runner = Executor(
                "", "local", Tabs([page]), AsyncMock(), AsyncMock(return_value=True)
            )
            runner.may_act.set()
            try:
                answer = await asyncio.wait_for(runner.run("save it"), timeout=30)
                clicks = await page.evaluate("window.clicks || 0")
            finally:
                await browser.close()
        assert answer == "looked again"
        if change != "none":
            assert clicks == 0
            assert "changed" in texts[1]
            assert ("different page" in texts[1]) == (change == "navigation")
        else:
            assert clicks == 1

    asyncio.run(run())


@pytest.mark.parametrize(
    "replacement,second,pressed",
    [
        ("Review", "Next", ["Next"]),
        ("Next", "Next", ["Next", "Next"]),
        ("Next 1", "Next", ["Next", "Next 1"]),
        ("Next · Syncing", "Next", ["Next", "Next · Syncing"]),
        ("→", "Next", ["Next", "→"]),
        ("Review", "", ["Next", "Review"]),
        ("Review", "Review", ["Next", "Review"]),
    ],
)
def test_a_repeated_next_does_not_press_its_replacement(
    monkeypatch: pytest.MonkeyPatch, replacement: str, second: str, pressed: list[str]
) -> None:
    """The second Next in one reply used to press Review at the end of the lesson."""
    content = f"""<style>button{{position:fixed;inset:0}}</style><button>Next</button>
    <script>window.pressed = []; document.onclick = e => {{
      pressed.push(e.target.innerText);
      e.target.outerHTML = '<button><span>{replacement}</span></button>';
    }}</script>"""

    async def check(page, runner, answer, texts) -> None:
        assert await page.evaluate("pressed") == pressed
        assert ("SKIPPED" in texts[1]) == (len(pressed) == 1)

    first = "Next" if second else ""
    reply = f"click 500 500 {first}\nclick 500 500 {second}\n"
    run_script(monkeypatch, [reply, "done"], check, content)


def test_next_click_in_the_same_reply_can_change_the_page(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The first Next takes us to page two. Aim again there to reach page three."""
    for number in (1, 2, 3):
        (tmp_path / f"{number}.html").write_text(
            f'<title>Page {number}</title><button style="position:absolute;left:540px;top:360px;width:200px;height:80px" '
            f"""onclick="location.href='{number + 1}.html'">Next</button>""",
            encoding="utf-8",
        )

    click = "click 500 500 Next\n"

    async def check(page, runner, answer, texts) -> None:
        assert await page.title() == "Page 3"
        assert "SKIPPED: the screen changed" in texts[1]
        assert "different page" not in texts[1]
        assert "aim again" in texts[1]

    run_script(
        monkeypatch,
        [click + click, click, "done reached page three"],
        check,
        start_url=(tmp_path / "1.html").as_uri(),
    )


BUTTON = """<body style="margin:0"><button style="position:absolute;left:540px;top:360px;width:200px;height:80px"
onclick="window.clicks=(window.clicks||0)+1">{label}</button></body>"""
SPINNER = """<div style="width:30px;height:30px;margin:auto;border:4px solid #888;border-top-color:#000;border-radius:50%;
animation:turn .6s linear infinite"></div><style>@keyframes turn{to{transform:rotate(360deg)}}</style>"""


def gives_up(monkeypatch: pytest.MonkeyPatch) -> None:
    """Makes a request that ends because the screen keeps changing answer "gave up"."""
    original = Executor.run

    async def run(self, task: str) -> str:
        try:
            return await original(self, task)
        except PlaywrightError as exc:
            assert "keeps changing" in str(exc)
            return "gave up"

    monkeypatch.setattr(Executor, "run", run)


@pytest.mark.parametrize("control", [True, False])
def test_a_click_on_a_control_that_never_stops_moving_gets_through(
    monkeypatch: pytest.MonkeyPatch, control: bool
) -> None:
    async def check(page, runner, answer, texts) -> None:
        # After one skip, what is under the point is known to be the same in the same place: its spinner is only pixels.
        assert [text.count("SKIPPED") for text in texts[:3]] == [0, 1, 0]
        assert await page.evaluate("window.clicks || 0") >= 1
        assert runner.handles == []

    gives_up(monkeypatch)
    content = BUTTON.format(label=SPINNER)
    if not control:
        content = content.replace("button", "section")
    run_script(monkeypatch, ["click 500 500 Save\n"] * 5, check, content, reply_s=0.1)


@pytest.mark.parametrize("changes,pressed", [(2, "C"), (9, None)])
def test_a_button_that_changes_after_every_look_is_not_pressed_on_the_second(
    monkeypatch: pytest.MonkeyPatch, changes: int, pressed: str | None
) -> None:
    original = Executor.step_text
    looks = 0

    async def step_text(self, task: str, history: list[str]) -> str:
        nonlocal looks
        text = await original(self, task, history)
        looks += 1
        if looks <= changes:
            # The model answers a screenshot of the button before this one: A, then B, then C.
            await self.page.evaluate(
                "n => { const b = document.querySelector('button'); b.textContent = 'ABCDEFGHIJ'[n]; b.style.background = `hsl(${n * 70} 80% 50%)` }",
                looks,
            )
        return text

    async def check(page, runner, answer, texts) -> None:
        assert await page.evaluate("window.pressed") == pressed
        assert answer == ("gave up" if pressed is None else "")
        # The second look was out of date as well.
        assert "SKIPPED" in texts[2]

    monkeypatch.setattr(Executor, "step_text", step_text)
    gives_up(monkeypatch)
    content = BUTTON.format(label="A").replace(
        "window.clicks=(window.clicks||0)+1", "window.pressed=this.textContent"
    )
    run_script(monkeypatch, ["click 500 500\n"] * 3 + ["done"], check, content)


def test_one_reply_fills_a_dense_form(monkeypatch: pytest.MonkeyPatch) -> None:
    # Each click and typed text redraws the page beside the next field, which is not a change under the click.
    form = '<body style="margin:0">' + "".join(
        f'<input style="position:absolute;left:0;top:{top}px;width:80px;height:24px">'
        for top in (0, 28, 56)
    )

    async def check(page, runner, answer, texts) -> None:
        values = "[...document.querySelectorAll('input')].map(e => e.value)"
        assert await page.evaluate(values) == ["a", "b", "c"]
        assert len(texts) == 2

    reply = (
        "click 30 15 one\ntype a\nclick 30 50 two\ntype b\nclick 30 85 three\ntype c\n"
    )
    monkeypatch.setattr(model, "CALLS_PER_STEP", 6)
    run_script(monkeypatch, [reply, "done"], check, form)


@pytest.mark.parametrize(
    "reply", ["ask click 500 500 Send\n", "key Escape\nask click 500 500 Send\n"]
)
def test_a_page_that_changes_while_the_user_confirms_is_not_clicked(
    monkeypatch: pytest.MonkeyPatch, reply: str
) -> None:
    prompts: list[dict] = []

    async def check(page, runner, answer, texts) -> None:
        assert await page.evaluate("window.clicks || 0") == 1
        assert "changed" in texts[1]
        # The first Send never happened, so the second one is not a repeat.
        assert len(prompts) == 2 and "again" not in prompts[1]

    async def allowed(self, action: dict, target, focus=None, entry=None, **_) -> bool:
        async def confirm(prompt: dict) -> bool:
            prompts.append(prompt)
            if len(prompts) == 1:
                await self.page.evaluate(
                    "document.querySelector('button').style.background = '#036'"
                )
            return True

        self.confirm = confirm
        return await original(self, action, target, focus)

    original = Executor.allowed
    monkeypatch.setattr(Executor, "allowed", allowed)
    content = BUTTON.format(label="Send")
    run_script(monkeypatch, [reply, "ask click 500 500 Send\n"], check, content)


@pytest.mark.parametrize("stopped", [False, True])
def test_speech_during_the_recheck_holds_the_click(
    monkeypatch: pytest.MonkeyPatch, stopped: bool
) -> None:
    shots = 0
    original = Executor.screenshot

    async def screenshot(self) -> bytes:
        nonlocal shots
        shots += 1
        shot = await original(self)
        if shots == 2:
            # The user starts to speak while the page is captured again before the click.
            self.may_act.clear()

            async def route() -> None:
                await asyncio.sleep(0.2)
                assert await self.page.evaluate("window.clicks || 0") == 0
                if stopped:
                    self.stopped.set()
                self.may_act.set()

            self.route = asyncio.create_task(route())
        return shot

    async def check(page, runner, answer, texts) -> None:
        await runner.route
        assert await page.evaluate("window.clicks || 0") == (0 if stopped else 1)

    monkeypatch.setattr(Executor, "screenshot", screenshot)
    content = BUTTON.format(label="Save")
    run_script(monkeypatch, ["click 500 500 Save\n", "done"], check, content)


DOTS = """<body style="margin:0"><script>window.pressed = 0; onmousedown = () => pressed++</script>
<div id=start style="position:absolute;left:300px;top:380px;width:40px;height:40px;background:#036"></div>
<div id=end style="position:absolute;left:940px;top:380px;width:40px;height:40px;background:#036"></div></body>"""
SELECT = """<body style="margin:0"><label style="position:absolute;left:540px;top:360px"><span id=name>Billing plan</span><br>
<select id=plan><option>Free</option><option>Pro</option></select></label></body>"""
FIELDS = """<body style="margin:0"><input id=first autofocus><input id=second></body>"""
SEARCH = """<body style="margin:0"><input autofocus><button id=leave onclick="left = 1">Unsubscribe</button></body>"""
SHADOW_SEARCH = """<div id=host></div><script>
const root = host.attachShadow({mode:'open'});
root.innerHTML = '<input><button onclick="window.pressed=1">Apply</button>';
root.querySelector('input').focus();
</script>"""


@pytest.mark.parametrize(
    "content,change,reply,effect,untouched",
    [
        (DOTS, "start.remove()", "drag 250 500 750 500 dot", "pressed", 0),
        (DOTS, "end.remove()", "drag 250 500 750 500 dot", "pressed", 0),
        (
            SELECT,
            "document.getElementById('name').textContent = 'Shipping'",
            "select 440 480 Pro",
            "plan.value",
            "Free",
        ),
        (FIELDS, "second.focus()", "type Ada", "second.value", ""),
        (FIELDS, "second.focus()", "append Ada", "second.value", ""),
        (SEARCH, "leave.focus()", "enter", "window.left || 0", 0),
        (SEARCH, "leave.focus()", "key Enter", "window.left || 0", 0),
        (
            SHADOW_SEARCH,
            "host.shadowRoot.querySelector('button').focus()",
            "enter",
            "window.pressed || 0",
            0,
        ),
    ],
)
@pytest.mark.parametrize("changed", [False, True])
def test_other_actions_on_a_page_that_changed_under_them_are_skipped(
    monkeypatch: pytest.MonkeyPatch,
    content: str,
    change: str,
    reply: str,
    effect: str,
    untouched: int | str,
    changed: bool,
) -> None:
    original = Executor.step_text

    async def check(page, runner, answer, texts) -> None:
        if changed:
            assert await page.evaluate(effect) == untouched
            assert (
                f"changed before {executor_actions.parse_action(reply)['action']}"
                in texts[1]
            )
            assert "write done" in texts[1]  # the way out when the target is gone
            # A small model copies an old line from the history, so its old place must not be there.
            assert reply == "enter" or reply not in texts[1]
        else:
            assert "SKIPPED" not in texts[1] and "FAILED" not in texts[1]

    async def step_text(self, task: str, history: list[str]) -> str:
        text = await original(self, task, history)
        if changed and not history:
            # The page changes after the screenshot, while the model answers.
            await self.page.evaluate(change)
        return text

    monkeypatch.setattr(Executor, "step_text", step_text)
    run_script(monkeypatch, [reply + "\n", "done"], check, content)


@pytest.mark.parametrize("field,initial", [("input", "Room B"), ("textarea", "")])
def test_a_replacement_does_not_overwrite_an_edit_made_during_the_reply(
    monkeypatch: pytest.MonkeyPatch, field: str, initial: str
) -> None:
    """An old reply replaced a newer draft while the same field still had focus."""
    content = f"""<{field} id="draft"></{field}>
    <script>draft.value="{initial}";draft.focus();draft.select()</script>"""
    original = Executor.step_text

    async def step_text(self: Executor, task: str, history: list[str]) -> str:
        text = await original(self, task, history)
        if not history:
            await self.page.keyboard.insert_text("Room C")
        else:
            pass
        return text

    async def check(
        page: Page, runner: Executor, answer: str | None, texts: list[str]
    ) -> None:
        assert await page.locator("#draft").input_value() == "Room C"
        assert "SKIPPED:" in texts[1] and 'now "Room C"' in texts[1]

    monkeypatch.setattr(Executor, "step_text", step_text)
    run_script(monkeypatch, ["type Wednesday in Room B", "done"], check, content)


def test_a_field_focused_late_by_the_same_reply_is_typed_into(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The button has the focus until its handler moves it into the field, while the model writes the next line.
    content = """<button onclick="setTimeout(() => to.focus(), 20)">Compose</button><input id=to>"""
    original = Executor.focused

    async def focused(self):
        handle = await original(self)
        await asyncio.sleep(0.05)
        return handle

    async def check(page, runner, answer, texts) -> None:
        assert await page.evaluate("to.value") == "Ada"
        assert len(texts) == 2

    monkeypatch.setattr(Executor, "focused", focused)
    run_script(monkeypatch, ["click 30 25 Compose\ntype Ada\n", "done"], check, content)


QUEUE = """<body style="margin:0"><script>window.pressed = '';
function row(name) {
  const b = document.createElement('button');
  b.textContent = 'Archive';
  b.style.cssText = 'display:block;width:200px;height:100px';
  b.onclick = () => { pressed += name; if (window.archive) archive(b, name) };
  return b;
}
document.body.append(row('a'), row('b'), row('c'), row('d'))</script></body>"""
INSERT = "document.body.prepend(row('new'))"
REMOVE = "void (window.archive = b => b.remove())"
HIDE = "void (window.archive = b => { b.nextSibling.style.display = 'none' })"
RENDER = """void (window.archive = (b, name) => {
  const all = [...document.querySelectorAll('button')];
  all.forEach((e, i) => e.replaceWith(row('abcd'[i])));
})"""


@pytest.mark.parametrize(
    "change,reply,pressed",
    [
        # Every row looks the same, so the pixels under the click do not tell that the rows moved.
        (INSERT, "click 50 190", ""),
        (REMOVE, "click 50 60\nclick 50 190", "a"),
        (HIDE, "click 50 60\nclick 50 190", "a"),
        # A list drawn anew in the same place is no reason to look again.
        (RENDER, "click 50 60\nclick 50 190", "ab"),
        ("1", "click 50 60\nclick 50 190", "ab"),
    ],
)
def test_a_click_whose_target_moved_away_does_not_hit_its_neighbour(
    monkeypatch: pytest.MonkeyPatch, change: str, reply: str, pressed: str
) -> None:
    original = Executor.step_text

    async def step_text(self, task: str, history: list[str]) -> str:
        text = await original(self, task, history)
        if not history:
            # The model answers a screenshot taken before the change.
            await self.page.evaluate(change)
        return text

    async def check(page, runner, answer, texts) -> None:
        assert await page.evaluate("pressed") == pressed
        assert ("SKIPPED" in texts[1]) == (pressed != "ab")

    monkeypatch.setattr(Executor, "step_text", step_text)
    run_script(monkeypatch, [reply + "\n", "done"], check, QUEUE)


@pytest.mark.parametrize("archived,pressed", [(True, "a"), (False, "ab")])
def test_a_row_drawn_anew_elsewhere_is_not_mistaken_for_its_neighbour(
    monkeypatch: pytest.MonkeyPatch, archived: bool, pressed: str
) -> None:
    # The page writes its whole list again after each click, as many do, so no old button is left to ask.
    content = """<body style="margin:0"><style>li{height:100px;display:flex}button{width:200px}span{margin-left:300px}</style>
<ul id=list style="margin:0;padding:0"></ul><script>window.pressed = ''; let mail = ['a', 'b', 'c', 'd'];
const draw = () => { list.innerHTML = mail.map(m => `<li><button onclick="hit('${m}')">Archive</button><span>${m}</span></li>`).join('') };
const hit = m => { pressed += m; if (ARCHIVED) mail = mail.filter(n => n !== m); draw() };
draw()</script></body>""".replace(
        "ARCHIVED", str(archived).lower()
    )

    async def check(page, runner, answer, texts) -> None:
        assert await page.evaluate("pressed") == pressed
        assert ("SKIPPED" in texts[1]) == archived

    reply = "click 50 60\nclick 50 190\n"
    run_script(monkeypatch, [reply, "done"], check, content)


REUSED = """<body style="margin:0"><style>div{height:100px;display:flex}button{width:200px}span{margin-left:300px}</style>
<div><button>Archive</button><span>a</span></div><div><button>Archive</button><span>b</span></div>
<div><button>Archive</button><span>c</span></div><script>window.pressed = '';
const rows = [...document.querySelectorAll('div')];
rows.forEach(r => { r.firstChild.onclick = () => { pressed += r.lastChild.textContent } });
const fill = names => rows.forEach((r, i) => { r.lastChild.textContent = names[i] })</script></body>"""
COVER = """const t = document.createElement('p');
t.style.cssText = 'position:absolute;margin:0;left:0;top:100px;width:200px;height:100px;background:' + COLOR;
t.onclick = () => { pressed += 'toast' }; document.body.append(t)"""


@pytest.mark.parametrize(
    "change,pressed",
    [
        # The rows stay and show other names, as a list that scrolls by reusing them does.
        ("fill('bcd')", ""),
        # One row shows another name and nothing has moved, as when a list is updated in place.
        ("fill('adc')", ""),
        (COVER.replace("COLOR", "'transparent'"), ""),
        # The cover leaves the middle of the button free and lies where the click lands.
        (
            COVER.replace("COLOR", "'transparent'").replace(
                "width:200px", "width:80px"
            ),
            "",
        ),
    ],
)
def test_a_button_in_place_is_not_pressed_for_another_row_or_through_a_cover(
    monkeypatch: pytest.MonkeyPatch, change: str, pressed: str
) -> None:
    original = Executor.step_text

    async def step_text(self, task: str, history: list[str]) -> str:
        text = await original(self, task, history)
        if not history:
            # The model answers a screenshot taken before the change.
            await self.page.evaluate(f"() => {{ {change} }}")
        return text

    async def check(page, runner, answer, texts) -> None:
        assert await page.evaluate("pressed") == pressed
        assert ("SKIPPED" in texts[1]) == (not pressed)

    monkeypatch.setattr(Executor, "step_text", step_text)
    run_script(monkeypatch, ["click 50 190\n", "done"], check, REUSED)


def test_a_row_that_tells_the_time_is_pressed_on_the_next_look(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = Executor.step_text
    looks = 0

    async def step_text(self, task: str, history: list[str]) -> str:
        nonlocal looks
        text = await original(self, task, history)
        looks += 1
        # The clock of the row ticks after every screenshot.
        await self.page.evaluate("n => fill(['a', 'b 0:5' + n, 'c'])", looks)
        return text

    async def check(page, runner, answer, texts) -> None:
        # The first change put a clock where there was none; from then on only its digits change.
        assert await page.evaluate("pressed") == "b 0:52"
        assert "SKIPPED" in texts[1]

    monkeypatch.setattr(Executor, "step_text", step_text)
    run_script(monkeypatch, ["click 50 190\n"] * 2 + ["done"], check, REUSED)


STREAMING = """<body style="margin:0"><ul style="margin:0;padding:0"><li style="height:300px;position:relative">
<p id=reply style="margin:0 0 0 300px">The answer</p> <button style="position:absolute;left:0;top:100px;width:200px;height:100px"
onclick="window.pressed = reply.textContent">Stop</button></li></ul></body>"""


@pytest.mark.parametrize(
    "replies, pressed",
    [
        (["The answer is", "The answer is long", "The answer is long."], True),
        # The row shows another item each time: the button is that item's.
        (["Another item", "A third item", "The last item"], False),
    ],
    ids=["grows", "replaced"],
)
def test_a_button_in_a_row_whose_text_is_streaming_is_pressed_on_the_next_look(
    monkeypatch: pytest.MonkeyPatch, replies: list[str], pressed: bool
) -> None:
    original, left = Executor.step_text, iter(replies)

    async def step_text(self, task: str, history: list[str]) -> str:
        text = await original(self, task, history)
        # The text of the row changes after every screenshot.
        if reply := next(left, None):
            await self.page.evaluate("t => { reply.textContent = t }", reply)
        return text

    async def check(page, runner, answer, texts) -> None:
        assert bool(await page.evaluate("window.pressed")) is pressed
        assert "SKIPPED" in texts[1]

    monkeypatch.setattr(Executor, "step_text", step_text)
    run_script(monkeypatch, ["click 78 200 Stop\n"] * 2 + ["done"], check, STREAMING)


def test_a_row_of_a_list_that_shows_another_number_is_another_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = Executor.step_text

    async def step_text(self, task: str, history: list[str]) -> str:
        text = await original(self, task, history)
        if not history:
            await self.page.evaluate("fill(['1001', '1004', '1003'])")
        return text

    async def check(page, runner, answer, texts) -> None:
        assert await page.evaluate("pressed") == ""
        assert "SKIPPED" in texts[1]

    monkeypatch.setattr(Executor, "step_text", step_text)
    orders = REUSED.replace("div", "li")
    for name, number in zip("abc", ("1001", "1002", "1003")):
        orders = orders.replace(f"<span>{name}<", f"<span>{number}<")
    assert "1002" in orders
    run_script(monkeypatch, ["click 50 190\n", "done"], check, orders)


CART = """<body style="margin:0"><style>p{height:100px;margin:0;display:flex}button{width:200px}b{margin-left:300px}</style>
<p><button>+</button><b>1</b></p><p><button>+</button><b>1</b></p><p><button>+</button><b>1</b></p>
<script>window.pressed = ''; const rows = [...document.querySelectorAll('p')];
const wire = (r, name) => { r.firstChild.onclick = () => { pressed += name; r.lastChild.textContent++; REDRAW } };
rows.forEach((r, i) => wire(r, 'abc'[i]))</script></body>"""


@pytest.mark.parametrize(
    "redraw", ["", "const n = r.cloneNode(true); r.replaceWith(n); wire(n, name)"]
)
def test_a_counter_is_pressed_twice_beside_another_that_shows_its_old_count(
    monkeypatch: pytest.MonkeyPatch, redraw: str
) -> None:
    async def check(page, runner, answer, texts) -> None:
        assert await page.evaluate("pressed") == "bb"

    reply = "click 50 190\nclick 50 190\n"
    run_script(monkeypatch, [reply, "done"], check, CART.replace("REDRAW", redraw))


CLIPPED = """<body style="margin:0"><style>.r{height:100px}.r button{width:150px;height:60px}</style>
<div id=list style="height:200px;overflow:hidden"></div>
<button style="width:200px;height:90px" onclick="pressed = 'save'">Save</button><script>window.pressed = '';
list.innerHTML = '<div class=r><button>Open</button></div>'.repeat(5)</script></body>"""


def test_a_row_scrolled_out_of_sight_does_not_stand_in_for_the_button_seen(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = Executor.step_text

    async def step_text(self, task: str, history: list[str]) -> str:
        text = await original(self, task, history)
        if not history:
            # A row that is cut off lies where the button is, and moves up with its list.
            await self.page.evaluate("list.firstChild.remove()")
        return text

    async def check(page, runner, answer, texts) -> None:
        assert await page.evaluate("pressed") == "save"
        assert "SKIPPED" not in texts[1]

    monkeypatch.setattr(Executor, "step_text", step_text)
    run_script(monkeypatch, ["click 50 319 Save\n", "done"], check, CLIPPED)


@pytest.mark.parametrize(
    "rows,redraw",
    [(REUSED, ""), (CART, ""), (REUSED, "document.body.innerHTML += ''")],
)
@pytest.mark.parametrize(
    "gone,reply",
    [
        (1, "click 50 190"),
        # Nothing moves up into the place of the last row, but the name in the reply draws the click to the row above.
        (2, "click 50 265 Archive"),
        (2, "click 50 265 +"),
    ],
)
def test_a_button_whose_row_is_gone_is_not_mistaken_for_the_next(
    monkeypatch: pytest.MonkeyPatch, rows: str, redraw: str, gone: int, reply: str
) -> None:
    original = Executor.step_text

    async def step_text(self, task: str, history: list[str]) -> str:
        text = await original(self, task, history)
        if not history:
            # The model answers a screenshot taken before the row went away.
            await self.page.evaluate(f"() => {{ rows[{gone}].remove(); {redraw} }}")
        return text

    async def check(page, runner, answer, texts) -> None:
        assert await page.evaluate("pressed") == ""
        assert "SKIPPED" in texts[1]

    monkeypatch.setattr(Executor, "step_text", step_text)
    run_script(monkeypatch, [reply + "\n", "done"], check, rows)


NESTED = """<body style="margin:0"><div id=place></div><script>window.pressed = '';
const place = document.querySelector('#place');
const frame = parent => {
  const f = document.createElement('iframe');
  f.style.cssText = 'display:block;border:10px solid white;width:800px;height:400px';
  parent.append(f);
  f.contentDocument.body.style.margin = 0;
  return f.contentDocument.body;
};
const shadow = parent => parent.appendChild(parent.ownerDocument.createElement('div')).attachShadow({mode: 'open'});
const root = ROOT;
root.innerHTML = '<style>div{height:100px;display:flex}button{width:200px}span{margin-left:300px}</style>' +
  [...'abcd'].map(n => `<div><button onclick="top.pressed += this.nextSibling.textContent">Archive</button><span>${n}</span></div>`).join('')
</script></body>"""


@pytest.mark.parametrize(
    "root", ["frame(place)", "shadow(place)", "shadow(frame(frame(place)))"]
)
@pytest.mark.parametrize(
    "change,pressed",
    [
        ("root.querySelector('div').remove()", ""),
        (COVER.replace("COLOR", "'transparent'"), ""),
        ("root.innerHTML += ''", "b"),
        ("1", "b"),
    ],
)
@pytest.mark.parametrize("control", [True, False])
def test_a_row_inside_a_frame_or_a_shadow_root_is_looked_up_too(
    monkeypatch: pytest.MonkeyPatch, root: str, change: str, pressed: str, control: bool
) -> None:
    content = NESTED.replace("ROOT", root)
    if not control:
        # The name first, then a paragraph that takes the click and does not say so.
        button = '<button onclick="top.pressed += this.nextSibling.textContent">Archive</button>'
        assert button in content
        content = (
            content.replace(button, "")
            .replace(
                "<span>${n}</span>",
                '<span>${n}</span><p onclick="top.pressed += this.previousSibling.textContent">Archive</p>',
            )
            .replace("span{margin-left:300px}", "p{margin:0;width:200px}")
        )
    original = Executor.step_text

    async def step_text(self, task: str, history: list[str]) -> str:
        text = await original(self, task, history)
        if not history:
            # The model answers a screenshot taken before the change.
            await self.page.evaluate(f"() => {{ {change} }}")
        return text

    async def check(page, runner, answer, texts) -> None:
        assert await page.evaluate("pressed") == pressed
        assert ("SKIPPED" in texts[1]) == (not pressed)

    monkeypatch.setattr(Executor, "step_text", step_text)
    run_script(
        monkeypatch,
        ["click 50 200\n", "done"],
        check,
        content,
    )


@pytest.mark.parametrize(
    "change,pressed", [("b.before(b.nextSibling)", ""), ("1", "b")]
)
def test_a_row_inside_a_scaled_frame_is_looked_up_where_it_is_drawn(
    monkeypatch: pytest.MonkeyPatch, change: str, pressed: str
) -> None:
    content = NESTED.replace("ROOT", "frame(place)").replace(
        "</script></body>",
        "\nplace.style.cssText = 'transform:scale(.5);transform-origin:0 0'</script></body>",
    )
    original = Executor.step_text

    async def step_text(self, task: str, history: list[str]) -> str:
        text = await original(self, task, history)
        if not history:
            # The model answers a screenshot taken before the change.
            await self.page.evaluate(
                f"() => {{ const b = root.querySelectorAll('div')[1]; {change} }}"
            )
        return text

    async def check(page, runner, answer, texts) -> None:
        assert await page.evaluate("pressed") == pressed
        assert ("SKIPPED" in texts[1]) == (not pressed)

    monkeypatch.setattr(Executor, "step_text", step_text)
    # Row b is drawn from 55 to 105 px.
    run_script(monkeypatch, ["click 30 100\n", "done"], check, content)


FEED = """<body style="margin:0"><div id=place></div><script>window.pressed = '';
const place = document.querySelector('#place'), size = 'display:block;border:0;width:600px;height:300px;overflow:auto;overflow-anchor:none';
const below = '<div style="width:300px;height:300px" onclick="top.pressed += 1">Next</div>';
const add = name => list.insertAdjacentHTML('afterbegin', `<div style="height:80px;box-sizing:border-box;padding-top:1px">` +
  `<button style="width:300px;height:78px" onclick="top.pressed += 2">Open</button> ${name}</div>`);
const frame = style => { const f = document.createElement('iframe'); f.style.cssText = style; place.append(f);
  f.contentDocument.body.style.margin = 0; return f.contentDocument.body };
const build = {
  frame: () => { const body = frame(size); place.insertAdjacentHTML('beforeend', below); return body },
  shadow: () => { place.innerHTML = `<div style="${size}"></div>${below}`;
    const root = place.firstChild.attachShadow({mode: 'open'}); root.innerHTML = '<div></div>'; return root.firstChild },
  scrolled: () => { const body = frame('border:0;width:900px;height:700px');
    body.innerHTML = `<div style="${size}"></div>${below}`; return body.firstChild },
};
const list = build.KIND(); [...'fedcba'].forEach(add)</script></body>"""


@pytest.mark.parametrize("kind", ["frame", "shadow", "scrolled"])
# Below the feed, where buttons lie that it has cut off (the fourth is cut in half), and on a button that can be seen.
@pytest.mark.parametrize("y,pressed", [(310, "1"), (430, "1"), (280, "")])
def test_a_button_that_a_feed_has_cut_off_is_not_under_the_point(
    monkeypatch: pytest.MonkeyPatch, kind: str, y: int, pressed: str
) -> None:
    original, names = Executor.step_text, iter("ghi")

    async def step_text(self, task: str, history: list[str]) -> str:
        text = await original(self, task, history)
        # A new row comes in on top after every screenshot.
        if name := next(names, None):
            await self.page.evaluate("name => add(name)", name)
        return text

    async def check(page, runner, answer, texts) -> None:
        assert await page.evaluate("pressed") == pressed
        assert ("SKIPPED" in texts[1]) == (not pressed)

    monkeypatch.setattr(Executor, "step_text", step_text)
    run_script(
        monkeypatch,
        [f"click 78 {y / 0.8:.0f}\n", "done"],
        check,
        FEED.replace("KIND", kind),
    )


SEATS = """<body style="margin:0"><style>text{font-size:16px}</style><svg id=plan width=900 height=600></svg><script>
window.pressed = ''; let rows = ['B', 'C', 'D'], cols = [1, 2, 3], note = '', free = '';
const draw = () => { plan.innerHTML = cols.map((c, x) => `<text x=${x * 100 + 215} y=20>${c}</text>`).join('') +
  rows.map((r, y) => `<text x=20 y=${y * 100 + 105}>${r}</text><text x=150 y=${y * 100 + 105}>${free}</text>` + cols.map((c, x) =>
    `<rect id=${r}${c} x=${x * 100 + 200} y=${y * 100 + 70} width=50 height=50 fill=#9cf />`).join('')).join('') +
  `<text x=600 y=205>${note}</text>` };
plan.onclick = e => { pressed += e.target.id };
draw()</script></body>"""


@pytest.mark.parametrize(
    "change,pressed",
    [
        # A seat is no control and all seats look alike; only the letter and the number beside them tell.
        ("rows.unshift('A')", ""),
        ("cols.unshift(0)", ""),
        ("rows.push('E')", "C2"),
        ("note = '12:01'", "C2"),
    ],
)
@pytest.mark.parametrize("y", [244, 265])
# Rows can all end in the same number of free seats, which then does not tell them apart.
@pytest.mark.parametrize("free", ["", "3"])
def test_a_shape_that_is_no_control_is_told_by_the_words_beside_it(
    monkeypatch: pytest.MonkeyPatch, change: str, pressed: str, y: int, free: str
) -> None:
    original = Executor.step_text

    async def step_text(self, task: str, history: list[str]) -> str:
        text = await original(self, task, history)
        if not history:
            # The model answers a screenshot taken before the change.
            await self.page.evaluate(f"() => {{ {change}; draw() }}")
        return text

    async def check(page, runner, answer, texts) -> None:
        assert await page.evaluate("pressed") == pressed
        assert ("SKIPPED" in texts[1]) == (not pressed)

    monkeypatch.setattr(Executor, "step_text", step_text)
    run_script(
        monkeypatch,
        [f"click 255 {y}\n", "done"],
        check,
        SEATS.replace("free = ''", f"free = '{free}'"),
    )


@pytest.mark.parametrize(
    "after,pressed",
    [
        # The page counts the seats taken, right above the next one.
        ("count.textContent = `Taken: ${taken}`", "B1C1D1"),
        # A row that is sold out goes away, or the next page of rows takes its place.
        ("rows.shift(); draw()", "B1"),
        ("rows = ['X', 'Y', 'Z']; draw()", "B1"),
    ],
)
def test_seats_taken_by_one_reply_are_not_skipped_for_the_count_they_change(
    monkeypatch: pytest.MonkeyPatch, after: str, pressed: str
) -> None:
    content = SEATS.replace(
        "pressed += e.target.id", f"pressed += e.target.id; taken++; {after}"
    )
    content = content.replace(
        "window.pressed = '';", "window.pressed = ''; let taken = 0;"
    )
    content = content.replace("y=20>", "y=-9>").replace(
        "<svg",
        "<p id=count style='position:absolute;margin:0;left:200px;top:20px'>Taken: 0</p><svg",
        1,
    )

    async def check(page, runner, answer, texts) -> None:
        assert await page.evaluate("pressed") == pressed
        assert ("SKIPPED" in texts[1]) == (pressed == "B1")

    reply = "click 175 119\nclick 175 244\nclick 175 369\n"
    run_script(monkeypatch, [reply, "done"], check, content)


CARDS = """<body style="margin:0"><style>.card{position:absolute;width:200px;height:60px}.card div{margin-left:20px;width:90px;height:30px}</style>
<div id=cards></div><script>window.pressed = ''; let names = ['Ada', 'Ben', 'Cleo', 'Dan', 'Eve', 'Finn'];
const draw = () => { cards.innerHTML = names.map((n, i) => `<div class=card style="left:${i % 3 * 200}px;top:${100 + (i / 3 | 0) * 60}px">` +
  `<span>${n}</span><div data-name=${n}>Delete</div></div>`).join('') };
cards.onclick = e => { if (e.target.dataset.name) { pressed += e.target.dataset.name + ' '; CHANGE } };
draw()</script></body>"""
SHEET = """if (!window.sheet) { sheet = document.createElement('div'); sheet.textContent = 'Please wait';
sheet.style.cssText = 'position:fixed;inset:0;background:#fff'; sheet.onclick = () => { pressed += 'sheet' }; document.body.append(sheet) }"""


@pytest.mark.parametrize(
    "change,pressed",
    [
        # Every card says Delete, and the cards above say it closer to the click than the card says its own name.
        ("names = names.filter(n => n !== 'Ada'); draw()", "Ada "),
        # The words are still in the page, under a sheet that the first click has opened.
        (SHEET, "Ada "),
        ("draw()", "Ada Eve "),
    ],
)
def test_a_second_click_beside_repeated_or_covered_words_is_checked_too(
    monkeypatch: pytest.MonkeyPatch, change: str, pressed: str
) -> None:
    async def check(page, runner, answer, texts) -> None:
        assert await page.evaluate("pressed") == pressed
        assert ("SKIPPED" in texts[1]) == (pressed == "Ada ")

    # Cards 1 and 5, on their Delete.
    reply = "click 51 168\nclick 207 242\n"
    run_script(monkeypatch, [reply, "done"], check, CARDS.replace("CHANGE", change))


def test_a_second_click_in_a_dense_grid_goes_by_the_name_of_its_own_card(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The name in the card below is closer in height to the click, and the longer name above reaches further towards it.
    dense = CARDS.replace(
        "['Ada', 'Ben', 'Cleo', 'Dan', 'Eve', 'Finn']",
        "['Ada', 'Beatrice', 'Cleo', 'Dan', 'Eve', 'Finn', 'Gus', 'Hal', 'Ivy']",
    )
    dense = dense.replace("(i / 3 | 0) * 60", "(i / 3 | 0) * 44")
    swap = "if (names[3] === 'Dan') { [names[3], names[4]] = ['Eve', 'Dan']; draw() }"

    async def check(page, runner, answer, texts) -> None:
        assert await page.evaluate("pressed") == "Ada "
        assert "SKIPPED" in texts[1]

    # Cards 1 and 5, on their Delete.
    reply = "click 31 160\nclick 188 225\n"
    run_script(monkeypatch, [reply, "done"], check, dense.replace("CHANGE", swap))


def test_reading_the_focus_does_not_wait_for_a_site_that_never_answers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def check(page, runner, answer, texts) -> None:
        async def never(route) -> None:
            await asyncio.Event().wait()

        await page.route("**/hung", never)
        await page.evaluate("() => { location.href = 'http://127.0.0.1/hung' }")
        await asyncio.sleep(0.3)
        assert await asyncio.wait_for(runner.focused(), timeout=5) is None
        assert await asyncio.wait_for(runner.laid_out(), timeout=5) is None

    run_script(monkeypatch, ["done"], check)


# A canvas that is redrawn on every frame, and a video that plays what it draws.
ANIMATED = """<body style="margin:0"><canvas width=1280 height=800 style="display:block"></canvas><script>
const c = document.querySelector("canvas"), g = c.getContext("2d");
(function draw() { for (let x = 0; x < 1280; x += 40) for (let y = 0; y < 800; y += 40) {
g.fillStyle = Math.random() < .5 ? "#000" : "#fff"; g.fillRect(x, y, 40, 40) } requestAnimationFrame(draw) })();
if (VIDEO) { const v = document.createElement("video"); v.muted = v.autoplay = true; v.srcObject = c.captureStream();
v.style = "position:absolute;left:0;top:0;width:1280px;height:800px"; document.body.append(v) }
for (const e of document.querySelectorAll("canvas,video"))
e.onclick = () => window.clicks = (window.clicks || 0) + 1;</script></body>"""


@pytest.mark.parametrize("video", ["false", "true"])
def test_a_click_on_a_playing_video_or_an_animated_canvas_gets_through(
    monkeypatch: pytest.MonkeyPatch, video: str
) -> None:
    async def check(page, runner, answer, texts) -> None:
        assert await page.evaluate("window.clicks || 0") == 1
        assert [text.count("SKIPPED") for text in texts[:3]] == [0, 1, 0]

    gives_up(monkeypatch)
    content = ANIMATED.replace("VIDEO", video)
    script = ["click 500 500\n"] * 2 + ["done"]
    run_script(monkeypatch, script, check, content, reply_s=0.1)


# Drawn over a still canvas or video, which fills the page and takes no part in the click.
OVER_PICTURE = """<body style="margin:0"><PICTURE width=1280 height=800 style="display:block"></PICTURE>
<TAG style="position:absolute;left:100px;top:100px;width:200px;height:80px;background:#fee"
onclick="window.clicks=(window.clicks||0)+1"></TAG></body>"""


@pytest.mark.parametrize("picture", ["canvas", "video"])
@pytest.mark.parametrize("tag", ["div", "img", "div role=menuitem"])
def test_what_is_drawn_over_a_canvas_or_a_video_is_clicked(
    monkeypatch: pytest.MonkeyPatch, picture: str, tag: str
) -> None:
    async def check(page, runner, answer, texts) -> None:
        assert await page.evaluate("window.clicks || 0") == 1
        assert "SKIPPED" not in texts[1]

    content = (
        OVER_PICTURE.replace("PICTURE", picture)
        .replace("</TAG>", f"</{tag.split()[0]}>")
        .replace("TAG", tag)
    )
    run_script(monkeypatch, ["click 156 175\n", "done"], check, content)


# Drawn over the right end of a field: an icon that shows the password, a suggestion.
OVER_FIELD = """<body style="margin:0"><FIELD style="position:absolute;left:100px;top:100px;width:400px;height:60px"></FIELD>
<COVER id=cover style="position:absolute;left:440px;top:110px;width:40px;height:40px;background:#fee;list-style:none"
onclick="window.clicks=(window.clicks||0)+1"></COVER></body>"""


@pytest.mark.parametrize("late", [False, True], ids=["seen", "appeared"])
@pytest.mark.parametrize(
    "field, cover", [("input", "span"), ("textarea", "li"), ("button", "span")]
)
def test_what_covers_part_of_a_control_is_clicked_only_if_it_was_seen(
    monkeypatch: pytest.MonkeyPatch, field: str, cover: str, late: bool
) -> None:
    async def check(page, runner, answer, texts) -> None:
        # What appeared after the screenshot is skipped once and clicked when it has been seen.
        assert ("SKIPPED" in texts[1]) is late
        assert await page.evaluate("window.clicks || 0") == 1

    content = OVER_FIELD.replace("FIELD", field).replace("COVER", cover)
    if late:
        content += "<script>cover.hidden=true;cover.style.display='none';setTimeout(()=>cover.style.display='block',400)</script>"
    script = ["click 359 162\n"] * (2 if late else 1) + ["done"]
    run_script(monkeypatch, script, check, content, reply_s=0.8 if late else 0)


@pytest.mark.parametrize(
    "cover",
    [
        '<a href="javascript:void(0)" ONCLICK><img style="ICON"></a>',
        '<label for=other ONCLICK><i style="ICON"></i></label><input type=checkbox id=other style="position:absolute;top:400px">',
        '<button style="width:4px;height:4px;padding:0;border:0" ONCLICK><i style="ICON"></i></button>',
    ],
    ids=["link", "label", "button"],
)
def test_an_icon_that_sticks_out_of_its_control_is_clicked(
    monkeypatch: pytest.MonkeyPatch, cover: str
) -> None:
    async def check(page, runner, answer, texts) -> None:
        assert "SKIPPED" not in texts[1]
        assert await page.evaluate("window.clicks || 0") == 1

    content = """<body style="margin:0"><input style="position:absolute;left:100px;top:100px;width:400px;height:60px">
<div style="position:absolute;left:440px;top:110px;font-size:4px;line-height:4px">COVER</div></body>"""
    icon = "position:absolute;left:0;top:0;width:40px;height:40px;background:#fee"
    content = content.replace("COVER", cover).replace("ICON", icon)
    content = content.replace("ONCLICK", 'onclick="window.clicks=(window.clicks||0)+1"')
    run_script(monkeypatch, ["click 359 175\n", "done"], check, content)


BOX = "position:absolute;left:100px;top:100px;width:200px;height:60px"
CLICKED = 'onclick="window.clicks=(window.clicks||0)+1"'
# A row whose text, well above the point, changes; what the row holds besides takes the place of BESIDES.
CHAT = """<ul style="margin:0;padding:0"><li style="position:relative;height:300px;list-style:none">
<p id=t style="margin:0 0 0 160px;font-size:18px">Stop is</p>BESIDES</li></ul>"""
GROWS = "n => { t.textContent += [' a', ' word', ' here'][n - 1] }"
PLAIN = f'<div style="{BOX};line-height:60px" {CLICKED}>Stop</div>'


@pytest.mark.parametrize(
    "content, change, clicked",
    [
        (
            f'<div style="{BOX}" {CLICKED}>Stop</div><p id=t style="position:absolute;left:205px;top:110px;margin:0;font-size:30px">000</p>',
            "n => { t.textContent = '888'.slice(n - 1) + '111' }",
            True,
        ),
        (
            f'<table style="{BOX}"><tr {CLICKED}><td id=t style="font-size:40px;text-align:center">$10</table>',
            "n => { t.textContent = '$' + ['88', '11', '74'][n - 1] }",
            True,
        ),
        (
            f'<canvas id=t style="{BOX}"></canvas><div style="{BOX}" {CLICKED}></div>',
            "n => { const c = t.getContext('2d'); c.fillStyle = ['red', 'lime', 'blue'][n % 3]; c.fillRect(0, 0, 999, 999) }",
            True,
        ),
        # The row shows another item each time: its plain Delete is that item's.
        (
            f'<ul><li style="{BOX}"><b id=t style="font-size:30px">first row</b> <div {CLICKED} style="position:absolute;inset:0">Delete</div></li></ul>',
            "n => { t.textContent = ['WWWWWWW', 'iiiiiii iiii', 'MMMMMMM'][n - 1] }",
            False,
        ),
        # The rows move up each time: another plain Delete is under the point.
        (
            f'<div id=t style="position:absolute;left:100px;top:100px">'
            + "".join(
                f'<div style="display:flex;height:60px"><div {CLICKED} style="width:110px">Delete</div>'
                f'<b style="font-size:40px">{name}</b></div>'
                for name in ("WWW", "iii", "MMM", "...", "XXX")
            )
            + "</div>",
            "() => { t.firstElementChild.remove() }",
            False,
        ),
        # An opacity of 0 is how a page lays a click target over a canvas, too.
        (
            f'<canvas id=t style="{BOX}"></canvas><div style="{BOX};opacity:0" {CLICKED}>Play</div>',
            "n => { const c = t.getContext('2d'); c.fillStyle = ['red', 'lime', 'blue'][n % 3]; c.fillRect(0, 0, 999, 999) }",
            True,
        ),
        # A dialog that was there but hidden opens over Save after the skip: the click would press its Log out.
        *(
            (
                f'<button style="{BOX}">Save</button><p id=t style="position:absolute;left:205px;top:110px;margin:0;font-size:30px">000</p>'
                f'<div id=d style="position:absolute;inset:0;{hidden}"><div style="{BOX}" {CLICKED}>Log out</div></div>',
                "n => { n === 1 ? t.textContent = '888' : d.style.cssText = 'position:absolute;inset:0;background:white' }",
                False,
            )
            for hidden in ("visibility:hidden", "opacity:0;pointer-events:none")
        ),
        # A reply is still being written above a Stop that is no control.
        (
            f'<p id=t style="position:absolute;left:100px;top:70px;margin:0;font-size:20px">The</p><div style="{BOX}" {CLICKED}>Stop</div>',
            "n => { t.textContent += ' answer is long'.split(' ', 4)[n] || '' }",
            True,
        ),
        # The reply is in the row of the Stop, which can be a picture, hold an icon or have more text after it.
        *(
            (CHAT.replace("BESIDES", besides), GROWS, True)
            for besides in (
                PLAIN + '<i style="position:absolute;left:900px;top:0">Copy</i>',
                f'<img style="{BOX}" {CLICKED}>',
                PLAIN.replace("Stop", "<svg width=200 height=60></svg>Stop"),
            )
        ),
        # The row shows another item each time, too far from the point for the pixels to tell.
        (
            CHAT.replace("BESIDES", PLAIN),
            "n => { t.textContent = ['Invoice', 'Lunch', 'Trip'][n - 1] }",
            False,
        ),
        # Without a control in it, a frame or a shadow root is like a video: known by its place.
        (
            f'<div style="{BOX}" {CLICKED}><iframe id=t style="border:0;width:200px;height:60px"></iframe></div>',
            "n => { t.contentDocument.body.innerHTML = '<p style=font-size:30px;margin:0 onclick=parent.clicks=1>' + 'WiM'[n - 1].repeat(5) }",
            True,
        ),
        # A button in it is read, as one outside is: it says something else each time.
        (
            f'<div style="{BOX}" {CLICKED}><iframe id=t style="border:0;width:200px;height:60px"></iframe></div>',
            "n => { t.contentDocument.body.innerHTML = '<button style=font-size:30px;width:100% onclick=parent.clicks=1>' + 'WiM'[n - 1].repeat(5) }",
            False,
        ),
        (
            f'<div style="{BOX}" {CLICKED}><div id=t></div></div>',
            "n => { (t.shadowRoot || t.attachShadow({mode: 'open'})).innerHTML = '<b style=font-size:50px>' + 'WiM'[n - 1].repeat(5) }",
            True,
        ),
        # Another frame or component is under the point each time.
        (
            '<div id=t style="position:absolute;left:100px;top:100px">'
            + "".join(
                f'<div {CLICKED}><iframe srcdoc="<body style=background:{color} onclick=parent.clicks=1>" '
                'style="display:block;border:0;width:200px;height:60px"></iframe></div>'
                for color in ("red", "lime", "blue", "gold", "pink")
            )
            + "</div>",
            "() => { t.firstElementChild.remove() }",
            False,
        ),
        (
            f'<iframe id=t style="{BOX};border:0" onload="this.contentDocument.onclick = () => {{ window.clicks = 1 }}"></iframe>',
            "n => { t.src = 'about:blank?' + 'abc'[n - 1]; t.style.background = ['red', 'lime', 'blue'][n - 1] }",
            False,
        ),
        (
            f'<img id=t style="{BOX}" {CLICKED}>',
            """async n => { t.src = "data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' width='9' height='9'><rect width='9' height='9' fill='"
            + ['red', 'lime', 'blue'][n - 1] + "'/></svg>"; await t.decode() }""",
            False,
        ),
    ],
    ids=[
        "stopwatch",
        "price",
        "canvas",
        "another-item",
        "moved-up",
        "transparent",
        "hidden-dialog",
        "faded-dialog",
        "reply-above",
        "reply-in-the-row",
        "reply-beside-a-picture",
        "reply-beside-an-icon",
        "another-item-far-away",
        "frame",
        "button-in-a-frame",
        "shadow",
        "another-frame",
        "frame-of-another-page",
        "picture",
    ],
)
def test_what_is_not_a_control_is_clicked_on_the_look_after_a_skip(
    monkeypatch: pytest.MonkeyPatch, content: str, change: str, clicked: bool
) -> None:
    original, looks = Executor.step_text, 0

    async def step_text(self, task: str, history: list[str]) -> str:
        nonlocal looks
        text = await original(self, task, history)
        looks += 1
        # The page changes beside or under the point after every screenshot.
        if looks <= 3:
            await self.page.evaluate(change, looks)
        return text

    async def check(page, runner, answer, texts) -> None:
        assert "SKIPPED" in texts[1]
        assert await page.evaluate("window.clicks || 0") == clicked

    monkeypatch.setattr(Executor, "step_text", step_text)
    run_script(monkeypatch, ["click 156 162\n"] * 2 + ["done"], check, content)


# A button component: the button is in its shadow root, its label in the page and only shown in its slot.
SLOTTED = f"""<ul style="margin:0"><li style="{BOX};list-style:none"><x-btn id=t>Accept</x-btn><b id=who>Ann</b></li></ul><script>
customElements.define('x-btn', class extends HTMLElement {{ connectedCallback() {{
  this.attachShadow({{mode: 'open'}}).innerHTML = '<button style="width:110px;height:60px" onclick="window.clicks = 1">INSIDE</button>' }} }})
</script>"""


@pytest.mark.parametrize(
    "inside",
    [
        "<slot></slot>",
        "<span><slot></slot></span>",
        "<slot>Button</slot>",
        "<x-label><slot></slot></x-label>",
    ],
)
@pytest.mark.parametrize(
    "change,clicked",
    [
        ("n => { t.textContent = ['Decline', 'Unfollow', 'Block'][n - 1] }", False),
        ("n => { who.textContent = ['Bob', 'Cleo', 'Dan'][n - 1] }", False),
        ("n => { if (n === 1) t.textContent = 'Decline' }", True),
    ],
    ids=["another-label", "another-row", "same-label"],
)
def test_a_button_component_is_known_by_the_label_in_its_slot(
    monkeypatch: pytest.MonkeyPatch, inside: str, change: str, clicked: bool
) -> None:
    original, looks = Executor.step_text, 0

    async def step_text(self, task: str, history: list[str]) -> str:
        nonlocal looks
        text = await original(self, task, history)
        looks += 1
        if looks <= 3:
            await self.page.evaluate(change, looks)
        return text

    async def check(page, runner, answer, texts) -> None:
        assert "SKIPPED" in texts[1]
        assert await page.evaluate("window.clicks || 0") == clicked

    monkeypatch.setattr(Executor, "step_text", step_text)
    run_script(
        monkeypatch,
        ["click 120 162\n"] * 2 + ["done"],
        check,
        SLOTTED.replace("INSIDE", inside),
    )


def test_only_typing_waits_for_the_focus(monkeypatch: pytest.MonkeyPatch) -> None:
    original, reads = Executor.focused, 0

    async def focused(self):
        nonlocal reads
        reads += 1
        # The page that the click is leaving does not answer.
        return await (asyncio.sleep(60) if reads == 2 else original(self))

    async def check(page, runner, answer, texts) -> None:
        assert await page.evaluate("window.clicks || 0") == 1
        assert len(texts) == 2 and runner.focus_read.done()

    monkeypatch.setattr(Executor, "focused", focused)
    run_script(
        monkeypatch, ["click 500 500\n", "done"], check, BUTTON.format(label="Save")
    )


@pytest.mark.parametrize(
    "pixels,note",
    [
        # A counter that goes from 0 to 1 beside a button, as on a real 1280 px screenshot.
        ((7, 6), "SMALL CHANGE: this changed only the area from 207 208 to 213 216"),
        # The smallest change of a digit, 5 to 6.
        ((2, 11), "SMALL CHANGE"),
        # A menu bar indicator that fades, as in a run where the click missed.
        ((3, 6), "NO EFFECT"),
        ((0, 0), "NO EFFECT"),
        ((800, 500), ""),
    ],
)
def test_a_counter_that_changes_is_not_said_to_have_had_no_effect(
    pixels: tuple[int, int], note: str
) -> None:
    def sample(draw: bool) -> screen.ScreenSample:
        image, data = Image.new("L", (1280, 720), "white"), io.BytesIO()
        if draw:
            image.paste("black", (266, 150, 266 + pixels[0], 150 + pixels[1]))
        image.save(data, "PNG")
        return screen.ScreenSample(data.getvalue() + bytes([draw]))

    seen = screen.no_effect(sample(True), sample(False), ["click 160 215 Green"])
    assert seen.startswith(note) and bool(seen) == bool(note)
    # After a wait the same small changes say that something did happen.
    waited = screen.no_effect(sample(True), sample(False), ["wait"])
    assert waited == (screen.WAITED_NOTE if note == "NO EFFECT" else "")


@pytest.mark.parametrize("image_format", ["PNG", "JPEG"])
def test_screen_change_detects_equal_luminance_colors(image_format: str) -> None:
    """A status indicator that changes color was reported as having no effect."""

    def sample(box_color: tuple[int, int, int], size: int) -> screen.ScreenSample:
        image = Image.new("RGB", (1280, 720), "white")
        image.paste(box_color, (266, 150, 266 + size, 150 + size))
        buffer = io.BytesIO()
        image.save(buffer, image_format, quality=70)
        return screen.ScreenSample(buffer.getvalue())

    red, green = (255, 0, 0), (0, 130, 0)
    before, after = sample(red, 10), sample(green, 10)
    assert screen.looks_same(before, after)
    assert screen.classify_wait_change(before, after) is screen.VisualChange.UNCHANGED
    changed_area = screen.small_change(before, after, pixels=True)
    if image_format == "PNG":
        assert changed_area == "266 150 to 276 160"
    else:
        assert changed_area
    assert screen.no_effect(after, before, ["click 210 215 Status"]).startswith(
        "SMALL CHANGE"
    )
    assert screen.no_effect(after, before, ["wait"]) == ""
    assert (
        screen.no_effect(sample(green, 300), sample(red, 300), ["click 210 215 Status"])
        == ""
    )
    assert screen.no_effect(after, after, ["click 210 215 Status"]).startswith(
        "NO EFFECT"
    )


def test_color_noise_does_not_hide_an_unchanged_screen() -> None:
    def sample(color: tuple[int, int, int]) -> screen.ScreenSample:
        buffer = io.BytesIO()
        Image.new("RGB", (128, 80), color).save(buffer, "PNG")
        return screen.ScreenSample(buffer.getvalue())

    before, after = sample((128, 128, 128)), sample((130, 127, 128))
    assert screen.no_effect(after, before, ["click 210 215 Status"]).startswith(
        "NO EFFECT"
    )


@pytest.mark.parametrize("wanted", [8, 99])
def test_a_dead_button_beside_a_clock_is_stuck_but_a_counter_is_not(
    monkeypatch: pytest.MonkeyPatch, wanted: int
) -> None:
    html = """<button style="position:absolute;left:40%;top:40%">Add</button><b id=clock>0</b>
    <script>window.clicks = 0; onclick = () => clicks++
    let n = 0; setInterval(() => clock.textContent = ++n % 10, 100)</script>"""

    async def check(page, runner, answer, texts) -> None:
        clicks = await page.evaluate("clicks")
        stuck = wanted > screen.SMALL_CHANGE_REPEATS
        assert clicks == (screen.SMALL_CHANGE_REPEATS if stuck else wanted)
        assert ("changed little" in events[-1]["answer"]) == stuck

    events: list[dict] = []
    replies = ["click 420 420 Add"] * wanted + ["done"]
    run_script(monkeypatch, replies, check, html, events=events)


@pytest.mark.parametrize(
    "turn,counts,rounds",
    [
        ("click 420 420 Add\nwait", False, 3),
        # A digit is too small a change for the note after a wait, but the clicks work.
        ("click 420 420 Add\nwait", True, 6),
        # Waiting for an opponent is not a loop.
        ("wait", False, 6),
    ],
)
def test_a_dead_click_followed_by_a_wait_is_stuck(
    monkeypatch: pytest.MonkeyPatch, turn: str, counts: bool, rounds: int
) -> None:
    html = f"""<p style="position:absolute;left:40%;top:36%">Add</p><b id=count>0</b>
    <script>window.clicks = 0; onclick = () => {{ clicks++; if ({str(counts).lower()}) count.textContent = clicks }}</script>"""

    async def still(self) -> None:
        pass

    async def check(page, runner, answer, texts) -> None:
        assert (
            len([m for m in runner.metrics if m.action["action"] == "wait"]) == rounds
        )
        assert (events[-1].get("status") == "stuck") == (rounds == 3)
        if rounds == 3:
            assert events[-1]["answer"] == "Stuck: 'click 420 420 Add' has no effect."

    events: list[dict] = []
    monkeypatch.setattr(Executor, "wait_still", still)
    run_script(
        monkeypatch,
        [turn] * 6 + ["done"],
        check,
        html,
        events=events,
        settle_s=executor_browser.SETTLE_S,
    )


def test_a_dead_button_is_stuck_while_text_out_of_view_ticks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    html = """<p style="position:absolute;left:40%;top:36%">Add</p><b id=clock style="position:absolute;top:3000px">0</b>
    <script>window.clicks = 0; onclick = () => clicks++
    let n = 0; setInterval(() => clock.textContent = ++n, 50)</script>"""

    async def check(page, runner, answer, texts) -> None:
        assert await page.evaluate("clicks") == 3
        assert "NEW ON THE PAGE" in texts[-1]
        assert events[-1]["status"] == "stuck"

    events: list[dict] = []
    run_script(
        monkeypatch,
        ["click 420 420 Add"] * 9 + ["done"],
        check,
        html,
        events=events,
        reply_s=0.1,
    )


@pytest.mark.parametrize("wanted", [6, 16])
def test_scrolling_until_the_page_changes_is_not_stuck(
    monkeypatch: pytest.MonkeyPatch, wanted: int
) -> None:
    """Three scrolls without effect ended a task that waited for a guest to knock."""
    html = """<h1 id=guest></h1>
    <script>setTimeout(() => guest.textContent = "Grace is waiting", 2000)</script>"""

    async def check(page, runner, answer, texts) -> None:
        assert answer == "Grace is here"
        assert any("NO EFFECT" in text for text in texts)
        assert await page.locator("#guest").inner_text() == "Grace is waiting"

    replies = ["scroll 1"] * wanted + ["done Grace is here"]
    run_script(monkeypatch, replies, check, html, reply_s=2.5 / wanted)


def test_scrolling_on_a_page_that_stays_the_same_is_stuck_after_a_while(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def check(page, runner, answer, texts) -> None:
        assert 3 < len(runner.metrics) < 30
        assert events[-1]["status"] == "stuck"
        assert events[-1]["answer"] == "Stuck: 'scroll 1' has no effect."

    events: list[dict] = []
    monkeypatch.setattr("gateway.executor.executor.SCROLL_WAIT_S", 1.5)
    replies = ["scroll 1"] * 30
    run_script(monkeypatch, replies, check, "<p>Hi", reply_s=0.25, events=events)


def test_a_skipped_action_is_not_said_to_have_had_no_effect() -> None:
    data = io.BytesIO()
    Image.new("RGB", (64, 40)).save(data, "PNG")
    sample = screen.ScreenSample(data.getvalue())
    assert "NO EFFECT" in screen.no_effect(sample, sample, ["click 1 1"])
    skipped = "SKIPPED: the screen changed before click, so it was not done"
    assert screen.no_effect(sample, sample, [skipped]) == ""


@pytest.mark.parametrize(
    "line,expected",
    [
        ("click 300, 324 Reply", ("click", 300, 324, "Reply")),
        ("click 309,180 Reply, all", ("click", 309, 180, "Reply, all")),
        ("double 5 6", ("double_click", 5, 6, "")),
        ("select 10, 20 Paris, Texas", ("select", 10, 20, "Paris, Texas")),
    ],
)
def test_a_comma_between_coordinates_is_read(line: str, expected: tuple) -> None:
    action = executor_actions.parse_action(line)
    name = action["option" if action["action"] == "select" else "element"]
    assert (action["action"], action["x"], action["y"], name) == expected


@pytest.mark.parametrize(
    "line,spaced",
    [
        ("drag 100, 200 300, 400 Card, blue", "drag 100 200 300 400 Card, blue"),
        ("drag 100,200 to 300,400", "drag 100 200 300 400"),
        ("drag 100, 200, 300, 400 Card", "drag 100 200 300 400 Card"),
        ("drag #2 to 800, 500", "drag #2 800 500"),
    ],
)
def test_a_comma_between_drag_coordinates_is_read(line: str, spaced: str) -> None:
    assert executor_actions.is_command(line)
    assert executor_actions.parse_action(line) == executor_actions.parse_action(spaced)


@pytest.mark.parametrize(
    "line,option", [("select 10 20 ,foo", ",foo"), ("select 10, 20 , ", ",")]
)
def test_a_comma_after_the_coordinates_belongs_to_the_option(
    line: str, option: str
) -> None:
    assert executor_actions.parse_action(line)["option"] == option


@pytest.mark.parametrize(
    "line",
    [
        # One number with a thousands comma, or two coordinates: nothing in the line tells.
        "click 1,000 500",
        "click 10 1,000 Save",
        "click 1,280",
        "double 1,000 500 Save",
        "select 1,000 500 Large",
        "click 10,",
        "click ,10 20",
        "click 10,,20",
        "select 10, 20",
        "drag 1,000 500 300 400",
        "drag 500 500 1,000 400",
        "drag #2 1,000 500",
    ],
)
def test_a_line_whose_coordinates_can_be_read_two_ways_is_not_a_command(
    line: str,
) -> None:
    with pytest.raises(ValueError):
        executor_actions.parse_action(line)


FIELDS = """<body style="margin:0"><textarea style="position:absolute;left:0;top:0;width:1280px;height:200px"></textarea>
<div contenteditable style="position:absolute;left:0;top:200px;width:1280px;height:200px"></div>
<input style="position:absolute;left:0;top:400px;width:1280px;height:200px">
<script>window.enters = 0; onkeydown = e => { if (e.key === "Enter") window.enters++; }</script></body>"""
READ_FIELDS = (
    "[document.querySelector('textarea').value,"
    "document.querySelector('[contenteditable]').innerText.replace(/\\n+/g,'\\n').trim(),"
    "document.querySelector('input').value,window.enters]"
)


@pytest.mark.parametrize("y,field", [(125, 0), (375, 1)])
@pytest.mark.parametrize("fence", ["", "```\n"])
def test_a_text_of_several_lines_is_typed_whole(
    monkeypatch: pytest.MonkeyPatch, y: int, field: int, fence: str
) -> None:
    async def check(page, runner, answer, texts) -> None:
        values = await page.evaluate(READ_FIELDS)
        assert values[field].replace("\n\n", "\n") == "Dear Ada,\nSee you.\nBob"
        # In a chat box a pressed Enter would send the message, and nobody would have been asked.
        assert values[3] == 0

    reply = f"{fence}click 500 {y} Body\ntype Dear Ada,\n\nSee you.\nBob\n{fence}"
    run_script(monkeypatch, [reply, "done"], check, FIELDS)


@pytest.mark.parametrize("first", ["type Wednesday", 'type_json "Wednesday"'])
def test_look_again_before_a_second_type_in_the_same_reply(
    monkeypatch: pytest.MonkeyPatch, first: str
) -> None:
    """The replacement overwrote the search term before the model could select the other field."""

    async def check(
        page: Page, runner: Executor, answer: str | None, texts: list[str]
    ) -> None:
        assert "Wednesday" in texts[1] and "Friday" not in texts[1]
        values = await page.evaluate(READ_FIELDS)
        assert values[0] == "Wednesday"
        assert values[2] == "Friday"

    replies = [
        f"click 500 125 Find\n{first}\ntype Friday",
        "click 500 625 Replace\ntype Friday",
        "done",
    ]
    run_script(monkeypatch, replies, check, FIELDS)


@pytest.mark.parametrize(
    ("first", "second", "expected_second"),
    [
        (
            "type Wednesday",
            "type Friday is the release day, so please send the notes by Thursday.",
            "Friday is the release day, so please send the notes by Thursday.",
        ),
        (
            'type_json "Wednesday"',
            'type_json "Friday is the release day, so please send the notes by Thursday."',
            "Friday is the release day, so please send the notes by Thursday.",
        ),
        ("append Wednesday", "type Friday", "Friday"),
        ('append_json "Wednesday"', 'type_json "Friday"', "Friday"),
    ],
)
def test_look_again_before_a_streamed_or_post_append_type(
    monkeypatch: pytest.MonkeyPatch, first: str, second: str, expected_second: str
) -> None:
    """The first part of a streamed second type, or a type after append, must not overwrite the first field."""
    replies = [
        f"click 500 125 Find\n{first}\n{second}\n",
        f"click 500 625 Replace\n{second}\n",
        "done",
    ]
    texts: list[str] = []

    async def deltas(self, client, image: str, text: str):
        texts.append(text)
        reply = replies[len(texts) - 1]
        for start in range(0, len(reply), 8):
            yield reply[start : start + 8]

    monkeypatch.setattr(Executor, "deltas", deltas)
    monkeypatch.setattr(executor_browser, "SETTLE_S", 0)
    monkeypatch.setattr(executor_browser, "DRAFT_STEPS", False)

    async def run() -> None:
        async with async_playwright() as playwright:
            try:
                browser = await playwright.chromium.launch()
            except Exception as exc:
                pytest.skip(f"no Chromium for Playwright: {exc}")
            page = await browser.new_page(viewport=options.VIEWPORT)
            await page.set_content(FIELDS)
            runner = Executor(
                "", "local", Tabs([page]), AsyncMock(), AsyncMock(return_value=True)
            )
            runner.may_act.set()
            try:
                await asyncio.wait_for(runner.run("request"), timeout=30)
                assert "Wednesday" in texts[1] and "Friday" not in texts[1]
                values = await page.evaluate(READ_FIELDS)
                assert values[0] == "Wednesday"
                assert values[2] == expected_second
            finally:
                await browser.close()

    asyncio.run(run())


@pytest.mark.parametrize(
    ("lines", "enable_notes"),
    [
        ("`type Wednesday`\ntype Friday", False),
        ("`append Wednesday`\ntype Friday", False),
        ("type Wednesday\nprogress Moving to Replace\ntype Friday", False),
        ('type_json "Wednesday"\nnote Wednesday entered\ntype Friday', True),
    ],
    ids=[
        "backtick_type",
        "backtick_append",
        "intervening_progress",
        "intervening_note",
    ],
)
def test_look_again_after_backtick_wrapped_or_non_focus_lines(
    monkeypatch: pytest.MonkeyPatch, lines: str, enable_notes: bool
) -> None:
    """Backtick-wrapped typing and intervening progress or note lines must not bypass the consecutive-type guard."""
    if enable_notes:
        monkeypatch.setattr(executor_actions, "NOTES", True)

    async def check(
        page: Page, runner: Executor, answer: str | None, texts: list[str]
    ) -> None:
        assert "Wednesday" in texts[1] and "Friday" not in texts[1]
        values = await page.evaluate(READ_FIELDS)
        assert values[0] == "Wednesday"
        assert values[2] == "Friday"

    replies = [
        f"click 500 125 Find\n{lines}",
        "click 500 625 Replace\ntype Friday",
        "done",
    ]
    run_script(monkeypatch, replies, check, FIELDS)


def test_focus_change_after_progress_still_allows_second_type_in_same_reply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A click after an intervening progress line still moves focus and lets the next type run."""

    async def check(
        page: Page, runner: Executor, answer: str | None, texts: list[str]
    ) -> None:
        assert len(texts) == 2
        values = await page.evaluate(READ_FIELDS)
        assert values[0] == "Wednesday"
        assert values[2] == "Friday"

    replies = [
        "click 500 125 Find\ntype Wednesday\nprogress Moving to Replace\nclick 500 625 Replace\ntype Friday",
        "done",
    ]
    run_script(monkeypatch, replies, check, FIELDS)


def test_the_command_after_a_text_of_several_lines_still_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def check(page, runner, answer, texts) -> None:
        values = await page.evaluate(READ_FIELDS)
        assert values[0] == "one\ntwo\nthree\nfour"
        assert values[2] == "Bob"

    reply = "click 500 125 Body\ntype one\ntwo\nappend \nthree\nfour\nclick 500 625 Name\ntype Bob"
    run_script(monkeypatch, [reply, "done"], check, FIELDS)


def test_enter_settles_before_the_next_screenshot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Submitting a search could show the old input to the model again."""
    settle = AsyncMock(return_value=None)
    screenshot = Executor.screenshot
    frames: list[tuple[int, int]] = []

    async def capture(self: Executor) -> bytes:
        frames.append((await self.page.evaluate("window.enters"), settle.await_count))
        return await screenshot(self)

    async def check(page, runner, answer, texts) -> None:
        # The later lines of a reply take a screenshot of their own before they act.
        assert [frame for frame in frames if frame[0]] == [(1, 1)]
        assert settle.await_args.args[3] is None  # clicked_at

    monkeypatch.setattr(Executor, "settle", settle)
    monkeypatch.setattr(Executor, "screenshot", capture)
    reply = "click 500 625 Name\ntype Ada\nenter\n"
    run_script(monkeypatch, [reply, "done"], check, FIELDS)


@pytest.mark.parametrize("press", ["enter", "key Enter"])
def test_key_enter_ends_the_step_and_settles_like_enter(
    monkeypatch: pytest.MonkeyPatch, press: str
) -> None:
    """The lines after Enter were planned on a screenshot the key press may have replaced."""
    settle = AsyncMock(return_value=None)
    screenshot = Executor.screenshot
    frames: list[tuple[int, int]] = []

    async def capture(self: Executor) -> bytes:
        frames.append((await self.page.evaluate("window.enters"), settle.await_count))
        return await screenshot(self)

    async def check(page, runner, answer, texts) -> None:
        values = await page.evaluate(READ_FIELDS)
        assert (values[0], values[2], values[3]) == ("", "Ada", 1)
        assert [frame for frame in frames if frame[0]] == [(1, 1)]
        assert "click 500 125 Body" not in texts[1]

    monkeypatch.setattr(Executor, "settle", settle)
    monkeypatch.setattr(Executor, "screenshot", capture)
    reply = f"click 500 625 Name\ntype Ada\n{press}\nclick 500 125 Body\ntype Late\n"
    run_script(monkeypatch, [reply, "done"], check, FIELDS)


def test_a_text_of_several_lines_does_not_press_enter_in_a_one_line_field(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def check(page, runner, answer, texts) -> None:
        values = await page.evaluate(READ_FIELDS)
        assert values[2].split() == ["Ada", "Bob"]
        assert values[3] == 0

    run_script(
        monkeypatch, ["click 500 625 Name\ntype Ada\nBob\n", "done"], check, FIELDS
    )


@pytest.mark.parametrize(
    "reply,left",
    [
        ("append \nBest, Bob\n", "old draft\nBest, Bob"),
        ("append\n\nBest, Bob\n", "old draft\n\nBest, Bob"),
        ("type\nBest, Bob\n", "Best, Bob"),
    ],
)
def test_a_text_that_starts_on_the_next_line_does_not_send_the_draft(
    monkeypatch: pytest.MonkeyPatch, reply: str, left: str
) -> None:
    async def check(page, runner, answer, texts) -> None:
        values = await page.evaluate(READ_FIELDS)
        assert (values[0], values[3]) == (left, 0)

    page = FIELDS.replace("></textarea>", ">old draft</textarea>")
    run_script(monkeypatch, [f"click 500 125 Body\n{reply}", "done"], check, page)


def test_an_explanation_after_the_closing_fence_is_not_typed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def check(page, runner, answer, texts) -> None:
        assert (await page.evaluate(READ_FIELDS))[0] == "one\ntwo"

    reply = "```\nclick 500 125 Body\ntype one\ntwo\n```\nThis fills in the body."
    run_script(monkeypatch, [reply, "done"], check, FIELDS)


@pytest.mark.parametrize(
    "content,note",
    [
        ("<textarea autofocus style='opacity:0'></textarea>", "NO EFFECT"),
        ("Nothing to type into", "nothing was typed"),
    ],
)
def test_an_indented_text_without_effect_still_counts_as_stuck(
    monkeypatch: pytest.MonkeyPatch, content: str, note: str
) -> None:
    async def check(page, runner, answer, texts) -> None:
        assert note in texts[-1] and len(texts) < 6

    replies = ["type def f():\n    return 1"] * 8
    run_script(monkeypatch, replies, check, f"<body>{content}</body>")


@pytest.mark.parametrize("after, marked", [("done", True), ("enter\n", False)])
def test_click_mark_stays_until_the_next_action(
    monkeypatch: pytest.MonkeyPatch, after: str, marked: bool
) -> None:
    monkeypatch.setattr(executor_browser, "CLICK_MARK", True)

    async def check(page, runner, answer, texts) -> None:
        assert await page.title() == "pricing"
        assert (
            await page.evaluate("!!document.getElementById('__sglive_mark')") is marked
        )

    run_script(monkeypatch, ["click 80 30 Pricing link\n", after, "done"], check)


@pytest.mark.parametrize("rounds,changed", [(2, False), (3, False), (3, True)])
@pytest.mark.parametrize("repeat", [False, True])
def test_review_counts_only_dispatched_rounds(monkeypatch, repeat, rounds, changed):
    """Holding a proposal must not duplicate feedback or reset the dispatched count."""
    monkeypatch.setattr(executor, "CLICK_SEQUENCE_HINT", True)
    monkeypatch.setattr(executor, "REVIEW_REPEAT", True)
    pair = "click 250 500 A\nclick 750 500 B\n"
    html = "<script>window.n = 0; document.onclick = () => document.title = String(++n)</script>"

    if changed:
        html += "<script>document.addEventListener('click', () => document.body.style.background='blue')</script>"

    async def check(page, runner, answer, texts):
        clicks = 2 * (rounds + int(repeat))
        assert await page.title() == str(clicks)
        assert len(runner.metrics) == clicks
        assert "NOT been executed" in texts[2]
        assert "BATCH COUNT" not in texts[0]
        for text in texts[1:3]:
            assert text.count("NO EFFECT") == int(not changed)
            assert text.count("BATCH COUNT") == int(rounds >= 3)
        if repeat:
            assert f"BATCH COUNT: {rounds + 1} rounds of 2 clicks" in texts[3]
            assert all(line.count("BATCH COUNT") <= 1 for line in texts[3].splitlines())
        else:
            assert len(texts) == 3

    replacement = pair if repeat else "done checked"
    run_script(
        monkeypatch, [pair * rounds, pair, replacement, "done checked"], check, html
    )


@pytest.mark.parametrize(
    "enabled,progress",
    [(False, ""), (True, ""), (True, "Source"), (True, "Destination")],
)
def test_repeated_click_sequence_feedback(
    monkeypatch: pytest.MonkeyPatch, enabled: bool, progress: str
) -> None:
    monkeypatch.setattr(executor, "REVIEW_REPEAT", False)
    monkeypatch.setattr(executor, "CLICK_SEQUENCE_HINT", enabled)
    # Note (EddieTzy): move a distant panel while keeping both click targets in place.
    html = """<style>body{margin:0}button{position:absolute;width:120px;height:80px;background:white;top:360px}</style>
    <div id="panel" style="width:200px;height:180px"></div>
    <button style="left:260px">Source</button><button style="left:900px">Destination</button>
    <script>let n=0; document.onclick = event => {
      document.title=String(++n);
      if (event.target.innerText === 'Destination') {
        panel.style.background = n % 4 ? 'black' : 'white';
      }
      if (event.target.innerText === 'PROGRESS') {
        event.target.style.background = Math.ceil(n/2) % 2 ? 'black' : 'white';
      }
    }</script>"""
    html = html.replace("PROGRESS", progress)
    batch = "click 250 500 Source\nclick 750 500 Destination\n"

    async def check(page, runner, answer, texts) -> None:
        assert await page.title() == "8"
        assert answer == "finished"
        assert all("BATCH COUNT" not in text for text in texts[:3])
        assert all("REPEATED CLICKS" not in text for text in texts)
        for rounds in (3, 4):
            expected = f"BATCH COUNT: {rounds} consecutive rounds of 2 clicks already executed."
            assert (expected in texts[rounds]) == enabled
            assert "If complete" not in texts[rounds]

    run_script(monkeypatch, [batch] * 4 + ["done finished"], check, html)


@pytest.mark.parametrize("progress_only_turn", [False, True])
def test_progress_keeps_repeated_click_batch_feedback(
    monkeypatch: pytest.MonkeyPatch, progress_only_turn: bool
) -> None:
    monkeypatch.setattr(executor, "CLICK_SEQUENCE_HINT", True)
    content = """<style>body{margin:0}button{position:absolute;width:120px;height:80px;top:360px}</style>
    <button style="left:260px">Source</button><button style="left:900px">Destination</button>
    <script>let clicks=0;document.onclick=()=>document.title=String(++clicks)</script>"""
    batch = (
        "progress Found both targets\nclick 250 500 Source\nclick 750 500 Destination\n"
    )
    replies = [batch] * 4 + ["done finished\n"]
    if progress_only_turn:
        replies.insert(3, "progress The task is still running\n")

    async def check(page, runner, answer, texts) -> None:
        assert await page.title() == "8"
        assert answer == "finished"
        assert "BATCH COUNT: 3" in texts[3]
        if progress_only_turn:
            assert "BATCH COUNT: 3" in texts[4]
            assert "BATCH COUNT: 4" in texts[5]
        else:
            assert "BATCH COUNT: 4" in texts[4]

    run_script(monkeypatch, replies, check, content)


def test_progress_after_click_pair_keeps_feedback_on_the_action(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    content = """<style>body{margin:0}button{position:absolute;width:120px;height:80px;top:360px}</style>
    <button style="left:260px">Source</button><button style="left:900px">Destination</button>"""
    batch = "click 250 500 Source\nclick 750 500 Destination\nprogress Checked both targets\n"

    async def check(page, runner, answer, texts) -> None:
        assert answer == "finished"
        lines = texts[1].splitlines()
        action = next(line for line in lines if line.startswith("click 750 500"))
        progress = next(line for line in lines if line.startswith("progress "))
        feedback = ("NO EFFECT:", "SMALL CHANGE:")
        assert any(marker in action for marker in feedback)
        assert not any(marker in progress for marker in feedback)

    run_script(monkeypatch, [batch, "done finished\n"], check, content)


def test_click_sequence_resets_on_another_action(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(executor, "REVIEW_REPEAT", False)
    monkeypatch.setattr(executor, "CLICK_SEQUENCE_HINT", True)
    batch = "click 250 500 Source\nclick 750 500 Destination\n"

    async def check(page, runner, answer, texts) -> None:
        assert len(texts) == 6
        assert all("BATCH COUNT" not in text for text in texts)

    run_script(
        monkeypatch, [batch, batch, "key ArrowDown", batch, batch, "done"], check
    )


def test_small_distant_change_does_not_suggest_a_stall():
    before = screen.ScreenSample(b"score 3")
    current = before.next_sample(b"score 4")
    batch = [(250, 500), (750, 500)]
    assert screen.sequence_feedback(before, current, batch, 4) == (
        "BATCH COUNT: 4 consecutive rounds of 2 clicks already executed."
    )
    assert "REPEATED CLICKS" in screen.sequence_feedback(
        current, current.next_sample(current.data), batch, 4
    )


def test_counter_advances_away_from_clicks(monkeypatch):
    monkeypatch.setattr(executor, "REVIEW_REPEAT", False)
    monkeypatch.setattr(executor, "CLICK_SEQUENCE_HINT", True)
    html = """<output>0</output><script>
    document.onclick = () => document.querySelector("output").textContent++;
    </script>"""

    async def check(page, runner, answer, texts):
        assert await page.locator("output").text_content() == "8"
        assert "BATCH COUNT: 4 consecutive rounds" in texts[-1]
        for text in texts:
            assert "REPEATED CLICKS" not in text

    run_script(
        monkeypatch, ["click 250 500 A\nclick 750 500 B"] * 4 + ["done"], check, html
    )


def test_batched_rounds_and_new_request(monkeypatch):
    monkeypatch.setattr(executor, "REVIEW_REPEAT", False)
    monkeypatch.setattr(executor, "CLICK_SEQUENCE_HINT", True)
    pair = "click 250 500 A\nclick 750 500 B\n"
    html = "<script>window.n = 0; document.onclick = () => document.title = String(++n)</script>"

    async def check(page, runner, answer, texts):
        assert await page.title() == "8"
        assert "BATCH COUNT: 3 rounds of 2 clicks" in texts[1]
        assert "screen is identical" in texts[1]
        assert "NOT CONFIRMED" in texts[2]
        assert "BATCH COUNT: 4" in texts[2]
        await runner.run("request")
        assert "BATCH COUNT" not in texts[-1]

    run_script(
        monkeypatch,
        [pair * 3, pair + "done four", "done confirmed", "done"],
        check,
        html,
    )


@pytest.mark.parametrize(
    "different",
    ["click 750 500 B\nclick 250 500 A", "click 250 500 A\nclick 750 600 C"],
)
def test_order_or_position_change_breaks_streak(monkeypatch, different):
    monkeypatch.setattr(executor, "REVIEW_REPEAT", False)
    monkeypatch.setattr(executor, "CLICK_SEQUENCE_HINT", True)
    pair = "click 250 500 A\nclick 750 500 B\n"

    async def check(page, runner, answer, texts):
        assert len(texts) == 5
        assert all("BATCH COUNT" not in t for t in texts)

    run_script(
        monkeypatch, [pair, pair, different, pair, "done"], check, "<p>Empty</p>"
    )


def test_count_reports_executed_rounds_without_truncating_reply(monkeypatch):
    monkeypatch.setattr(executor, "REVIEW_REPEAT", False)
    monkeypatch.setattr(executor, "CLICK_SEQUENCE_HINT", True)
    pair = "click 250 500 A\nclick 750 500 B\n"
    html = "<script>window.n = 0; document.onclick = () => document.title = String(++n)</script>"

    async def check(page, runner, answer, texts):
        assert await page.title() == "20"
        assert "BATCH COUNT" not in texts[1]
        assert "BATCH COUNT: 4 rounds of 2 clicks" in texts[2]
        assert "BATCH COUNT: 10 rounds of 2 clicks" in texts[3]

    run_script(monkeypatch, [pair * 2, pair * 2, pair * 6, "done"], check, html)


@pytest.mark.parametrize("enabled", [False, True])
def test_blink_keeps_the_small_change_note(monkeypatch, enabled):
    monkeypatch.setattr(executor, "REVIEW_REPEAT", False)
    monkeypatch.setattr(executor, "CLICK_SEQUENCE_HINT", enabled)
    batch = "click 250 500 A\nclick 750 500 B\n"
    html = """<div style="width:12px;height:12px"></div><script>
    let n = 0
    document.onclick = () => {
      document.querySelector('div').style.background = ++n % 4 ? 'black' : 'white'
    }
    </script>"""

    async def check(page, runner, answer, texts):
        for i, text in enumerate(texts[1:], 1):
            assert text.count("SMALL CHANGE") == i
            assert ("BATCH COUNT" in text) == (enabled and i >= 3)

    run_script(monkeypatch, [batch] * 4 + ["done"], check, html)


def native_observation_for(page):
    page.screen_stream = Mock(generation=0)
    page.stop_capture = AsyncMock()
    page.observation = lambda target, permission, current: FakeObservation(
        page, target, permission
    )


def blank_jpeg():
    output = io.BytesIO()
    Image.new("RGB", (1280, 800)).save(output, "JPEG")
    return output.getvalue()


@pytest.mark.parametrize("switch_window", [False, True])
def test_mac_table_refresh_and_window_change(monkeypatch, switch_window):
    monkeypatch.setattr(executor, "REVIEW_REPEAT", False)
    monkeypatch.setattr(executor, "CLICK_SEQUENCE_HINT", True)
    patch_all(monkeypatch, "executor", "DESKTOP", True)
    patch_all(monkeypatch, "executor", "MACOS", True)
    monkeypatch.setattr(executor_browser, "SETTLE_S", 0)
    page = Mock()
    native_observation_for(page)
    original = Mock(
        size=(1280, 800),
        image_size=(1280, 800),
        point=Mock(side_effect=lambda x, y: (round(x * 1.28), round(y * 0.8))),
        image_point=Mock(side_effect=lambda point: point),
    )
    other = Mock(
        size=(1280, 800),
        image_size=(1280, 800),
        point=Mock(side_effect=lambda x, y: (round(x * 1.28), round(y * 0.8))),
        image_point=Mock(side_effect=lambda point: point),
    )
    page.foreground.return_value = original
    page.apps_on_other_screens.return_value = []
    page.has_open_edit.return_value = False
    page.windows_on_screen.return_value = ""
    page.title = AsyncMock(return_value="Test")
    page.act = AsyncMock()
    page.screenshot = AsyncMock(return_value=blank_jpeg())
    control = {"role": "button", "name": "Other", "rect": (0, 0, 50, 50)}
    page.page_ready = AsyncMock(return_value=False)
    page.elements = AsyncMock(
        side_effect=[[], [], [control], [control], [control], [control]]
    )
    prompts = []

    async def deltas(self, *args):
        prompts.append(args[-1])
        if len(prompts) == 6:
            yield "done"
        else:
            yield "click 250 500 A\nclick 750 500 B\n"
            if switch_window and len(prompts) == 2:
                page.foreground.return_value = other

    monkeypatch.setattr(Executor, "deltas", deltas)
    patch_all(monkeypatch, "executor", "looks_same", lambda *args: True)
    actor = Executor("", "local", Tabs([page]), AsyncMock(), AsyncMock())
    actor.may_act.set()
    actor.allowed = AsyncMock(return_value=True)
    actor.moved_on = AsyncMock(return_value=False)
    asyncio.run(actor.run("repeat"))
    assert page.act.await_count == 10
    assert ("BATCH COUNT: 3" in prompts[3]) == (not switch_window)
    assert f"BATCH COUNT: {3 if switch_window else 5} rounds" in prompts[-1]


def two_acts_on_a_mac(
    monkeypatch, second: str, draw, controls=(), hit: str = "", replies=()
) -> tuple[Mock, list[str], AsyncMock]:
    """Runs a reply that clicks at 100 100 and then does second. draw(acts) is the screen after so many acts."""
    patch_all(monkeypatch, "executor", "DESKTOP", True)
    patch_all(monkeypatch, "executor", "MACOS", True)
    monkeypatch.setattr(executor_browser, "SETTLE_S", 0)
    page, prompts = Mock(), []
    native_observation_for(page)
    page.foreground.return_value = Mock(
        size=(1280, 800),
        image_size=(1280, 800),
        point=Mock(side_effect=lambda x, y: (round(x * 1.28), round(y * 0.8))),
        image_point=Mock(side_effect=lambda point: point),
    )
    page.apps_on_other_screens.return_value = []
    page.has_open_edit.return_value = False
    page.windows_on_screen.return_value = ""
    page.title = AsyncMock(return_value="Mail")
    page.act = AsyncMock(return_value=None)
    page.page_ready = AsyncMock(return_value=False)
    page.elements = AsyncMock(return_value=list(controls))
    page.in_place = Mock(return_value=True)
    page.action_hits = AsyncMock(
        side_effect=lambda *_: (("element", hit),) if page.act.await_count else ()
    )
    page.security_switch.return_value = None
    page.buttons_within.return_value = []
    page.presses_checkout.return_value = False
    page.same_hits.return_value = True

    async def screenshot(**_) -> bytes:
        output = io.BytesIO()
        draw(page.act.await_count).save(output, "JPEG")
        return output.getvalue()

    page.screenshot = AsyncMock(side_effect=screenshot)
    lines = iter([f"click 100 100 Mail\n{second}\n", *replies, "done over\n"])

    async def deltas(self, *args):
        prompts.append(str(args[-1]))
        yield next(lines)

    monkeypatch.setattr(Executor, "deltas", deltas)
    confirm = AsyncMock(return_value=False)
    actor = Executor("", "local", Tabs([page]), AsyncMock(), confirm)
    actor.may_act.set()
    asyncio.run(actor.run("read the mail"))
    return page, prompts, confirm


def acts_of(page: Mock) -> list[str]:
    return [call.args[1]["action"] for call in page.act.await_args_list]


LATER_ACTS = [
    "click 700 600 Old",
    "double 700 600 Old",
    "drag 700 600 900 600 Old",
    "drag 300 900 700 600 Old",
]


def new_page(acts: int) -> Image.Image:
    """The first act opens another page."""
    image = Image.new("RGB", (1280, 800), "white")
    if acts:
        ImageDraw.Draw(image).rectangle((860, 460, 940, 500), fill="black")
    return image


def new_corner(acts: int) -> Image.Image:
    """The first act changes only what is around itself."""
    image = Image.new("RGB", (1280, 800), "white")
    if acts:
        ImageDraw.Draw(image).rectangle((100, 60, 180, 100), fill="black")
    return image


@pytest.mark.parametrize("second", LATER_ACTS)
def test_mac_does_no_later_act_where_the_reply_changed_the_screen(
    monkeypatch, second: str
) -> None:
    """The second click of a reply opened old mails and pressed Compose on a page the model had not seen."""
    page, prompts, _ = two_acts_on_a_mac(monkeypatch, second, new_page)
    assert acts_of(page) == ["click"]
    assert "SKIPPED: the screen" in prompts[1]


@pytest.mark.parametrize("second", LATER_ACTS)
def test_mac_does_a_later_act_where_nothing_changed(monkeypatch, second: str) -> None:
    page, prompts, _ = two_acts_on_a_mac(monkeypatch, second, new_corner)
    assert len(acts_of(page)) == 2
    assert "SKIPPED" not in prompts[1]


def test_mac_checks_a_listed_control_without_a_screenshot(monkeypatch) -> None:
    control = {"role": "button", "name": "Old", "rect": (850, 450, 950, 510)}
    page, *_ = two_acts_on_a_mac(monkeypatch, "click 700 600 Old", new_page, [control])
    listed = page.screenshot.await_count
    assert acts_of(page) == ["click", "click"]
    page, *_ = two_acts_on_a_mac(monkeypatch, "click 700 600 Old", new_corner)
    assert page.screenshot.await_count == listed + 1


def test_mac_replies_that_each_get_one_act_done_do_not_end_the_request(
    monkeypatch,
) -> None:
    """Each stroke of a drawing starts where the one before ended."""

    def drawing(acts: int) -> Image.Image:
        image = Image.new("RGB", (1280, 800), "white")
        for i in range(acts):
            ImageDraw.Draw(image).rectangle(
                (850 + 9 * i, 440, 855 + 9 * i, 520), fill="black"
            )
        return image

    stroke = "drag 700 600 720 600 line"
    page, prompts, _ = two_acts_on_a_mac(
        monkeypatch, stroke, drawing, replies=[f"{stroke}\n{stroke}\n"] * 5
    )
    assert acts_of(page) == ["click"] + ["drag"] * 5
    assert len(prompts) == 7


def test_mac_does_no_later_act_without_a_screenshot(monkeypatch) -> None:
    done = []

    def broken(acts: int) -> Image.Image:
        done.append(acts)
        if acts:
            raise PlaywrightError("The screen could not be captured")
        return new_page(0)

    with pytest.raises(PlaywrightError, match="could not be captured"):
        two_acts_on_a_mac(monkeypatch, "click 700 600 Old", broken)
    assert max(done) == 1


@pytest.mark.parametrize("name", ["Pay", "Delete forever"])
def test_mac_asks_before_a_later_click_on_a_risky_button(
    monkeypatch, name: str
) -> None:
    """By the name of what is there now, not by the name that the model expects."""
    page, _, confirm = two_acts_on_a_mac(
        monkeypatch, "click 700 600 Old", new_corner, hit=name
    )
    assert acts_of(page) == ["click"]
    confirm.assert_awaited_once()
    assert confirm.await_args.args[0]["target"] == name


def test_the_first_look_at_a_browser_lists_its_page(monkeypatch):
    """The page's controls and its focused field both exist only once the browser has built the tree."""
    patch_all(monkeypatch, "executor", "DESKTOP", True)
    patch_all(monkeypatch, "executor", "MACOS", True)
    built, prompts = [], []
    page = Mock()
    native_observation_for(page)
    page.foreground.return_value = Mock(size=(1280, 800), image_size=(1280, 800))
    page.apps_on_other_screens.return_value = []
    page.has_open_edit.return_value = False
    page.windows_on_screen.return_value = ""
    page.title = AsyncMock(return_value="Test")
    page.act = AsyncMock()
    page.screenshot = AsyncMock(return_value=blank_jpeg())
    page.page_ready = AsyncMock(side_effect=lambda target: built.append(1))
    page.focus.side_effect = lambda target: "field" if built else None
    page.elements = AsyncMock(
        side_effect=lambda target: (
            [{"role": "button", "name": "Green", "rect": (0, 0, 50, 50)}]
            if built
            else []
        )
    )

    async def deltas(self, *args):
        prompts.append(args[-1])
        yield "type hello\n" if len(prompts) == 1 else "done"

    monkeypatch.setattr(Executor, "deltas", deltas)
    patch_all(monkeypatch, "executor", "looks_same", lambda *args: True)
    actor = Executor("", "local", Tabs([page]), AsyncMock(), AsyncMock())
    actor.may_act.set()
    actor.allowed = AsyncMock(return_value=True)
    actor.moved_on = AsyncMock(return_value=False)
    asyncio.run(actor.run("type hello"))
    assert "Green" in prompts[0]
    assert actor.allowed.await_args_list[0].args[2] == "field"


@pytest.mark.parametrize(
    ("deltas", "expected"),
    [
        (["click 1 2 Next\n</thi", "nk>\n\ndone"], ["click"]),
        (["click 1 2 Next</think>", "\ndone"], ["click"]),
        (["type a\nb\n</think>\ndone"], ["type"]),
        (["done 5 left\n", "</think>\nclick 1 2 Next"], ["done"]),
        (["</think>\n\nclick 1 2 Next\n</think>\n\ndone"], ["click"]),
        (["The button is on the right.\n</think>\n\nclick 1 2 Next\n"], ["click"]),
        (["</think>", "\n\nclick 1 2 Next\ndone"], ["click", "done"]),
        (list(" \n<think>\nclick 1 2 Next\n</think>\ndone ready"), ["done"]),
        (["<think>\nclick 1 2 Next\n"], []),
        (["<|close|>thi", "nk<|sep|>click 1 2 Next\n"], ["click"]),
        (
            ["The heading is on line one.\n<|close|>think<|sep|>click 1 2 Next\n"],
            ["click"],
        ),
        (["click 1 2 Next<|close|>think<|sep|>", "\ndone"], ["click"]),
        (
            list(
                " \n<|open|>think<|sep|>\nclick 1 2 Next\n<|close|>think<|sep|>\ndone ready"
            ),
            ["done"],
        ),
        (["<|open|>think<|sep|>\nclick 1 2 Next\n"], []),
    ],
)
def test_a_reply_ends_at_think_tag_only_after_an_action(
    monkeypatch: pytest.MonkeyPatch, deltas: list[str], expected: list[str]
) -> None:
    """A click inside a leading think block used to run before the closing tag arrived."""

    async def reply(*args: object) -> AsyncIterator[str]:
        for delta in deltas:
            yield delta

    async def read() -> list[dict[str, str | int]]:
        actor = Executor("", "local", Tabs([Mock()]), AsyncMock(), AsyncMock())
        monkeypatch.setattr(actor, "step_text", AsyncMock(return_value=""))
        monkeypatch.setattr(actor, "deltas", reply)
        return [action async for action, _ in actor.ask_model(None, "t", [], "", b"")]

    actions = asyncio.run(read())
    assert [action["action"] for action in actions] == expected
    assert "think" not in str(actions)


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        (
            "The heading is on line one.\n<|close|>think<|sep|>click 1 2 Next\n",
            [("click", "")],
        ),
        (
            "The button is on the right.\n</think>\n\nclick 1 2 Next\ndone\n",
            [("click", ""), ("done", "")],
        ),
        (
            "type uses </think> and then more\nenter\n",
            [("type", "uses </think> and then more"), ("enter", "")],
        ),
        (
            "The field is focused.\n</think>\ntype uses </think> and then more\nenter\n",
            [("type", "uses </think> and then more"), ("enter", "")],
        ),
        (
            "type first line\nuses <|close|>think<|sep|> and more\nenter\n",
            [
                ("type", "first line\nuses <|close|>think<|sep|> and more"),
                ("enter", ""),
            ],
        ),
        (
            'type_json "uses </think> and then more"\nenter\n',
            [("type", "uses </think> and then more"), ("enter", "")],
        ),
        (
            'Plan first.\n<|close|>think<|sep|>type_json "uses <|close|>think<|sep|> and more"\nenter\n',
            [("type", "uses <|close|>think<|sep|> and more"), ("enter", "")],
        ),
    ],
)
def test_reasoning_none_strips_think_tags_only_before_the_first_command(
    monkeypatch: pytest.MonkeyPatch,
    response: str,
    expected: list[tuple[str, str]],
) -> None:
    """With reasoning set to none, closing think tags inside typed text must not truncate the text or drop later commands."""

    async def read(chunks: list[str]) -> list[tuple[str, str]]:
        async def reply(*args: object) -> AsyncIterator[str]:
            for chunk in chunks:
                yield chunk

        actor = Executor(
            "",
            "local",
            Tabs([Mock()]),
            AsyncMock(),
            AsyncMock(),
            reasoning="none",
        )
        monkeypatch.setattr(actor, "step_text", AsyncMock(return_value=""))
        monkeypatch.setattr(actor, "deltas", reply)
        return [
            (str(action["action"]), str(action.get("text", "")))
            async for action, _ in actor.ask_model(None, "t", [], "", b"")
        ]

    whole = asyncio.run(read([response]))
    split = asyncio.run(read(list(response)))

    assert whole == expected
    assert split == expected


@pytest.mark.parametrize(
    "response, expected",
    [
        (
            "click 283 279 D4\n\n<tool_call>\n<function>\n<parameter>\ntype\n268\n</parameter>\n</function>",
            ["click 283 279 D4"],
        ),
        ("select 305 345 Hotel<tool_call>", ["select 305 345 Hotel"]),
        ("progress Waiting...<tool_call>\n", ["progress Waiting..."]),
        (
            "question Which address?<tool_call>\n<function=click>\nkey a",
            ["question Which address?"],
        ),
        (
            "click 1 2 Explain <tool_call> in XML\nkey a",
            ["click 1 2 Explain <tool_call> in XML", "key a"],
        ),
        ("select 1 2 <tool_call>\nkey a", ["select 1 2 <tool_call>", "key a"]),
        ("click 1 2 Box<tool_call>type ready<tool_call>type ready", ["click 1 2 Box"]),
        (
            "click 1 2 Box<tool_call><function=type>ready</function></tool_call>",
            ["click 1 2 Box"],
        ),
        (
            "click 769 223 Month<tool_call>results]\nclick 734 531 July[/results]\n",
            ["click 769 223 Month"],
        ),
        (
            "progress Opening the menu<tool_call>\n<function=click>\nkey Enter",
            ["progress Opening the menu"],
        ),
        ("I am thinking<tool_call>\n<think></think>key b\n</tool_call>", []),
        (
            "type 268<tool_call>\r\n<function=type>\r\nenter\r\n</function>",
            ["type 268"],
        ),
        ("type 268<tool_call>\n<key Enter</key Enter>", ["type 268"]),
        (
            "type Show <tool_call></tool_call> here",
            ["type Show <tool_call></tool_call> here"],
        ),
        (
            "type Show <tool_call><x/></tool_call> here\nkey Tab",
            ["type Show <tool_call><x/></tool_call> here", "key Tab"],
        ),
        ("type 268<tool_call><function=type>\nenter\n</function>", ["type 268"]),
        ("type 268<tool_call>\n<function=type>", ["type 268"]),
        ("append 268<tool_call>\n<function>\nenter\n</function>", ["append 268"]),
        ("type <tool_call>\n<function=type>\nkey a", []),
        ("enter<tool_call>\n<function=click>\nkey Tab", []),
        ("enter<tool_call><function=x></function></tool_call>\nkey b", []),
        ("done<tool_call>\n<function=scroll>", []),
        (
            "type Write <tool_call>\non its own line",
            ["type Write <tool_call>\non its own line"],
        ),
        (
            "type first line\n<tool_call>\nlast line",
            ["type first line\n<tool_call>\nlast line"],
        ),
        ("select 30 40 A<tool_call> B\n", ["select 30 40 A<tool_call> B"]),
        (
            "progress Explain <tool_call> in XML\nkey Tab\n",
            ["progress Explain <tool_call> in XML", "key Tab"],
        ),
        ('append_json "<tool_call>"\n', ['append_json "<tool_call>"']),
        (
            'type_json "<tool_call>\\n<function=type>"\n',
            ['type_json "<tool_call>\\n<function=type>"'],
        ),
        (
            "type uses <tool_call> and then more\nkey a",
            ["type uses <tool_call> and then more", "key a"],
        ),
        ('type_json "<tool_call>"\n</think>\nkey Enter', ['type_json "<tool_call>"']),
        ("The tag <tool_call> is shown\nkey a", ["key a"]),
        ("type abc\nxyz<tool_call>\n<function=x>\nenter", ["type abc\nxyz"]),
        (
            "click 1 2\ntype abc\n<function=enter>\n</function>",
            ["click 1 2", "type abc"],
        ),
        (
            "type abc\nxyz\n<function=append_json>\n<parameter=a>\nb\n",
            ["type abc\nxyz"],
        ),
        ("type abc\n<function=enter>", ["type abc"]),
        ("type a <function=x> b\nkey a", ["type a <function=x> b", "key a"]),
        ("click 1 2 Start<tool_call>  \n<function>\nkey Tab", ["click 1 2 Start"]),
    ],
)
def test_only_top_level_lines_are_actions(
    monkeypatch: pytest.MonkeyPatch, response: str, expected: list[str]
) -> None:
    """A model wrote XML after a click and the executor typed its closing tags into a spreadsheet."""

    async def read(chunks: list[str]) -> list[str]:
        async def reply(*args: object) -> AsyncIterator[str]:
            for chunk in chunks:
                yield chunk

        actor = Executor("", "local", Tabs([Mock()]), AsyncMock(), AsyncMock())
        monkeypatch.setattr(actor, "step_text", AsyncMock(return_value=""))
        monkeypatch.setattr(actor, "deltas", reply)
        return [
            line
            async for _, line in actor.ask_model(None, "t", [], "", b"", in_parts=True)
        ]

    assert asyncio.run(read([response])) == expected
    assert asyncio.run(read(list(response))) == expected


def test_a_line_that_looks_like_a_call_is_typed_if_the_user_asks_for_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def reply(*args: object) -> AsyncIterator[str]:
        yield "type Example:\n<function=enter>\n"

    async def read() -> list[str]:
        actor = Executor("", "local", Tabs([Mock()]), AsyncMock(), AsyncMock())
        monkeypatch.setattr(actor, "step_text", AsyncMock(return_value=""))
        monkeypatch.setattr(actor, "deltas", reply)
        task = "Type Example: and <function=enter> below it"
        return [a["text"] async for a, _ in actor.ask_model(None, task, [], "", b"")]

    assert asyncio.run(read()) == ["Example:\n<function=enter>"]


@pytest.mark.parametrize("prefix", ["", "<think>\nkey ArrowLeft\n</think>\n"])
def test_a_reply_with_a_reasoning_effort_is_read_past_the_think_tag(
    monkeypatch: pytest.MonkeyPatch,
    prefix: str,
) -> None:
    """An explicit think block used to add a key press even with reasoning enabled."""

    async def reply(*args: object) -> AsyncIterator[str]:
        yield prefix + "type a\n</think>\nclick 1 2 Next\n"

    async def read() -> list[str]:
        actor = Executor(
            "", "local", Tabs([Mock()]), AsyncMock(), AsyncMock(), reasoning="low"
        )
        monkeypatch.setattr(actor, "step_text", AsyncMock(return_value=""))
        monkeypatch.setattr(actor, "deltas", reply)
        return [a["action"] async for a, _ in actor.ask_model(None, "t", [], "", b"")]

    assert asyncio.run(read()) == ["type", "click"]


def test_settle_without_click_history(monkeypatch):
    """The listen-ahead path settles a click before the executor starts its own run."""
    actor = Executor("", "local", Tabs([Mock()]), AsyncMock(), AsyncMock())
    monkeypatch.setattr(executor_browser, "SETTLE_S", 0)
    asyncio.run(actor.settle("", [], None, None))


def test_encoded_document_preserves_command_lines_before_real_progress_and_question(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = '  Quiz\nquestion 1 of 5\nprogress report\n"quoted" `ticks` \\path\t中文 e\u0301 👨‍👩‍👧‍👦\n  '
    last = "\nquestion 2 of 5\nprogress appendix\n "
    ask = AsyncMock(return_value="Blue")
    events: list[dict] = []

    def connect_reply(runner: Executor, request: int) -> None:
        runner.ask = ask

    async def check(page, runner, answer, texts) -> None:
        assert answer == "Finished"
        assert await page.locator("textarea").input_value() == first + last
        assert await page.evaluate("window.enters") == 0
        ask.assert_awaited_once_with("Which color?")
        assert [metric.action["action"] for metric in runner.metrics] == [
            "click",
            "type",
            "append",
        ]
        assert [event for event in events if event["type"] == "assistant_message"] == [
            {
                "type": "assistant_message",
                "kind": "progress",
                "text": "Document is ready",
            }
        ]

    reply = (
        "click 500 125 Body\ntype_json "
        + json.dumps(first, ensure_ascii=False)
        + "\nappend_json "
        + json.dumps(last, ensure_ascii=False)
        + "\nprogress Document is ready\nquestion Which color?\nkey Enter\n"
    )
    run_script(
        monkeypatch,
        [reply, "done Finished"],
        check,
        FIELDS,
        events=events,
        on_request=connect_reply,
    )


TRACK = (
    '<label for=t>Track</label><select id=t aria-label="Course track" style="position:absolute;left:100px;top:100px;width:200px">'
    "<option>Choose a track<option>Training<option>Agents<option value=none></option></select>"
    "<label style='position:absolute;left:100px;top:300px'>Meal: <select id=m><option>None<option>Vegan</select></label>"
)


@pytest.mark.parametrize(
    "option", ["Track Training", "track: Training.", "Course track Training"]
)
def test_select_drops_the_dropdowns_own_name_before_the_option(
    monkeypatch: pytest.MonkeyPatch, option: str
) -> None:
    async def check(page, runner, answer, texts) -> None:
        assert await page.evaluate("document.querySelector('#t').value") == "Training"
        assert len(texts) == 2

    line = f"select {round(200 / 1.28)} {round(110 / 0.8)} {option}\n"
    run_script(monkeypatch, [line, "done"], check, TRACK)


def test_select_drops_the_text_of_a_label_around_the_dropdown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def check(page, runner, answer, texts) -> None:
        assert await page.evaluate("document.querySelector('#m').value") == "Vegan"

    x, y = 170, 310
    line = f"select {round(x / 1.28)} {round(y / 0.8)} Meal: Vegan\n"
    run_script(monkeypatch, [line, "done"], check, TRACK)


@pytest.mark.parametrize(
    "before,option,chosen",
    [
        ("Size ", "Size 32 inch", "32 inch"),
        ("<b>Size:</b> <span>", "size: 32 inch.", "32 inch"),
        ("<table><tr><td>Size</td><td>", "Size 32 inch", "32 inch"),
        ("Size ", "Size 32", "All"),
        ("Size ", "Not 32 inch", "All"),
        ("尺寸", "尺寸32 inch", "32 inch"),
        ("1 ", "132 inch", "All"),
        ("1 ", "1 32 inch", "32 inch"),
        ("1. ", "1.32 inch", "All"),
        ("- ", "-32 inch", "All"),
        ("1. ", "1. 32 inch", "32 inch"),
    ],
    ids=[
        "text",
        "element",
        "table cell",
        "part of an option",
        "other words",
        "no space in Chinese",
        "row number is part of the number",
        "row number",
        "row number with a period is part of the number",
        "dash is a minus sign",
        "row number with a period",
    ],
)
def test_select_drops_the_plain_text_before_the_dropdown(
    monkeypatch: pytest.MonkeyPatch, before: str, option: str, chosen: str
) -> None:
    async def check(page, runner, answer, texts) -> None:
        assert await page.evaluate("document.querySelector('select').value") == chosen
        assert ("the options are" in texts[1]) == (chosen == "All")

    place = "style='position:absolute;left:100px;top:100px;width:200px;height:30px'"
    line = f"select {round(200 / 1.28)} {round(115 / 0.8)} {option}\n"
    page = f"<body>{before}<select {place}><option>All<option>32 inch</select></body>"
    run_script(monkeypatch, [line, "done"], check, page)


@pytest.mark.parametrize(
    "option", ["Training Pro", "Advanced Training", "Meal Training", "Track"]
)
def test_select_does_not_guess_an_option_that_only_looks_alike(
    monkeypatch: pytest.MonkeyPatch, option: str
) -> None:
    async def check(page, runner, answer, texts) -> None:
        assert (
            await page.evaluate("document.querySelector('#t').value")
            == "Choose a track"
        )
        assert "the options are" in texts[1]

    line = f"select {round(200 / 1.28)} {round(110 / 0.8)} {option}\n"
    run_script(monkeypatch, [line, "done"], check, TRACK)


@pytest.mark.parametrize("kind", ["type_json", "append_json"])
@pytest.mark.parametrize("ending", ["\n", "\r", "\r\n"])
def test_encoded_trailing_line_break_never_sends_a_chat_message(
    monkeypatch: pytest.MonkeyPatch, kind: str, ending: str
) -> None:
    content = """<body style="margin:0"><form method=post onsubmit="return false">
<textarea aria-label=Message style="width:100%;height:200px">draft</textarea><button>Send</button></form>
<script>window.sent=[];document.querySelector('textarea').onkeydown=e=>{
if(e.key==='Enter'){e.preventDefault();window.sent.push(e.target.value);}};</script>"""
    confirmations: list[dict] = []
    value = "new draft" + ending

    def observe_confirmation(runner: Executor, request: int) -> None:
        async def confirm(action: dict) -> bool:
            confirmations.append(action)
            assert await runner.page.evaluate("window.sent") == []
            return False

        runner.confirm = confirm

    async def check(page, runner, answer, texts) -> None:
        expected = ("draft" if kind == "append_json" else "") + value
        assert await page.locator("textarea").input_value() == expected.replace(
            "\r\n", "\n"
        ).replace("\r", "\n")
        assert await page.evaluate("window.sent") == []
        assert len(confirmations) == 1 and confirmations[0]["action"] == "enter"

    reply = "click 500 125 Message\n" + kind + " " + json.dumps(value) + "\n"
    run_script(
        monkeypatch,
        # A marked send first goes back to the model.
        [reply, "key Tab\nask enter\n", "ask enter\n", "done Draft remains unsent"],
        check,
        content,
        on_request=observe_confirmation,
    )


def test_mixed_plain_append_json_gets_corrected_before_writing_document(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def check(page, runner, answer, texts) -> None:
        assert await page.locator("textarea").input_value() == "old draft\neggs\nbread"
        assert "append_json" in texts[1] and "literal" in texts[1].lower()
        assert [metric.action["action"] for metric in runner.metrics] == [
            "click",
            "append",
        ]

    content = FIELDS.replace("></textarea>", ">old draft</textarea>")
    run_script(
        monkeypatch,
        [
            'click 500 125 Body\nappend "\\neggs\\nbread"\n',
            'append_json "\\neggs\\nbread"\n',
            "done Updated",
        ],
        check,
        content,
    )


@pytest.mark.parametrize("text", ['"quoted" C:\\notes', '"\\\\neggs\\\\nbread"'])
def test_plain_text_quotes_and_literal_backslashes_remain_literal(
    monkeypatch: pytest.MonkeyPatch, text: str
) -> None:
    async def check(page, runner, answer, texts) -> None:
        assert await page.locator("textarea").input_value() == text

    run_script(
        monkeypatch, ["click 500 125 Body\ntype " + text + "\n", "done"], check, FIELDS
    )


def test_truncated_json_feedback_recovers_with_complete_short_chunks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def check(page, runner, answer, texts) -> None:
        assert await page.locator("textarea").input_value() == "eggs\nbread\nmilk"
        assert "cut off" in texts[1].lower() and "append_json" in texts[1]
        assert [metric.action["action"] for metric in runner.metrics] == [
            "click",
            "type",
            "append",
        ]

    run_script(
        monkeypatch,
        [
            'click 500 125 Body\ntype_json "eggs\\nbread',
            'type_json "eggs\\nbread"\nappend_json "\\nmilk"\n',
            "done Updated",
        ],
        check,
        FIELDS,
    )


@pytest.mark.parametrize("kind", ["type_json", "append_json"])
def test_long_json_fits_the_model_request_before_writing_document(
    monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    """A 300-token response limit left a long JSON draft empty or unchanged."""
    value = (
        "\n".join(
            f"Line {number}: " + "alpha beta gamma delta epsilon " * 8
            for number in range(1, 25)
        )
        + "\n"
    )
    original = "Existing note\n"
    completions = iter(
        [
            "click 500 125 Body\n" + kind + " " + json.dumps(value) + "\n",
            "done Document updated\n",
        ]
    )
    bodies: list[dict] = []

    def handle(request: httpx.Request) -> httpx.Response:
        assert request.url.host == "model.invalid"
        assert request.url.path == "/v1/chat/completions"
        body = json.loads(request.content)
        bodies.append(body)
        fragments = next(completions).split(" ")
        allowed = fragments[: body["max_tokens"]]
        content = " ".join(allowed)
        reason = "stop" if len(allowed) == len(fragments) else "length"
        chunks = [
            {"choices": [{"delta": {"content": content[start : start + 37]}}]}
            for start in range(0, len(content), 37)
        ]
        chunks.append({"choices": [{"delta": {}, "finish_reason": reason}]})
        return httpx.Response(
            200,
            text="".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks)
            + "data: [DONE]\n\n",
        )

    monkeypatch.setattr(executor_browser, "SETTLE_S", 0)
    monkeypatch.setattr(executor_browser, "DRAFT_STEPS", False)

    async def run() -> None:
        async with async_playwright() as playwright:
            try:
                browser = await playwright.chromium.launch()
            except Exception as exc:
                pytest.skip(f"no Chromium for Playwright: {exc}")
            page = await browser.new_page(viewport=options.VIEWPORT)
            await page.set_content(
                FIELDS.replace("></textarea>", ">" + original + "</textarea>")
            )
            try:
                async with httpx.AsyncClient(
                    transport=httpx.MockTransport(handle)
                ) as client:
                    monkeypatch.setattr(
                        client, "send", HTTP_SEND.__get__(client, httpx.AsyncClient)
                    )
                    runner = Executor(
                        "https://model.invalid/v1",
                        "local",
                        Tabs([page]),
                        AsyncMock(),
                        AsyncMock(return_value=False),
                    )
                    runner.http = client
                    runner.may_act.set()
                    answer = await asyncio.wait_for(
                        runner.run("Write all 24 lines"), 30
                    )
                assert answer == "Document updated"
                assert (
                    await page.locator("textarea").input_value()
                    == (original if kind == "append_json" else "") + value
                )
                assert await page.evaluate("window.enters") == 0
                assert len(bodies) == 2
                assert [metric.action["action"] for metric in runner.metrics] == [
                    "click",
                    kind.removesuffix("_json"),
                ]
            finally:
                await browser.close()

    asyncio.run(run())


def test_readable_json_history_still_stops_ineffective_repeated_typing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    literal = "  Quiz   heading   NO EFFECT: is literal text"
    reply = "type_json " + json.dumps(literal) + "\n"
    events: list[dict] = []

    async def check(page, runner, answer, texts) -> None:
        assert len(texts) <= 4
        assert any("Quiz   heading" in text for text in texts[1:])
        assert not any("\\u0020" in text for text in texts)
        assert events[-1]["status"] == "stuck"

    run_script(
        monkeypatch, [reply] * 8, check, "<body>No input here</body>", events=events
    )


def test_the_dump_shows_what_the_model_was_told_and_whether_the_screen_changed(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    patch_all(monkeypatch, "executor", "DUMP_DIR", str(tmp_path))

    async def check(page, runner, answer, texts) -> None:
        log = (tmp_path / "log.txt").read_text(encoding="utf-8")
        assert len(list(tmp_path.glob("*.jpg"))) == log.count("  told: ") == 3
        assert "nothing to compare the screen with" in log
        assert "screen changed by 0.00" in log
        # The step that ends the request does nothing, but what it was told is there.
        for text in texts:
            assert text.replace("\n", "\n    ") in log
        assert log.count("  did: click 100 900 Nothing   ok") == 2

    replies = ["click 100 900 Nothing"] * 2 + ["done"]
    run_script(monkeypatch, replies, check, "<p>Still</p>")


@pytest.mark.parametrize(
    "line,expected_dy",
    [
        ("scroll 500", 500),
        ("scroll -1000", -1000),
        ("scroll DY 500", 500),
        ("scroll DY -1000", -1000),
        ("scroll dy=-250", -250),
    ],
)
def test_parse_action_scroll_offset(line: str, expected_dy: int) -> None:
    assert executor_actions.parse_action(line) == {
        "action": "scroll",
        "dy": expected_dy,
    }


@pytest.mark.parametrize("line", ["scroll", "scroll DY", "scroll down"])
def test_parse_action_scroll_rejects_invalid(line: str) -> None:
    with pytest.raises(ValueError):
        executor_actions.parse_action(line)


def test_scroll_prompts_document_direction() -> None:
    assert "positive down, negative up" in executor_prompts.BROWSER_LINES
    assert "positive down, negative up" in executor_prompts.DESKTOP_LINES
    assert "scroll X Y DY" in executor_prompts.BROWSER_LINES


@pytest.mark.parametrize("platform,follows", [("darwin", True), ("win32", False)])
def test_only_a_mac_is_told_to_click_a_list_that_moves_in_one_reply(
    platform: str, follows: bool
) -> None:
    # The platform is read on import, and the standard library needs the real one.
    probe = f"""
import sys
import gateway.tick
from gateway import config
config.settings = config.from_command_line(["--desktop"])
real, sys.platform = sys.platform, {platform!r}
import gateway.executor.options
sys.platform = real
from gateway.executor import prompts
print(prompts.SYSTEM_PROMPT)
"""
    prompt = subprocess.check_output(
        [sys.executable, "-c", probe],
        cwd=Path(__file__).resolve().parent.parent,
        text=True,
    )
    line = next(row for row in prompt.splitlines() if row.startswith("click #N "))
    assert "it never misses" in line
    assert ("write a line for each at once" in line) == follows


def test_scroll_switches_between_two_lists_without_clicking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both lists can still scroll when the model switches to the right one."""
    content = """<!doctype html><style>
    body { margin: 0; display: flex }
    section { width: 50vw; height: 100vh; overflow: auto }
    button { display: block; width: 100%; height: 2000px }
    </style>
    <section><button>Left</button></section><section><button>Right</button></section>
    <script>window.clicks = 0; document.onclick = () => clicks++</script>"""

    async def check(
        page: Page, runner: Executor, answer: str, texts: list[str]
    ) -> None:
        assert answer == "ok"
        assert await page.locator("section").evaluate_all(
            "lists => lists.map(list => list.scrollTop)"
        ) == [120, 200]
        assert await page.evaluate("window.clicks") == 0

    replies = ["scroll 250 500 120", "scroll 750 500 300", "scroll -100", "done ok"]
    run_script(monkeypatch, replies, check, content)


def test_browser_scroll_rejects_pixels_past_the_last_column() -> None:
    """A wheel outside the viewport must not reach the previous list."""
    page = Mock(mouse=AsyncMock())
    runner = Executor("", "deepseek-chat", Tabs([page]), None, None)
    runner.image_size = (1280, 800)
    with pytest.raises(PlaywrightError, match="outside the captured display"):
        asyncio.run(runner.execute(runner.read_action("scroll 1280 400 300")))
    page.mouse.move.assert_not_called()
    page.mouse.wheel.assert_not_called()


@pytest.mark.parametrize(
    "flags, expected_commands",
    [
        ([], {"click", "done"}),
        (["--desktop"], {"click", "open_app", "done"}),
        (["--client-screen"], {"click", "done"}),
    ],
)
def test_no_action_note_forbids_tool_calls_and_shows_valid_examples(
    flags: list[str], expected_commands: set[str]
) -> None:
    code = (
        "import json;"
        "from gateway import config;"
        f"config.settings = config.from_command_line({flags!r});"
        "from gateway.executor import actions, prompts;"
        "examples = [line.strip() for line in prompts.NO_ACTION_EXAMPLE.splitlines() if line.strip()];"
        "parsed = [actions.parse_action(line)['action'] for line in examples if actions.is_command(line)];"
        "print(json.dumps({'note': prompts.NO_ACTION_NOTE, 'examples': examples, 'parsed': parsed}))"
    )
    run = subprocess.run(
        [sys.executable, "-c", code],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        check=True,
        text=True,
    )
    result = json.loads(run.stdout)
    assert "tool calls" in result["note"]
    assert len(result["examples"]) == len(result["parsed"])
    assert set(result["parsed"]) == expected_commands
    for line in result["examples"]:
        assert line in result["note"]


@pytest.mark.parametrize(
    "reply, expected_json_command",
    [
        ('type "Quiz\\nquestion 1 of 5"', "type_json"),
        ('click 500 125 Body\nappend "\\neggs\\nbread"', "append_json"),
        ('`append "\\neggs\\nbread"`', "append_json"),
        ('type first line\nappend "\\nsecond line"', "append_json"),
    ],
)
def test_final_plain_text_command_without_trailing_newline_rejects_json_string(
    reply: str, expected_json_command: str
) -> None:
    """A final plain type or append line without a trailing newline used to bypass the JSON string guard."""

    async def collect(stream_reply: str) -> list[tuple[dict[str, object], str]]:
        runner = Executor(
            "http://unused/v1", "test", Tabs([AsyncMock()]), AsyncMock(), AsyncMock()
        )

        async def deltas(
            client: httpx.AsyncClient | None, image: str, text: str
        ) -> AsyncIterator[str]:
            yield stream_reply

        runner.deltas = deltas
        runner.step_text = AsyncMock(return_value="step")
        return [
            parsed_action
            async for parsed_action in runner.ask_model(
                None, "task", [], "", b"screenshot"
            )
        ]

    without_newline = asyncio.run(collect(reply))
    with_newline = asyncio.run(collect(reply + "\n"))
    assert without_newline == with_newline
    final_action, _ = without_newline[-1]
    assert final_action["action"] == "unreadable"
    message = str(final_action.get("message", ""))
    assert expected_json_command in message and "literal" in message.lower()


@pytest.mark.parametrize(
    "command, literal_text",
    [
        ("type", '"quoted" C:\\notes'),
        ("append", '"\\\\neggs\\\\nbread"'),
    ],
)
def test_final_plain_text_command_without_trailing_newline_keeps_literal_quotes(
    command: str, literal_text: str
) -> None:
    """Plain literal quotes and backslashes without a trailing newline must still be typed verbatim."""

    async def collect() -> list[tuple[dict[str, object], str]]:
        runner = Executor(
            "http://unused/v1", "test", Tabs([AsyncMock()]), AsyncMock(), AsyncMock()
        )

        async def deltas(
            client: httpx.AsyncClient | None, image: str, text: str
        ) -> AsyncIterator[str]:
            yield f"{command} {literal_text}"

        runner.deltas = deltas
        runner.step_text = AsyncMock(return_value="step")
        return [
            parsed_action
            async for parsed_action in runner.ask_model(
                None, "task", [], "", b"screenshot"
            )
        ]

    parsed_actions = asyncio.run(collect())
    assert parsed_actions == [
        ({"action": command, "text": literal_text}, f"{command} {literal_text}")
    ]


@pytest.mark.parametrize("command", ["type", "append"])
def test_final_spaced_text_command_without_trailing_newline_keeps_stuck_detection(
    monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    """Three spaces in a final type or append line without a trailing newline used to hide NO EFFECT feedback."""
    buffer = io.BytesIO()
    Image.new("RGB", (64, 40), (120, 120, 120)).save(buffer, "JPEG")
    unchanged_frame = buffer.getvalue()
    prompts: list[str] = []
    events: list[dict[str, object]] = []
    typed_payloads: list[str] = []

    async def run() -> None:
        page = AsyncMock()
        page.url = "http://site/editor"
        page.title.return_value = "Editor"
        page.is_closed = Mock(return_value=False)
        page.screenshot.return_value = unchanged_frame

        async def emit(event: dict[str, object]) -> None:
            events.append(event)

        runner = Executor(
            "http://unused/v1",
            "test",
            Tabs([page]),
            emit,
            AsyncMock(return_value=True),
        )
        runner.may_act.set()
        runner.read_focus = Mock(return_value=None)
        runner.laid_out = AsyncMock(return_value=None)
        runner.read_page_lines = AsyncMock(return_value=None)
        runner.moved_on = AsyncMock(return_value=False)

        async def record_execute(action: dict[str, object]) -> None:
            typed_payloads.append(str(action["text"]))

        async def deltas(
            client: httpx.AsyncClient | None, image: str, text: str
        ) -> AsyncIterator[str]:
            prompts.append(text)
            yield f"{command} col1   col2"

        runner.execute = record_execute
        runner.deltas = deltas
        await runner.run("Type into the editor")

    monkeypatch.setattr(executor_browser, "SETTLE_S", 0)
    patch_all(monkeypatch, "executor", "STYLE", "line")
    patch_all(monkeypatch, "executor", "DESKTOP", False)
    patch_all(monkeypatch, "executor", "MAX_STEPS", 6)
    asyncio.run(run())

    assert typed_payloads == ["col1   col2"] * 3
    assert len(prompts) == 3
    assert f"{command} col1 col2   NO EFFECT" in prompts[1]
    assert events[-1]["type"] == "done" and events[-1]["status"] == "stuck"


@pytest.mark.parametrize(
    "replies, stop_during_first, expected_logs",
    [
        (
            [
                'I will open it.<|open|>tools<|sep|><|open|>call tool="computer" index="1"<|sep|>click #2<|close|>tools<|sep|>',
                "click #2\n",
            ],
            False,
            [
                (
                    "(first try)",
                    'I will open it.<|open|>tools<|sep|><|open|>call tool="computer" index="1"<|sep|>click #2<|close|>tools<|sep|>',
                )
            ],
        ),
        (
            [
                "<think>need to open email</think>",
                "Still thinking without a command.",
                "click #2\n",
            ],
            False,
            [
                ("(first try)", "<think>need to open email</think>"),
                ("(retry)", "Still thinking without a command."),
            ],
        ),
        (
            ["", "done ok\n"],
            False,
            [("(first try)", "reply=''")],
        ),
        (
            ["click #2\n"],
            False,
            [],
        ),
        (
            ["I will open it."],
            True,
            [],
        ),
    ],
)
def test_no_command_logs_raw_reply_on_first_try_and_retry(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    replies: list[str],
    stop_during_first: bool,
    expected_logs: list[tuple[str, str]],
) -> None:
    """When a reply yields no command, log the raw reply including think blocks and tool markup, but stay silent on normal replies or user stop."""
    reply_index = 0

    async def read() -> list[tuple[dict[str, str | int], str]]:
        actor = Executor(
            "", "moonshotai/kimi-k3", Tabs([Mock()]), AsyncMock(), AsyncMock()
        )
        monkeypatch.setattr(actor, "step_text", AsyncMock(return_value="step"))

        async def deltas(
            client: httpx.AsyncClient | None, image: str, prompt_text: str
        ) -> AsyncIterator[str]:
            nonlocal reply_index
            reply = replies[reply_index]
            reply_index += 1
            if stop_during_first:
                actor.stopped.set()
            else:
                pass
            for offset in range(0, len(reply), 9):
                yield reply[offset : offset + 9]

        monkeypatch.setattr(actor, "deltas", deltas)
        return [item async for item in actor.ask_for_action(None, "t", [], "", b"")]

    with caplog.at_level(logging.WARNING, logger=model.__name__):
        asyncio.run(read())

    warnings = [
        record.getMessage()
        for record in caplog.records
        if record.getMessage().startswith("No command in")
    ]
    assert len(warnings) == len(expected_logs)
    for message, (attempt_tag, expected_snippet) in zip(warnings, expected_logs):
        assert "moonshotai/kimi-k3" in message
        assert attempt_tag in message
        assert expected_snippet in message


def test_no_command_logs_sse_reasoning_tool_calls_and_stop_reason(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """SSE replies with empty content still log reasoning_content, reasoning, streamed tool_calls and stop_reason, and clear them between attempts."""

    def sse(chunks: list[dict[str, object]]) -> str:
        return "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + (
            "data: [DONE]\n\n"
        )

    responses = [
        sse(
            [
                {"choices": [{"delta": {"reasoning_content": "checking tab "}}]},
                {
                    "choices": [
                        {
                            "delta": {"reasoning": "then click"},
                            "finish_reason": "length",
                        }
                    ]
                },
            ]
        ),
        sse(
            [
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "function": {"name": "click", "arguments": ""},
                                    }
                                ]
                            }
                        }
                    ]
                },
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "function": {"arguments": '{"x": 1}'},
                                    }
                                ]
                            }
                        }
                    ]
                },
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 1,
                                        "function": {
                                            "name": "type",
                                            "arguments": '{"text": "hi"}',
                                        },
                                    }
                                ]
                            },
                            "finish_reason": "tool_calls",
                        }
                    ]
                },
            ]
        ),
    ]
    call_index = 0

    def handle(request: httpx.Request) -> httpx.Response:
        nonlocal call_index
        body = responses[call_index]
        call_index += 1
        return httpx.Response(200, text=body)

    async def read() -> list[tuple[dict[str, str | int], str]]:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            monkeypatch.setattr(
                client, "send", HTTP_SEND.__get__(client, httpx.AsyncClient)
            )
            actor = Executor(
                "https://model.invalid/v1",
                "kimi-k3.1-pro",
                Tabs([Mock()]),
                AsyncMock(),
                AsyncMock(),
            )
            monkeypatch.setattr(actor, "step_text", AsyncMock(return_value="step"))
            return [
                item async for item in actor.ask_for_action(client, "t", [], "", b"")
            ]

    with caplog.at_level(logging.WARNING, logger=model.__name__):
        actions = asyncio.run(read())

    assert actions == []
    warnings = [
        record.getMessage()
        for record in caplog.records
        if record.getMessage().startswith("No command in")
    ]
    assert len(warnings) == 2
    assert "(first try, stop reason 'length')" in warnings[0]
    assert "reply=''" in warnings[0]
    assert "reasoning='checking tab then click'" in warnings[0]
    assert "(retry, stop reason 'tool_calls')" in warnings[1]
    assert "reasoning=" not in warnings[1]
    assert """tool_calls='click{"x": 1}type{"text": "hi"}'""" in warnings[1]


def test_no_command_keeps_desktop_reply_out_of_warning_log(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    tmp_path: Path,
) -> None:
    """Desktop replies can quote private windows and text, so stderr gets metadata only while DUMP_DIR keeps the full reply."""
    secret_reply = "I see your private email subject: Payroll."
    patch_all(monkeypatch, "executor", "DESKTOP", True)

    async def read() -> list[tuple[dict[str, str | int], str]]:
        actor = Executor("", "kimi-k3", Tabs([Mock()]), AsyncMock(), AsyncMock())
        monkeypatch.setattr(actor, "step_text", AsyncMock(return_value="step"))
        replies = [secret_reply, "click #2\n"]
        index = 0

        async def deltas(
            client: httpx.AsyncClient | None, image: str, prompt_text: str
        ) -> AsyncIterator[str]:
            nonlocal index
            actor.stop_reason = "stop"
            yield replies[index]
            index += 1

        monkeypatch.setattr(actor, "deltas", deltas)
        return [item async for item in actor.ask_for_action(None, "t", [], "", b"")]

    patch_all(monkeypatch, "executor", "DUMP_DIR", None)
    with caplog.at_level(logging.WARNING, logger=model.__name__):
        asyncio.run(read())
    warnings = [
        record.getMessage()
        for record in caplog.records
        if record.getMessage().startswith("No command in")
    ]
    assert warnings == ["No command in kimi-k3 reply (first try, stop reason 'stop')"]
    assert secret_reply not in warnings[0]

    caplog.clear()
    patch_all(monkeypatch, "executor", "DUMP_DIR", str(tmp_path))
    with caplog.at_level(logging.WARNING, logger=model.__name__):
        asyncio.run(read())
    warnings = [
        record.getMessage()
        for record in caplog.records
        if record.getMessage().startswith("No command in")
    ]
    assert warnings == ["No command in kimi-k3 reply (first try, stop reason 'stop')"]
    assert secret_reply not in warnings[0]
    dump_text = (tmp_path / "log.txt").read_text(encoding="utf-8")
    assert (
        f"  No command in kimi-k3 reply (first try, stop reason 'stop'): reply={secret_reply!r}"
        in dump_text
    )


def test_no_command_logs_claude_stop_reason(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A Claude stream with no text logs its stop_reason (such as refusal) instead of looking like an empty reply."""

    class EmptyClaudeStream:
        def __init__(self, reason: str) -> None:
            self.reason = reason

        async def __aenter__(self) -> "EmptyClaudeStream":
            return self

        async def __aexit__(self, exc_type, exc, tb) -> None:
            return None

        @property
        async def text_stream(self) -> AsyncIterator[str]:
            yield ""

        async def get_final_message(self) -> Mock:
            return Mock(stop_reason=self.reason)

    timing = Mock()
    monkeypatch.setattr(model, "MODEL_TIMING", Mock(get=Mock(return_value=timing)))
    reasons = iter(["max_tokens", "refusal"])

    async def read() -> list[tuple[dict[str, str | int], str]]:
        actor = Executor(
            "", "claude-sonnet-5-5", Tabs([Mock()]), AsyncMock(), AsyncMock()
        )
        monkeypatch.setattr(actor, "step_text", AsyncMock(return_value="step"))
        actor.claude = Mock()
        actor.claude.messages.stream = Mock(
            side_effect=lambda **kwargs: EmptyClaudeStream(next(reasons))
        )
        return [item async for item in actor.ask_for_action(None, "t", [], "", b"")]

    with caplog.at_level(logging.WARNING, logger=model.__name__):
        actions = asyncio.run(read())

    assert actions == []
    timing.text_received.assert_not_called()
    warnings = [
        record.getMessage()
        for record in caplog.records
        if record.getMessage().startswith("No command in")
    ]
    assert warnings == [
        "No command in claude-sonnet-5-5 reply (first try, stop reason 'max_tokens'): reply=''",
        "No command in claude-sonnet-5-5 reply (retry, stop reason 'refusal'): reply=''",
    ]


@pytest.mark.parametrize(
    ("control_html", "should_reject"),
    [
        (
            '<button id="control" onclick="window.activated=true">Save</button>',
            True,
        ),
        ('<input id="control" type="checkbox">', True),
        (
            '<select id="control"><option>One</option><option>Two</option></select>',
            True,
        ),
        ('<div id="control" tabindex="0" contenteditable="true"></div>', False),
    ],
)
def test_typing_rejects_focused_non_text_controls_before_sending_keys(
    monkeypatch: pytest.MonkeyPatch, control_html: str, should_reject: bool
) -> None:
    content = (
        control_html
        + """<script>
    window.activated = false;
    window.keys = [];
    document.getElementById('control').focus();
    document.addEventListener('keydown', event => window.keys.push(event.key));
    </script>"""
    )

    async def check(
        page: Page, runner: Executor, answer: str | None, texts: list[str]
    ) -> None:
        if should_reject:
            assert await page.evaluate("window.activated") is False
            assert await page.evaluate("window.keys") == []
            is_checked = await page.evaluate(
                "Boolean(document.getElementById('control').checked)"
            )
            assert is_checked is False
            assert "FAILED:" in texts[1] and "not a text field" in texts[1]
        else:
            assert await page.locator("#control").inner_text() == "hi there"

    run_script(monkeypatch, ["type hi there\n", "done"], check, content)


@pytest.mark.parametrize("container", ["iframe", "shadow"])
def test_datetime_local_fields_in_frames_and_shadow_roots_accept_comma_separators(
    monkeypatch: pytest.MonkeyPatch, container: str
) -> None:
    if container == "iframe":
        content = (
            "<iframe id='frame' srcdoc='<input id=\"when\" type=\"datetime-local\">'></iframe>"
            "<script>const frame=document.getElementById('frame');"
            "frame.onload=()=>{frame.focus();frame.contentDocument.getElementById('when').focus()};</script>"
        )
        read_value = "document.getElementById('frame').contentDocument.getElementById('when').value"
    else:
        content = (
            "<div id='host'></div><script>"
            "const root=document.getElementById('host').attachShadow({mode:'open'});"
            'root.innerHTML=\'<input id="when" type="datetime-local">\';'
            "root.getElementById('when').focus();</script>"
        )
        read_value = (
            "document.getElementById('host').shadowRoot.getElementById('when').value"
        )

    async def check(
        page: Page, runner: Executor, answer: str | None, texts: list[str]
    ) -> None:
        assert await page.evaluate(read_value) == "2026-06-18T14:30"

    run_script(monkeypatch, ["type 2026-06-18, 14:30\n", "done"], check, content)


@pytest.mark.parametrize(
    ("page_html", "aim_px", "element_name", "expected_hit"),
    [
        (
            "<iframe id='frame' style='position:fixed;left:40px;top:40px;width:240px;height:140px;border:0' "
            'srcdoc=\'<button id="inner" style="position:fixed;left:40px;top:40px;width:80px;height:30px">Apply</button>\'></iframe>',
            (60, 60),
            "Apply",
            "button inner",
        ),
        (
            "<iframe id='frame' style='position:fixed;left:40px;top:40px;width:200px;height:100px;padding:25px;border:4px solid black' "
            'srcdoc=\'<button id="padded_inner" style="position:fixed;left:10px;top:15px;width:80px;height:30px">Apply</button>\'></iframe>',
            (95, 108),
            "Apply",
            "button padded_inner",
        ),
        (
            "<iframe id='frame' style='position:fixed;left:40px;top:40px;width:200px;height:100px;padding:25px;border:4px solid black' "
            'srcdoc=\'<button id="padded_inner" style="position:fixed;left:10px;top:25px;width:80px;height:30px">Apply</button>\'></iframe>',
            (105, 78),
            "Apply",
            "button padded_inner",
        ),
        (
            "<button id='outer' style='position:fixed;left:50px;top:30px;width:80px;height:30px'>Apply</button>"
            "<iframe id='frame' style='position:fixed;left:40px;top:70px;width:240px;height:140px;border:0' "
            'srcdoc=\'<div id="inside" style="position:fixed;left:0;top:0;width:200px;height:100px">Blank</div>\'></iframe>',
            (80, 90),
            "Apply",
            "div inside",
        ),
        (
            "<div id='outside' style='position:fixed;left:40px;top:20px;width:120px;height:40px'>Blank</div>"
            "<iframe id='frame' style='position:fixed;left:40px;top:65px;width:240px;height:140px;border:0' "
            'srcdoc=\'<button id="inner" style="position:fixed;left:10px;top:5px;width:80px;height:30px">Apply</button>\'></iframe>',
            (80, 45),
            "Apply",
            "div outside",
        ),
        (
            "<div id='host' style='position:fixed;left:40px;top:40px;width:200px;height:100px'></div>"
            "<script>const root=document.getElementById('host').attachShadow({mode:'open'});"
            'root.innerHTML=\'<button id="shadow_apply" style="position:fixed;left:60px;top:70px;width:80px;height:30px">Apply</button>\';</script>',
            (65, 50),
            "Apply",
            "button shadow_apply",
        ),
        (
            "<md-b id='host' style='position:fixed;left:40px;top:40px'>Delete</md-b>"
            "<button id='second_btn' style='position:fixed;left:130px;top:40px;width:90px;height:32px'>Delete all</button>"
            "<script>const root=document.getElementById('host').attachShadow({mode:'open'});"
            'root.innerHTML=\'<button id="first_btn" style="width:80px;height:32px"><slot></slot></button>\';</script>',
            (116, 56),
            "Delete",
            "button first_btn",
        ),
        (
            "<md-b id='host' style='position:fixed;left:40px;top:40px'><span id='slot_item'>Delete</span></md-b>"
            "<button id='second_btn' style='position:fixed;left:130px;top:40px;width:90px;height:32px'>Delete all</button>"
            "<script>const root=document.getElementById('host').attachShadow({mode:'open'});"
            'root.innerHTML=\'<button id="first_btn" style="width:80px;height:32px"><slot></slot></button>\';</script>',
            (116, 56),
            "Delete button",
            "button first_btn",
        ),
        (
            "<label id='dead' style='position:fixed;left:100px;top:100px;width:140px;height:24px'>Departure Date</label>"
            "<div id='picker' style='position:fixed;left:100px;top:132px;width:140px;height:32px'>2026-06-18</div>",
            (140, 148),
            "Departure Date",
            "div picker",
        ),
        (
            "<label id='linked' for='box' style='position:fixed;left:100px;top:100px;width:140px;height:24px'>Departure Date</label>"
            "<input id='box' type='checkbox' style='position:fixed;left:260px;top:100px'>"
            "<div id='blank' style='position:fixed;left:100px;top:132px;width:140px;height:32px'>Blank</div>",
            (140, 148),
            "Departure Date",
            "input box",
        ),
        (
            "<label id='listener_label' style='position:fixed;left:100px;top:100px;width:140px;height:24px'>Departure Date</label>"
            "<div id='blank' style='position:fixed;left:100px;top:132px;width:140px;height:32px'>Blank</div>"
            "<script>document.getElementById('listener_label').addEventListener('click', () => { window.top.activated = 'listener_label'; });</script>",
            (140, 148),
            "Departure Date",
            "activated listener_label",
        ),
        (
            "<div id='clickable_parent' style='position:fixed;left:100px;top:100px;width:140px;height:24px'>"
            "<label id='parent_label'>Departure Date</label></div>"
            "<div id='blank' style='position:fixed;left:100px;top:132px;width:140px;height:32px'>Blank</div>"
            "<script>document.getElementById('clickable_parent').addEventListener('click', () => { window.top.activated = 'clickable_parent'; });</script>",
            (140, 148),
            "Departure Date",
            "activated clickable_parent",
        ),
    ],
)
def test_snap_stays_within_the_hit_frame_and_handles_slots_padding_and_labels(
    page_html: str,
    aim_px: tuple[int, int],
    element_name: str,
    expected_hit: str,
) -> None:
    async def run() -> str:
        async with async_playwright() as playwright:
            try:
                browser = await playwright.chromium.launch()
            except Exception as exc:
                pytest.skip(f"no Chromium for Playwright: {exc}")
            page = await browser.new_page(viewport=options.VIEWPORT)
            await page.set_content(page_html)
            await page.evaluate(
                """() => {
                    const listen = root => root.addEventListener('click', event => {
                        const target = event.composedPath().find(
                            node => node.nodeType === 1 && (node.matches('button,input,label') || node.id)
                        );
                        const chosen = event.composedPath().find(
                            node => node.nodeType === 1 && node.tagName === 'BUTTON'
                        ) || target;
                        window.top.lastClicked = chosen.tagName.toLowerCase() + ' ' + chosen.id;
                    }, true);
                    listen(document);
                    for (const frame of document.querySelectorAll('iframe')) {
                        if (frame.contentDocument) listen(frame.contentDocument);
                    }
                }"""
            )
            runner = Executor("", "local", Tabs([page]), None, None)
            width, height = runner.image_size
            action = {
                "action": "click",
                "element": element_name,
                "x": round(aim_px[0] * 1000 / width),
                "y": round(aim_px[1] * 1000 / height),
            }

            await runner.snap(action)
            land_x, land_y = runner.pixel(action)
            await page.mouse.click(land_x, land_y)
            hit = str(
                await page.evaluate(
                    "window.activated ? 'activated ' + window.activated : window.lastClicked"
                )
            )
            await browser.close()
            return hit

    assert asyncio.run(run()) == expected_hit


def test_native_settle_receives_the_action_region(monkeypatch):
    settle = AsyncMock(return_value=None)
    monkeypatch.setattr(Executor, "native_settle", settle)
    two_acts_on_a_mac(monkeypatch, "click 700 600 Old", new_corner)
    region = settle.await_args.args[2]
    assert region == pytest.approx((0.6625, 0.54, 0.7375, 0.66))


@pytest.mark.parametrize(
    "case, unchanged",
    [
        ("partial", ["Guides"]),
        ("both", ["Grid", "Guides"]),
        ("success", []),
        ("single", []),
        ("separate", []),
        ("repeat", []),
        ("replaced", []),
        ("mixed", []),
        ("plain", []),
        ("disabled", []),
        ("interrupted", []),
        ("unreadable", []),
        ("native", ["Guides"]),
        ("one_plain", []),
        ("same_name", ["Grid"]),
    ],
)
def test_unchanged_controls_in_one_step(
    monkeypatch: pytest.MonkeyPatch, case: str, unchanged: list[str]
) -> None:
    """A change to Grid can hide a missed click on Guides in the same reply."""
    if case == "disabled":
        monkeypatch.setattr(
            checks,
            "settings",
            checks.settings.model_copy(update={"action_observation": False}),
        )
    else:
        pass
    grid = "" if case == "both" else "this.ariaPressed='true'"
    guides = {
        "success": "this.ariaChecked='true'",
        "replaced": "this.replaceWith(this.cloneNode(true))",
        "mixed": "this.ariaChecked='mixed'",
    }.get(case, "")
    state = "" if case == "plain" else 'role="switch" aria-checked="false"'
    content = f"""<style>button{{position:absolute;top:50px;width:120px;height:80px}}</style>
        <button style="left:40px" aria-pressed="false" onclick="{grid}">Grid</button>
        <button style="left:240px" {state} onclick="{guides}">Guides</button>"""
    if case == "native":
        content = """<input type="checkbox" style="position:absolute;left:60px;top:50px;width:80px;height:80px">
        <input type="checkbox" style="position:absolute;left:320px;top:50px;width:100px;height:80px" onclick="event.preventDefault()">"""
    elif case == "same_name":
        content = content.replace("Guides", "Grid")
    elif case == "one_plain":
        content = content.replace('aria-pressed="false"', "").replace(
            "this.ariaPressed='true'", "void 0"
        )
    else:
        pass
    first, second = "click 100 90 Grid\n", "click 300 90 Guides\n"
    if case == "same_name":
        second = second.replace("Guides", "Grid")
    else:
        pass
    reads = []

    def on_request(runner: Executor, number: int) -> None:
        if number != 1:
            return
        original = JSHandle.evaluate

        async def evaluate(handle: JSHandle, expression: str, arg=None):
            if expression != executor.UNCHANGED_CLICKS_JS:
                return await original(handle, expression, arg)
            reads.append(number)
            if case == "unreadable":
                raise PlaywrightError("document gone")
            if case == "interrupted":
                runner.may_act.clear()
                runner.may_act.set()
            return await original(handle, expression, arg)

        monkeypatch.setattr(JSHandle, "evaluate", evaluate)

    replies = {
        "single": [second],
        "separate": [first, second],
        "repeat": [second + second],
    }.get(case, [first + second])

    async def check(
        page: Page, runner: Executor, answer: str, texts: list[str]
    ) -> None:
        assert len(texts) >= len(replies) + 2
        notes = [
            line
            for text in texts
            for line in text.splitlines()
            if "unchanged since click" in line
        ]
        assert len(notes) == len(unchanged)
        for name, line in zip(unchanged, notes, strict=True):
            assert name in line and "off" in line
        assert "unchanged since click" not in texts[-1]
        assert all("unchanged since click" not in line for line in runner.history)
        if case == "native":
            assert await page.locator("input").first.is_checked()
            assert not await page.locator("input").last.is_checked()
        else:
            assert await page.locator("button").last.get_attribute("aria-checked") == {
                "success": "true",
                "mixed": "mixed",
                "plain": None,
            }.get(case, "false")
        if case == "same_name":
            assert notes[0].startswith("click 300 90")
        if case in ("disabled", "single", "separate"):
            assert not reads
        elif case in ("interrupted", "unreadable", "partial"):
            assert reads

    run_script(
        monkeypatch,
        [*replies, "wait\n", "done Finished"],
        check,
        content,
        on_request=on_request,
    )
