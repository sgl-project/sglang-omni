"""A long text is typed while the model is still writing it."""

import asyncio
import json
from collections.abc import AsyncIterator, Mapping
from typing import Literal
from unittest.mock import AsyncMock

import httpx
import pytest
from gateway.executor import browser as executor_browser
from gateway.executor import model, options
from gateway.executor.executor import Executor
from gateway.executor.tabs import Tabs
from gateway.session.gateway import Gateway
from gateway.session.memory import EventKind
from patching import patch_all
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import Page, async_playwright

FIELDS = """<body style="margin:0"><textarea style="width:100%;height:300px"></textarea>
<input aria-label=Other><script>window.letters=0;document.onkeydown=e=>{if(e.key.length===1&&!e.ctrlKey&&!e.metaKey)window.letters++}</script>"""
# An editor of paragraphs. With drops=true it loses lines that are entered after others, as Lexical does.
EDITOR = """<body style="margin:0"><div contenteditable style="height:300px"><p><br></p></div><script>const drops=%s;
document.querySelector("div").addEventListener("beforeinput",e=>{
if(drops&&e.data?.includes("\\n")&&getSelection().isCollapsed&&e.target.innerText.trim())e.preventDefault()})</script>"""
LINES = (
    "Plan for Friday, please read it before we meet:\n- fix the login page for all of the browsers that people still use\n\n"
    "- write the notes for the new version, and then send them around to everybody in the team"
)
FIRST = "Dear team, thank you all for the work on the release this week. "
REST = "The next one is planned for Friday, so please send your notes by Thursday."


def read_reply(
    monkeypatch: pytest.MonkeyPatch, reply: str, in_parts: bool
) -> list[tuple[dict, str]]:
    async def deltas(
        self: Executor, client: httpx.AsyncClient, image: str, text: str
    ) -> AsyncIterator[str]:
        for start in range(0, len(reply), 3):
            yield reply[start : start + 3]

    monkeypatch.setattr(Executor, "deltas", deltas)

    async def run() -> list[tuple[dict, str]]:
        runner = Executor("", "local", Tabs([AsyncMock()]), None, None)
        stream = runner.ask_model(None, "t", [], "", b"", None, "", in_parts)
        return [step async for step in stream]

    return asyncio.run(run())


@pytest.mark.parametrize(
    "command",
    [
        "type " + FIRST + REST,
        "append " + FIRST + "\n\n" + REST + "\nenter the room, not the key",
        "type_json " + json.dumps(FIRST + '\n"' + REST + '"\n'),
        "append_json " + json.dumps("明天下午三点开会，请大家准时参加。😀" * 6),
        "type " + "明天下午三点开会，请大家准时参加。" * 6,
        "type " + FIRST + FIRST + "x" * 45 + "`  </think>",
        # The "ask" of the next line would make the rest long enough for a part.
        "type " + FIRST + "x" * 37,
        "type_json " + json.dumps(FIRST + FIRST + "x" * 45 + ".\n"),
        "type_json " + json.dumps(FIRST + "\n\n\n- a b\n\n\n- c d\n" * 3 + REST),
    ],
)
def test_the_parts_are_the_text_that_was_typed_at_once(
    monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    reply = f"click 5 5 Body\n{command}\nask enter\nkey Tab\n"
    whole = read_reply(monkeypatch, reply, in_parts=False)
    parts = read_reply(monkeypatch, reply, in_parts=True)
    typing = [action for action, _ in parts if action["action"] in ("type", "append")]
    assert len(typing) > 1
    # A line break that is typed alone sends the message in some chat boxes.
    assert all(action["text"].strip() for action in typing)
    # The caret can be one character early for each line break, and must still be in the last line.
    assert all(
        len(action["text"].rpartition("\n")[2]) > action["text"].count("\n")
        for action in typing[:-1]
    )
    assert "".join(action["text"] for action in typing) == whole[1][0]["text"]
    assert parts[len(typing)][1] == whole[1][1]
    assert parts[len(typing) + 1 :] == whole[2:]


@pytest.mark.parametrize(
    "reply",
    [
        "type weather in Pittsburgh\nenter\n",
        "type " + "1" * model.TEXT_PART_CHARS + ".50\nenter\n",
        'type_json "eggs\\nbread"\nkey Tab\n',
        # Plain type refuses a JSON string, and only its end shows that it is one.
        "type " + json.dumps(FIRST + "\n" + REST) + "\n",
    ],
)
def test_a_short_or_refused_text_is_one_action(
    monkeypatch: pytest.MonkeyPatch, reply: str
) -> None:
    assert read_reply(monkeypatch, reply, in_parts=True) == read_reply(
        monkeypatch, reply, in_parts=False
    )


@pytest.mark.parametrize("command", ["type", "append"])
@pytest.mark.parametrize("spaces", [" ", "   "])
def test_a_leading_tab_never_types_in_the_first_cell(
    monkeypatch: pytest.MonkeyPatch, command: str, spaces: str
) -> None:
    reply = f"{command}{spaces}\t{FIRST}{REST}\n"
    [(action, _)] = read_reply(monkeypatch, reply, in_parts=True)
    assert action["action"] == "unreadable"
    assert f"{command}_json" in action["message"]


def run_typing(
    monkeypatch: pytest.MonkeyPatch,
    replies: list[list[str]],
    between,
    check,
    html: str = FIELDS,
) -> None:
    """Streams each reply in its pieces. between(page, runner) runs before the last piece of the first reply."""
    texts: list[str] = []
    events: list[dict] = []

    async def run() -> None:
        async with async_playwright() as playwright:
            try:
                browser = await playwright.chromium.launch()
            except Exception as exc:
                pytest.skip(f"no Chromium for Playwright: {exc}")
            page = await browser.new_page(viewport=options.VIEWPORT)
            await page.set_content(html)

            async def deltas(
                self: Executor, client: httpx.AsyncClient, image: str, text: str
            ) -> AsyncIterator[str]:
                texts.append(text)
                *pieces, last = replies[len(texts) - 1]
                for piece in pieces:
                    yield piece
                if len(texts) == 1:
                    await between(page, runner)
                else:
                    pass
                yield last

            monkeypatch.setattr(Executor, "deltas", deltas)
            monkeypatch.setattr(executor_browser, "SETTLE_S", 0)

            async def emit(event: dict) -> None:
                events.append(json.loads(json.dumps(event, default=str)))

            runner = Executor(
                "", "local", Tabs([page]), emit, AsyncMock(return_value=True)
            )
            runner.may_act.set()
            await asyncio.wait_for(runner.run("Write the mail"), 30)
            await check(page, runner, texts, events)
            await browser.close()

    asyncio.run(run())


@pytest.mark.parametrize("command", ["type", "type_json"])
def test_the_start_is_on_the_page_before_the_reply_ends(
    monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    line = f"{command} " + (
        FIRST + REST if command == "type" else json.dumps(FIRST + REST)
    )

    async def between(page: Page, runner: Executor) -> None:
        shown = await page.input_value("textarea")
        assert len(shown) >= model.TEXT_PART_CHARS and (FIRST + REST).startswith(shown)

    async def check(page, runner, texts, events) -> None:
        assert await page.input_value("textarea") == FIRST + REST
        # Only the lines of a JSON text can be list items, which key presses would let an editor reformat.
        letters = len(FIRST + REST) if command == "type" else 0
        assert await page.evaluate("window.letters") == letters
        # One text stays one action, one line of the history and one row on the page.
        assert [metric.action for metric in runner.metrics][1:] == [
            {"action": "type", "text": FIRST + REST}
        ]
        assert texts[1].endswith(f"click 500 125 Body\n{line}")
        typing = [e for e in events if e.get("action", {}).get("action") == "type"]
        assert [e["type"] for e in typing].count("action") == 1
        assert len({e["action_id"] for e in typing}) == 1
        assert typing[-1]["type"] == "action_text"
        assert typing[-1]["action"]["text"] == FIRST + REST

    pieces = ["click 500 125 Body\n", line[:75], line[75:] + "\n"]
    run_typing(monkeypatch, [pieces, ["done Written"]], between, check)


def test_a_streamed_second_row_starts_in_the_next_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A split before the line break put the second row in the last cell of the first."""
    html = """<table role="grid"><tr><td><input><td><input>
    <tr><td><input id="next"><td><input></table>
    <script>document.querySelector("input").focus();
    document.onkeydown=e=>{if(e.key==="Enter")document.getElementById("next").focus()}</script>"""
    pieces = [
        r'type_json "Introduction to Astronomy\tNorth Campus Hall\n文',
        '学\\t东楼"\n',
    ]

    async def check(
        page: Page,
        runner: Executor,
        texts: list[str],
        events: list[Mapping[str, object]],
    ) -> None:
        values = await page.eval_on_selector_all(
            "input", "fields=>fields.map(e=>e.value)"
        )
        assert values == [
            "Introduction to Astronomy",
            "North Campus Hall",
            "文学",
            "东楼",
        ]
        assert not any(event.get("status") == "skipped" for event in events)

    run_typing(monkeypatch, [pieces, ["done"]], AsyncMock(), check, html)


@pytest.mark.parametrize("ending", ["", "\n"])
def test_streamed_rows_do_not_repeat_in_the_last_focused_cell(
    monkeypatch: pytest.MonkeyPatch, ending: str
) -> None:
    """Checking all rows in one editable cell rewrote the last value or the next row."""
    html = """<table role="grid" id="courses">
    <tr><td>Art<td><tr><td><td><tr><td>Music<td>North</table>
    <script>
    for (const cell of courses.querySelectorAll("td")) {
        cell.role = "gridcell";
        cell.contentEditable = "true";
    }
    courses.rows[0].cells[0].focus();
    courses.onkeydown = e => {
        if (e.key !== "Enter") return;
        e.preventDefault();
        courses.rows[e.target.parentElement.rowIndex + 1]?.cells[0].focus();
    };</script>"""
    prefix = "Introduction to applied mathematics for engineers"
    text = prefix + " Labs\tEast\nMusic\tWest" + ending

    async def between(page: Page, runner: Executor) -> None:
        assert await page.locator("td").first.inner_text() == prefix

    async def check(
        page: Page,
        runner: Executor,
        texts: list[str],
        events: list[Mapping[str, object]],
    ) -> None:
        assert await page.locator("td").all_inner_texts() == [
            prefix + " Labs",
            "East",
            "Music",
            "West",
            "Music",
            "North",
        ]
        assert not any(event.get("status") == "skipped" for event in events)

    line = "type_json " + json.dumps(text)
    split = line.index(" Labs") + 2
    pieces = [line[:split], line[split:] + "\n"]
    run_typing(monkeypatch, [pieces, ["done"]], between, check, html)


@pytest.mark.parametrize("drops", ["false", "true"])
@pytest.mark.parametrize("text", [LINES, FIRST + "\n- bring the notes"])
def test_a_rich_editor_never_shows_a_wrong_text(
    monkeypatch: pytest.MonkeyPatch, text: str, drops: str
) -> None:
    async def between(page: Page, runner: Executor) -> None:
        shown = await page.inner_text("div")
        assert len(shown) >= 40
        assert "".join(text.split()).startswith("".join(shown.split()))
        assert ("write the notes" in shown) == (text == LINES and drops == "false")

    async def check(page, runner, texts, events) -> None:
        paragraphs = await page.eval_on_selector_all(
            "p", "all=>all.map(p=>p.textContent)"
        )
        assert [line.rstrip() for line in paragraphs] == [
            line.rstrip() for line in text.split("\n")
        ]

    encoded = json.dumps(text)
    pieces = [encoded[start : start + 9] for start in range(0, len(encoded) - 9, 9)]
    pieces = ["click 500 125 Body\ntype_json ", *pieces]
    pieces.append(encoded[9 * (len(pieces) - 1) :] + "\n")
    run_typing(monkeypatch, [pieces, ["done Written"]], between, check, EDITOR % drops)


def test_an_append_to_a_rich_editor_waits_for_the_whole_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def between(page: Page, runner: Executor) -> None:
        assert (await page.inner_text("div")).strip() == "Hello"

    async def check(page, runner, texts, events) -> None:
        assert (await page.inner_text("div")).strip() == "Hello" + FIRST + REST

    pieces = ["click 500 125 Body\n", "append " + FIRST, REST + "\n"]
    html = (EDITOR % "false").replace("<br>", "Hello")
    run_typing(monkeypatch, [pieces, ["done Written"]], between, check, html)


def test_a_field_that_stops_answering_is_reported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def between(page: Page, runner: Executor) -> None:
        runner.enter_text = AsyncMock(side_effect=PlaywrightError("gone"))

    async def check(page, runner, texts, events) -> None:
        assert "the rest of the text was not typed" in texts[1]

    pieces = ["click 500 125 Body\n", "type " + FIRST, REST + "\nkey Tab\n"]
    run_typing(monkeypatch, [pieces, ["done Written"]], between, check)


COURSE_TITLE = "Introduction to applied mathematics for engineers"
TITLE_LIMIT = f"maxlength={len(COURSE_TITLE)}"


@pytest.mark.parametrize(
    ("first", "second", "third", "title", "expected", "error"),
    [
        ("readonly", "", "", "CS101", ["CS102", "", ""], "read-only"),
        ("", "readonly", "", "CS101", ["CS101", "", ""], "read-only"),
        ("", "maxlength=2", "", "CS101", ["CS101", "", ""], "maxlength"),
        ("", "disabled", "readonly", "CS101", ["CS101", "", ""], "focus did not move"),
        ("readonly", "", "", "", ["CS102", "A😀", "East"], ""),
        (
            "maxlength=5",
            "maxlength=3 value=Mon",
            "",
            "CS101",
            ["CS101", "A😀", "East"],
            "",
        ),
        (TITLE_LIMIT, "", "", COURSE_TITLE, [COURSE_TITLE, "A😀", "East"], ""),
        (
            TITLE_LIMIT,
            "readonly",
            "",
            COURSE_TITLE,
            [COURSE_TITLE, "", ""],
            "read-only",
        ),
    ],
)
def test_grid_cells_check_only_their_own_text(
    monkeypatch: pytest.MonkeyPatch,
    first: str,
    second: str,
    third: str,
    title: str,
    expected: list[str],
    error: str,
) -> None:
    """A grid filled later cells after a rejected value or charged them to the first cell's limit."""
    html = f"""<table><tr><td><input {first} value=CS102><td><input {second}><td><input {third}>
    <tr><td>ENG<td>Fri<td>West<tr><td>ART<td>Wed<td>Hall</table>
    <script>document.querySelector("input").focus();window.enters=0;
    document.onkeydown=e=>{{if(e.key==="Enter")enters++}}</script>"""
    pieces = [f'type_json "{title}\\tA', '😀\\tEast\\n"\n']

    async def between(page: Page, runner: Executor) -> None:
        before = title if title == COURSE_TITLE else "CS102"
        assert await page.locator("input").first.input_value() == before

    async def check(
        page: Page,
        runner: Executor,
        texts: list[str],
        events: list[Mapping[str, object]],
    ) -> None:
        values = await page.locator("input").evaluate_all(
            "fields => fields.map(e => e.value)"
        )
        assert values == expected
        assert await page.evaluate("enters") == (0 if error else 1)
        if error:
            (failure,) = [e for e in events if e.get("status") == "failed"]
            assert error in failure["message"]
            assert failure["type"] == (
                "action_feedback" if title == COURSE_TITLE else "action"
            )
        else:
            assert not any(e.get("status") in ("failed", "skipped") for e in events)

    run_typing(monkeypatch, [pieces, ["done"]], between, check, html)


def test_maxlength_rejects_the_first_part_and_allows_a_shorter_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def check(
        page: Page,
        runner: Executor,
        texts: list[str],
        events: list[Mapping[str, object]],
    ) -> None:
        assert "FAILED:" in texts[1] and "maxlength" in texts[1]
        assert "key Tab" not in texts[1]
        assert "inserted" not in runner.metrics[1].action
        assert await page.input_value("textarea") == "A😀B"
        assert await page.input_value("input") == ""

    pieces = ["click 500 125 Body\n", 'type_json "' + FIRST, REST + '"\nkey Tab\n']
    html = FIELDS.replace("<textarea ", "<textarea maxlength=4 ")
    replies = [pieces, ['type_json "A😀B"\n'], ["done Written"]]
    run_typing(monkeypatch, replies, AsyncMock(), check, html)


def test_maxlength_preserves_the_parts_already_typed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prefix = ""

    async def between(page: Page, runner: Executor) -> None:
        nonlocal prefix
        prefix = await page.input_value("textarea")
        assert len(prefix) > len(FIRST) and (FIRST + REST).startswith(prefix)
        await page.locator("textarea").evaluate(
            "field=>field.maxLength=field.value.length+1"
        )

    async def check(
        page: Page,
        runner: Executor,
        texts: list[str],
        events: list[Mapping[str, object]],
    ) -> None:
        assert await page.input_value("textarea") == prefix
        assert await page.evaluate("document.activeElement.matches('textarea')")
        assert runner.metrics[-1].action["text"] == prefix
        assert prefix in texts[1] and "maxlength" in texts[1]
        assert "Thursday" not in texts[1] and "key Tab" not in texts[1]
        feedback = next(event for event in events if event["type"] == "action_feedback")
        assert feedback["status"] == "failed" and "maxlength" in feedback["message"]

    pieces = ["click 500 125 Body\n", 'type_json "' + FIRST, REST, '"\nkey Tab\n']
    run_typing(monkeypatch, [pieces, ["done Checked"]], between, check)


def test_the_rest_never_goes_into_another_field(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def between(page: Page, runner: Executor) -> None:
        await page.focus("input")

    async def check(page, runner, texts, events) -> None:
        assert await page.input_value("input") == ""
        assert FIRST.startswith(await page.input_value("textarea"))
        assert "the rest of the text was not typed" in texts[1]
        assert "key Tab" not in texts[1]

    pieces = ["click 500 125 Body\n", "type " + FIRST, REST + "\nkey Tab\n"]
    run_typing(monkeypatch, [pieces, ["done Written"]], between, check)


@pytest.mark.parametrize("move_to", [None, "inside", "outside"])
def test_typing_stays_in_the_original_field_in_a_frame(
    monkeypatch: pytest.MonkeyPatch, move_to: Literal["inside", "outside"] | None
) -> None:
    """The rest of a message went to a different field when the first was in a frame."""
    on_input = (
        "oninput='this.nextElementSibling.focus()'" if move_to == "inside" else ""
    )
    content = f"""<iframe sandbox="allow-scripts" style="width:100%;height:300px"
srcdoc="<textarea {on_input} style='width:100%;height:200px'></textarea><input value=Keep>"></iframe>
<input value=Keep>"""
    prefix = ""

    async def between(page: Page, runner: Executor) -> None:
        nonlocal prefix
        frame = page.frames[1]
        prefix = await frame.input_value("textarea")
        assert prefix and FIRST.startswith(prefix)
        if move_to == "inside":
            assert await frame.evaluate("document.activeElement.matches('input')")
        elif move_to == "outside":
            await page.focus("input")
        else:
            pass

    async def check(
        page: Page,
        runner: Executor,
        texts: list[str],
        events: list[Mapping[str, object]],
    ) -> None:
        frame = page.frames[1]
        assert await frame.input_value("input") == "Keep"
        assert await page.input_value("input") == "Keep"
        assert await frame.input_value("textarea") == (
            prefix if move_to else FIRST + REST
        )
        assert ("the rest of the text was not typed" in texts[1]) == bool(move_to)
        assert ("key Tab" in texts[1]) == (not move_to)
        assert any(event.get("status") == "skipped" for event in events) == bool(
            move_to
        )

    pieces = ["click 500 125 Body\n", 'type_json "' + FIRST, REST + '"\nkey Tab\n']
    run_typing(monkeypatch, [pieces, ["done Written"]], between, check, content)


def test_a_stop_ends_the_typing(monkeypatch: pytest.MonkeyPatch) -> None:
    async def between(page: Page, runner: Executor) -> None:
        runner.stopped.set()

    async def check(page, runner, texts, events) -> None:
        shown = await page.input_value("textarea")
        assert shown and FIRST.startswith(shown)
        assert len(texts) == 1

    pieces = ["click 500 125 Body\n", "type " + FIRST, REST + "\nkey Tab\n"]
    run_typing(monkeypatch, [pieces], between, check)


def test_typing_waits_while_the_user_speaks(monkeypatch: pytest.MonkeyPatch) -> None:
    async def speak(page: Page, runner: Executor) -> None:
        await asyncio.sleep(0.3)
        assert FIRST.startswith(await page.input_value("textarea"))
        runner.may_act.set()

    async def between(page: Page, runner: Executor) -> None:
        runner.may_act.clear()
        speaking.append(asyncio.create_task(speak(page, runner)))

    async def check(page, runner, texts, events) -> None:
        await speaking[0]
        assert await page.input_value("textarea") == FIRST + REST

    speaking: list[asyncio.Task] = []
    pieces = ["click 500 125 Body\n", "type " + FIRST, REST + "\n"]
    run_typing(monkeypatch, [pieces, ["done Written"]], between, check)


def test_a_cut_off_json_text_goes_on_where_it_ends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    encoded = json.dumps(FIRST + REST)

    async def between(page: Page, runner: Executor) -> None:
        shown = await page.input_value("textarea")
        replies[1][0] = "append_json " + json.dumps((FIRST + REST)[len(shown) :]) + "\n"

    async def check(page, runner, texts, events) -> None:
        assert await page.input_value("textarea") == FIRST + REST
        assert "No text was entered" not in texts[1]
        assert "is entered up to" in texts[1] and "append_json" in texts[1]

    replies = [
        ["click 500 125 Body\n", "type_json " + encoded[:70], encoded[70:72]],
        [""],
        ["done Written"],
    ]
    run_typing(monkeypatch, replies, between, check)


@pytest.mark.parametrize("after", ["", "question Who reads it?\n", "key Tab\n"])
def test_a_text_whose_reply_is_lost_is_not_taken_for_the_whole_text(
    monkeypatch: pytest.MonkeyPatch, after: str
) -> None:
    async def between(page: Page, runner: Executor) -> None:
        raise httpx.RemoteProtocolError("closed without a complete message")

    async def check(page, runner, texts, events) -> None:
        shown = await page.input_value("textarea")
        if after:
            assert shown == FIRST + REST and "CUT OFF" not in texts[1]
        else:
            assert shown and FIRST.startswith(shown)
            assert f"\ntype {shown.rstrip()}   CUT OFF:" in texts[1]

    patch_all(monkeypatch, "executor", "LOST_REPLY_WAITS_S", (0, 0, 0))
    rest = [REST + "\n" + after] if after else []
    pieces = ["click 500 125 Body\n", "type " + FIRST, *rest, ""]
    run_typing(monkeypatch, [pieces, ["done Written"]], between, check)


def test_memory_keeps_a_growing_text_as_one_action() -> None:
    gateway = Gateway()
    gateway.memory.record(EventKind.INSTRUCTION, "Write the mail")
    grown = {"type": "action_text", "action": {"action": "type", "text": "Dear team"}}
    asyncio.run(gateway.on_executor_event(grown))
    assert gateway.memory.lines() == ['User: "Write the mail"']
    assert not gateway.task_actions
    first = {
        "type": "action",
        "action": {"action": "type", "text": "Dear"},
        "model_ms": 0,
        "prompt_tokens": 0,
    }
    asyncio.run(gateway.on_executor_event(first))
    asyncio.run(gateway.on_executor_event(grown))
    assert gateway.memory.lines()[1:] == ["  you: type Dear team"]
    assert gateway.task_actions == ["type Dear team"]
