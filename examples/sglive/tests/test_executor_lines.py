"""The screenshot executor's line commands, run against a local page with scripted model replies."""

import asyncio
from unittest.mock import AsyncMock

import httpx
import pytest
from gateway import executor
from gateway.executor import Executor, Tabs
from playwright.async_api import async_playwright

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
    events: list[dict] | None = None,
    *,
    requested_clicks: int | None = None,
    group_width: int = 1,
) -> None:
    """Runs one request whose model turns are replies, then check(page, runner, answer, texts)."""
    texts: list[str] = []

    async def deltas(self, client, image: str, text: str):
        texts.append(text)
        yield replies[len(texts) - 1] if len(texts) <= len(replies) else "done"

    monkeypatch.setattr(Executor, "deltas", deltas)
    monkeypatch.setattr(executor, "SETTLE_S", 0)

    async def run() -> None:
        async with async_playwright() as playwright:
            try:
                browser = await playwright.chromium.launch()
            except Exception as exc:
                pytest.skip(f"no Chromium for Playwright: {exc}")
            page = await browser.new_page(viewport=executor.VIEWPORT)
            await page.set_content(content)

            async def emit(event: dict) -> None:
                if events is not None:
                    events.append(event)

            runner = Executor("", "local", Tabs([page]), emit, lambda action: True)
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


@pytest.mark.parametrize("line", ["scroll DY", "click the Send button", "select 10 20"])
def test_malformed_line_is_a_failed_step(
    monkeypatch: pytest.MonkeyPatch, line: str
) -> None:
    async def check(page, runner, answer, texts) -> None:
        assert answer == "fixed"
        assert "not a valid command" in texts[1]

    run_script(monkeypatch, [line + "\n", "done fixed"], check)


def test_done_answer_keeps_every_line(monkeypatch: pytest.MonkeyPatch) -> None:
    async def check(page, runner, answer, texts) -> None:
        assert answer == "first line\nsecond line"

    run_script(monkeypatch, ["done first line\nsecond line\n"], check)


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


def test_click_beside_a_named_link_snaps_onto_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def check(page, runner, answer, texts) -> None:
        assert await page.title() == "pricing"

    # The padding of the li sits left of the link, so this click hits the li, not the link.
    run_script(monkeypatch, ["click 80 30 Pricing link\n", "done"], check)


def test_grid_sentence_is_replaceable() -> None:
    # The Claude prompt and bench/sts_steps.py swap this sentence for pixels; a reworded prompt would silently keep the grid.
    assert executor.GRID_COORDS in executor.SYSTEM_PROMPT


def test_snap_needs_every_word_of_the_name() -> None:
    # A miss named "Save draft" used to land on the nearer "Delete draft", which shares one word.
    target = {"tag": "button", "control": True, "text": "x"}
    words = executor.name_words("Save draft")
    assert not executor.hits_named(words, {**target, "text": "Delete draft"})
    assert executor.hits_named(words, {**target, "text": "Save draft"})
    assert executor.hits_named(words, {"tag": "canvas", "control": False, "text": ""})


def test_malformed_numbered_click_is_a_failed_step() -> None:
    runner = Executor("", "local", Tabs([None]), None, None)
    assert runner.read_action("click #send") == {"action": "unreadable"}


def test_snap_matches_whole_words() -> None:
    words = executor.name_words("Save draft")
    target = {"tag": "button", "control": True, "text": "delete-unsaved-draft"}
    assert not executor.hits_named(words, target)
    assert executor.hits_named(
        executor.name_words("发送"), {**target, "text": "发送邮件"}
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
            page = await browser.new_page(viewport=executor.VIEWPORT)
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
            page = await browser.new_page(viewport=executor.VIEWPORT)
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
            await runner.snap(action)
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


def test_role_words_name_a_kind() -> None:
    assert executor.name_kind("Pro Plan radio button") == executor.KINDS["radio"]
    assert executor.name_kind("Call mom checkbox") == executor.KINDS["checkbox"]
    assert executor.name_kind("Pricing link") == executor.KINDS["link"]
    assert executor.name_kind("Call mom") == ""
    assert executor.name_words("Dark mode radio") == ["dark", "mode"]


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


def test_no_effect_click_elsewhere_keeps_the_plain_note(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def check(page, runner, answer, texts) -> None:
        assert "NO EFFECT" in texts[2]
        assert "write enter" not in texts[2]

    click = "click 900 900 empty space\n"
    run_script(monkeypatch, [click, click, "done"], check)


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
    action = executor.parse_action(line)
    name = action["option" if action["action"] == "select" else "element"]
    assert (action["action"], action["x"], action["y"], name) == expected


@pytest.mark.parametrize(
    "line,option", [("select 10 20 ,foo", ",foo"), ("select 10, 20 , ", ",")]
)
def test_a_comma_after_the_coordinates_belongs_to_the_option(
    line: str, option: str
) -> None:
    assert executor.parse_action(line)["option"] == option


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
    ],
)
def test_a_line_whose_coordinates_can_be_read_two_ways_is_not_a_command(
    line: str,
) -> None:
    with pytest.raises(ValueError):
        executor.parse_action(line)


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


def test_the_command_after_a_text_of_several_lines_still_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def check(page, runner, answer, texts) -> None:
        values = await page.evaluate(READ_FIELDS)
        assert values[0] == "one\ntwo\nthree\nfour"
        assert values[2] == "Bob"

    reply = "click 500 125 Body\ntype one\ntwo\nappend \nthree\nfour\nclick 500 625 Name\ntype Bob"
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


def test_an_indented_text_without_effect_still_counts_as_stuck(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def check(page, runner, answer, texts) -> None:
        assert "NO EFFECT" in texts[-1] and len(texts) < 6

    replies = ["type def f():\n    return 1"] * 8
    run_script(monkeypatch, replies, check, "<body>Nothing to type into</body>")


@pytest.mark.parametrize("after, marked", [("done", True), ("enter\n", False)])
def test_click_mark_stays_until_the_next_action(
    monkeypatch: pytest.MonkeyPatch, after: str, marked: bool
) -> None:
    monkeypatch.setattr(executor, "CLICK_MARK", True)

    async def check(page, runner, answer, texts) -> None:
        assert await page.title() == "pricing"
        assert (
            await page.evaluate("!!document.getElementById('__sglive_mark')") is marked
        )

    run_script(monkeypatch, ["click 80 30 Pricing link\n", after, "done"], check)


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
