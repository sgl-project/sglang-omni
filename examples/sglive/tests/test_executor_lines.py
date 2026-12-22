"""The screenshot executor's line commands, run against a local page with scripted model replies."""

import asyncio
from unittest.mock import AsyncMock, Mock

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
    monkeypatch: pytest.MonkeyPatch, replies: list[str], check, content: str = PAGE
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
            events: list[dict] = []

            async def emit(event: dict) -> None:
                events.append(event)

            runner = Executor("", "local", Tabs([page]), emit, lambda action: True)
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

    run_script(monkeypatch, ["select 990 990 Large\n", "done gave up"], check)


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
    "enabled,progress",
    [(False, ""), (True, ""), (True, "Source"), (True, "Destination")],
)
def test_repeated_click_sequence_feedback(
    monkeypatch: pytest.MonkeyPatch, enabled: bool, progress: str
) -> None:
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


def test_click_sequence_resets_on_another_action(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(executor, "CLICK_SEQUENCE_HINT", True)
    batch = "click 250 500 Source\nclick 750 500 Destination\n"

    async def check(page, runner, answer, texts) -> None:
        assert len(texts) == 6
        assert all("BATCH COUNT" not in text for text in texts)

    run_script(
        monkeypatch, [batch, batch, "key ArrowDown", batch, batch, "done"], check
    )


def test_small_distant_change_does_not_suggest_a_stall():
    before = executor.ScreenSample(b"score 3")
    current = before.next_sample(b"score 4")
    batch = [(250, 500), (750, 500)]
    assert executor.sequence_feedback(before, current, batch, 4) == (
        "BATCH COUNT: 4 consecutive rounds of 2 clicks already executed."
    )
    assert "REPEATED CLICKS" in executor.sequence_feedback(
        current, current.next_sample(current.data), batch, 4
    )


def test_counter_advances_away_from_clicks(monkeypatch):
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
    monkeypatch.setattr(executor, "CLICK_SEQUENCE_HINT", True)
    pair = "click 250 500 A\nclick 750 500 B\n"

    async def check(page, runner, answer, texts):
        assert len(texts) == 5
        assert all("BATCH COUNT" not in t for t in texts)

    run_script(
        monkeypatch, [pair, pair, different, pair, "done"], check, "<p>Empty</p>"
    )


def test_count_reports_executed_rounds_without_truncating_reply(monkeypatch):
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
def test_blink_preserves_no_effect(monkeypatch, enabled):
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
            assert text.count("NO EFFECT") == i
            assert ("BATCH COUNT" in text) == (enabled and i >= 3)

    run_script(monkeypatch, [batch] * 4 + ["done"], check, html)


@pytest.mark.parametrize("switch_window", [False, True])
def test_mac_table_refresh_and_window_change(monkeypatch, switch_window):
    monkeypatch.setattr(executor, "CLICK_SEQUENCE_HINT", True)
    monkeypatch.setattr(executor, "DESKTOP", True)
    monkeypatch.setattr(executor, "MACOS", True)
    monkeypatch.setattr(executor, "SETTLE_S", 0)
    page = Mock()
    original = Mock(image_size=(1280, 800))
    other = Mock(image_size=(1280, 800))
    page.foreground.return_value = original
    page.title = AsyncMock(return_value="Test")
    page.act = AsyncMock()
    page.screenshot = AsyncMock(return_value=b"same")
    control = {"role": "button", "name": "Other"}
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
    monkeypatch.setattr(executor, "looks_same", lambda *args: True)
    actor = Executor("", "local", Tabs([page]), AsyncMock(), AsyncMock())
    actor.may_act.set()
    actor.allowed = AsyncMock(return_value=True)
    asyncio.run(actor.run("repeat"))
    assert page.act.await_count == 10
    assert ("BATCH COUNT: 3" in prompts[3]) == (not switch_window)
    assert f"BATCH COUNT: {3 if switch_window else 5} rounds" in prompts[-1]


def test_settle_without_click_history(monkeypatch):
    """The listen-ahead path settles a click before the executor starts its own run."""
    actor = Executor("", "local", Tabs([Mock()]), AsyncMock(), AsyncMock())
    monkeypatch.setattr(executor, "SETTLE_S", 0)
    asyncio.run(actor.settle("", [], None, None))
