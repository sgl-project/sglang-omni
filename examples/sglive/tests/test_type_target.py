"""Where typed text goes when the focus is not on a text field, run in a real page with scripted model replies."""

import asyncio
import html
from unittest.mock import AsyncMock

import pytest
from gateway import executor
from gateway.executor import Executor, Tabs
from playwright.async_api import Page, Route, async_playwright

# Note (Jiaxin Deng): the page counts what reaches it, also from a frame, so a key that was not to go out is seen.
STYLE = """<!doctype html><style>body{margin:0}.at{position:absolute;left:0;top:0;width:400px;height:50px}</style>
<script>window.keys = []; window.presses = 0;
addEventListener('keydown', e => top.keys.push(e.key), true);
addEventListener('click', () => top.presses++, true)</script>"""
CLICK = "click 100 30 Visit date\n"


def run_script(
    monkeypatch: pytest.MonkeyPatch, content: str, replies: list[str], check
) -> None:
    """Runs one request whose model turns are replies, then check(page, runner, prompts)."""
    prompts: list[str] = []

    async def deltas(self, client, image: str, text: str):
        prompts.append(text)
        yield replies[len(prompts) - 1] if len(prompts) <= len(replies) else "done"

    monkeypatch.setattr(Executor, "deltas", deltas)
    monkeypatch.setattr(executor, "SETTLE_S", 0)

    async def run() -> None:
        async with async_playwright() as playwright:
            try:
                browser = await playwright.chromium.launch()
            except Exception as exc:
                pytest.skip(f"no Chromium for Playwright: {exc}")
            page = await browser.new_page(viewport=executor.VIEWPORT)
            await page.set_content(STYLE + content)
            runner = Executor(
                "", "local", Tabs([page]), AsyncMock(), AsyncMock(return_value=True)
            )
            runner.may_act.set()
            try:
                await asyncio.wait_for(runner.run("request"), timeout=60)
                await check(page, runner, prompts)
            finally:
                await browser.close()

    asyncio.run(run())


def in_shadow_root(content: str, mode: str = "open") -> str:
    return f"""<x-field>Any day</x-field><script>const root = document.querySelector('x-field').attachShadow({{mode: '{mode}'}});
root.innerHTML = `<style>.at{{position:absolute;left:0;top:0;width:400px;height:50px}}</style>{content}`</script>"""


def in_frame(content: str) -> str:
    return f'<iframe style="border:0;width:600px;height:300px" srcdoc="{html.escape(STYLE + content)}"></iframe>'


def test_text_for_a_control_that_takes_none_is_a_failed_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A date typed into a button was reported as done, 22 times in a row, and its spaces pressed the button."""
    controls = [
        ("<button class=at>Pick a date</button>", "Pick a date"),
        (
            "<label for=day style='margin-left:500px'>Visit date</label><button id=day class=at>June 1</button>",
            "Visit date",
        ),
        (
            "<button class=at role=combobox aria-haspopup=dialog>Any time</button>",
            "Any time",
        ),
        ("<button class=at role=option>June 2</button>", "June 2"),
        ("<a class=at href='#'>Calendar</a>", "Calendar"),
        ("<details><summary class=at>More dates</summary></details>", "More dates"),
        ("<input type=checkbox class=at aria-label=Flexible>", "Flexible"),
        ("<label>One way<input type=radio class=at></label>", "One way"),
        ("<div class=at role=tab tabindex=0>Dates</div>", "Dates"),
        (in_shadow_root("<button class=at><slot></slot></button>"), "Any day"),
        (in_frame("<button class=at>Return date</button>"), "Return date"),
    ]

    async def check(page: Page, runner: Executor, prompts: list[str]) -> None:
        for row, (_, name) in enumerate(controls):
            command = "append" if row % 2 else "type"
            failure = prompts[row + 1].splitlines()[-1]
            assert failure.startswith(
                f"{command} June 18, 2026   FAILED: nothing was typed, the focus is on '{name}', which takes no text"
            )
            assert failure.endswith("or click a text field first")
        assert await page.evaluate("[keys, presses]") == [[], len(controls)]

    content = "".join(
        f"<div style='position:absolute;top:{row * 60}px;width:900px;height:50px'>{control}</div>"
        for row, (control, _) in enumerate(controls)
    )
    replies = [
        f"click 100 {row * 75 + 30}\n{'append' if row % 2 else 'type'} June 18, 2026\n"
        for row in range(len(controls))
    ]
    run_script(monkeypatch, content, replies, check)


@pytest.mark.parametrize("opener", ["button", "div"])
def test_a_field_that_a_fading_dialog_focuses_late_is_typed_into(
    monkeypatch: pytest.MonkeyPatch, opener: str
) -> None:
    async def check(page: Page, runner: Executor, prompts: list[str]) -> None:
        assert await page.input_value("input") == "June 18"
        assert "FAILED" not in prompts[1]

    content = f"""<{opener} class=at onclick="setTimeout(() => document.querySelector('input').focus(), 300)">Search</{opener}>
<input style="margin-top:100px" value=old>"""
    run_script(monkeypatch, content, [f"{CLICK}type June 18\n"], check)


@pytest.mark.parametrize(
    "content,reason",
    [
        ("<p class=at>June 2026</p>", "no text field has the focus"),
        ("<input class=at disabled>", "no text field has the focus"),
        (in_frame("<p class=at>June 2026</p>"), "no text field has the focus"),
        (
            "<input class=at readonly value='June 1' placeholder='Visit date'>",
            "the focus is on 'Visit date', which takes no text",
        ),
        (
            "<button class=at aria-haspopup=listbox>Any country</button>",
            "the focus is on 'Any country', which takes no text",
        ),
    ],
)
def test_text_that_changes_nothing_on_the_screen_is_a_failed_step(
    monkeypatch: pytest.MonkeyPatch, content: str, reason: str
) -> None:
    async def check(page: Page, runner: Executor, prompts: list[str]) -> None:
        assert f"type Canada   FAILED: nothing was typed, {reason}" in prompts[1]

    run_script(monkeypatch, content, [f"{CLICK}type Canada\n"], check)


GAME = "<div id=board style='margin-top:100px;font-size:40px'></div>"
DRAWS = "e => { if (e.key.length === 1) board.append(e.key) }"


@pytest.mark.parametrize(
    "content",
    [
        f"{GAME}<script>onkeydown = {DRAWS}</script>",
        f"{GAME}<div class=at tabindex=0 role=grid>Cells</div><script>onkeydown = {DRAWS}</script>",
        f"{GAME}<script>onkeydown = e => setTimeout({DRAWS}, 300, e)</script>",
        in_frame(f"{GAME}<script>onkeydown = {DRAWS}</script>"),
        # Note (Jiaxin Deng): a canvas and a closed shadow root change without a change to the document.
        "<canvas id=c width=400 height=80></canvas><script>onkeydown = () => c.getContext('2d').fillRect(0, 0, 50, 50)</script>",
        in_shadow_root("<p>?</p>", "closed")
        + "<script>onkeydown = e => { root.querySelector('p').textContent += e.key }</script>",
        # Note (Jiaxin Deng): a select made of a button, whose option the letters pick.
        "<button class=at role=combobox aria-haspopup=listbox onkeydown=\"if (event.key === 'n') textContent = 'Canada'\">Any</button>",
        # Note (Jiaxin Deng): what a remote desktop draws on its canvas may come late.
        "<canvas class=at tabindex=0></canvas>",
    ],
    ids=[
        "document",
        "grid",
        "late",
        "frame",
        "picture",
        "closed root",
        "select",
        "canvas",
    ],
)
def test_keys_that_the_page_takes_itself_are_no_failure(
    monkeypatch: pytest.MonkeyPatch, content: str
) -> None:
    async def check(page: Page, runner: Executor, prompts: list[str]) -> None:
        assert "FAILED" not in prompts[1]
        assert "".join(await page.evaluate("keys")).endswith("canada")

    run_script(monkeypatch, content, [f"{CLICK}type canada\n"], check)


@pytest.mark.parametrize(
    "field,read",
    [
        (
            "<textarea class=at role=combobox>old</textarea>",
            "document.querySelector('textarea').value",
        ),
        (
            "<div class=at contenteditable role=button>old</div>",
            "document.querySelector('div').innerText",
        ),
        (
            in_shadow_root("<input class=at value=old>"),
            "root.querySelector('input').value",
        ),
        (
            in_shadow_root("<input class=at value=old>", "closed"),
            "root.querySelector('input').value",
        ),
        (
            in_frame("<input class=at value=old>"),
            "frames[0].document.querySelector('input').value",
        ),
        (
            "<div class=at>old</div><script>document.designMode = 'on'</script>",
            "document.body.innerText.trim()",
        ),
    ],
)
def test_the_text_of_a_field_is_still_replaced(
    monkeypatch: pytest.MonkeyPatch, field: str, read: str
) -> None:
    async def check(page: Page, runner: Executor, prompts: list[str]) -> None:
        assert await page.evaluate(read) == "June 18"
        assert "FAILED" not in prompts[1]

    run_script(monkeypatch, field, [f"{CLICK}type June 18\n"], check)


def slider(low: float, high: float, step: float, start: float, right: int = 1) -> str:
    return f"""<div class=at role=slider tabindex=0 aria-label=Budget aria-valuenow={start}></div><script>
const thumb = document.querySelector('[role=slider]');
let value = {start};
thumb.onkeydown = e => {{
  const way = {{ArrowRight: {right}, ArrowLeft: {-right}}}[e.key] || 0;
  value = Math.min({high}, Math.max({low}, Math.round((value + way * {step}) / {step}) * {step}));
  requestAnimationFrame(() => thumb.setAttribute('aria-valuenow', value));
}}</script>"""


VALUE = "+document.querySelector('[role=slider]').getAttribute('aria-valuenow')"


@pytest.mark.parametrize(
    "content,text,value",
    [
        (slider(0, 100, 5, 50), "70", 70),
        # Note (Jiaxin Deng): the first press goes to 55 here, and to 945 from 952.
        (slider(0, 1000, 5, 52), "900", 900),
        (slider(0, 1000, 5, 952), "20%", 20),
        (slider(0, 5000, 50, 200), "$1,500", 1500),
        (slider(-1, 1, 0.1, 0), "-0.3", -0.3),
        # Note (Jiaxin Deng): in a right-to-left page the right arrow lowers the number.
        (slider(0, 100, 1, 50, right=-1), "70", 70),
        (in_frame(slider(0, 100, 5, 50)), "70", 70),
    ],
)
def test_a_number_typed_at_a_slider_moves_it_there(
    monkeypatch: pytest.MonkeyPatch, content: str, text: str, value: float
) -> None:
    async def check(page: Page, runner: Executor, prompts: list[str]) -> None:
        assert "FAILED" not in prompts[1]
        frame = page.frames[-1]
        assert await frame.evaluate(VALUE) == pytest.approx(value)

    run_script(monkeypatch, content, [f"{CLICK}type {text}\n"], check)


@pytest.mark.parametrize(
    "text,reason,value",
    [
        (
            "52",
            "the slider 'Budget' is at 50 and its arrow keys do not take it to 52",
            50,
        ),
        (
            "200",
            "the slider 'Budget' is at 100 and its arrow keys do not take it to 200",
            100,
        ),
        ("cheap", "the focus is on the slider 'Budget', which takes a number", 50),
    ],
)
def test_a_text_the_slider_cannot_take_is_a_failed_step_that_says_where_it_stands(
    monkeypatch: pytest.MonkeyPatch, text: str, reason: str, value: float
) -> None:
    async def check(page: Page, runner: Executor, prompts: list[str]) -> None:
        assert f"type {text}   FAILED: nothing was typed, {reason}" in prompts[1]
        assert await page.evaluate(VALUE) == value

    content = slider(0, 100, 5, 50)
    run_script(monkeypatch, content, [f"{CLICK}type {text}\n"], check)


@pytest.mark.parametrize(
    "content,method,call,keys",
    [
        # Note (Jiaxin Deng): the click before it reads the page once too.
        ("<input class=at>", "read_pressed", 2, []),
        (slider(0, 100, 1, 50), "read_pressed", 3, ["ArrowRight"]),
        ("<p class=at>Nothing</p>", "glimpse", 1, []),
    ],
    ids=["field", "slider", "nothing"],
)
def test_no_key_goes_out_once_the_user_begins_to_speak(
    monkeypatch: pytest.MonkeyPatch,
    content: str,
    method: str,
    call: int,
    keys: list[str],
) -> None:
    """The page can take a second to say what has the focus, long after the last check that nobody speaks."""
    original, calls = getattr(Executor, method), 0

    async def spoken_over(self: Executor, *arguments: str | float) -> list | bytes:
        nonlocal calls
        found = await original(self, *arguments)
        calls += 1
        if calls == call:
            self.may_act.clear()
            asyncio.get_running_loop().call_later(0.2, self.may_act.set)
        else:
            pass
        return found

    async def check(page: Page, runner: Executor, prompts: list[str]) -> None:
        assert "type 90   FAILED: Action interrupted by user input" in prompts[1]
        assert await page.evaluate("keys") == keys

    monkeypatch.setattr(Executor, method, spoken_over)
    run_script(monkeypatch, content, [f"{CLICK}type 90\n"], check)


def test_a_page_waiting_for_a_site_that_never_answers_is_still_typed_into(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def check(page: Page, runner: Executor, prompts: list[str]) -> None:
        async def never(route: Route) -> None:
            await asyncio.Event().wait()

        await page.route("**/hung", never)
        await page.evaluate("() => { location.href = 'http://127.0.0.1/hung' }")
        await asyncio.sleep(0.3)
        action = {"action": "type", "text": "new"}
        await asyncio.wait_for(runner.execute(action), timeout=5)
        await runner.stop_loading()
        assert await page.input_value("input") == "new"

    run_script(monkeypatch, "<input class=at>", [f"{CLICK}type old\n"], check)
