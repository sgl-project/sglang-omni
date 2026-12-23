"""Typing into native date, time and range fields, run in a real page with scripted model replies."""

import asyncio
import html
from datetime import date
from unittest.mock import AsyncMock

import pytest
from gateway import executor
from gateway.executor import Executor, Tabs
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import Page, Route, async_playwright

# Note (Jiaxin Deng): like React, a field here reports only a value that did not come through its own value property, so
# a value set by a script of the page itself would go unseen.
PAGE_SCRIPT = """<script>const seen = {};
for (const field of document.querySelectorAll('input')) {
  const native = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value');
  let known = field.value;
  Object.defineProperty(field, 'value', {get() { return native.get.call(this) },
    set(value) { known = value; native.set.call(this, value) }});
  let reported = '';
  field.addEventListener('input', () => { if (field.value !== known) reported = known = field.value });
  field.addEventListener('change', () => { if (reported) seen[field.id] = reported });
}</script>"""
# Note (Jiaxin Deng): longer than the second after which a field that had already changed was reported as failed.
SLOW_HANDLER = (
    'onchange="for (const end = performance.now() + 1200; performance.now() < end;);"'
)


def fields(attributes: list[str]) -> str:
    """One field to a row, 30 px apart, so a click in the middle lands on the day, the minute or the year."""
    return "".join(
        f'<input id="field{row}" style="position:absolute;left:0;top:{row * 30}px;width:160px;height:24px" {attribute}>'
        for row, attribute in enumerate(attributes)
    )


def type_into(row: int, text: str) -> str:
    return f"click 62 {round((row * 30 + 12) / 0.8)}\ntype {text}\n"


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
            await page.set_content(content)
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


def test_typed_text_becomes_the_value_the_page_sees(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A date typed into a native field was lost or got the year 242026 when the click landed in the middle."""
    typed = [
        ("type=date", "2026-12-24", "2026-12-24"),
        ("type=date", "12/24/2026", "2026-12-24"),
        ("type=date", "December 24, 2026", "2026-12-24"),
        ("type=date", "2026年12月24日", "2026-12-24"),
        ("type=date value=2028-01-05", "12月24号", "2028-12-24"),
        ("type=date", "Dec 24th.", f"{date.today().year}-12-24"),
        (f"type=date {SLOW_HANDLER}", "2026-12-24", "2026-12-24"),
        ("type=time", "3 pm", "15:00"),
        ("type=time", "15:30", "15:30"),
        ("type=time", "12:05 a.m.", "00:05"),
        ("type=time", "下午3点", "15:00"),
        ("type=time", "晚上8点半", "20:30"),
        ("type=time step=1", "15:30:45", "15:30:45"),
        ("type=datetime-local", "2026-12-24 15:30", "2026-12-24T15:30"),
        ("type=datetime-local", "December 24, 2026 at 3:30 PM", "2026-12-24T15:30"),
        (
            "type=datetime-local value=2028-01-05T09:00",
            "12月24日下午3点",
            "2028-12-24T15:00",
        ),
        ("type=month", "December 2026", "2026-12"),
        ("type=month value=2028-01", "12月", "2028-12"),
        ("type=week", "2026-W52", "2026-W52"),
        # Note (Jiaxin Deng): this day is in the last week of the year before.
        ("type=week", "January 1, 2027", "2026-W53"),
        ("type=range max=10 step=0.5", "7.5", "7.5"),
    ]

    async def check(page: Page, runner: Executor, prompts: list[str]) -> None:
        assert await page.evaluate("seen") == {
            f"field{row}": value for row, (_, _, value) in enumerate(typed)
        }
        assert not any("FAILED" in prompt for prompt in prompts)
        # Note (Jiaxin Deng): only a tool call can have white space around its text.
        await runner.execute({"action": "type", "text": "8\n"})
        assert await page.input_value("[type=range]") == "8"

    content = fields([attributes for attributes, _, _ in typed]) + PAGE_SCRIPT
    replies = [type_into(row, text) for row, (_, text, _) in enumerate(typed)]
    run_script(monkeypatch, content, replies, check)


def test_a_value_the_field_cannot_take_is_a_failed_step_that_says_what_it_takes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    refused = [
        ("type=date", "next Friday", "YYYY-MM-DD"),
        ("type=date", "12/24/26", "YYYY-MM-DD"),
        ("type=date", "24/12/2026", "YYYY-MM-DD"),
        ("type=date max=2026-12-31", "2027-01-05", "12/31/2026 or earlier"),
        ("type=date min=2026-12-01 step=7", "2026-12-24", "12/22/2026 and 12/29/2026"),
        ("type=time", "3:30", "HH:MM"),
        ("type=time step=1", "3:30:45", "HH:MM"),
        ("type=time", "3点", "HH:MM"),
        # Note (Jiaxin Deng): midnight, which is on the next day.
        ("type=time", "晚上12点", "HH:MM"),
        # Note (Jiaxin Deng): noon to many speakers, midnight on a clock.
        ("type=time", "上午12点", "HH:MM"),
        ("type=date readonly", "2026-12-24", "read-only"),
        ("type=datetime-local", "12/24/2026", "YYYY-MM-DD HH:MM"),
        ("type=month", "12/24/2026", "YYYY-MM"),
        ("type=week", "2026-W54", "YYYY-Www"),
        ("type=range max=10", "half", "from 0 to 10"),
        ("type=range max=10", "20", "from 0 to 10"),
    ]

    async def check(page: Page, runner: Executor, prompts: list[str]) -> None:
        for row, (_, text, reason) in enumerate(refused):
            failure = prompts[row + 1].split(f"type {text}   FAILED: ")[-1]
            assert reason in failure.splitlines()[0], text
        assert await page.evaluate("seen") == {}

    content = fields([attributes for attributes, _, _ in refused]) + PAGE_SCRIPT
    replies = [type_into(row, text) for row, (_, text, _) in enumerate(refused)]
    run_script(monkeypatch, content, replies, check)


def test_a_date_field_in_a_frame_is_filled(monkeypatch: pytest.MonkeyPatch) -> None:
    async def check(page: Page, runner: Executor, prompts: list[str]) -> None:
        assert await page.frames[1].input_value("input") == "2026-12-24"

    content = f'<body style="margin:0"><iframe style="border:0" srcdoc="{html.escape(fields(["type=date"]))}"></iframe>'
    run_script(monkeypatch, content, [type_into(0, "12/24/2026")], check)


def test_a_user_who_begins_to_speak_as_the_field_is_read_holds_the_typing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A read that waited for a slow frame let the keys out long after the last check that nobody speaks."""
    execute = Executor.execute

    async def spoken_over(self: Executor, action: dict[str, str | int]) -> None:
        if action["action"] == "type":
            asyncio.get_running_loop().call_soon(self.may_act.clear)
        else:
            pass
        await execute(self, action)

    async def check(page: Page, runner: Executor, prompts: list[str]) -> None:
        assert await page.input_value("input") == ""
        assert "type new   FAILED: Action interrupted by user input" in prompts[1]

    monkeypatch.setattr(Executor, "execute", spoken_over)
    run_script(monkeypatch, fields(["type=text"]), [type_into(0, "new")], check)


def test_a_page_waiting_for_a_site_that_never_answers_is_typed_into_unless_the_user_speaks(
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
        asyncio.get_running_loop().call_soon(runner.may_act.clear)
        with pytest.raises(PlaywrightError, match="interrupted by user input"):
            await runner.execute({"action": "type", "text": "newer"})
        await runner.stop_loading()
        assert await page.input_value("input") == "new"

    run_script(monkeypatch, fields(["type=text"]), [type_into(0, "old")], check)
