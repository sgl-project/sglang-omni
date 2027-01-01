"""Where typed text goes when the focus is not on a text field, run in a real page with scripted model replies."""

import asyncio
import html

import pytest
from gateway.executor.executor import Executor
from playwright.async_api import Page
from test_executor_lines import run_script

# The page counts what reaches it, also from a frame, so a key that was not to go out is seen.
STYLE = """<!doctype html><style>body{margin:0}.at{position:absolute;left:0;top:0;width:400px;height:50px}</style>
<script>window.keys = []; window.presses = 0;
addEventListener('keydown', e => top.keys.push(e.key), true);
addEventListener('click', () => top.presses++, true)</script>"""
CLICK = "click 100 30\n"


def in_shadow_root(content: str, mode: str = "open") -> str:
    return f"""<x-field>Any day</x-field><script>const root = document.querySelector('x-field').attachShadow({{mode: '{mode}'}});
root.innerHTML = `<style>.at{{position:absolute;left:0;top:0;width:400px;height:50px}}</style>{content}`</script>"""


def in_frame(content: str) -> str:
    return f'<iframe style="border:0;width:600px;height:300px" srcdoc="{html.escape(STYLE + content)}"></iframe>'


@pytest.mark.parametrize("command", ["type", 'type_json ""'])
def test_empty_replacement_does_not_submit_the_old_value(
    monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    """Typing nothing selected the old note and the next Enter submitted it unchanged."""
    content = """<form onsubmit="event.preventDefault(); sent.push(note.value)">
      <input id=note value="Private note">
    </form><script>window.sent = []; note.focus()</script>"""

    async def check(
        page: Page, runner: Executor, answer: str | None, prompts: list[str]
    ) -> None:
        assert await page.evaluate("[sent, keys]") == [[], []]
        assert await page.input_value("#note") == "Private note"
        assert "FAILED: nothing was typed" in prompts[1] and "empty" in prompts[1]

    run_script(monkeypatch, [f"{command}\nenter\n", "done"], check, STYLE + content)


def test_a_reply_typed_into_nothing_is_not_sent_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """35B typed without a click and pressed Send in the same reply; the mail went nowhere and was reported as sent."""

    async def check(page, runner, answer, prompts) -> None:
        assert (
            "type See you Thursday   FAILED: nothing was typed, no text field has the focus"
            in prompts[1]
        )
        assert await page.evaluate("sent") == ["See you Thursday"]

    content = """<textarea class=at></textarea><button style="position:absolute;top:100px;left:0;width:400px;height:50px"
onclick="sent.push(document.querySelector('textarea').value)">Send</button><script>window.sent = []</script>"""
    replies = [
        "type See you Thursday\nclick 100 170 Send\n",
        f"{CLICK}type See you Thursday\nclick 100 170 Send\n",
    ]
    run_script(monkeypatch, replies, check, STYLE + content)


@pytest.mark.parametrize(
    "control",
    [
        "<a class=at href='#'>Calendar</a>",
        "<details><summary class=at>More dates</summary></details>",
        "<div class=at role=tab tabindex=0>Dates</div>",
        "<div class=at role=menuitem tabindex=0>Delete</div>",
        in_shadow_root("<button class=at><slot></slot></button>"),
        in_frame("<button class=at>Return date</button>"),
    ],
)
def test_text_for_a_control_that_is_pressed_is_a_failed_step(
    monkeypatch: pytest.MonkeyPatch, control: str
) -> None:
    async def check(page, runner, answer, prompts) -> None:
        assert (
            "FAILED: nothing was typed, the focused control is not a text field"
            in prompts[1]
        )
        assert await page.evaluate("[keys, presses]") == [[], 1]

    run_script(monkeypatch, [f"{CLICK}type June 18\n"], check, STYLE + control)


@pytest.mark.parametrize("opener", ["button", "div"])
def test_a_field_that_a_fading_dialog_focuses_late_is_typed_into(
    monkeypatch: pytest.MonkeyPatch, opener: str
) -> None:
    async def check(page, runner, answer, prompts) -> None:
        assert await page.input_value("input") == "June 18"
        assert "FAILED" not in prompts[1]

    content = f"""<{opener} class=at onclick="setTimeout(() => document.querySelector('input').focus(), 300)">Search</{opener}>
<input style="margin-top:100px" value=old>"""
    run_script(monkeypatch, [f"{CLICK}type June 18\n"], check, STYLE + content)


@pytest.mark.parametrize(
    "content",
    [
        "<p class=at>June 2026</p>",
        "<input class=at disabled>",
        "<input class=at readonly value='June 1'>",
        in_frame("<p class=at>June 2026</p>"),
    ],
)
def test_text_that_changes_nothing_on_the_screen_is_a_failed_step(
    monkeypatch: pytest.MonkeyPatch, content: str
) -> None:
    """A space scrolls the page, which looked as if the text had been taken."""

    async def check(page, runner, answer, prompts) -> None:
        assert (
            "type June 18, 2026   FAILED: nothing was typed, no text field"
            in prompts[1]
        )
        assert await page.evaluate("[keys.join(''), scrollY]") == ["June", 0]

    content += "<div style='height:3000px'></div>"
    run_script(monkeypatch, [f"{CLICK}type June 18, 2026\n"], check, STYLE + content)


GAME = "<div id=board style='margin-top:100px;font-size:40px'></div>"
DRAWS = "e => { if (e.key.length === 1) board.append(e.key) }"


@pytest.mark.parametrize(
    "content",
    [
        f"{GAME}<script>onkeydown = {DRAWS}</script>",
        f"{GAME}<div class=at tabindex=0 role=grid>Cells</div><script>onkeydown = {DRAWS}</script>",
        f"{GAME}<script>onkeydown = e => setTimeout({DRAWS}, 300, e)</script>",
        in_frame(f"{GAME}<script>onkeydown = {DRAWS}</script>"),
        # What a remote desktop draws on its canvas may come late.
        "<canvas class=at tabindex=0></canvas>",
        "<canvas class=at></canvas>",
        "<ul class=at role=listbox tabindex=0><li role=option>Canada</li></ul>",
    ],
    ids=["document", "grid", "late", "frame", "canvas", "canvas without focus", "list"],
)
def test_keys_that_the_page_takes_itself_are_no_failure(
    monkeypatch: pytest.MonkeyPatch, content: str
) -> None:
    async def check(page, runner, answer, prompts) -> None:
        assert "FAILED" not in prompts[1]
        assert "".join(await page.evaluate("keys")).endswith("canada day")

    run_script(monkeypatch, [f"{CLICK}type canada day\n"], check, STYLE + content)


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
    async def check(page, runner, answer, prompts) -> None:
        assert await page.evaluate(read) == "June 18"
        assert "FAILED" not in prompts[1]

    run_script(monkeypatch, [f"{CLICK}type June 18\n"], check, STYLE + field)


@pytest.mark.parametrize(
    "content,call,keys",
    [
        ("<p class=at>Nothing</p>", 1, []),
        (f"{GAME}<script>onkeydown = {DRAWS}</script>", 2, ["9", "0"]),
    ],
    ids=["nothing", "game"],
)
def test_no_key_goes_out_once_the_user_begins_to_speak(
    monkeypatch: pytest.MonkeyPatch, content: str, call: int, keys: list[str]
) -> None:
    original, calls = Executor.glimpse, 0

    async def spoken_over(self: Executor) -> bytes | None:
        nonlocal calls
        found = await original(self)
        calls += 1
        if calls == call:
            self.may_act.clear()
            asyncio.get_running_loop().call_later(0.2, self.may_act.set)
        else:
            pass
        return found

    async def check(page, runner, answer, prompts) -> None:
        assert "type 90 days   FAILED: Action interrupted by user input" in prompts[1]
        assert await page.evaluate("keys") == keys

    monkeypatch.setattr(Executor, "glimpse", spoken_over)
    run_script(monkeypatch, [f"{CLICK}type 90 days\n"], check, STYLE + content)
