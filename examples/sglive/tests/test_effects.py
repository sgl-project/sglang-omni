"""Which browser actions the model is told had no effect, with scripted replies on a local page."""

import asyncio
import html
from unittest.mock import AsyncMock

import httpx
import pytest
from gateway import effects, executor
from gateway.executor import Executor, FramePrefill, Tabs
from playwright.async_api import async_playwright


def run_script(
    monkeypatch: pytest.MonkeyPatch, replies: list[str], content: str
) -> tuple[list[str], list[dict], str]:
    """Runs one request whose model turns are replies; returns the prompts, the events and the text left on the page."""
    texts: list[str] = []
    events: list[dict] = []

    async def deltas(self, client: httpx.AsyncClient, image: str, text: str):
        texts.append(text)
        yield replies[len(texts) - 1] if len(texts) <= len(replies) else "done"

    async def emit(event: dict) -> None:
        events.append(event)

    async def run() -> str:
        async with async_playwright() as playwright:
            try:
                browser = await playwright.chromium.launch()
            except Exception as exc:
                pytest.skip(f"no Chromium for Playwright: {exc}")
            context = await browser.new_context(viewport=executor.VIEWPORT)
            # A route without an answer: the site never opens.
            await context.route("**/never", lambda route: None)
            page = await context.new_page()
            await page.set_content(content)
            tabs = Tabs([page])
            tabs.watch(context)
            runner = Executor("", "local", tabs, emit, AsyncMock(return_value=True))
            runner.may_act.set()
            try:
                await asyncio.wait_for(runner.run("request"), timeout=30)
                return await page.inner_text("body")
            finally:
                await browser.close()

    monkeypatch.setattr(Executor, "deltas", deltas)
    monkeypatch.setattr(executor, "STYLE", "line")
    shown = asyncio.run(run())
    return texts, events, shown


def without_effect(text: str) -> list[str]:
    """The actions that a prompt says had no effect."""
    lines = [line.split("   ") for line in text.splitlines()]
    return [line for line, *notes in lines if "NO EFFECT" in "".join(notes)]


COUNTER = """<button style="position:absolute;left:600px;top:380px;width:40px;height:40px"
onclick="count.textContent++">+</button><b id=count>0</b>"""


def test_a_button_that_works_can_be_clicked_five_times(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Three clicks on a counter's + ended the request as stuck with the counter at 3."""
    replies = ["click 484 500 +\n"] * 5 + ["done"]
    texts, events, shown = run_script(monkeypatch, replies, COUNTER)
    assert shown.split() == ["+", "5"] and events[-1]["status"] == "completed"
    assert without_effect(texts[-1]) == []


CONTROLS = """<style>body > * {position:absolute; left:100px; margin:0}</style>
<input type=checkbox style="top:0"><input type=radio style="top:40px">
<svg style="top:80px" width=20 height=20 fill=none stroke=black onclick="this.setAttribute('fill', 'gold')">
<path d="M10 1l3 6 6 1-4 5 1 6-6-3-6 3 1-6-4-5 6-1z"/></svg>
<style>[role=switch] {width:20px; height:20px; border-radius:9px; background:#ccc} [aria-checked=true] {background:#2a7}</style>
<div role=switch aria-checked=false style="top:120px" onclick="this.setAttribute('aria-checked', true)"></div>
<button style="top:160px" onclick="badge.textContent++">Cart <b id=badge>0</b></button>
<select style="top:200px"><option>S<option>L</select>
<input style="top:240px">
<div id=list style="top:280px;width:40px;height:40px;overflow:auto"><p>1<p>2<p>3</div>
<div id=host style="top:360px"></div>
<script>host.attachShadow({mode: "open"}).innerHTML = "<input type=checkbox>"</script>
<style>label {width:20px; height:20px; background:#ccc} label:has(:checked) {background:#2a7}</style>
<label style="top:400px"><input type=checkbox hidden></label>
<audio id=sound></audio><button style="top:440px" onclick="sound.play()">Play</button>"""


def test_a_small_change_is_an_effect(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each of these actions worked, and the model was told that it had not."""
    replies = [
        "click 85 12\n",
        "click 85 62\n",
        "click 86 112 star\n",
        "click 86 162 switch\n",
        "click 90 212 Cart\n",
        "select 85 262 L\n",
        "click 90 312\ntype Ada\n",
        "click 90 375\nscroll 300\n",
        "click 85 462\n",
        "click 86 512 drawn switch\n",
        "click 90 562 Play\n",
        "done",
    ]
    texts, _, _ = run_script(monkeypatch, replies, CONTROLS)
    assert len(texts) == len(replies) and "FAILED" not in texts[-1]
    assert without_effect(texts[-1]) == []


HOVER = "<style>button:hover {background: black}</style>"
# Sites record every click in elements that are not drawn.
TRACKED = """<input type=hidden id=log><script>document.onclick = () => {
  log.value = performance.now()
  document.body.insertAdjacentHTML("beforeend", "<img hidden>")
}</script>"""


@pytest.mark.parametrize("extra", ["", HOVER, TRACKED])
def test_a_dead_button_still_ends_as_stuck(
    monkeypatch: pytest.MonkeyPatch, extra: str
) -> None:
    dead = COUNTER.replace("count.textContent++", "") + extra
    texts, events, _ = run_script(monkeypatch, ["click 484 500 +\n"] * 6, dead)
    assert events[-1]["status"] == "stuck"
    assert len(texts) == 3 and len(without_effect(texts[-1])) == 2


FRAME = "<body style='margin:0'><input type=checkbox style='position:absolute;left:0;top:0'><input style='position:absolute;left:0;top:40px'>"
# Without allow-same-origin a frame is another site to the page around it.
SURFACES = f"""<canvas width=200 height=200 style="position:absolute;left:100px;top:0"
onclick="getContext('2d').fillRect(event.offsetX, event.offsetY, 16, 16)"></canvas>
<iframe sandbox srcdoc="{html.escape(FRAME)}" style="position:absolute;left:100px;top:300px;border:0"></iframe>"""


def test_a_canvas_or_a_frame_is_judged_by_its_pixels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    replies = [
        "click 120 100 canvas\n",
        "click 120 100 canvas again\n",
        "click 85 384 checkbox in the frame\n",
        "click 150 460 nothing in the frame\n",
        "click 90 438\ntype Ada\n",
        "done",
    ]
    texts, _, _ = run_script(monkeypatch, replies, SURFACES)
    assert without_effect(texts[-1]) == [
        "click 120 100 canvas again",
        "click 150 460 nothing in the frame",
    ]


def test_a_page_that_cannot_be_read_is_judged_by_its_pixels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(effects, "READ_TIMEOUT_S", 0)
    replies = ["click 85 12 checkbox\n", "click 900 900 empty space\n", "done"]
    texts, _, _ = run_script(monkeypatch, replies, CONTROLS)
    assert without_effect(texts[-1]) == ["click 900 900 empty space"]


def test_a_password_counts_by_its_length_only(monkeypatch: pytest.MonkeyPatch) -> None:
    field = "<input type=password style='position:absolute;left:0;top:0'>"
    replies = ["click 40 12\ntype 1234\n", "type 5678\n", "type 56789\n", "done"]
    texts, _, _ = run_script(monkeypatch, replies, field)
    assert without_effect(texts[-1]) == ["type 5678"]


@pytest.mark.parametrize("works", [True, False])
def test_the_prefilled_step_has_the_same_note(
    monkeypatch: pytest.MonkeyPatch, works: bool
) -> None:
    early: list[str] = []

    def warm(self, body: dict) -> None:
        early.append(body["messages"][1]["content"][1]["text"])

    monkeypatch.setattr(executor, "PREFILL", True)
    monkeypatch.setattr(FramePrefill, "warm", warm)
    content = COUNTER if works else COUNTER.replace("count.textContent++", "")
    texts, _, _ = run_script(monkeypatch, ["click 484 500 +\n", "done"], content)
    assert early == texts[1:]
    assert bool(without_effect(early[0])) != works


def test_a_window_still_opening_is_reported_although_the_page_changed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    opener = COUNTER.replace(
        "count.textContent++",
        "count.textContent++; window.open('http://127.0.0.1/never')",
    )
    texts, _, _ = run_script(monkeypatch, ["click 484 500 +\n", "done"], opener)
    assert "a new tab is still opening" in texts[1]


def test_a_wait_on_a_still_board_is_reported_although_its_clock_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    board = """<h1>Board</h1><small id=clock></small>
<script>setInterval(() => clock.textContent = Math.round(performance.now()), 50)</script>"""
    texts, _, _ = run_script(monkeypatch, ["wait\n", "done"], board)
    assert "wait   NOTHING HAPPENED: it is your move" in texts[1]
