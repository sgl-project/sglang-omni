"""Drawing with the pen and holding the mouse button down, in a real page."""

import asyncio
import io
import json
import math
import re
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from gateway.bar.state import describe
from gateway.executor import actions
from gateway.executor import browser as executor_browser
from gateway.executor import options
from gateway.executor import prompts as executor_prompts
from gateway.executor.actions import parse_action
from gateway.executor.executor import WAIT_INSTRUCTION, Executor
from gateway.executor.model import STROKE_START, FilteredReply
from gateway.executor.page_scripts import STROKES_JS
from gateway.executor.screen import left_line
from gateway.executor.tabs import Tabs
from gateway.session.gateway import Gateway
from patching import patch_all
from PIL import Image, ImageDraw
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import Page, async_playwright

PAGE = """<body style="margin:0"><canvas id=c width=1280 height=700 style="display:block;touch-action:none"></canvas>
<button id=send style="position:absolute;left:0;top:720px;width:200px;height:60px">Send</button><script>
window.strokes = []; window.presses = []; window.clicks = 0; let down = 0; send.onclick = () => clicks++;
const pen = c.getContext('2d'), at = event => [event.clientX, event.clientY];
addEventListener('pointerdown', event => { down = performance.now(); strokes.push([at(event)]); pen.moveTo(...at(event)); });
addEventListener('pointermove', event => { if (down) { strokes.at(-1).push(at(event)); pen.lineTo(...at(event)); pen.stroke(); } });
addEventListener('pointerup', () => { presses.push(performance.now() - down); down = 0; });
</script>"""
CIRCLE = "M 440 350 A 200 200 0 1 0 840 350 A 200 200 0 1 0 440 350"


def on_page(check, allow: bool = True) -> None:
    async def run() -> None:
        async with async_playwright() as playwright:
            try:
                browser = await playwright.chromium.launch()
            except Exception as exc:
                pytest.skip(f"no Chromium for Playwright: {exc}")
            page = await browser.new_page(viewport=options.VIEWPORT)
            await page.set_content(PAGE)
            gateway = Gateway()
            gateway.tabs, gateway.broadcast = Tabs([page]), AsyncMock()
            gateway.executor = Executor(
                "", "local", gateway.tabs, AsyncMock(), AsyncMock(return_value=allow)
            )
            gateway.executor.may_act.set()
            try:
                await check(page, gateway)
            finally:
                await gateway.http.aclose()
                await browser.close()

    asyncio.run(run())


def script(monkeypatch: pytest.MonkeyPatch, *replies: str) -> list[tuple[str, str]]:
    requests: list[tuple[str, str]] = []

    async def deltas(self, client, image, text, system="", max_tokens=300):
        requests.append((system or self.line_system_prompt(), text))
        yield replies[len(requests) - 1]

    monkeypatch.setattr(Executor, "deltas", deltas)
    monkeypatch.setattr(executor_browser, "SETTLE_S", 0)
    patch_all(monkeypatch, "executor", "STYLE", "line")
    return requests


def test_drag_along_canvas_edge_leaves_a_continuous_line() -> None:
    """A horizontal drag used to leave the canvas and skip most of the bottom row."""

    async def check(page: Page, gateway: Gateway) -> None:
        executor = gateway.executor
        await executor.execute(executor.read_action("drag 250 874 750 874 Pencil"))
        assert await page.evaluate(
            "pen.getImageData(320, 699, 640, 1).data.every((value, i) => i % 4 !== 3 || value > 0)"
        )

    on_page(check)


def test_short_canvas_stroke_stops_at_the_requested_point() -> None:
    """Crossing the native drag threshold left ink beyond the end of a short line."""

    async def check(page: Page, gateway: Gateway) -> None:
        executor = gateway.executor
        await executor.execute(executor.read_action("drag 250 400 252 400 Pencil"))
        assert await page.evaluate("pen.getImageData(321, 320, 1, 1).data[3]") > 0
        assert await page.evaluate("pen.getImageData(323, 320, 1, 1).data[3]") == 0

    on_page(check)


@pytest.mark.parametrize("child", ["", '<canvas width="4" height="40"></canvas>'])
def test_short_drag_from_a_narrow_handle_starts_native_drop(child: str) -> None:
    """Moving straight to a nearby drop target can miss the browser's drag threshold."""

    async def check(page: Page, gateway: Gateway) -> None:
        await page.set_content(
            f"""<div id="handle" draggable="true" style="position:absolute;left:638px;top:380px;width:4px;height:40px">{child}</div>
            <div id="target" style="position:absolute;left:642px;top:380px;width:80px;height:40px"
                 ondragover="event.preventDefault()" ondrop="this.append(handle)"></div>"""
        )
        executor = gateway.executor
        await executor.execute(executor.read_action("drag 500 500 502 500 Handle"))
        assert await page.locator("#target > #handle").count() == 1

    on_page(check)


def test_a_drawing_is_asked_for_on_its_own_and_drawn_round(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests = script(
        monkeypatch,
        "draw 500 450 a big circle\n",
        f"Middle (640, 350), 400 wide\n`{CIRCLE}`",
        "done",
    )

    async def check(page, gateway) -> None:
        await gateway.executor.run("Draw a circle")
        [stroke] = await page.evaluate("strokes")
        assert len(stroke) > 60
        assert all(abs(math.hypot(x - 640, y - 350) - 200) < 1.5 for x, y in stroke)
        steps = [math.dist(a, b) for a, b in zip(stroke, stroke[1:])]
        assert max(steps) < 20
        prompts = [system for system, _ in requests]
        assert prompts[1] == executor_prompts.DRAW_PROMPT
        assert all(executor_prompts.DRAW_LINE_HELP in prompts[step] for step in (0, 2))
        assert requests[1][1] == (
            "Request: Draw a circle\nDraw: a big circle\n"
            "Middle of the drawing area: (640, 360)"
        )
        assert "draw 500 450 a big circle" in requests[2][1]

    on_page(check)


def test_each_m_is_a_stroke_and_corners_stay(monkeypatch: pytest.MonkeyPatch) -> None:
    path = "M 100 100 L 303 100 L 303 205 Z m 300 0 l 50 0 M 700 300 M 800 300 q 50 -80 100 0 t 100 0"
    script(monkeypatch, "draw 500 450 shapes", path, "done")

    async def check(page, gateway) -> None:
        await gateway.executor.run("Draw shapes")
        square, line, wave = await page.evaluate("strokes")
        for corner in ([100, 100], [303, 100], [303, 205]):
            assert min(math.dist(corner, point) for point in square) < 1
        assert math.dist(square[0], square[-1]) < 1
        assert math.dist(line[0], (400, 100)) < 1 and line[-1] == [450, 100]
        assert min(y for _, y in wave) < 262 and max(y for _, y in wave) > 338

    on_page(check)


@pytest.mark.parametrize(
    "path, corner",
    [
        ("M500 200 l184 0 0 200", (684, 200)),
        ("M500 200 684 200 684 400", (684, 200)),
        ("M500 200h100 87V300 407", (687, 200)),
        ("M100 100c0 50 90 50 90 0 0 50 90 50 90 0", (190, 100)),
        ("M100 300q40-90 83 0 40-90 83 0", (183, 300)),
    ],
)
def test_corners_stay_where_the_letter_is_not_repeated(
    path: str, corner: tuple[int, int]
) -> None:
    async def check(page, gateway) -> None:
        (stroke,) = await page.evaluate(STROKES_JS, path)
        assert min(math.dist(corner, point) for point in stroke) < 0.01

    on_page(check)


@pytest.mark.parametrize(
    "path",
    [
        "M100 100L200 200 M500 200 l184 0 0 200 M950 100 V300",
        "M100 100 L200 150 m50 0 l30 30 M300 300 C350 200 450 200 500 300 m10 0 h90",
        "M100 100 a60 40 20 1 0 90 10 Z m5 5 l40 0 M700 300 q50 -90 100 0 t100 0",
    ],
)
def test_a_path_in_parts_gives_the_same_strokes_as_the_whole(path: str) -> None:
    async def check(page, gateway) -> None:
        whole = await page.evaluate(STROKES_JS, path)
        parts = [
            await page.evaluate(STROKES_JS, part)
            for part in STROKE_START.split(path)[1:]
        ]
        assert len(parts) > 1 and sum(parts, []) == whole

    on_page(check)


@pytest.mark.parametrize(
    "path, message",
    [
        ("M 440 600 A 200 200 0 1 0 840 600", "leaves the screenshot"),
        ("I cannot draw this.", "no line to draw"),
        ("<think>M 100 100 L 200 100</think>Cannot draw.", "no line to draw"),
        ("<think>M 100 100 L 200 100", "no line to draw"),
        ("M 100 100", "no line to draw"),
    ],
)
def test_a_path_that_cannot_be_drawn_presses_nothing(
    monkeypatch: pytest.MonkeyPatch, path: str, message: str
) -> None:
    """A trial stroke in a thinking block could reach the page without a final path."""
    requests = script(monkeypatch, "draw 500 450 a circle", path, "done")

    async def check(page, gateway) -> None:
        await gateway.executor.run("Draw a circle")
        assert await page.evaluate("strokes") == []
        assert "FAILED" in requests[2][1] and message in requests[2][1]

    on_page(check)


def written_slowly(
    monkeypatch: pytest.MonkeyPatch, *parts: str
) -> tuple[asyncio.Event, list[str]]:
    """Holds the reply back after its first part until the event is set."""
    go_on, prompts = asyncio.Event(), []

    async def deltas(self, client, image, text, system="", max_tokens=300):
        self.cut_off = False
        prompts.append(text)
        if system != executor_prompts.DRAW_PROMPT:
            yield "draw 500 450 lines\n" if len(prompts) == 1 else "done"
        else:
            self.is_drawing_requested = True
            try:
                for number, part in enumerate(parts):
                    if number == 1:
                        await go_on.wait()
                    yield part
            finally:
                self.is_drawing_requested = False

    monkeypatch.setattr(Executor, "deltas", deltas)
    monkeypatch.setattr(executor_browser, "SETTLE_S", 0)
    patch_all(monkeypatch, "executor", "STYLE", "line")
    return go_on, prompts


def test_a_stroke_is_drawn_while_the_next_is_written(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    go_on, prompts = written_slowly(
        monkeypatch,
        "Two lines\nM 100 100 L 300 100 M 100 200",
        " L 300 200 M 100 300 L",
        " 300 300",
    )

    async def check(page, gateway) -> None:
        gateway.executor.reasoning = "none"
        run = asyncio.create_task(gateway.executor.run("Draw lines"))
        await page.wait_for_function("presses.length === 1", timeout=10000)
        assert not run.done() and len(prompts) == 2
        go_on.set()
        await run
        strokes = await page.evaluate("strokes")
        assert [stroke[-1] for stroke in strokes] == [
            [300, 100],
            [300, 200],
            [300, 300],
        ]
        assert "FAILED" not in prompts[-1]

    on_page(check)


def test_thinking_that_may_be_text_is_not_drawn_early(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    go_on, _ = written_slowly(
        monkeypatch,
        "Try M 100 100 L 300 100 M 100 200",
        " L 300 200</think>One line\nM 100 300 L 300 300",
    )

    async def check(page, gateway) -> None:
        gateway.executor.reasoning = "low"
        run = asyncio.create_task(gateway.executor.run("Draw a line"))
        await asyncio.sleep(1)
        assert await page.evaluate("strokes") == []
        go_on.set()
        await run
        [stroke] = await page.evaluate("strokes")
        assert stroke[0][1] == 300

    on_page(check)


def test_a_drawing_that_never_ends_stops(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("gateway.executor.model.MAX_DRAWING_CHARS", 60)
    go_on, prompts = written_slowly(
        monkeypatch, "Lines\nM 100 100 L 300 100 M 100 200", *[" L 300 200"] * 50
    )
    go_on.set()

    async def check(page, gateway) -> None:
        gateway.executor.reasoning = "none"
        await gateway.executor.run("Draw lines")
        assert len(await page.evaluate("strokes")) == 1
        assert "the rest is missing" in prompts[-1]

    on_page(check)


def test_a_hold_on_a_risky_button_asks_first(monkeypatch: pytest.MonkeyPatch) -> None:
    script(monkeypatch, "hold 78 938 900 this")

    async def check(page, gateway) -> None:
        await page.evaluate("send.textContent = 'Pay now'")
        await gateway.executor.run("request")
        gateway.executor.confirm.assert_awaited_once()
        assert await page.evaluate("[strokes.length, clicks]") == [0, 0]

    on_page(check, allow=False)


@pytest.mark.parametrize("over", ["", "top:200px", "top:200px;opacity:0"])
def test_no_stroke_starts_on_a_button(
    monkeypatch: pytest.MonkeyPatch, over: str
) -> None:
    middle = 230 if over else 750
    path = f"{CIRCLE} M 50 {middle} a 5 5 0 1 0 10 0 z"
    requests = script(monkeypatch, "draw 500 450 a face", path, "done")

    async def check(page, gateway) -> None:
        await page.evaluate("style => { send.style.cssText += ';' + style }", over)
        await gateway.executor.run("Draw a face")
        gateway.executor.confirm.assert_not_awaited()
        assert await page.evaluate("[strokes.length, clicks]") == [0, 0]
        assert "starts on a button or outside" in requests[2][1]

    on_page(check)


@pytest.mark.parametrize(
    "layer, drawn",
    [
        ("<div style='position:absolute;inset:0'></div>", 1),
        ("<div onclick='clicks++' style='position:absolute;inset:0'>Clear</div>", 0),
    ],
)
def test_a_clear_layer_over_the_area_is_drawn_on(
    monkeypatch: pytest.MonkeyPatch, layer: str, drawn: int
) -> None:
    script(monkeypatch, "draw 500 450 a circle", CIRCLE, "done")

    async def check(page, gateway) -> None:
        await page.evaluate(
            "html => document.body.insertAdjacentHTML('beforeend', html)", layer
        )
        await gateway.executor.run("Draw a circle")
        assert await page.evaluate("[strokes.length, clicks]") == [drawn, 0]

    on_page(check)


@pytest.mark.parametrize("model", ["local", "claude-opus-5-5"])
def test_a_reply_cut_off_at_its_limit_is_not_drawn(
    monkeypatch: pytest.MonkeyPatch, model: str
) -> None:
    replies = [
        ("draw 500 450 a line\n", "stop"),
        ("M 100 100 L 200 2", "length"),
        ("done", "stop"),
    ]
    sent = []

    def answer(request: httpx.Request) -> httpx.Response:
        text, reason = replies[len(sent)]
        sent.append(json.loads(request.content))
        choice = {"delta": {"content": text}, "finish_reason": reason}
        return httpx.Response(200, text=f"data: {json.dumps({'choices': [choice]})}\n")

    class Stream:
        async def __aenter__(self):
            text, reason = replies[len(sent)]
            sent.append(self)
            self.text_stream = self.words(text)
            self.reason = {"stop": "end_turn", "length": "max_tokens"}[reason]
            return self

        async def __aexit__(self, *error) -> None:
            pass

        async def words(self, text: str):
            yield text

        async def get_final_message(self):
            return SimpleNamespace(stop_reason=self.reason)

    monkeypatch.setattr(executor_browser, "SETTLE_S", 0)
    patch_all(monkeypatch, "executor", "STYLE", "line")
    client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **options: client(transport=httpx.MockTransport(answer)),
    )

    async def check(page, gateway) -> None:
        executor = gateway.executor
        executor.base_url, executor.model = "http://model", model
        executor.claude = SimpleNamespace(
            messages=SimpleNamespace(stream=lambda **params: Stream())
        )
        await executor.run("Draw a line")
        assert len(sent) == 3
        assert await page.evaluate("strokes") == []

    on_page(check)


def test_the_button_is_held_for_the_time(monkeypatch: pytest.MonkeyPatch) -> None:
    requests = script(
        monkeypatch, "hold 500 450 800 NAME Record\nclick 500 450\n", "done"
    )

    async def check(page, gateway) -> None:
        await gateway.executor.run("request")
        # The screen is looked at again after a hold, so the click planned with it is not done.
        [ms] = await page.evaluate("presses")
        assert 750 < ms < 2500
        assert "hold 500 450 800" in requests[1][1]

    on_page(check)


def test_the_note_after_a_hold_says_that_it_ran_its_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests = script(monkeypatch, "hold 100 958 800 Start", "done")

    async def check(page, gateway) -> None:
        await page.set_content(
            """<button style="position:fixed;left:0;top:740px;width:200px;height:50px"
            onpointerup="s.textContent='Running'">Start</button><p id=s>Stopped</p>"""
        )
        await gateway.executor.run("Start it")
        assert "the button was held for the full time and released" in requests[1][1]
        assert "had no effect" not in requests[1][1]

    on_page(check)


def test_a_key_and_the_mouse_button_are_told_apart() -> None:
    mouse, key = parse_action("hold 640 230 800 Record"), parse_action("hold 5 800")
    assert (mouse["action"], mouse["ms"]) == ("long_press", 800)
    assert (key["action"], key["key"], key["ms"]) == ("hold", "5", 800)
    assert actions.is_command("hold ArrowRight 800")


@pytest.mark.parametrize(
    "reply",
    [
        "Try M 0 0 L 9 9 first</think>\nM 100 100 L 200 100",
        "M 100 100 L 200 100</think>",
    ],
)
def test_a_path_inside_the_thinking_is_not_drawn(
    monkeypatch: pytest.MonkeyPatch, reply: str
) -> None:
    script(monkeypatch, "draw 500 450 a line", reply, "done")

    async def check(page, gateway) -> None:
        await gateway.executor.run("Draw a line")
        [stroke] = await page.evaluate("strokes")
        assert math.dist(stroke[0], (100, 100)) < 1 and stroke[-1] == [200, 100]

    on_page(check)


def test_a_hold_that_is_too_long_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    requests = script(monkeypatch, "hold 500 450 10001 Record", "done")

    async def check(page, gateway) -> None:
        await gateway.executor.run("request")
        assert await page.evaluate("strokes") == []
        assert "hold takes 1 to 10000 ms" in requests[1][1]

    on_page(check)


@pytest.mark.parametrize(
    "replies",
    [["hold 500 450 9000 Record\n"], ["draw 500 450 a circle\n", CIRCLE * 5]],
)
def test_a_stop_releases_the_button(
    monkeypatch: pytest.MonkeyPatch, replies: list[str]
) -> None:
    script(monkeypatch, *replies)

    async def check(page, gateway) -> None:
        gateway.task = asyncio.create_task(gateway.executor.run("request"))
        await page.wait_for_function("strokes.length === 1")
        started = time.perf_counter()
        await gateway.stop("user")
        assert time.perf_counter() - started < 0.8
        await page.wait_for_function("presses.length === 1", timeout=1000)

    on_page(check)


def test_a_stop_while_the_path_is_written_draws_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    script(monkeypatch, "draw 500 450 a circle\n")
    asked = asyncio.Event()

    async def never(self, client, task, what, middle):
        asked.set()
        await asyncio.sleep(60)

    monkeypatch.setattr(Executor, "drawing_path", never)

    async def check(page, gateway) -> None:
        gateway.task = asyncio.create_task(gateway.executor.run("request"))
        await asyncio.wait_for(asked.wait(), 10)
        started = time.perf_counter()
        await gateway.stop("user")
        assert time.perf_counter() - started < 0.8
        assert gateway.task is None or gateway.task.done()
        assert await page.evaluate("strokes") == []

    on_page(check)


def test_a_confirmed_hold_presses_the_risky_button(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    script(monkeypatch, "hold 78 938 600 this", "done")

    async def check(page, gateway) -> None:
        await page.evaluate("send.textContent = 'Pay now'")
        await gateway.executor.run("request")
        gateway.executor.confirm.assert_awaited_once()
        assert await page.evaluate("[presses.length, clicks]") == [1, 1]

    on_page(check)


@pytest.mark.parametrize(
    "html, request_text, draw, hold",
    [
        (
            "<p>Name <input></p><svg width=24 height=24></svg>",
            "Fill it in",
            False,
            False,
        ),
        ("<p>Household threshold</p>", "Read it", False, False),
        ("<canvas width=600 height=400></canvas>", "Draw a cat", True, False),
        ("<svg width=600 height=400></svg>", "Draw a cat", True, False),
        ("<button>Hold to record</button>", "Record a note", False, True),
        ("<button aria-label='Hold to record'></button>", "Record", False, True),
        ("<button>Forest</button>", "长按森林", False, True),
    ],
)
def test_the_commands_are_offered_only_where_they_are_needed(
    html: str, request_text: str, draw: bool, hold: bool
) -> None:
    async def check(page, gateway) -> None:
        await page.set_content(html)
        body = await gateway.executor.step_request(request_text, [], b"")
        prompt = body["messages"][0]["content"]
        assert (executor_prompts.DRAW_LINE_HELP in prompt) == draw
        assert (executor_prompts.MOUSE_HOLD_HELP in prompt) == hold
        assert prompt.count(WAIT_INSTRUCTION) == 1
        plain = prompt.replace(WAIT_INSTRUCTION + "\n", "")
        always = executor_prompts.SYSTEM_PROMPT + executor_prompts.WHOLE_PAGE_RULES
        assert (plain == always) == (not draw and not hold)

    on_page(check)


def test_holding_keys_during_a_click() -> None:
    """A request to hold Control and Shift led to a long press or a separate key press."""

    async def check(page, gateway) -> None:
        await page.set_content(
            """<button onclick="keys.push([event.ctrlKey || event.metaKey, event.shiftKey])">Budget</button>
            <script>window.keys = []</script>"""
        )
        agent = gateway.executor
        body = await agent.step_request(
            "Hold Control and Shift and click Budget", [], b""
        )
        prompt = body["messages"][0]["content"]
        example = re.search(r"click \w+\+\w+ X Y NAME", prompt)
        assert example and "hold X Y MS NAME" in prompt
        await agent.execute(
            parse_action(example[0].replace("X Y NAME", "25 20 Budget"))
        )
        await agent.execute(parse_action("click 25 20 Budget"))
        assert await page.evaluate("keys") == [[True, True], [False, False]]
        plain = await agent.step_request("Click Budget", [], b"")
        assert example[0] not in plain["messages"][0]["content"]

    on_page(check)


def test_only_the_exact_form_is_a_command(monkeypatch: pytest.MonkeyPatch) -> None:
    lines = ("draw 500 450 a tree", "hold 500 450 800 Record", "hold 500 450 800 ms")
    for line in lines:
        assert actions.is_command(line)
    for line in ("draw a tree", "draw 5 lots", "hold on 5", "hold the 2 doors"):
        assert not actions.is_command(line)
    # The desktop prompt offers neither, and its mice cannot do them.
    patch_all(monkeypatch, "executor", "DESKTOP", True)
    assert not any(map(actions.is_command, lines))


def test_the_bar_names_the_action() -> None:
    assert describe(parse_action("draw 500 450 a tree")) == "draw a tree"
    assert describe(parse_action("hold 5 5 800 Rec"), chinese=True) == "长按 Rec"


def with_bar(gateway) -> list[tuple[float, float]]:
    points = []
    gateway.executor.show_pen, gateway.executor.page_top = points.append, 80
    return points


def started_points(gateway) -> list[object]:
    events = [call.args[0] for call in gateway.executor.emit.call_args_list]
    return [
        event["desktop_point"] for event in events if event["type"] == "action_started"
    ]


def test_the_bar_follows_the_pen_on_the_screen(monkeypatch: pytest.MonkeyPatch) -> None:
    """The browser's own pointer does not move, so without this nothing on the screen shows where it draws."""
    script(monkeypatch, "draw 500 450 a line\n", "Line\nM 100 100 L 900 100", "done")

    async def check(page, gateway) -> None:
        await page.evaluate(
            "for (const [name, value] of Object.entries({screenX: 40, screenY: 30}))"
            " Object.defineProperty(window, name, {value, configurable: true})"
        )
        points = with_bar(gateway)
        await gateway.executor.run("Draw a line")
        assert 140 <= points[0][0] < 200 and points[-1] == (940, 210)
        assert started_points(gateway) == [(680, 470)]

    on_page(check)


def test_a_page_that_does_not_tell_its_place_is_drawn_on_without_the_pointer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    script(monkeypatch, "draw 500 450 a line\n", "Line\nM 100 100 L 900 100", "done")

    async def check(page, gateway) -> None:
        points = with_bar(gateway)
        evaluate = page.evaluate

        async def without_answer(script, *arguments):
            if "screenX" in script:
                await asyncio.sleep(60)
            else:
                return await evaluate(script, *arguments)

        monkeypatch.setattr(page, "evaluate", without_answer)
        await asyncio.wait_for(gateway.executor.run("Draw a line"), timeout=20)
        assert len(await evaluate("strokes")) == 1
        assert points == [] and started_points(gateway) == [None]

    on_page(check)


def test_the_pen_waits_while_the_user_speaks(monkeypatch: pytest.MonkeyPatch) -> None:
    go_on, _ = written_slowly(
        monkeypatch,
        "Lines\nM 100 100 L 300 100 M 100 200",
        " L 300 200 M 100 300 L 300 300",
    )

    async def check(page, gateway) -> None:
        gateway.executor.reasoning = "none"
        run = asyncio.create_task(gateway.executor.run("Draw lines"))
        await page.wait_for_function("presses.length === 1", timeout=10000)
        gateway.executor.may_act.clear()
        go_on.set()
        await asyncio.sleep(0.5)
        assert await page.evaluate("strokes.length") == 1
        gateway.executor.may_act.set()
        await run
        assert await page.evaluate("strokes.length") == 3

    on_page(check)


@pytest.mark.parametrize("error", [None, httpx.ReadError("gone"), FilteredReply("cut")])
def test_a_drawing_whose_reply_breaks_off_is_reported_as_unfinished(
    monkeypatch: pytest.MonkeyPatch, error: Exception | None
) -> None:
    prompts = []

    async def deltas(self, client, image, text, system="", max_tokens=300):
        self.cut_off = self.has_refused = False
        prompts.append(text)
        if system != executor_prompts.DRAW_PROMPT:
            yield "draw 500 450 lines\n" if len(prompts) == 1 else "done"
        else:
            yield "Lines\nM 100 100 L 300 100 M 100 200"
            if error is None:
                self.has_refused = True
            else:
                raise error

    monkeypatch.setattr(Executor, "deltas", deltas)
    monkeypatch.setattr(executor_browser, "SETTLE_S", 0)
    patch_all(monkeypatch, "executor", "STYLE", "line")

    async def check(page, gateway) -> None:
        gateway.executor.reasoning = "none"
        await gateway.executor.run("Draw lines")
        assert await page.evaluate("strokes.length") == 1
        # A refusal ends the task, so nothing more is asked.
        assert ("the rest is missing" in prompts[-1]) is (error is not None)

    on_page(check)


def test_a_failed_drawing_ends_its_request(monkeypatch: pytest.MonkeyPatch) -> None:
    go_on, _ = written_slowly(
        monkeypatch, "Lines\nM 20 750 L 60 750 M 100 200", " L 300 200"
    )

    async def check(page, gateway) -> None:
        gateway.executor.reasoning = "none"
        is_open = []
        emit = gateway.executor.emit

        async def record(event: dict) -> None:
            if event["type"] == "action":
                is_open.append(gateway.executor.is_drawing_requested)
            await emit(event)

        gateway.executor.emit = record
        await gateway.executor.run("Draw lines")
        assert is_open == [False] and not go_on.is_set()

    on_page(check)


def test_a_skipped_drawing_ends_its_request_before_the_next_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    go_on, _ = written_slowly(
        monkeypatch, "Lines\nM 100 100 L 300 100 M 100 200", " L 300 200"
    )
    replies, is_open = Executor.deltas, []

    async def deltas(self, client, image, text, system="", max_tokens=300):
        if system != executor_prompts.DRAW_PROMPT:
            is_open.append(vars(self).get("is_drawing_requested"))
        async for part in replies(self, client, image, text, system, max_tokens):
            yield part

    monkeypatch.setattr(Executor, "deltas", deltas)

    async def check(page, gateway) -> None:
        gateway.executor.reasoning = "none"
        monkeypatch.setattr(gateway.executor, "moved_on", AsyncMock(return_value=True))
        await gateway.executor.run("Draw lines")
        assert await page.evaluate("strokes.length") == 0
        assert is_open[:2] == [None, False] and not go_on.is_set()

    on_page(check)


def test_the_rest_is_not_drawn_on_a_page_that_moved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    go_on, prompts = written_slowly(
        monkeypatch,
        "Lines\nM 100 100 L 300 100 M 100 200",
        " L 300 200 M 100 300 L 300 300",
    )

    async def check(page, gateway) -> None:
        gateway.executor.reasoning = "none"
        run = asyncio.create_task(gateway.executor.run("Draw lines"))
        await page.wait_for_function("presses.length === 1", timeout=10000)
        await page.evaluate("c.style.marginTop = '60px'")
        go_on.set()
        await run
        assert await page.evaluate("strokes.length") == 1
        assert "the page moved, so the rest is missing" in prompts[-1]

    on_page(check)


def test_scrolling_between_strokes_in_one_reply_stops_the_pen(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The second line used to land on the wrong part of the canvas and count as a success."""
    requests = script(
        monkeypatch, "draw 500 450 lines", "M100 100H300 M100 200H300", "done"
    )

    async def check(page: Page, gateway: Gateway) -> None:
        gateway.executor.reasoning = "low"
        await page.evaluate(
            """document.body.style.height = '1400px';
            addEventListener('pointerup', () => scrollBy(0, 60), {once: true})"""
        )
        await gateway.executor.run("Draw two lines")
        assert await page.evaluate("[strokes.length, presses.length]") == [1, 1]
        assert "the page moved, so the rest is missing" in requests[-1][1]

    on_page(check)


def test_a_page_that_changes_with_each_stroke_gets_the_whole_drawing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A whiteboard may save its state in the address and put each stroke in a layer of its own."""
    go_on, prompts = written_slowly(
        monkeypatch,
        "Lines\nM 100 100 L 300 100 M 100 200",
        " L 300 200 M 100 300 L 300 300",
    )

    async def check(page, gateway) -> None:
        gateway.executor.reasoning = "none"
        await page.evaluate(
            """addEventListener('pointerup', () => { location.hash = strokes.length;
            document.body.insertAdjacentHTML('beforeend',
            '<svg style="position:absolute;left:0;top:0;width:600px;height:400px"></svg>'); })"""
        )
        run = asyncio.create_task(gateway.executor.run("Draw lines"))
        await page.wait_for_function("presses.length === 1", timeout=10000)
        go_on.set()
        await run
        assert await page.evaluate("strokes.length") == 3
        assert "FAILED" not in prompts[-1]

    on_page(check)


def test_only_the_answer_is_drawn_when_thinking_comes_against_the_setting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    go_on, _ = written_slowly(
        monkeypatch,
        "Try M 100 100 L 300 100 M 100 150",
        " L 300 150</think>Lines\nM 100 300 L 300 300 M",
        " 100 400 L 300 400",
    )
    go_on.set()

    async def check(page, gateway) -> None:
        gateway.executor.reasoning = "none"
        await gateway.executor.run("Draw lines")
        strokes = await page.evaluate("strokes")
        assert [stroke[0][1] for stroke in strokes] == [300, 400]

    on_page(check)


def test_long_thinking_does_not_count_as_a_long_drawing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("gateway.executor.model.MAX_DRAWING_CHARS", 60)
    script(
        monkeypatch,
        "draw 500 450 a line",
        "Where to put it? " * 20 + "</think>Line\nM 100 300 L 300 300",
        "done",
    )

    async def check(page, gateway) -> None:
        gateway.executor.reasoning = "low"
        await gateway.executor.run("Draw a line")
        assert await page.evaluate("strokes.length") == 1

    on_page(check)


@pytest.mark.parametrize(
    "later, message",
    [
        (" L 300 200 M 50 750 L 300 300", "a line starts on a button"),
        (" L 300 200 M 100 300 L 1500 300", "the path leaves the screenshot"),
    ],
)
def test_the_later_strokes_are_checked_like_the_first(
    monkeypatch: pytest.MonkeyPatch, later: str, message: str
) -> None:
    go_on, prompts = written_slowly(
        monkeypatch, "Lines\nM 100 100 L 300 100 M 100 200", later
    )
    go_on.set()

    async def check(page, gateway) -> None:
        gateway.executor.reasoning = "none"
        await gateway.executor.run("Draw lines")
        assert await page.evaluate("[strokes.length, clicks]") == [2, 0]
        assert message in prompts[-1] and "the rest is missing" in prompts[-1]

    on_page(check)


def test_a_stop_between_two_parts_leaves_the_rest_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    go_on, _ = written_slowly(
        monkeypatch, "Lines\nM 100 100 L 300 100 M 100 200", " L 300 200"
    )

    async def check(page, gateway) -> None:
        gateway.executor.reasoning = "none"
        run = asyncio.create_task(gateway.executor.run("Draw lines"))
        await page.wait_for_function("presses.length === 1", timeout=10000)
        gateway.executor.may_act.clear()
        go_on.set()
        await asyncio.sleep(0.3)
        gateway.executor.stopped.set()
        gateway.executor.may_act.set()
        await run
        assert await page.evaluate("strokes.length") == 1

    on_page(check)


def test_a_pen_that_leaves_no_line_stops_the_drawing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With a selection tool chosen, each stroke drags something else, so the screen still changes."""
    go_on, prompts = written_slowly(
        monkeypatch,
        "Lines\nM 100 100 L 300 100 M 100 200",
        " L 300 200 M 100 300 L 300 300",
    )
    go_on.set()

    async def check(page, gateway) -> None:
        gateway.executor.reasoning = "none"
        await page.evaluate(
            """pen.stroke = () => {};
            addEventListener('pointerup', () => pen.fillRect(280, 80, 300, 200))"""
        )
        await gateway.executor.run("Draw lines")
        assert await page.evaluate("strokes.length") == 1
        assert "no line where the pen went, so the drawing was stopped" in prompts[-1]
        assert "nothing was drawn" not in prompts[-1]

    on_page(check)


def test_the_height_above_the_page_is_read_from_a_move_of_the_pointer() -> None:
    async def check(page, gateway) -> None:
        assert await executor_browser.height_above_page(page) is not None

    on_page(check)


def test_a_line_that_shows_a_little_later_is_seen(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    go_on, prompts = written_slowly(
        monkeypatch, "Lines\nM 100 100 L 300 100 M 100 200", " L 300 200"
    )
    go_on.set()

    async def check(page, gateway) -> None:
        gateway.executor.reasoning = "none"
        await page.evaluate(
            """const now = pen.stroke.bind(pen); pen.stroke = () => {};
            addEventListener('pointerup', () => setTimeout(now, 150))"""
        )
        await gateway.executor.run("Draw lines")
        assert await page.evaluate("strokes.length") == 2
        assert "FAILED" not in prompts[-1]

    on_page(check)


@pytest.mark.parametrize(
    "shapes, seen",
    [
        ([((0, 101, 199, 102), (255, 0, 0))], True),
        ([((0, 100, 159, 100), (255, 0, 0))], True),
        ([((180, 60, 199, 140), (255, 0, 0))], False),
        ([((0, 120, 199, 140), (255, 0, 0))], False),
        ([], False),
    ],
    ids=["beside the path", "most of it", "shape across it", "elsewhere", "nothing"],
)
def test_a_line_is_told_from_a_change_elsewhere(shapes: list, seen: bool) -> None:
    """The pen is red on a green of the same brightness, and the path ends on the edge of the picture."""

    def picture(shapes: list) -> bytes:
        image, data = Image.new("RGB", (200, 200), (0, 130, 0)), io.BytesIO()
        for box, color in shapes:
            ImageDraw.Draw(image).rectangle(box, fill=color)
        image.save(data, "PNG")
        return data.getvalue()

    path = [[[x, 100] for x in range(0, 201, 10)]]
    assert left_line(picture([]), picture(shapes), path) is seen


def test_a_middle_outside_the_screen_is_not_told(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests = script(
        monkeypatch, "draw 1400 450 a line", "Line\nM 100 300 L 300 300", "done"
    )

    async def check(page, gateway) -> None:
        gateway.executor.model = "deepseek-flash"
        await gateway.executor.run("Draw a line")
        assert requests[1][1] == "Request: Draw a line\nDraw: a line"
        assert await page.evaluate("strokes.length") == 1

    on_page(check)


def test_the_height_is_read_again_when_the_start_page_leads_to_another() -> None:
    answers = [PlaywrightError("Execution context was destroyed"), None, 80]
    page = SimpleNamespace(
        evaluate=AsyncMock(side_effect=answers),
        mouse=SimpleNamespace(move=AsyncMock()),
        wait_for_load_state=AsyncMock(),
    )
    assert asyncio.run(executor_browser.height_above_page(page)) == 80


def test_a_page_that_never_answers_only_costs_the_pointer() -> None:
    async def hangs(*arguments) -> None:
        await asyncio.sleep(60)

    page = SimpleNamespace(evaluate=hangs, wait_for_load_state=hangs)
    began = time.monotonic()
    assert asyncio.run(executor_browser.height_above_page(page)) is None
    assert time.monotonic() - began < 6
