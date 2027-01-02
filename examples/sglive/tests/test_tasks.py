"""Desktop, drawing and two-application tasks with scripted model replies, judged from the resulting state.

Every task also has a wrong script, which the judge must reject. Nothing here captures the screen or posts events.
"""

import asyncio
import io
from collections.abc import Callable
from dataclasses import dataclass, field
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from gateway.executor import browser as executor_browser
from gateway.executor import options
from gateway.executor.executor import Executor
from gateway.executor.tabs import Tabs
from patching import FakeObservation, patch_all
from PIL import Image, ImageDraw
from playwright.async_api import async_playwright

# Both the pages and the windows are laid out in the 0-1000 coordinates of the model's replies.
CENTERED = (
    "<style>.at{position:absolute;transform:translate(-50%,-50%);margin:0}</style>"
)
DOTS = {"1": (200, 250), "2": (550, 200), "3": (700, 700), "4": (250, 750)}
BOARD_PAGE = (
    CENTERED
    + "".join(
        f'<b class=at id=dot{name} style="left:{x / 10}vw;top:{y / 10}vh">{name}</b>'
        for name, (x, y) in DOTS.items()
    )
    + """<script>const lines=[];let from='';
const dot=e=>[...document.querySelectorAll('b')].find(b=>{const r=b.getBoundingClientRect();
return Math.hypot(r.x+r.width/2-e.clientX,r.y+r.height/2-e.clientY)<20})?.textContent||'';
onmousedown=e=>{from=dot(e);e.preventDefault()};onmouseup=e=>{lines.push(from+dot(e))}</script>"""
)
SLIDER_PAGE = (
    CENTERED
    + """<input type=range id=width min=0 max=100 step=10 value=0 class=at style="left:50vw;top:50vh;width:60vw">
<script>const widths=[];width.onchange=()=>widths.push(+width.value)</script>"""
)
SETTINGS_PAGE = (
    CENTERED
    + """<select id=theme class=at style="left:30vw;top:30vh"><option>Light</option><option>Dark</option></select>
<button id=apply class=at style="left:30vw;top:60vh">Apply</button>
<script>const chosen=[],applied=[];theme.onchange=()=>chosen.push(theme.value);apply.onclick=()=>applied.push(theme.value)</script>"""
)
CALCULATOR_PAGE = "<h1>17 + 25 =</h1>"
ANSWER_PAGE = (
    CENTERED
    + """<input id=answer class=at style="left:30vw;top:30vh"><button id=save class=at style="left:30vw;top:60vh">Save</button>
<script>const typed=[],saved=[];answer.oninput=()=>typed.push(answer.value);save.onclick=()=>saved.push(answer.value)</script>"""
)


@dataclass(frozen=True)
class PageTask:
    pages: list[str]
    replies: list[str]
    wrong_replies: list[str]
    result: str
    expected: list


PAGE_TASKS = {
    "drawing_join_dots": PageTask(
        [BOARD_PAGE],
        ["drag 200 250 550 200", "drag 550 200 700 700", "drag 700 700 250 750"],
        ["drag 200 250 700 700", "drag 700 700 250 750"],
        "lines",
        ["12", "23", "34"],
    ),
    "drawing_slider": PageTask(
        [SLIDER_PAGE],
        ["drag 206 500 617 500"],
        ["drag 206 500 382 500"],
        "widths",
        [70],
    ),
    "desktop_settings": PageTask(
        [SETTINGS_PAGE],
        ["select 300 300 Dark", "click 300 600 Apply"],
        ["click 300 600 Apply", "select 300 300 Dark"],
        "[chosen, applied]",
        [["Dark"], ["Dark"]],
    ),
    "two_apps_sum": PageTask(
        [CALCULATOR_PAGE, ANSWER_PAGE],
        ["note 42\ntab 2", "click 300 300 answer\ntype 42", "click 300 600 Save"],
        ["note 42\ntab 2", "click 300 300 answer\ntype 41", "click 300 600 Save"],
        "[typed.every(value => '42'.startsWith(value)), saved]",
        [True, ["42"]],
    ),
}


@dataclass(frozen=True)
class Target:
    application: str
    display_id: int = 1
    size: tuple[int, int] = (1000, 1000)
    image_size: tuple[int, int] = (1000, 1000)

    @property
    def window(self) -> str:
        return self.application

    def point(self, x: int, y: int) -> tuple[float, float]:
        return x / 1000 * self.size[0], y / 1000 * self.size[1]

    def image_point(self, point: tuple[float, float]) -> tuple[float, float]:
        return (
            point[0] * self.image_size[0] / self.size[0],
            point[1] * self.image_size[1] / self.size[1],
        )


@dataclass
class ScriptedMac:
    """Applications that fill one display, behind the methods the executor calls on the macOS driver."""

    application: str
    focused: str = ""
    texts: dict[str, str] = field(default_factory=dict)
    log: list[str] = field(default_factory=list)
    dispatch_timing: dict = field(default_factory=dict)
    screen_stream: SimpleNamespace = field(
        default_factory=lambda: SimpleNamespace(generation=0)
    )

    def observation(
        self, target: Target, permission: int, is_current
    ) -> FakeObservation:
        return FakeObservation(self, target, permission)

    async def stop_capture(self, generation=None) -> None:
        pass

    CONTROLS = {
        "Calculator": {"17 + 25": (300, 300)},
        "Notes": {"Note": (300, 300), "Save": (300, 600)},
        "Shop": {"Message": (300, 300), "Pay now": (300, 600)},
        "Board": DOTS,
        "Update": {"Restart": (300, 600)},
    }

    def control(self, x: int, y: int) -> str:
        return next(
            (
                name
                for name, (left, top) in self.CONTROLS[self.application].items()
                if abs(x - left) <= 20 and abs(y - top) <= 20
            ),
            "",
        )

    def has_user_acted(self, target: Target) -> bool:
        return False

    def foreground(self) -> Target:
        return Target(self.application)

    def focus(self, target: Target) -> str:
        return self.focused

    def hit(self, target: Target, action: dict) -> tuple[str, str] | None:
        name = self.control(action["x"], action["y"]) if "x" in action else ""
        return (name, name) if name else None

    def presses_checkout(self, hit: tuple[str, str], enter: bool = False) -> bool:
        return False

    def may_lose(self, element, activates: bool, named: str) -> bool:
        return False

    def buttons_within(self, target, action: dict, hits: tuple, controls) -> list:
        return []

    def security_switch(self, target, action, hits, controls, entry) -> None:
        return None

    def same_hits(self, target, before: tuple, after: tuple) -> bool:
        return before == after

    async def action_hits(self, target: Target, action: dict) -> tuple:
        hits = [self.hit(target, action)]
        if action["action"] == "drag":
            hits.append(
                self.hit(
                    target,
                    {"action": "click", "x": action["to_x"], "y": action["to_y"]},
                )
            )
        return tuple(hits)

    def in_place(self, target: Target, control: dict, action: dict) -> bool:
        return self.control(action["x"], action["y"]) == control["name"]

    def has_open_edit(self, target: Target) -> bool:
        return False

    def apps_on_other_screens(self) -> list[str]:
        return []

    def windows_on_screen(self, size: tuple[int, int]) -> str:
        return ""

    async def title(self) -> str:
        return self.application

    async def page_ready(self, target) -> bool:
        return False

    async def elements(self, target: Target) -> list[dict]:
        return [
            {"role": "control", "name": name, "rect": (x - 20, y - 20, x + 20, y + 20)}
            for name, (x, y) in self.CONTROLS[target.application].items()
        ]

    async def screenshot(self, *, target: Target) -> bytes:
        image = Image.new("RGB", target.image_size, "white")
        ImageDraw.Draw(image).text((20, 20), f"{target.application} {self.texts}")
        shot = io.BytesIO()
        image.save(shot, "JPEG")
        return shot.getvalue()

    async def act(
        self, target: Target, action: dict, control: dict | None, **kwargs
    ) -> None:
        kind = action["action"]
        if kind == "open_app":
            self.application, self.focused = action["name"], ""
        elif kind == "type":
            self.texts[self.focused] = self.texts.get(self.focused, "") + action["text"]
        elif kind == "key":
            self.log.append(f"{action['key']} {self.texts}")
        elif kind == "drag":
            start = self.control(action["x"], action["y"])
            self.log.append(start + self.control(action["to_x"], action["to_y"]))
        elif kind == "click":
            self.focused = self.control(action["x"], action["y"])
            if self.focused in ("Save", "Pay now", "Restart"):
                self.log.append(f"{self.focused} {self.texts}")
        else:
            raise AssertionError(f"no task uses {kind}")


@dataclass(frozen=True)
class DesktopTask:
    application: str
    replies: list[str]
    wrong_replies: list[str]
    expected: list[str]
    confirmed: bool = True
    # Runs after the second screenshot was taken and before the reply to it arrives.
    interruption: Callable[[ScriptedMac], None] | None = None


def update_comes_to_front(mac: ScriptedMac) -> None:
    mac.application = "Update"


DESKTOP_TASKS = {
    "desktop_save_note": DesktopTask(
        "Notes",
        ["click #1\ntype milk", "key Command+s"],
        ["type milk", "key Command+s"],
        ["Command+s {'Note': 'milk'}"],
    ),
    "desktop_payment_declined": DesktopTask(
        "Shop",
        ["click #1\ntype hello", "click #2"],
        ["click #1\ntype hello", "key Command+s"],
        [],
        confirmed=False,
    ),
    "desktop_window_comes_to_front": DesktopTask(
        "Notes",
        ["click #1\ntype milk", "click #2", "note milk\nopen Notes", "click #2"],
        ["click #1\ntype milk", "click #2", "click #1", "open Notes", "click #2"],
        ["Save {'Note': 'milk'}"],
        interruption=update_comes_to_front,
    ),
    "two_apps_sum_on_desktop": DesktopTask(
        "Calculator",
        ["open Notes", "click #1\ntype 42", "click #2"],
        ["click #1\ntype 42", "note 42\nopen Notes", "click #2"],
        ["Save {'Note': '42'}"],
    ),
    "two_apps_drawing_and_note": DesktopTask(
        "Board",
        [
            "drag 200 250 550 200",
            "note joined\nopen Notes",
            "click #1\ntype joined",
            "click #2",
        ],
        [
            "drag 200 250 700 700",
            "note joined\nopen Notes",
            "click #1\ntype joined",
            "click #2",
        ],
        ["12", "Save {'Note': 'joined'}"],
    ),
    "drawing_join_dots_on_desktop": DesktopTask(
        "Board",
        ["drag #1 550 200", "drag #2 700 700", "drag #3 250 750"],
        ["drag #1 550 200", "drag #1 700 700", "drag #3 250 750"],
        ["12", "23", "34"],
    ),
}


@pytest.fixture(autouse=True)
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    async def reject(*args, **kwargs) -> None:
        pytest.fail("Unit tests must not contact model services")

    monkeypatch.setattr(httpx.AsyncClient, "send", reject)
    monkeypatch.setattr(executor_browser, "SETTLE_S", 0)


async def run_replies(
    pages: list,
    replies: list[str],
    confirmed: bool = True,
    interrupt: Callable[[], None] | None = None,
) -> None:
    class ScriptedExecutor(Executor):
        scripted_steps = 0

        async def deltas(self, client, image: str, text: str):
            self.scripted_steps += 1
            if self.scripted_steps == 2 and interrupt is not None:
                interrupt()
            yield (
                replies[self.scripted_steps - 1]
                if self.scripted_steps <= len(replies)
                else "done"
            )

    runner = ScriptedExecutor(
        "", "local", Tabs(pages), AsyncMock(), AsyncMock(return_value=confirmed)
    )
    runner.may_act.set()
    await asyncio.wait_for(runner.run("request"), timeout=30)


@pytest.mark.parametrize("is_wrong", [False, True], ids=["right", "wrong"])
@pytest.mark.parametrize("name", PAGE_TASKS)
def test_page_task(name: str, is_wrong: bool) -> None:
    task = PAGE_TASKS[name]

    async def run() -> None:
        async with async_playwright() as playwright:
            try:
                browser = await playwright.chromium.launch()
            except Exception as exc:
                pytest.skip(f"no Chromium for Playwright: {exc}")
            context = await browser.new_context(viewport=options.VIEWPORT)
            pages = []
            for content in task.pages:
                page = await context.new_page()
                await page.set_content(content)
                pages.append(page)
            await run_replies(pages, task.wrong_replies if is_wrong else task.replies)
            result = await pages[-1].evaluate(task.result)
            await browser.close()
        assert (result == task.expected) is not is_wrong, result

    asyncio.run(run())


@pytest.mark.parametrize("is_wrong", [False, True], ids=["right", "wrong"])
@pytest.mark.parametrize("name", DESKTOP_TASKS)
def test_desktop_task(
    monkeypatch: pytest.MonkeyPatch, name: str, is_wrong: bool
) -> None:
    task = DESKTOP_TASKS[name]
    patch_all(monkeypatch, "executor", "DESKTOP", True)
    patch_all(monkeypatch, "executor", "MACOS", True)
    mac = ScriptedMac(task.application)

    asyncio.run(
        run_replies(
            [mac],
            task.wrong_replies if is_wrong else task.replies,
            task.confirmed,
            task.interruption and (lambda: task.interruption(mac)),
        )
    )
    assert (mac.log == task.expected) is not is_wrong, mac.log
