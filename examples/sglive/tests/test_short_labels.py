"""Clicks named by a label without a word of three letters, run in Chromium with scripted model replies."""

import asyncio
from unittest.mock import AsyncMock

import pytest
from gateway import executor
from gateway.executor import Executor, Tabs
from playwright.async_api import async_playwright

STYLE = (
    "<style>body{margin:0}button,a{display:block;box-sizing:border-box;min-width:40px;height:40px}"
    ".cell{width:40px;height:40px;cursor:pointer}</style>"
    "<script>clicks=[];addEventListener('click',e=>"
    "clicks.push([e.target.id||e.target.innerText,e.clientX,e.clientY]))</script>"
)


def boxes(*controls: tuple[int, int, str]) -> str:
    """Each control at its left and top edge on the page."""
    return "".join(
        f'<div style="position:absolute;left:{left}px;top:{top}px">{control}</div>'
        for left, top, control in controls
    )


def landed(
    monkeypatch: pytest.MonkeyPatch, cases: list[tuple[str, int, int, str]]
) -> list[tuple[str, int, int]]:
    """Runs one request per case, whose only click aims at a pixel; returns the element it reached and where."""
    replies: list[str] = []

    async def deltas(self, client, image: str, text: str):
        yield replies.pop(0)

    monkeypatch.setattr(Executor, "deltas", deltas)
    monkeypatch.setattr(executor, "SETTLE_S", 0)

    async def run() -> list[tuple[str, int, int]]:
        async with async_playwright() as playwright:
            try:
                browser = await playwright.chromium.launch()
            except Exception as exc:
                pytest.skip(f"no Chromium for Playwright: {exc}")
            page = await browser.new_page(viewport=executor.VIEWPORT)
            found = []
            for page_html, x, y, name in cases:
                await page.set_content(STYLE + page_html)
                x = round(x * 1000 / executor.VIEWPORT["width"])
                y = round(y * 1000 / executor.VIEWPORT["height"])
                replies[:] = [f"click {x} {y} {name}\n", "done"]
                runner = Executor(
                    "", "local", Tabs([page]), AsyncMock(), AsyncMock(return_value=True)
                )
                runner.may_act.set()
                await asyncio.wait_for(runner.run("request"), timeout=60)
                found += await page.evaluate("clicks.splice(0)")
            await browser.close()
            return found

    return asyncio.run(run())


DAYS = boxes(
    *((320 + 48 * i, 200, f"<button>{13 + i}</button>") for i in range(4)),
    (320 + 48 * 4, 200, "<button>Next day</button>"),
)
DIALOG = boxes(
    (320, 200, '<input type=submit id=OK value=OK style="width:80px">'),
    (416, 200, '<button style="width:80px">Cancel</button>'),
)
TRIP = boxes(
    (320, 200, "<button>Day 1</button>"),
    (400, 200, "<button>Day 2</button>"),
    (400, 250, "<button>2</button>"),
)
# A frame is a page of its own, so it reports its clicks itself.
FRAME = (
    "<iframe id=dialog title=Payment style='border:0;width:160px;height:40px' srcdoc=\"<body>OK<script>"
    "onclick=e=>parent.clicks.push(['frame',e.clientX+320,e.clientY+200])</script>\"></iframe>"
)


def test_a_short_label_moves_the_click_onto_the_control_that_shows_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # "15" aimed at the cell 14 pressed 14, and "OK" aimed at Cancel pressed Cancel.
    cases = [
        (DAYS, 388, 220, "15", "15"),
        (DAYS, 388, 220, "day 15", "15"),
        (DIALOG, 456, 220, "OK", "OK"),
        (DIALOG, 456, 220, "OK button", "OK"),
        # A spoken request ends in a full stop, and the model copies it.
        (DIALOG, 456, 220, "OK.", "OK"),
        (
            boxes((320, 200, "<button>+</button>"), (368, 200, "<button>-</button>")),
            388,
            220,
            "+",
            "+",
        ),
        # Day cells that are plain elements made clickable by a script.
        (
            boxes(
                *(
                    (320 + 48 * i, 200, f"<div class=cell>{13 + i}</div>")
                    for i in range(4)
                )
            ),
            388,
            220,
            "15",
            "15",
        ),
        # The name as written goes before the 2 that was hit.
        (TRIP, 420, 270, "Day 2", "Day 2"),
        # Beside the button, in a box that shows nothing but OK.
        (
            '<div style="padding:200px 320px"><button id=inside>OK</button></div>',
            300,
            220,
            "OK",
            "inside",
        ),
        # The nearer of two, in a box that is clickable too.
        (
            boxes(
                (320, 200, "<div class=cell><button id=near>OK</button></div>"),
                (420, 200, "<button id=far>OK</button>"),
            ),
            370,
            220,
            "OK",
            "near",
        ),
        # A radio button and its label are one control, not two that could both be meant.
        (
            boxes(
                (320, 200, "<label for=m>M</label><input type=radio id=m>"),
                (380, 200, "<button>L</button>"),
            ),
            400,
            220,
            "M",
            "m",
        ),
    ]
    found = landed(monkeypatch, [case[:4] for case in cases])
    assert [label for label, _, _ in found] == [case[4] for case in cases]


def test_a_short_label_leaves_the_click_where_it_is(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cases = [
        # Already on the right control, away from its middle.
        (DAYS, 430, 210, "15"),
        (DAYS, 430, 210, "day 15"),
        (TRIP, 410, 230, "Day 2"),
        # A day drawn on a plain element, with a button of the same number beside it.
        (boxes((320, 200, "15"), (360, 200, "<button>15</button>")), 328, 208, "15"),
        # A field named by what was typed into it.
        (
            boxes(
                (320, 200, "<input placeholder=Day value=15>"),
                (320, 230, "<button>15</button>"),
            ),
            328,
            208,
            "15",
        ),
        # No control shows 15 alone: it starts a time, is an id and a form value, was typed into a field, counts the
        # messages of a row, or is covered by another button.
        (
            boxes(
                (320, 200, "<button>14</button>"),
                (368, 200, "<button>15:30</button>"),
                (320, 248, "<button id=15 value=15>Delete</button>"),
                (320, 296, "<input value=15>"),
                (368, 248, "<div class=cell>Inbox <b>15</b></div>"),
                (416, 200, "<button>15</button>"),
                (416, 200, "<button>16</button>"),
            ),
            340,
            220,
            "15",
        ),
        # Between two rows with the same button: either one may be meant.
        (
            boxes((320, 200, "<button>OK</button>"), (320, 260, "<button>OK</button>")),
            340,
            248,
            "OK",
        ),
        # The second link, not the page number 2.
        (
            boxes((320, 200, "<a href=#x>vLLM</a>"), (320, 248, "<a href=#y>2</a>")),
            340,
            220,
            "link 2",
        ),
        # What a frame, a canvas, an icon or a blank cell shows cannot be read, whatever its id, title or aria-label says.
        (boxes((320, 200, FRAME), (320, 248, "<button>OK</button>")), 340, 220, "OK"),
        (
            boxes(
                (320, 200, "<canvas id=board width=80 height=40></canvas>"),
                (320, 248, "<button>5</button>"),
            ),
            340,
            220,
            "5",
        ),
        (
            boxes(
                (320, 200, "<button id=close aria-label=Close>&times;</button>"),
                (320, 248, "<a href=#x>X</a>"),
            ),
            340,
            220,
            "X",
        ),
        (
            boxes(
                (320, 200, "<button aria-label='cell 5'></button>"),
                (368, 200, "<button>X</button>"),
            ),
            340,
            220,
            "X",
        ),
        # The right control, which shows more than the name.
        (
            boxes(
                (320, 200, "<button>Day 2 Kyoto</button>"),
                (320, 248, "<button>2</button>"),
            ),
            340,
            220,
            "Day 2",
        ),
        (
            boxes(
                (320, 200, "<select><option>1<option value=qty_2 selected>2</select>"),
                (368, 200, "<a href=#y>2</a>"),
            ),
            328,
            208,
            "2",
        ),
        # On the price of the day, in a cell made clickable by a script.
        (
            boxes(
                (320, 200, "<div class=cell>15<br><small>$120</small></div>"),
                (368, 200, "<button>15</button>"),
            ),
            330,
            228,
            "day 15",
        ),
    ]
    found = landed(monkeypatch, cases)
    # The model's grid of 1000 steps is up to a pixel off the aim.
    assert [(x, y) for _, x, y in found] == [
        (pytest.approx(x, abs=1), pytest.approx(y, abs=1)) for _, x, y, _ in cases
    ]
