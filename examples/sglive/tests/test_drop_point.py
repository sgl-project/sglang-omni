"""Where a drag ends: past the middle of a list item that another one is dropped on, else where the model aimed."""

import asyncio

import pytest
from gateway import executor
from playwright.async_api import Page
from test_executor_lines import run_script

# Eight items of 200x60, one or four in a row. The list goes by the middle of the item under the pointer, as sortable
# lists and boards do. The text selected before the drag has nothing to do with it.
LIST = """<style>body{margin:0}ul{margin:0;padding:0;display:flex;flex-wrap:wrap;width:WIDTHpx;direction:DIRECTION}
li{list-style:none;width:200px;height:60px;background:#eee}</style><ul>ITEMS</ul><p>selected</p><script>
getSelection().selectAllChildren(document.querySelector('p'));let held=null;
document.onpointerdown=e=>{held=e.target.closest('li');e.preventDefault()};
document.onpointerup=e=>{const over=e.target.closest('li'),r=over.getBoundingClientRect();
if(WIDTH===200?e.clientY<r.top+30:(e.clientX<r.left+100)===('DIRECTION'==='ltr'))over.before(held);
else over.after(held)}</script>""".replace(
    "ITEMS",
    "".join(
        f"<li><svg width=20 height=60><rect width=20 height=60 /></svg>{name}</li>"
        for name in "ABCDEFGH"
    ),
)


def drag(start_x: float, start_y: float, end_x: float, end_y: float) -> str:
    """The model's line for a drag between two points of the 1280x800 page."""
    x, y, u, v = (
        round(at) for at in (start_x / 1.28, start_y / 0.8, end_x / 1.28, end_y / 0.8)
    )
    return f"drag {x} {y} {u} {v} item"


@pytest.mark.parametrize(
    ("width", "direction", "line", "order"),
    [
        pytest.param(200, "ltr", drag(100, 210, 100, 30), "DABCEFGH", id="up"),
        pytest.param(200, "ltr", drag(100, 30, 100, 210), "BCDAEFGH", id="down"),
        pytest.param(200, "ltr", drag(10, 210, 100, 30), "DABCEFGH", id="svg-grip"),
        pytest.param(800, "ltr", drag(700, 30, 102, 30), "DABCEFGH", id="left"),
        pytest.param(800, "ltr", drag(100, 30, 698, 30), "BCDAEFGH", id="right"),
        pytest.param(800, "ltr", drag(100, 90, 500, 30), "ABECDFGH", id="row-above"),
        pytest.param(800, "ltr", drag(700, 30, 300, 90), "ABCEFDGH", id="row-below"),
        pytest.param(800, "rtl", drag(700, 90, 300, 30), "ABECDFGH", id="rtl"),
    ],
)
def test_an_item_takes_the_place_of_the_one_it_is_dropped_on(
    monkeypatch: pytest.MonkeyPatch, width: int, direction: str, line: str, order: str
) -> None:
    async def check(page, *_) -> None:
        assert "".join((await page.inner_text("ul")).split()) == order

    page = LIST.replace("WIDTH", str(width)).replace("DIRECTION", direction)
    run_script(monkeypatch, [line, "done ok"], check, page)


ENDED = """<style>*{margin:0;padding:0;box-sizing:border-box}body{font:20px/30px monospace}
.row{display:flex}.box{width:300px;height:150px;user-select:none}</style><script>ondragover=e=>e.preventDefault();
onpointerup=ondrop=e=>{document.title=Math.round(e.clientX)+' '+Math.round(e.clientY)}</script>"""
CARD = "<div draggable=true>card</div>"
LINES = "<p>one<br>two<br>three<br>four<br>five</p>"


@pytest.mark.parametrize(
    ("content", "start", "end"),
    [
        pytest.param(
            f"<div class=row><div class=box>{CARD}</div><div class=box></div></div>",
            (100, 15),
            (450, 75),
            id="card-into-an-equal-column",
        ),
        pytest.param(
            f"<div class=box draggable=true></div>{CARD * 3}",
            (100, 165),
            (100, 75),
            id="file-onto-a-far-bigger-folder",
        ),
        pytest.param(CARD * 4, (100, 15), (100, 64), id="edge-between-two-items"),
        pytest.param(
            "<table><tr><td class=box><div style='float:right;width:9px;height:150px;cursor:col-resize'></div></td>"
            "<td class=box></td></tr></table>",
            (296, 30),
            (450, 30),
            id="resize-handle",
        ),
        pytest.param(
            "<div class=box style='position:absolute'></div>"
            "<div class=box style='position:absolute;left:400px'></div>",
            (150, 10),
            (550, 75),
            id="window",
        ),
        pytest.param(
            "<svg width=400><rect width=100 height=60 /><rect x=200 width=100 height=60 /></svg>",
            (50, 30),
            (252, 30),
            id="shape-in-a-drawing",
        ),
        pytest.param(LINES * 2, (0, 15), (200, 225), id="text-selection"),
    ],
)
def test_any_other_drag_ends_where_the_model_aimed(
    monkeypatch: pytest.MonkeyPatch,
    content: str,
    start: tuple[int, int],
    end: tuple[int, int],
) -> None:
    async def check(page, *_) -> None:
        ended = [int(at) for at in (await page.title()).split()]
        assert ended == pytest.approx(end, abs=1)

    run_script(monkeypatch, [drag(*start, *end), "done ok"], check, ENDED + content)


def test_a_file_dropped_on_a_folder_beside_it_goes_into_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A tree puts a file before or after a folder where it is dropped on the first or the last quarter of its row."""

    async def check(page, *_) -> None:
        assert 8 < int((await page.title()).split()[1]) < 24

    rows = "<div draggable=true style='height:32px'>row</div>" * 4
    run_script(monkeypatch, [drag(100, 112, 100, 16), "done ok"], check, ENDED + rows)


def test_a_page_that_does_not_answer_gets_the_drag_as_aimed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    evaluate = Page.evaluate

    async def unanswered(page: Page, script: str, *arguments):
        if script == executor.PAST_MIDDLE_JS:
            await asyncio.sleep(60)
        return await evaluate(page, script, *arguments)

    async def check(page, *_) -> None:
        assert await page.title() == "99 16"

    monkeypatch.setattr(Page, "evaluate", unanswered)
    run_script(
        monkeypatch, [drag(100, 105, 100, 16), "done ok"], check, ENDED + CARD * 4
    )
