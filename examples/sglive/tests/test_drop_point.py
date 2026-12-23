"""Where a dragged list item lands: before or after the item it is dropped on."""

import pytest
from test_executor_lines import run_script

# The list decides by the middle of each item, as sortable lists and boards do.
LIST = """<style>body{margin:0}ul{margin:0;padding:0;display:flex;flex-direction:DIRECTION}
li{list-style:none;width:200px;height:60px;background:#eee}#bin{width:200px;height:60px;margin-top:300px}</style>
<ul><li>One</li><li>Two</li><li>Three</li><li>Four</li></ul><div id=bin>Bin</div><script>
const ul=document.querySelector('ul'),across='DIRECTION'==='row';let held=null;
ul.onpointerdown=e=>{held=e.target;e.preventDefault()};
document.onpointerup=e=>{if(!held)return;document.title=e.clientX+' '+e.clientY;
const next=[...ul.children].filter(c=>c!==held).find(c=>{const r=c.getBoundingClientRect();
return across?e.clientX<r.left+r.width/2:e.clientY<r.top+r.height/2});
if(ul.contains(e.target))ul.insertBefore(held,next||null);held=null}</script>"""


def middle(item: int, direction: str) -> str:
    """The middle of an item in the model's coordinates, 0 to 1000 of a 1280x800 page."""
    x, y = (200 * item + 100, 30) if direction == "row" else (100, 60 * item + 30)
    return f"{round(x / 1.28)} {round(y / 0.8)}"


@pytest.mark.parametrize("direction", ["column", "row"])
@pytest.mark.parametrize(
    ("start", "end", "order"),
    [
        (3, 0, "Four One Two Three"),
        (0, 3, "Two Three Four One"),
        (2, 1, "One Three Two Four"),
        (0, 1, "Two One Three Four"),
    ],
)
def test_an_item_takes_the_place_of_the_one_it_is_dropped_on(
    monkeypatch: pytest.MonkeyPatch, direction: str, start: int, end: int, order: str
) -> None:
    async def check(page, *_) -> None:
        assert (await page.inner_text("ul")).split() == order.split()

    drag = f"drag {middle(start, direction)} {middle(end, direction)} item"
    run_script(
        monkeypatch, [drag, "done ok"], check, LIST.replace("DIRECTION", direction)
    )


def test_a_drop_elsewhere_lands_where_the_model_aimed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def check(page, *_) -> None:
        assert [round(float(at)) for at in (await page.title()).split()] == [128, 560]

    run_script(
        monkeypatch,
        ["drag 78 38 100 700 One onto the bin", "done ok"],
        check,
        LIST.replace("DIRECTION", "column"),
    )


def test_a_selection_over_paragraphs_ends_where_the_model_aimed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def check(page, *_) -> None:
        assert await page.evaluate("getSelection().toString()") == "one\n\ntwo"

    text = (
        "<style>body{margin:0;font:20px/30px monospace}p{margin:0;height:90px}</style>"
        "<p>one</p><p>two<br>three<br>four</p>"
    )
    run_script(monkeypatch, ["drag 0 20 200 131 the words", "done ok"], check, text)
