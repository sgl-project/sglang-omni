"""Rows written with tabs and line breaks reach the cells of a grid, and stay one text anywhere else."""

import asyncio
from unittest.mock import AsyncMock

import pytest
from gateway.executor.executor import Executor
from gateway.executor.tabs import Tabs
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import async_playwright

# As a spreadsheet does it: one input sits in the selected cell, Tab moves right and Enter goes to the next row.
GRID = """<table></table><script>
const table=document.querySelector("table"), entry=document.createElement("input");
for(let r=0;r<3;r++){const row=table.insertRow();for(let c=0;c<4;c++)row.insertCell()}
table.rows[0].cells[3].textContent="kept";table.rows[2].cells[0].textContent="kept";
let at=[0,0];
function select(r,c){at=[r,c];table.rows[r].cells[c].append(entry);entry.value="";entry.focus()}
entry.onkeydown=e=>{if(e.key!=="Tab"&&e.key!=="Enter")return;e.preventDefault();
 const value=entry.value;entry.value="";entry.parentElement.append(value);
 if(window.lost)return entry.blur();
 e.key==="Tab"?select(at[0],at[1]+1):select(at[0]+1,0)};
select(0,0);
</script>"""
CELLS = '() => [...document.querySelectorAll("tr")].map(r => [...r.cells].map(c => c.textContent + (c.querySelector("input")?.value ?? "")))'
# Layout tables around a message box, where Enter sends.
SEND = """<script>window.sent=0;document.onkeydown=e=>{if(e.key==="Enter"&&!e.shiftKey){window.sent++;e.preventDefault()}}</script>"""
CHAT = (
    f"""{SEND}<table><tr><td><input></td><td><button>Send</button></td></tr></table>"""
)
WIDE_CHAT = f"""{SEND}<table><tr><td></td><td><input></td><td><button>Send</button></td></tr><tr></tr><tr></tr></table>"""


def typed(html: str, text: str, read: str) -> object:
    async def run() -> object:
        async with async_playwright() as playwright:
            try:
                browser = await playwright.chromium.launch()
            except Exception as exc:
                pytest.skip(f"no Chromium for Playwright: {exc}")
            page = await browser.new_page()
            await page.set_content(html)
            await page.locator("input").first.focus()
            runner = Executor("", "local", Tabs([page]), AsyncMock(), AsyncMock())
            try:
                await runner.enter_text(text)
                failed = ""
            except PlaywrightError as exc:
                failed = str(exc)
            found = await page.evaluate(read), failed
            await browser.close()
            return found

    return asyncio.run(run())


def test_two_rows_of_three_fill_their_cells_and_no_other() -> None:
    assert typed(GRID, "a\tb\tc\r\nd\te\tf", CELLS) == (
        [["a", "b", "c", "kept"], ["d", "e", "f", ""], ["kept", "", "", ""]],
        "",
    )


def test_one_row_of_tabs_fills_one_row() -> None:
    assert typed(GRID, "a\tb", CELLS)[0][0] == ["a", "b", "", "kept"]


def test_tab_cannot_skip_a_day_spanning_two_rows() -> None:
    """Tab jumped from course to room and the room name overwrote the note."""
    table = """<table>
    <tr><td>Math</td><td rowspan="2">Monday</td><td>A</td><td></td></tr>
    <tr><td><input></td><td><input></td><td><input value="keep"></td></tr>
    <tr><td>Art</td><td>Friday</td><td>C</td><td></td></tr></table>"""
    cells, failed = typed(table, "Physics\tTuesday\tB", CELLS)
    assert cells[1] == ["Physics", "", "keep"]
    assert "did not move" in failed


@pytest.mark.parametrize("locked", [False, True])
def test_enter_checks_the_column_after_a_merged_label(locked: bool) -> None:
    """A merged label made the next column look like the starting column."""
    table = f"""<table>
    <tr><th>Class</th><th>Term</th><th>Course</th><th>Room</th><th>Note</th></tr>
    <tr><td>1</td><td>Fall</td><td><input></td><td><input></td><td></td></tr>
    <tr><td colspan="2">2 Fall</td><td><input {"disabled" if locked else ""}></td>
    <td><input></td><td><input value="keep"></td></tr></table>
    <script>document.onkeydown=e=>{{
      if(e.key==="Enter")document.querySelector("tr:last-child input:enabled").focus()
    }}</script>"""
    cells, failed = typed(table, "Math\tA\nArt\tB", CELLS)
    assert cells[2][1:] == (["", "", "keep"] if locked else ["Art", "B", "keep"])
    if locked:
        assert "input row 2, column 1" in failed
    else:
        assert not failed


@pytest.mark.parametrize("course", ["", "Math"])
def test_a_missed_tab_reports_the_input_position(course: str) -> None:
    """A skipped or rejected value was counted as typed when Tab missed the next cell."""
    table = """<table role="grid"><tr><td>Monday</td>
    <td><input value="Art" onbeforeinput="return false"></td>
    <td><input disabled></td><td><input value="keep"></td></tr></table>"""
    cells, failed = typed(table, f"{course}\tRoom B", CELLS)
    assert cells == [["Monday", "Art", "", "keep"]]
    assert "input row 1, column 2" in failed and "Typed" not in failed


def test_lines_without_tabs_stay_one_text_in_the_focused_box() -> None:
    cells, _ = typed(GRID, "one\ntwo", CELLS)
    assert cells[0][0] == "one two" and cells[1][0] == ""


@pytest.mark.parametrize("html", [CHAT, WIDE_CHAT])
def test_a_message_box_in_a_layout_table_sends_nothing(html: str) -> None:
    assert typed(html, "one\ttwo\nthree", "() => window.sent")[0] == 0


def test_typing_stops_when_the_focus_is_lost_midway() -> None:
    lost = GRID + "<script>window.lost=true</script>"
    cells, failed = typed(lost, "a\tb\nc\td", CELLS)
    assert cells[0] == ["a", "", "", "kept"] and "did not move" in failed


def test_tab_to_the_expected_column_in_another_grid_stops_typing() -> None:
    """Tab reached the next grid's second column and the rest of the row was typed there."""
    grids = """<div role=grid><div role=row><div role=gridcell><input></div></div></div>
    <div role=grid><div role=row><div role=gridcell>Fall</div>
    <div role=gridcell contenteditable id=other></div></div></div>"""
    cells, failed = typed(
        grids,
        "Math\tTue",
        '() => [document.querySelector("input").value, other.textContent]',
    )
    assert cells == ["Math", ""] and "did not move" in failed


def test_replacing_the_first_cell_keeps_typing_in_the_same_grid() -> None:
    grid = """<div role=grid><div role=row>
    <div role=gridcell id=first><input></div>
    <div role=gridcell contenteditable id=next onfocus="first.replaceWith(first.cloneNode(true))"></div>
    </div></div>"""
    assert typed(
        grid, "Math\tTue", "() => [first.firstChild.value, next.textContent]"
    ) == (
        ["Math", "Tue"],
        "",
    )


@pytest.mark.parametrize("key", ["\t", "\n"])
def test_typing_that_moves_focus_out_of_the_grid_sends_no_more_keys(key: str) -> None:
    html = (
        GRID
        + """<textarea id=notes></textarea><button>Reference</button>
    <script>entry.oninput=()=>{if(entry.value==="42")notes.focus()}</script>"""
    )
    result, failed = typed(
        html,
        "A\t42" + key,
        "() => [entry.value, notes.value, document.activeElement.id]",
    )
    assert result == ["42", "", "notes"] and failed
