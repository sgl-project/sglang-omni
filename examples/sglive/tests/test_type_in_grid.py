"""Rows written with tabs and line breaks reach the cells of a grid, and stay one text anywhere else."""

import asyncio
from unittest.mock import AsyncMock

import pytest
from gateway.executor.executor import Executor
from gateway.executor.tabs import Tabs
from playwright.async_api import async_playwright

# As a spreadsheet does it: one input sits in the selected cell, Tab moves right and Enter goes to the next row.
GRID = """<table></table><script>
const table=document.querySelector("table"), entry=document.createElement("input");
for(let r=0;r<3;r++){const row=table.insertRow();for(let c=0;c<3;c++)row.insertCell()}
let at=[0,0];
function select(r,c){at=[r,c];table.rows[r].cells[c].append(entry);entry.value="";entry.focus()}
entry.onkeydown=e=>{if(e.key!=="Tab"&&e.key!=="Enter")return;e.preventDefault();
 const cell=entry.parentElement;cell.dataset.value=entry.value;
 e.key==="Tab"?select(at[0],at[1]+1):select(at[0]+1,0)};
select(0,0);
</script>"""
# A layout table around a message box: Enter would send.
CHAT = """<form onsubmit="window.sent=true;return false"><table><tr><td><input autofocus></td></tr></table></form>"""


def typed(html: str, text: str, read: str) -> object:
    async def run() -> object:
        async with async_playwright() as playwright:
            try:
                browser = await playwright.chromium.launch()
            except Exception as exc:
                pytest.skip(f"no Chromium for Playwright: {exc}")
            page = await browser.new_page()
            await page.set_content(html)
            await page.locator("input").focus()
            runner = Executor("", "local", Tabs([page]), AsyncMock(), AsyncMock())
            await runner.enter_text(text)
            found = await page.evaluate(read)
            await browser.close()
            return found

    return asyncio.run(run())


def test_rows_written_with_tabs_fill_the_cells_of_a_grid() -> None:
    read = """() => [...document.querySelectorAll("tr")].map(r => [...r.cells].map(c => c.querySelector("input")?.value ?? c.dataset.value ?? ""))"""
    assert typed(GRID, "a\tb\tc\r\nd\te", read)[:2] == [
        ["a", "b", "c"],
        ["d", "e", ""],
    ]


def test_a_text_with_tabs_and_line_breaks_does_not_send_a_form() -> None:
    assert typed(CHAT, "one\ttwo\nthree", "() => window.sent ?? false") is False
