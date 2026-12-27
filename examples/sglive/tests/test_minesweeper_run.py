"""The fixed Minesweeper boards: one provably safe cell at every step, checked by playing them on the test page."""

import asyncio

import pytest
from minesweeper_run import BOARDS, CELLS, OPENING, PAGE, mistake, safe_cells
from playwright.async_api import async_playwright


def test_a_single_number_proves_nothing_safe() -> None:
    assert safe_cells({"A9": 1}) == set()
    assert safe_cells({"A9": 0}) == {"A8", "B8", "B9"}


@pytest.mark.parametrize(
    ("written", "hit", "expected"),
    [
        ("G5", "H5", "MISSED G5, hit H5"),
        ("G5格子", "no cell", "MISSED G5, hit no cell"),
        ("cell H5", "H5", "CHOSE H5, not G5"),
        ("A1", "B1", "CHOSE A1, not G5, and MISSED it, hit B1"),
        ("bottom-left cell", "H5", "UNCLEAR hit H5, not G5"),
        ("G5 or H5", "H5", "UNCLEAR hit H5, not G5"),
    ],
)
def test_a_miss_is_told_apart_from_a_wrong_choice(
    written: str, hit: str, expected: str
) -> None:
    assert mistake(written, hit, "G5") == expected


@pytest.mark.parametrize("mines", BOARDS)
def test_every_position_has_one_safe_cell(mines: str) -> None:
    async def play() -> None:
        async with async_playwright() as playwright:
            try:
                browser = await playwright.chromium.launch()
            except Exception as exc:
                pytest.skip(f"no Chromium for Playwright: {exc}")
            page = await browser.new_page()
            await page.goto(PAGE.as_uri())
            await page.evaluate("mines => start(mines)", mines.split())
            wanted = {OPENING}
            while wanted:
                assert len(wanted) == 1
                await page.click(f"[aria-label={wanted.pop()}]")
                assert await page.evaluate("outcome") != "lost"
                numbers = await page.evaluate("visible()")
                wanted = (
                    safe_cells(numbers) if len(numbers) < len(CELLS) - 10 else set()
                )
            assert await page.evaluate("outcome") == "won"
            await browser.close()

    asyncio.run(play())
