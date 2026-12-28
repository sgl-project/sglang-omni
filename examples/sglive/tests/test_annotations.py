"""Browser line annotations track visible text without editing the page."""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import pytest
from gateway.executor import actions
from gateway.executor.browser import BrowserActions
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import Page, async_playwright, expect


def test_annotations_do_not_interrupt_dictation_or_run_on_desktop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    line = "annotate circle HTTP"
    assert actions.is_command(line)
    assert not actions.is_command(line, in_text=True)
    with pytest.raises(ValueError):
        actions.parse_action("annotate circle")
    monkeypatch.setattr(actions, "DESKTOP", True)
    assert not actions.is_command(line)
    with pytest.raises(ValueError):
        actions.parse_action(line)


@asynccontextmanager
async def annotation_page() -> AsyncIterator[tuple[Page, BrowserActions]]:
    async with async_playwright() as playwright:
        try:
            browser = await playwright.chromium.launch()
        except PlaywrightError as error:
            pytest.skip(f"Chromium unavailable: {error}")
        page = await browser.new_page()
        executor = BrowserActions()
        executor.page = page
        try:
            yield page, executor
        finally:
            await browser.close()


def test_marks_track_visible_text_and_clear_together() -> None:
    async def run() -> None:
        async with annotation_page() as (page, executor):
            await page.set_content(
                '<body style="height:2000px"><div style="display:none">HTTP</div>'
                '<p style="margin-top:160px">The <b>HTTP</b> protocol is stateless.</p>'
            )
            original = await page.locator("body").inner_html()
            for command in (
                "circle HTTP",
                "arrow HTTP | <b>protocol</b>",
                "ring The HTTP protocol is stateless.",
                "highlight HTTP protocol",
            ):
                await executor.execute(actions.parse_action(f"annotate {command}"))
            host = page.locator("sglive-ink")
            assert await host.locator("div").inner_text() == "<b>protocol</b>"
            await expect(host.locator("div")).to_have_css("transform", "none")
            assert (
                await host.evaluate("e => getComputedStyle(e).pointerEvents") == "none"
            )
            assert (
                await page.evaluate("String([...CSS.highlights.get('sglive-ink')][0])")
                == "HTTP protocol"
            )
            path = host.locator("path").first
            top = await path.evaluate("e => e.getBoundingClientRect().top")
            await page.evaluate("scrollBy(0, 70)")
            await page.wait_for_function(
                """top => Math.abs(document.querySelector('sglive-ink').shadowRoot
                .querySelector('path').getBoundingClientRect().top - top + 70) < 1""",
                arg=top,
            )
            with pytest.raises(PlaywrightError, match="No visible match"):
                await executor.execute(actions.parse_action("annotate circle missing"))
            await executor.execute(actions.parse_action("annotate clear"))
            assert await host.count() == 0
            assert not await page.evaluate("CSS.highlights.has('sglive-ink')")
            assert await page.locator("body").inner_html() == original

    asyncio.run(run())


@pytest.mark.parametrize("case", ["blocks", "reflow"])
def test_marks_across_blocks_and_page_edits(case: str) -> None:
    async def run() -> None:
        async with annotation_page() as (page, executor):
            await page.set_content(
                '<body style="height:500px"><h1>Overview</h1><p>HT<b>TP</b> is stateless.</p>'
            )
            if case == "blocks":
                await executor.execute(
                    actions.parse_action("annotate ring Overview HTTP is stateless.")
                )
                with pytest.raises(PlaywrightError, match="No visible match"):
                    await executor.execute(
                        actions.parse_action("annotate circle OverviewHTTP")
                    )
            else:
                await executor.execute(actions.parse_action("annotate circle HTTP"))
                path = page.locator("sglive-ink path").first
                top = await path.evaluate("e => e.getBoundingClientRect().top")
                await page.evaluate(
                    "() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(() => r())))"
                )
                await page.locator("p").evaluate(
                    "p => p.insertAdjacentHTML('beforebegin', '<div>new row</div>')"
                )
                await page.wait_for_function(
                    """top => document.querySelector('sglive-ink').shadowRoot
                    .querySelector('path').getBoundingClientRect().top > top + 5""",
                    arg=top,
                    timeout=2000,
                )
                await page.locator("p").evaluate("p => p.remove()")
                await path.wait_for(state="detached", timeout=2000)

    asyncio.run(run())
