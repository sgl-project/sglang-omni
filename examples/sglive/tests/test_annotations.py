"""Browser line annotations track visible text without editing the page."""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import pytest
from gateway.executor import actions
from gateway.executor.browser import BrowserActions
from gateway.executor.tabs import Tabs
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
        executor.tabs = Tabs([page])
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


async def expect_circle_on_word(page: Page) -> None:
    await page.wait_for_function(
        """() => {
          const path = document.querySelector('sglive-ink').shadowRoot.querySelector('path');
          if (!path) return false;
          const mark = path.getBoundingClientRect();
          const word = document.querySelector('b').getBoundingClientRect();
          return Math.abs(mark.x + mark.width / 2 - word.x - word.width / 2) < 1 &&
            Math.abs(mark.y + mark.height / 2 - word.y - word.height / 2) < 1;
        }""",
        timeout=2000,
    )


def test_marks_in_scrolling_article() -> None:
    """A clipped match drew over the heading and blocked marking the next visible match."""

    async def run() -> None:
        async with annotation_page() as (page, executor):
            await page.set_content(
                '<h1 style="height:180px">Web protocols</h1>'
                '<article style="height:120px;overflow:auto">'
                '<section style="height:160px">HTTP basics</section>'
                '<section style="height:160px"><b>HTTP</b> headers</section></article>'
            )
            await executor.execute(actions.parse_action("annotate arrow HTTP | basics"))
            host = page.locator("sglive-ink")
            await expect(host.locator("div")).to_have_text("basics")
            article = page.locator("article")
            await article.evaluate("e => e.scrollTop = 160")
            await expect(host.locator("path")).to_have_count(0, timeout=2000)
            await expect(host.locator("div")).to_have_count(0)
            await executor.execute(actions.parse_action("annotate circle HTTP"))
            await expect_circle_on_word(page)
            await article.evaluate("e => e.scrollTop = 0")
            await expect(host.locator("div")).to_have_text("basics")

    asyncio.run(run())


def test_marks_after_page_zoom() -> None:
    """Root CSS zoom scaled the overlay a second time, moving the circle off its word."""

    async def run() -> None:
        async with annotation_page() as (page, executor):
            await page.set_content(
                '<p style="text-align:center">The <b>HTTP</b> protocol</p>'
            )
            await executor.execute(actions.parse_action("annotate circle HTTP"))
            await expect_circle_on_word(page)
            await page.evaluate("document.documentElement.style.zoom = '125%'")
            await expect_circle_on_word(page)

    asyncio.run(run())


@pytest.mark.parametrize(
    ("case", "html", "query"),
    [
        (
            "display_none_inline",
            '<p style="margin:40px"><b>Total <span style="display:none">hidden</span> Price</b></p>',
            "Total Price",
        ),
        (
            "hidden_suffix",
            '<p style="margin:40px">Total <span style="display:none">Price</span></p>'
            '<p style="margin:40px"><b>Total Price</b></p>',
            "Total Price",
        ),
        (
            "visibility_hidden",
            '<p style="margin:40px">Total <span style="visibility:hidden">Price</span></p>'
            '<p style="margin:40px"><b>Total Price</b></p>',
            "Total Price",
        ),
        (
            "collapsed_details",
            "<details><summary>Summary</summary>Hidden body</details>"
            '<p style="margin:40px"><b>Summary Hidden body</b></p>',
            "Summary Hidden body",
        ),
        (
            "display_contents",
            '<p style="margin:40px"><span style="display:contents;visibility:hidden">Total Price</span></p>'
            '<p style="margin:40px"><b><span style="display:contents">Total Price</span></b></p>',
            "Total Price",
        ),
    ],
)
def test_marks_skip_hidden_inline_text_and_collapsed_details(
    case: str, html: str, query: str
) -> None:
    """Hidden text nodes must not break matching or cause marks to land on the wrong line."""

    async def run() -> None:
        async with annotation_page() as (page, executor):
            await page.set_content(html)
            await executor.execute(actions.parse_action(f"annotate circle {query}"))
            await expect_circle_on_word(page)

    asyncio.run(run())
