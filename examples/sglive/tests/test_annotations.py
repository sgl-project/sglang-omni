"""Browser line annotations track visible text without editing the page."""

import asyncio

import pytest
from gateway.executor import actions
from gateway.executor.browser import BrowserActions
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import async_playwright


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


def test_marks_track_visible_text_and_clear_together() -> None:
    async def run() -> None:
        async with async_playwright() as playwright:
            try:
                browser = await playwright.chromium.launch()
            except PlaywrightError as error:
                pytest.skip(f"Chromium unavailable: {error}")
            page = await browser.new_page()
            executor = BrowserActions()
            executor.page = page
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
            assert (
                await host.locator("div").evaluate("e => getComputedStyle(e).transform")
                == "none"
            )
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
            await browser.close()

    asyncio.run(run())
