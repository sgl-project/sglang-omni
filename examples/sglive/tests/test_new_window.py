"""A window that a page opens becomes the tab in front, from the next look on."""

import asyncio
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock

import pytest
from gateway.executor import browser as executor_browser
from gateway.executor import options
from gateway.executor import tabs as executor_tabs
from gateway.executor.executor import Executor
from gateway.executor.tabs import Tabs
from gateway.session.gateway import Gateway
from patching import patch_all
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import async_playwright

OPENER = """<title>opener</title><style>button {position:absolute; left:0; width:640px; height:200px}</style>
<button style="top:0" onclick="show()">Open</button>
<button style="top:300px" onclick="document.title = 'opener clicked'">Other</button>
<script>
function show() {
  const popup = window.open("about:blank", "", FEATURES);
  popup.document.write(`<title>popup</title><button style="position:absolute; left:640px; top:400px; width:640px; height:300px"
    onclick="opener.document.title = 'answered'; window.close()">OK</button>`);
  popup.document.close();
}
</script>"""


@asynccontextmanager
async def browsing(
    monkeypatch: pytest.MonkeyPatch, features: str = "", *, page_count: int = 2
):
    """run(turn, ...) runs one request; a turn is the model's line, or a coroutine function that returns it."""

    async def deltas(self, client, image: str, text: str, system: str = ""):
        turn = next(self.lines, "done ok")
        yield (turn if isinstance(turn, str) else await turn()) + "\n"

    monkeypatch.setattr(Executor, "deltas", deltas)
    patch_all(monkeypatch, "executor", "STYLE", "line")
    async with async_playwright() as playwright:
        try:
            browser = await playwright.chromium.launch()
        except Exception as exc:
            pytest.skip(f"no Chromium for Playwright: {exc}")
        context = await browser.new_context(viewport=options.VIEWPORT)
        pages = [await context.new_page() for _ in range(page_count)]
        await pages[0].set_content(OPENER.replace("FEATURES", repr(features)))
        await pages[1].set_content("<title>second</title>")
        tabs = Tabs(pages)
        tabs.watch(context)

        async def run(*turns) -> None:
            runner = Executor(
                "", "local", tabs, AsyncMock(), AsyncMock(return_value=True)
            )
            runner.lines = iter(turns)
            runner.may_act.set()
            await asyncio.wait_for(runner.run("request"), timeout=20)

        yield tabs, run
        await browser.close()


@pytest.mark.parametrize("features", ["", "width=500,height=400"])
def test_the_model_can_use_a_window_that_a_click_opened(
    monkeypatch: pytest.MonkeyPatch, features: str
) -> None:
    async def scenario() -> None:
        async with browsing(monkeypatch, features) as (tabs, run):
            await run("click 250 125 Open")
            assert await tabs.titles() == ["opener", "second", "popup"]
            assert await tabs.page.title() == "popup"
            # The window closes itself on OK; the page that opened it is in front again.
            await run("click 750 688 OK")
            assert await tabs.titles() == ["answered", "second"]
            assert await tabs.page.title() == "answered"

    asyncio.run(scenario())


def test_a_window_ready_during_the_last_wait_is_in_the_partial_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The step limit left the model looking at the opener after the result window loaded."""
    patch_all(monkeypatch, "executor", "MAX_STEPS", 2)
    monkeypatch.setattr(executor_browser, "DRAFT_STEPS", False)

    async def scenario() -> None:
        async with browsing(monkeypatch) as (tabs, run):
            opener = tabs.page
            await opener.evaluate(
                """() => {
                    document.querySelector("button").onclick = async () => {
                        await new Promise(resolve => window.ready = resolve);
                        show();
                    };
                }"""
            )
            seen = []

            async def wait() -> str:
                async with opener.context.expect_page():
                    await opener.evaluate("ready()")
                while not tabs.opened:
                    await asyncio.sleep(0.01)
                return "wait"

            async def summarize() -> str:
                seen.append(await tabs.page.title())
                return "The result window opened."

            await run("click 250 125 Open", wait, summarize)
            assert seen == ["popup"]

    asyncio.run(scenario())


def test_a_window_that_opens_late_does_not_take_the_click(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        async with browsing(monkeypatch) as (tabs, run):
            opener = tabs.page

            async def click_after_a_window_opened() -> str:
                async with opener.context.expect_page():
                    await opener.evaluate("show()")
                return "click 250 500 Other"

            await run(click_after_a_window_opened)
            assert await opener.title() == "opener clicked"
            assert await tabs.page.title() == "popup"

    asyncio.run(scenario())


def test_a_window_that_never_finishes_loading_leaves_the_opener_usable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        async with browsing(monkeypatch) as (tabs, run):
            opener = tabs.page
            await opener.context.route(
                "**/ad",
                lambda route: route.fulfill(
                    content_type="text/html", body='<img src="/never.png">'
                ),
            )
            # A route without an answer: the image keeps loading.
            await opener.context.route("**/never.png", lambda route: None)
            await opener.evaluate(
                "() => {document.querySelector('button').onclick = () => window.open('http://127.0.0.1/ad')}"
            )
            await run("click 250 125 Open", "click 250 500 Other")
            assert await opener.title() == "opener clicked"

    asyncio.run(scenario())


@pytest.mark.parametrize("slow", ["/", "/image.png"])
def test_the_model_is_told_that_a_window_is_still_opening(
    monkeypatch: pytest.MonkeyPatch, slow: str
) -> None:
    step_text, texts = Executor.step_text, []

    async def seen(self, task: str, history: list[str]) -> str:
        texts.append(await step_text(self, task, history))
        return texts[-1]

    monkeypatch.setattr(Executor, "step_text", seen)
    # A draft reads the text of a step once more.
    monkeypatch.setattr(executor_browser, "DRAFT_STEPS", False)

    async def scenario() -> None:
        answer = asyncio.Event()

        async def serve(reader, writer) -> None:
            if (await reader.readline()).split()[1].decode() == slow:
                await answer.wait()
            body = b"<title>slow</title><img src=/image.png>"
            writer.write(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/html\r\nConnection: close\r\n\r\n"
                + body
            )
            writer.close()

        web = await asyncio.start_server(serve, "127.0.0.1", 0)
        url = f"http://127.0.0.1:{web.sockets[0].getsockname()[1]}/"
        async with browsing(monkeypatch) as (tabs, run):
            await tabs.page.set_content(
                f'<title>opener</title><a href="{url}" target="_blank" style="position:absolute;inset:0">Open</a>'
            )

            async def wait() -> str:
                answer.set()
                return "wait"

            await run("click 250 125 Open", wait, "wait", "done ok")
            assert "new tab is still opening" in texts[1]
            assert await tabs.page.title() == "slow"
            assert "still opening" not in texts[-1].splitlines()[-1]

    asyncio.run(scenario())


@pytest.mark.parametrize("missing", ["/", "/image.png"])
def test_a_window_that_never_loads_is_not_waited_for_in_later_requests(
    monkeypatch: pytest.MonkeyPatch, missing: str
) -> None:
    """The model was told in every later request that a new tab was still opening, and never got to see a window that lacked only a picture."""
    monkeypatch.setattr(executor_tabs, "OPENING_LIMIT_S", 0.5)

    async def scenario() -> None:
        async def serve(reader, writer) -> None:
            if (await reader.readline()).split()[1].decode() == missing:
                await asyncio.Event().wait()
            else:
                pass
            writer.write(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/html\r\nConnection: close\r\n\r\n"
                b"<title>window</title><img src=/image.png>"
            )
            writer.close()

        web = await asyncio.start_server(serve, "127.0.0.1", 0)
        url = f"http://127.0.0.1:{web.sockets[0].getsockname()[1]}/"
        async with browsing(monkeypatch) as (tabs, run):
            await tabs.page.set_content(
                f'<title>opener</title><a href="{url}" target="_blank" style="position:absolute;inset:0">Open</a>'
            )
            await run("click 250 125 Open")
            assert tabs.opening
            async with asyncio.timeout(10):
                while tabs.opening or (missing != "/" and not tabs.opened):
                    await asyncio.sleep(0.02)
            await run("done ok")
            shown = "opener" if missing == "/" else "window"
            assert await tabs.page.title() == shown

    asyncio.run(scenario())


@pytest.mark.parametrize("rel", ["noopener", "opener"])
def test_a_link_that_downloads_a_file_leaves_no_window_opening(
    monkeypatch: pytest.MonkeyPatch, rel: str
) -> None:
    async def scenario() -> None:
        async def serve(reader, writer) -> None:
            await reader.readline()
            writer.write(
                b"HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\n"
                b"Content-Disposition: attachment; filename=a.bin\r\nConnection: close\r\n\r\nabc"
            )
            writer.close()

        web = await asyncio.start_server(serve, "127.0.0.1", 0)
        url = f"http://127.0.0.1:{web.sockets[0].getsockname()[1]}/"
        async with browsing(monkeypatch) as (tabs, run):
            await tabs.page.set_content(
                f'<title>opener</title><a href="{url}" target="_blank" rel="{rel}">Get</a>'
            )
            async with tabs.page.context.expect_page():
                await tabs.page.click("a")
            await asyncio.sleep(0.2)
            assert not tabs.opening
            assert await tabs.titles() == ["opener", "second"]

    asyncio.run(scenario())


def test_the_client_sees_the_opener_once_the_window_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        async with browsing(monkeypatch) as (tabs, run):
            await run("click 250 125 Open")
            await tabs.page.close()
            gateway = Gateway()
            gateway.tabs, gateway.clients = tabs, {AsyncMock()}
            frames: asyncio.Queue[dict] = asyncio.Queue()
            gateway.broadcast = frames.put
            loop = asyncio.create_task(gateway.frame_loop())
            frame = await asyncio.wait_for(frames.get(), timeout=5)
            assert (frame["tabs"], frame["active"]) == (["opener", "second"], 0)
            loop.cancel()
            await asyncio.gather(loop, return_exceptions=True)
            await gateway.http.aclose()

    asyncio.run(scenario())


def test_router_tracks_popups_followed_while_reading_titles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The router marked a closed popup active when the executor renumbered the remaining tabs."""

    async def scenario() -> None:
        async with browsing(monkeypatch) as (tabs, _):
            opener = tabs.page
            await tabs.pages.pop().close()
            gateway = Gateway()
            gateway.tabs = tabs
            try:
                for title, expected in (
                    ("details", "Tabs: [1] opener  [2] details (active)"),
                    ("report", "Tabs: [1] opener  [2] details  [3] report (active)"),
                ):
                    async with opener.expect_popup() as opening:
                        await opener.evaluate("show()")
                    popup = await opening.value
                    await popup.evaluate("title => document.title = title", title)
                    async with asyncio.timeout(5):
                        while popup not in tabs.opened:
                            await asyncio.sleep(0)
                    asyncio.get_running_loop().call_soon(tabs.follow)
                    assert await gateway.screen_for_router() == expected
                await tabs.pages[1].close()
                asyncio.get_running_loop().call_soon(tabs.follow)
                assert await gateway.screen_for_router() == (
                    "Tabs: [1] opener  [2] report (active)"
                )
            finally:
                await gateway.http.aclose()

    asyncio.run(scenario())


def test_a_new_tab_can_replace_the_last_closed_tab(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        async with browsing(monkeypatch) as (tabs, run):
            context = tabs.page.context
            for page in context.pages:
                await page.close()
            tabs.follow()
            replacement = await context.new_page()
            async with asyncio.timeout(5):
                while replacement not in tabs.opened:
                    await asyncio.sleep(0)
            tabs.follow()
            assert tabs.page is replacement
            assert tabs.pages == [replacement]

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("active", "closing", "expected"), [(1, 0, 1), (1, 1, 2), (2, 2, 1)]
)
def test_closing_a_startup_tab_renumbers_the_remaining_pages(
    monkeypatch: pytest.MonkeyPatch, active: int, closing: int, expected: int
) -> None:
    """A closed startup page kept its tab number and could still be the target of a click."""

    async def scenario() -> None:
        async with browsing(monkeypatch, page_count=3) as (tabs, run):
            pages = tabs.pages.copy()
            tabs.select(active)
            generation = tabs.generation
            await pages[closing].close()
            tabs.follow()
            assert tabs.page is pages[expected]
            assert tabs.generation == generation + (closing == active)
            assert tabs.pages == tabs.page.context.pages
            second = tabs.page.context.pages[1]
            await second.set_content(
                """<button style="position:absolute;inset:0" onclick="document.title='read'">Read</button>"""
            )
            await run("note Read is on tab 2\ntab 2", "click 500 500 Read")
            assert await second.title() == "read"

    asyncio.run(scenario())


@pytest.mark.parametrize("close_opener", [False, True])
def test_a_window_goes_back_to_the_page_that_opened_it(
    monkeypatch: pytest.MonkeyPatch, close_opener: bool
) -> None:
    """Closing a popup could return to a startup tab that had already closed."""

    async def scenario() -> None:
        async with browsing(monkeypatch) as (tabs, run):
            first, second = tabs.pages
            async with first.expect_popup() as opening:
                await first.evaluate("() => { window.open('about:blank') }")
            popup = await opening.value
            # The user is on the second tab by the time the window has loaded.
            tabs.index = 1
            for _ in range(100):
                if tabs.opened:
                    break
                await asyncio.sleep(0.02)
            tabs.follow()
            assert tabs.page is popup
            if close_opener:
                await first.close()
                tabs.follow()
                assert tabs.page is popup
            else:
                pass
            await popup.close()
            tabs.follow()
            assert tabs.page is (second if close_opener else first)
            assert popup not in tabs.openers

    asyncio.run(scenario())


def test_a_popup_closed_before_the_next_look_does_not_steal_focus(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A background popup that closed before it was shown switched the active tab to its opener."""

    async def scenario() -> None:
        async with browsing(monkeypatch) as (tabs, run):
            first, second = tabs.pages
            async with first.expect_popup() as opening:
                await first.evaluate("show()")
            popup = await opening.value
            tabs.select(1)
            generation = tabs.generation
            async with asyncio.timeout(5):
                while popup not in tabs.opened:
                    await asyncio.sleep(0)
            await popup.close()
            tabs.follow()
            assert tabs.page is second
            assert tabs.generation == generation
            assert await tabs.titles() == ["opener", "second"]

    asyncio.run(scenario())


def test_a_window_opened_by_a_window_outlives_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        async with browsing(monkeypatch) as (tabs, run):
            first = tabs.page
            opened = []
            for opener in (first, None, first):
                async with (opener or opened[0]).expect_popup() as opening:
                    await (opener or opened[0]).evaluate(
                        "() => { window.open('about:blank') }"
                    )
                opened.append(await opening.value)
            for _ in range(100):
                if len(tabs.opened) == 3:
                    break
                await asyncio.sleep(0.02)
            tabs.follow()
            outer, inner, other = opened
            assert tabs.page is other
            await other.close()
            tabs.follow()
            # Not the window that happened to be listed before it.
            assert tabs.page is first
            tabs.index = tabs.pages.index(inner)
            await outer.close()
            tabs.follow()
            assert tabs.page is inner
            await inner.close()
            tabs.follow()
            assert tabs.page is first
            assert tabs.pages == [first, tabs.pages[1]] and not tabs.openers

    asyncio.run(scenario())


def test_a_form_sent_to_a_window_that_never_comes_is_forgotten(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A form answered with no content opens no window, and its request stayed remembered for good."""

    class Sent:
        method = "POST"

        def is_navigation_request(self) -> bool:
            return True

        @property
        def frame(self):
            raise PlaywrightError("Frame for this navigation request is not available")

    monkeypatch.setattr(executor_tabs, "OPENING_LIMIT_S", 0.05)

    async def scenario() -> None:
        tabs, request = Tabs([]), Sent()
        tabs.expect(request)
        assert tabs.windows == {request: True}
        tabs.finish_request(request)
        assert tabs.windows == {request: True}
        await asyncio.sleep(0.2)
        assert tabs.windows == {}

    asyncio.run(scenario())
