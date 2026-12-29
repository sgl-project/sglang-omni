"""A site that never answers must not keep the browser from the next step or the next request."""

import asyncio
import time
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, Mock

import pytest
from gateway.executor import browser as executor_browser
from gateway.executor import options
from gateway.executor.executor import Executor
from gateway.executor.prefill import FramePrefill
from gateway.executor.tabs import Tabs
from gateway.session.gateway import Gateway
from patching import patch_all
from playwright.async_api import CDPSession
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import Page, async_playwright


@asynccontextmanager
async def browsing(monkeypatch: pytest.MonkeyPatch):
    """A gateway on /old, and start(lines), which runs a request whose model turns are these lines."""

    async def serve(reader, writer) -> None:
        path = (await reader.readline()).split()[1].decode()
        if path == "/hung":
            await asyncio.sleep(60)
        elif path == "/slow":
            await asyncio.sleep(1)
        else:
            pass
        body = f'<title>{path}</title><a href="/hung" style="display:block;height:300px">Next</a>'
        head = f"HTTP/1.1 200 OK\r\nContent-Type: text/html\r\nConnection: close\r\nContent-Length: {len(body)}\r\n\r\n"
        writer.write((head + body).encode())
        writer.close()

    async def deltas(self, client, image: str, text: str):
        yield next(self.lines, "done ok") + "\n"

    monkeypatch.setattr(Executor, "deltas", deltas)
    monkeypatch.setattr(executor_browser, "SETTLE_S", 0)
    monkeypatch.setattr(executor_browser, "DRAFT_STEPS", False)
    patch_all(monkeypatch, "executor", "STYLE", "line")
    web = await asyncio.start_server(serve, "127.0.0.1", 0)
    base = f"http://127.0.0.1:{web.sockets[0].getsockname()[1]}"
    async with async_playwright() as playwright:
        try:
            browser = await playwright.chromium.launch()
        except Exception as exc:
            pytest.skip(f"no Chromium for Playwright: {exc}")
        context = await browser.new_context(viewport=options.VIEWPORT)
        page = await context.new_page()
        await page.goto(f"{base}/old")
        gateway = Gateway()
        gateway.tabs, gateway.broadcast = Tabs([page]), AsyncMock()

        def start(*lines: str) -> asyncio.Task:
            confirm = AsyncMock(return_value=True)
            gateway.executor = Executor(
                "", "local", gateway.tabs, gateway.broadcast, confirm
            )
            gateway.executor.lines = iter(lines)
            gateway.executor.may_act.set()
            gateway.task = asyncio.create_task(gateway.executor.run("request"))
            return gateway.task

        yield base, page, gateway, start
        await gateway.http.aclose()
        await browser.close()


def test_a_tab_that_never_answers_does_not_hold_up_the_others() -> None:
    """A second tab that was busy in a script for good kept every later request waiting for its title."""

    async def scenario() -> None:
        answer, asked = asyncio.Event(), []

        async def late() -> str:
            asked.append("busy")
            await answer.wait()
            return "busy"

        tabs = Tabs(
            [
                AsyncMock(url="/old", title=AsyncMock(return_value="old")),
                AsyncMock(url="/busy", title=late),
            ]
        )
        for _ in range(3):
            assert await asyncio.wait_for(tabs.titles(), timeout=5) == ["old", "/busy"]
        # Each wait would hold up a step.
        assert asked == ["busy"]
        answer.set()
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert await tabs.titles() == ["old", "busy"]

    asyncio.run(scenario())


def test_preview_cancellation_leaves_one_title_read_for_the_router() -> None:
    """The preview and router made two calls for the same document."""

    async def run() -> None:
        gateway = Gateway()
        entered, resume = asyncio.Event(), asyncio.Event()

        async def title() -> str:
            entered.set()
            await resume.wait()
            return "Editor"

        page = AsyncMock(url="about:blank")
        page.title.side_effect = title
        gateway.tabs = Tabs([page])
        preview = asyncio.create_task(gateway.tabs.titles())
        try:
            await asyncio.wait_for(entered.wait(), 2)
            router = asyncio.create_task(gateway.screen_for_router())
            await asyncio.sleep(0)
            preview.cancel()
            with pytest.raises(asyncio.CancelledError):
                await preview
            resume.set()
            assert await router == "Open page: Editor"
            page.title.assert_awaited_once()
            page.title.side_effect = None
            page.title.return_value = "Changed"
            assert await gateway.screen_for_router() == "Open page: Changed"
        finally:
            resume.set()
            await gateway.http.aclose()

    asyncio.run(run())


def test_a_stalled_single_tab_does_not_keep_delaying_the_router() -> None:
    """Every routing attempt waited for the same stuck tab, even after a preview timed out."""

    async def run() -> None:
        page = AsyncMock(url="https://example.test/?private")
        answer = asyncio.Event()
        page.title.side_effect = answer.wait
        gateway = Gateway()
        gateway.tabs = Tabs([page])
        try:
            assert await gateway.tabs.titles() == [page.url]
            for _ in range(2):
                assert await gateway.screen_for_router() == ""
            page.title.assert_awaited_once()
            answer.set()
            await asyncio.sleep(0)
            page.title.side_effect = None
            page.title.return_value = ""
            assert await gateway.screen_for_router() == ""
            assert await gateway.tabs.titles() == [page.url]
            page.title.return_value = "Recovered"
            assert await gateway.screen_for_router() == "Open page: Recovered"
        finally:
            answer.set()
            await gateway.http.aclose()

    asyncio.run(run())


@pytest.mark.parametrize(
    "boundary", ["reload", "close", "crash", "removed", "switch", "disconnect"]
)
def test_new_title_read_survives_a_late_old_reply(boundary: str) -> None:
    """A discarded read must neither supply its title nor untrack a later read."""

    async def run() -> None:
        page = AsyncMock(url="about:blank")
        page.on = Mock()
        page.main_frame.page = page
        gateway = Gateway()
        tabs = gateway.tabs = Tabs([AsyncMock(url="about:blank"), page])
        tabs.watch_page(page)
        entered, finish = asyncio.Event(), asyncio.Event()
        fresh, resume = asyncio.Event(), asyncio.Event()

        async def title() -> str:
            if not entered.is_set():
                entered.set()
                try:
                    await finish.wait()
                except asyncio.CancelledError:
                    await finish.wait()
                return "Old"
            else:
                fresh.set()
                await resume.wait()
                return "New"

        page.title.side_effect = title
        old = asyncio.create_task(tabs.title(page))
        try:
            await asyncio.wait_for(entered.wait(), 2)
            if boundary == "reload":
                tabs.navigated(page.main_frame)
            elif boundary == "removed":
                page.is_closed = Mock(return_value=True)
                tabs.openers[page] = tabs.page
                tabs.follow()
                assert page not in tabs.pages
            elif boundary in ("close", "crash"):
                for call in page.on.call_args_list:
                    if call.args[0] == boundary:
                        call.args[1](page)
                    else:
                        pass
            elif boundary == "switch":
                assert await gateway.open_conversation("next")
            else:
                gateway.forget_conversations()
            new = asyncio.create_task(tabs.title(page))
            await asyncio.wait_for(fresh.wait(), 2)
            finish.set()
            assert await old == page.url
            second = asyncio.create_task(tabs.title(page))
            await asyncio.sleep(0)
            resume.set()
            assert await asyncio.gather(new, second) == ["New", "New"]
            assert page.title.await_count == 2
        finally:
            finish.set()
            resume.set()
            await gateway.http.aclose()

    asyncio.run(run())


def test_title_list_cannot_mix_conversations() -> None:
    """A slow tab kept a previous conversation's already-read titles alive."""

    async def run() -> None:
        gateway = Gateway()
        first, slow = AsyncMock(url="/one"), AsyncMock(url="/two")
        gateway.tabs = Tabs([first, slow])
        first.title.return_value = "Old account"
        entered, release = asyncio.Event(), asyncio.Event()

        async def late() -> str:
            entered.set()
            await release.wait()
            return "Old balance"

        slow.title.side_effect = late
        reading = asyncio.create_task(gateway.tabs.titles())
        try:
            await asyncio.wait_for(entered.wait(), 2)
            first.title.assert_awaited_once()
            gateway.forget_conversations()
            release.set()
            assert await reading == ["", ""]
            first.title.return_value = "New account"
            slow.title.side_effect = None
            slow.title.return_value = "New balance"
            assert await gateway.tabs.titles() == ["New account", "New balance"]
        finally:
            release.set()
            await gateway.http.aclose()

    asyncio.run(run())


def test_alt_arrow_skips_an_unfocused_frame_that_never_loads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Alt+Left failed to go back when an unrelated frame was still loading."""

    async def run() -> None:
        async with browsing(monkeypatch) as (base, page, _, _):
            await page.goto(f"{base}/other")
            await page.locator("a").focus()
            async with page.expect_request(f"{base}/hung"):
                await page.evaluate(
                    """document.body.insertAdjacentHTML('beforeend', '<iframe src="/hung"></iframe>')"""
                )
            await executor_browser.press_shortcut(page, "Alt+ArrowLeft")
            assert page.url == f"{base}/old"

    asyncio.run(run())


def test_after_a_stop_the_next_request_can_act(monkeypatch: pytest.MonkeyPatch) -> None:
    async def run() -> None:
        async with browsing(monkeypatch) as (base, page, gateway, start):
            start(f"goto {base}/hung")
            await asyncio.sleep(0.5)
            started = time.perf_counter()
            await gateway.stop("user")
            assert time.perf_counter() - started < 1
            await asyncio.wait_for(start(f"goto {base}/other"), timeout=5)
            assert page.url == f"{base}/other"

    asyncio.run(run())


def test_a_tab_that_crashed_is_opened_again(monkeypatch: pytest.MonkeyPatch) -> None:
    """After a crash, as when memory ran out, every request ended with an error until the gateway was started again."""

    async def run() -> None:
        async with browsing(monkeypatch) as (base, page, gateway, start):
            gateway.tabs.watch(page.context)
            session = await page.context.new_cdp_session(page)
            async with page.expect_event("crash"):
                crash = asyncio.ensure_future(session.send("Page.crash"))
            # A look while the user still speaks can come at the same time; it must not open the tab once more.
            looks = asyncio.gather(start("done ok"), gateway.executor.screenshot())
            await asyncio.wait_for(looks, timeout=20)
            await asyncio.gather(crash, return_exceptions=True)
            assert len(page.context.pages) == 1
            assert gateway.tabs.page.url == f"{base}/old"
            # The new tab took the place of the old one, and the browser reported it as a window too.
            async with asyncio.timeout(5):
                while not gateway.tabs.opened:
                    await asyncio.sleep(0.02)
            await asyncio.wait_for(start(f"goto {base}/other"), timeout=20)
            assert await gateway.tabs.titles() == ["/other"]

    asyncio.run(run())


def test_a_goto_that_timed_out_is_a_failed_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    goto = Page.goto

    async def quick(self, url: str, **kwargs):
        return await goto(self, url, **{**kwargs, "timeout": 500})

    async def run() -> None:
        async with browsing(monkeypatch) as (base, page, _, start):
            monkeypatch.setattr(Page, "goto", quick)
            task = start(f"goto {base}/hung", f"goto {base}/other")
            await asyncio.wait_for(task, timeout=5)
            assert page.url == f"{base}/other"

    asyncio.run(run())


def test_a_hung_link_leaves_the_old_page_usable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    screenshot = Page.screenshot

    async def quick(self, **kwargs) -> bytes:
        if "timeout" in kwargs:
            kwargs["timeout"] = 100
        else:
            pass
        return await screenshot(self, **kwargs)

    step_text, texts = Executor.step_text, []

    async def seen(self, task: str, history: list[str]) -> str:
        texts.append(await step_text(self, task, history))
        return texts[-1]

    monkeypatch.setattr(Executor, "step_text", seen)

    async def run() -> None:
        async with browsing(monkeypatch) as (base, page, _, start):
            monkeypatch.setattr(Page, "screenshot", quick)
            task = start("click 100 100 Next", f"goto {base}/other")
            await asyncio.wait_for(task, timeout=10)
            assert page.url == f"{base}/other"
            # A form may have reached the site all the same, so the model must not take it for a click that missed.
            assert "LOADING STOPPED" in texts[1] and "NO EFFECT" not in texts[1]

    asyncio.run(run())


@pytest.mark.parametrize("prefill", [False, True])
def test_a_link_that_hangs_every_time_ends_the_request(
    monkeypatch: pytest.MonkeyPatch, prefill: bool
) -> None:
    screenshot, looks = Page.screenshot, 0

    async def quick(self, **kwargs) -> bytes:
        return await screenshot(self, **{**kwargs, "timeout": 100})

    async def deltas(self, client, image: str, text: str):
        nonlocal looks
        looks += 1
        yield "click 100 100 Next\n"

    async def run() -> None:
        async with browsing(monkeypatch) as (_, page, gateway, start):
            monkeypatch.setattr(Page, "screenshot", quick)
            monkeypatch.setattr(Executor, "deltas", deltas)
            if prefill:
                monkeypatch.setattr(executor_browser, "DRAFT_STEPS", True)
                monkeypatch.setattr(executor_browser, "SETTLE_S", 0.4)
                monkeypatch.setattr(FramePrefill, "warm", lambda self, request: None)
            await asyncio.wait_for(start(), timeout=20)
            assert looks == 3
            answer = gateway.broadcast.await_args.args[0]["answer"]
            assert "Stuck" in answer and "no effect" not in answer

    asyncio.run(run())


def test_a_stop_that_is_confirmed_late_still_counts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    send = CDPSession.send

    async def slow(self, method: str, params=None):
        reply = await send(self, method, params)
        await asyncio.sleep(0.5)
        return reply

    async def run() -> None:
        async with browsing(monkeypatch) as (_, page, gateway, start):
            await start("done ok")
            monkeypatch.setattr(CDPSession, "send", slow)
            await page.evaluate("()=>{setTimeout(()=>location.href='/hung',0)}")
            await asyncio.sleep(0.2)
            assert await gateway.executor.stop_loading()
            await asyncio.sleep(0.6)

    asyncio.run(run())


def test_a_page_that_opened_is_not_said_to_have_stopped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        async with browsing(monkeypatch) as (_, page, gateway, start):
            screenshot = page.screenshot

            async def late(**kwargs) -> bytes:
                # The page answers, but it cannot be captured in time.
                if "timeout" in kwargs:
                    raise PlaywrightError("Timeout")
                return await screenshot(**kwargs)

            await start("done ok")
            monkeypatch.setattr(page, "screenshot", late)
            await gateway.executor.screenshot()
            assert not gateway.executor.load_stopped

    asyncio.run(run())


def test_a_follow_up_request_keeps_the_page_that_is_opening(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        async with browsing(monkeypatch) as (base, page, gateway, start):
            async with page.expect_request("**/slow"):
                start(f"goto {base}/slow")
            await gateway.stop("superseded")
            await asyncio.wait_for(start("done ok"), timeout=5)
            # The look may have been at the old page, just before the new one replaced it.
            await page.wait_for_url(f"{base}/slow", timeout=5000)

    asyncio.run(run())


@pytest.mark.parametrize("cause", ["stop", "bad address"])
def test_a_page_that_answers_keeps_its_own_requests(
    monkeypatch: pytest.MonkeyPatch, cause: str
) -> None:
    async def run() -> None:
        async with browsing(monkeypatch) as (_, page, gateway, start):
            await start("done ok")
            await page.evaluate(
                "() => {fetch('/slow').then(() => document.title = 'saved', () => document.title = 'lost')}"
            )
            if cause == "stop":
                await gateway.stop("disconnect")
            else:
                with pytest.raises(PlaywrightError):
                    await gateway.executor.execute({"action": "goto", "url": "nowhere"})
            await page.wait_for_function("document.title !== '/old'", timeout=5000)
            assert await page.title() == "saved"

    asyncio.run(run())


def test_a_stop_that_comes_too_late_is_not_sent_to_the_next_page() -> None:
    sent: list[str] = []

    class Session:
        async def send(self, command: str) -> None:
            sent.append(f"{command} on {page.url}")

        async def detach(self) -> None:
            sent.append("detached")

    async def attach(page) -> Session:
        # The browser is slow to answer, so the stop is ready only after stop_loading has given up.
        await asyncio.sleep(0.4)
        return Session()

    async def never(script: str) -> None:
        await asyncio.sleep(5)

    page = AsyncMock(url="old", evaluate=never)
    page.context.new_cdp_session = attach

    async def scenario() -> None:
        runner = Executor("", "local", Tabs([page]), AsyncMock(), AsyncMock())
        await runner.stop_loading()
        # The next request opens another page.
        page.url = "next"
        await asyncio.sleep(0.3)

    asyncio.run(scenario())
    assert sent == ["detached"]
