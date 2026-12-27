"""The browser tabs the executor works in."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from urllib.parse import urldefrag

from gateway.executor.options import CLIENT, DESKTOP, MACOS, VIEWPORT
from playwright.async_api import BrowserContext
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import Frame, Page, Request
from playwright.async_api import TimeoutError as PlaywrightTimeoutError

# A request that takes longer than this is no answer to the last click, such as one that waits for news.
ANSWER_S = 1.0
# A page that is loading or hangs answers late or never, and the router and the model work without its title.
TITLE_TIMEOUT_S = 0.2
# A window that has not loaded after this long is shown as far as it came, and one that cannot be shown is no longer waited for.
OPENING_LIMIT_S = 10.0


@dataclass
class Tabs:
    """The tabs of the isolated browser and which one is in front; shared by the gateway and every executor."""

    pages: list[Page]
    index: int = 0
    generation: int = field(default=0, init=False)
    # Windows that pages opened since the last look.
    opened: list[Page] = field(default_factory=list, init=False)
    # Windows that have not loaded yet, so they cannot be shown.
    opening: set[Page | Request] = field(default_factory=set, init=False)
    # The page each of the windows came from, which is in front again once the window closes.
    openers: dict[Page, Page] = field(default_factory=dict, init=False)
    # The pages that show the answer to a form they sent, which a reload sends again.
    posted: set[Page] = field(default_factory=set, init=False)
    navigations: dict[Frame, Request] = field(default_factory=dict, init=False)
    # The requests of windows that Playwright has not reported yet, in the order sent, and whether each sends a form.
    windows: dict[Request, bool] = field(default_factory=dict, init=False)
    # When each request that has no answer yet was sent.
    requests: dict[Request, float] = field(default_factory=dict, init=False)
    # The tabs that have not said their title in time, until they do.
    unanswered: set[Page] = field(default_factory=set, init=False)
    # The tabs that crashed, as when memory runs out, until they are opened again.
    crashed: set[Page] = field(default_factory=set, init=False)
    reopening: asyncio.Lock = field(default_factory=asyncio.Lock, init=False)

    @property
    def page(self) -> Page:
        return self.pages[self.index]

    def select(self, index: int) -> None:
        previous = self.page
        self.index = index
        if self.page is not previous:
            self.generation += 1

    def watch(self, context: BrowserContext) -> None:
        for page in self.pages:
            page.on("crash", self.crashed.add)
            page.on("framenavigated", self.navigated)
        context.on("page", self.add)
        context.on("request", self.expect)
        context.on("requestfinished", self.finish_request)
        context.on("requestfailed", self.finish_request)

    def finish_request(self, request: Request) -> None:
        if request.is_navigation_request() and request in self.navigations.values():
            self.navigations.pop(request.frame)
        else:
            pass
        if request in self.windows:
            # A window still comes after a request that failed, with an error page, but never after one answered with no content.
            asyncio.get_running_loop().call_later(
                OPENING_LIMIT_S, self.windows.pop, request, None
            )
        else:
            pass
        self.opening.discard(request)
        self.requests.pop(request, None)

    def is_loading(self) -> bool:
        """Whether a page still waits for something it has just asked for."""
        oldest = time.monotonic() - ANSWER_S
        self.requests = {
            request: sent_at
            for request, sent_at in self.requests.items()
            if sent_at >= oldest
        }
        return bool(self.requests or self.opening)

    def expect(self, request: Request) -> None:
        """Remembers a window from its first request on: Playwright reports the page only once the site answers."""
        self.requests[request] = time.monotonic()
        if not request.is_navigation_request():
            return
        try:
            frame = request.frame
        except PlaywrightError:
            self.expect_window(request)
            self.windows[request] = request.method == "POST"
            return
        if frame.parent_frame is not None:
            return
        elif request.method == "POST":
            # A history step can miss the cached POST result and leave an error page that still resubmits on reload.
            self.navigations.pop(frame, None)
            self.posted.add(frame.page)
        elif frame.page in self.posted:
            self.navigations[frame] = request
        else:
            pass

    def navigated(self, frame: Frame) -> None:
        """Only a committed navigation replaces the form result that a reload would send again."""
        request = self.navigations.get(frame)
        if request is None or urldefrag(request.url).url != urldefrag(frame.url).url:
            return
        else:
            self.navigations.pop(frame)
            self.posted.discard(frame.page)

    def expect_window(self, window: Page | Request) -> None:
        self.opening.add(window)
        # Its site may never answer, or its script never end.
        asyncio.get_running_loop().call_later(
            OPENING_LIMIT_S, self.opening.discard, window
        )

    async def add(self, page: Page) -> None:
        page.on("crash", self.crashed.add)
        page.on("framenavigated", self.navigated)
        # F5 on the answer to a form with target=_blank sent the form again unasked: its request came before the page.
        # Only the last request counts, as a form answered with a redirect is not sent again.
        resends = False
        for request in list(self.windows):
            try:
                if request.frame is page.main_frame:
                    resends = self.windows.pop(request)
                else:
                    pass
            except PlaywrightError:
                # The request of another window that is not reported yet.
                pass
        if resends:
            self.posted.add(page)
        else:
            pass
        # A window whose link downloaded a file has no address and never loads.
        if page.url:
            self.expect_window(page)
        else:
            pass
        try:
            # A window opened with a size of its own; clicks are scaled by VIEWPORT.
            await page.set_viewport_size(VIEWPORT)
            # Playwright cannot capture a new window before it has loaded; until then the opener stays in front.
            try:
                await page.wait_for_load_state(timeout=OPENING_LIMIT_S * 1000)
            except PlaywrightTimeoutError:
                # Something in it never comes, such as a picture; once its loading is stopped the window can be captured.
                session = await page.context.new_cdp_session(page)
                await session.send("Page.stopLoading")
                await session.detach()
            opener = await page.opener()
        except PlaywrightError:
            return
        finally:
            self.opening.discard(page)
        if opener in self.pages or opener in self.openers:
            self.openers[page] = opener
        else:
            pass
        self.opened.append(page)

    async def reopen(self) -> None:
        """Puts a new tab with the same address in the place of the one in front, which crashed: Playwright refuses to load anything in it again."""
        async with self.reopening:
            crashed = self.page
            if crashed not in self.crashed:
                # Another look at the page came first.
                return
            else:
                page = await crashed.context.new_page()
            self.pages[self.pages.index(crashed)] = page
            self.generation += 1
            if crashed in self.openers:
                self.openers[page] = self.openers.pop(crashed)
            else:
                pass
            for window, opener in self.openers.items():
                if opener is crashed:
                    self.openers[window] = page
                else:
                    pass
            self.crashed.discard(crashed)
            await crashed.close()
            await page.goto(crashed.url, wait_until="domcontentloaded", timeout=15000)

    def follow(self) -> None:
        """Brings a newly opened window to the front and drops the closed ones. Called before the look that the next action is based on, so an action goes to the page that the model saw."""
        previous = front = self.page
        while self.opened:
            page = self.opened.pop(0)
            if page in self.pages:
                # The browser reports the tab of reopen() like any other.
                continue
            else:
                pass
            # A window with no opener to go back to, as from a link with rel=noopener, goes back to the page in front.
            self.openers.setdefault(page, front)
            self.pages.append(page)
            front = page
        while front in self.openers and front.is_closed():
            front = self.openers[front]
        self.pages = [
            page
            for page in self.pages
            if page not in self.openers or not page.is_closed()
        ]
        for page in [page for page in self.openers if page.is_closed()]:
            opener = self.openers.pop(page)
            # A window that the closed one opened goes back to where the closed one would have.
            for child, parent in self.openers.items():
                if parent is page:
                    self.openers[child] = opener
                else:
                    pass
        self.index = self.pages.index(front)
        if front is not previous:
            self.generation += 1

    async def title(self, page: Page) -> str:
        """The title of a tab, or its address while it has none or does not answer. A tab is not waited for again until it has answered."""
        if page in self.unanswered:
            return page.url
        else:
            asking = asyncio.ensure_future(page.title())

        def end(asking: asyncio.Future[str]) -> BaseException | None:
            self.unanswered.discard(page)
            # A tab that closes raises, and by then nobody may be waiting.
            return None if asking.cancelled() else asking.exception()

        asking.add_done_callback(end)
        await asyncio.wait([asking], timeout=TITLE_TIMEOUT_S)
        if not asking.done():
            self.unanswered.add(page)
            return page.url
        elif asking.exception():
            return page.url
        else:
            return asking.result() or page.url

    async def titles(self) -> list[str]:
        return await asyncio.gather(*(self.title(page) for page in self.pages))

    async def describe_for_executor(self) -> str:
        if CLIENT:
            return f"Active window: {self.page.shown}"
        # The screenshot shows one display. Without this line the model guesses application names or asks where a window is.
        apps = self.page.apps_on_other_screens() if MACOS else []
        there = f"\nOn another screen, not in the screenshot: {', '.join(apps)}"
        return await self.describe() + (there if apps else "")

    async def describe(self) -> str:
        if DESKTOP:
            return f"Active window: {await self.page.title()}"
        elif len(self.pages) == 1:
            return ""
        return "Tabs: " + "  ".join(
            f"[{i + 1}] {title}{' (active)' if i == self.index else ''}"
            for i, title in enumerate(await self.titles())
        )
