"""The browser tabs the executor works in."""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from urllib.parse import urldefrag

from gateway.executor.options import CLIENT, DESKTOP, MACOS, VIEWPORT
from playwright.async_api import BrowserContext, Dialog
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import Frame, Page, Request
from playwright.async_api import TimeoutError as PlaywrightTimeoutError

# A request that takes longer than this is no answer to the last click, such as one that waits for news.
ANSWER_S = 1.0
# A page that is loading or hangs answers late or never, and the router and the model work without its title.
TITLE_TIMEOUT_S = 0.2
# A window that has not loaded after this long is shown as far as it came, and one that cannot be shown is no longer waited for.
OPENING_LIMIT_S = 10.0
# As much of a dialog's text as the model is told.
DIALOG_TEXT_LIMIT = 300
# Nobody can answer a page's dialog here, so it is closed as before, and the model is told what it said. Untold, a click
# that opened one looked as if it had done nothing: gemma4 clicked Delete and Save 25 times each. Told only that the box
# was cancelled, it still clicked again, so the notes say what to do instead.
DIALOG_NOTES = {
    "alert": "THE PAGE SAID in a message box, now closed: {}. If that is about the request, tell the user",
    "confirm": (
        "THE PAGE ASKED in a box with OK and Cancel: {}. It cannot be answered here and was closed with Cancel, so "
        "the action did not happen. Do not repeat it: write done and tell the user what the page asked"
    ),
    "prompt": (
        "THE PAGE ASKED for text in a box: {}. It cannot be answered here and was closed without text. "
        "Do not repeat the action: write done and tell the user what the page asked"
    ),
}


@dataclass(slots=True)
class PageTitle:
    """Share a pending browser call and its timeout, never a completed title."""

    page: Page
    task: asyncio.Future[str] | None = None
    answer: asyncio.Future[str] | None = None
    stale: bool = False

    def read(self) -> asyncio.Future[str]:
        if self.task is not None and not self.task.done():
            assert self.answer is not None
            return self.answer
        else:
            loop = asyncio.get_running_loop()
            answer = self.answer = loop.create_future()
            self.task = asyncio.ensure_future(self.page.title())

        def timeout() -> None:
            # Note (Sh-Gao): keep the outstanding call so another request does not start a second wait.
            if not answer.done():
                answer.set_result("")
            else:
                pass

        timer = loop.call_later(TITLE_TIMEOUT_S, timeout)

        def finish(task: asyncio.Future[str]) -> None:
            timer.cancel()
            if self.task is task:
                self.task = self.answer = None
            else:
                pass
            result = "" if task.cancelled() or task.exception() else task.result()
            if not answer.done():
                answer.set_result(result)
            else:
                pass

        self.task.add_done_callback(finish)
        return answer


@dataclass
class Tabs:
    """The tabs of the isolated browser and which one is in front; shared by the gateway and every executor."""

    pages: list[Page]
    index: int = 0
    generation: int = field(default=0, init=False)
    main_frame_revision: int = field(default=0, init=False)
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
    page_titles: dict[Page, PageTitle] = field(default_factory=dict, init=False)
    # The dialogs that pages opened since the model was last told of them, as their kind and text.
    dialogs: list[tuple[str, str]] = field(default_factory=list, init=False)
    # The tabs that crashed, as when memory runs out, until they are opened again.
    crashed: set[Page] = field(default_factory=set, init=False)
    reopening: asyncio.Lock = field(default_factory=asyncio.Lock, init=False)

    @property
    def page(self) -> Page:
        return self.pages[self.index]

    @property
    def typing_target(self) -> tuple[int, int]:
        return self.generation, self.main_frame_revision

    def select(self, index: int) -> None:
        previous = self.page
        self.index = index
        if self.page is not previous:
            self.generation += 1

    def watch_page(self, page: Page) -> None:
        # Note (TtoastXin): Playwright stores its wrapper on the callback. A built-in set method cannot hold it.
        page.on("crash", lambda crashed: self.crashed.add(crashed))
        page.on("crash", self.forget_title)
        page.on("close", self.forget_title)
        page.on("framenavigated", self.navigated)

    def watch(self, context: BrowserContext) -> None:
        for page in self.pages:
            self.watch_page(page)
        context.on("page", self.add)
        context.on("dialog", self.close_dialog)
        context.on("request", self.expect)
        context.on("requestfinished", self.finish_request)
        context.on("requestfailed", self.finish_request)

    async def close_dialog(self, dialog: Dialog) -> None:
        """Answers a dialog as Playwright does when nothing listens, and keeps what it said."""
        try:
            if dialog.type == "beforeunload":
                # The question before a page is left is asked of the user before the step, in leaving_loses.
                await dialog.accept()
            else:
                self.dialogs.append((dialog.type, dialog.message))
                await dialog.dismiss()
        except PlaywrightError:
            # Its page closed first.
            pass

    def dialog_note(self) -> str:
        """What the pages said in dialogs since the last call, for the model."""
        dialogs, self.dialogs = self.dialogs, []
        notes = []
        for kind, text in dialogs:
            text = " ".join(text.split())
            if len(text) > DIALOG_TEXT_LIMIT:
                text = text[:DIALOG_TEXT_LIMIT] + "..."
            else:
                pass
            note = DIALOG_NOTES.get(kind, DIALOG_NOTES["alert"]).format(
                json.dumps(text, ensure_ascii=False)
            )
            # A page that asks the same thing at every click is quoted once.
            if note not in notes:
                notes.append(note)
            else:
                pass
        return "   ".join(notes)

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
        if frame is frame.page.main_frame:
            self.forget_title(frame.page)
        else:
            pass
        if self.pages and frame is self.page.main_frame:
            self.main_frame_revision += 1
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
        self.watch_page(page)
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
        # Note (TtoastXin): Chromium can report the empty page of a download as ":" before it closes.
        if page.url not in ("", ":"):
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
            if page.is_closed():
                continue
            else:
                front = page
        while front in self.openers and front.is_closed():
            front = self.openers[front]
        self.pages = [
            page
            for page in self.pages
            if page not in self.openers or not page.is_closed()
        ]
        for page in [page for page in self.openers if page.is_closed()]:
            self.forget_title(page)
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

    def forget_title(self, page: Page) -> None:
        title = self.page_titles.pop(page, None)
        if title is None:
            return
        else:
            title.stale = True
            if title.task is not None:
                title.task.cancel()
            else:
                pass

    def forget_titles(self) -> None:
        for page in list(self.page_titles):
            self.forget_title(page)

    def page_title(self, page: Page) -> PageTitle:
        if page not in self.page_titles:
            self.page_titles[page] = PageTitle(page)
        else:
            pass
        return self.page_titles[page]

    async def title(self, page: Page, *, fallback_to_url: bool = True) -> str:
        source = self.page_title(page)
        title = await asyncio.shield(source.read())
        if not source.stale and title:
            return title
        else:
            return page.url if fallback_to_url else ""

    async def titles(self) -> list[str]:
        sources = [self.page_title(page) for page in self.pages]
        answers = [source.read() for source in sources]
        # Note (Sh-Gao): one wait for the whole batch. Cancelling a preview must not cancel the router's read.
        if answers:
            await asyncio.wait(answers)
        else:
            pass
        return [
            "" if source.stale else answer.result() or source.page.url
            for source, answer in zip(sources, answers)
        ]

    async def describe_for_executor(self, size: tuple[int, int]) -> str:
        """size is the range of the coordinates that the model writes."""
        if CLIENT:
            return f"Active window: {self.page.shown}"
        # The screenshot shows one display. Without this line the model guesses application names or asks where a window is.
        apps = self.page.apps_on_other_screens() if MACOS else []
        there = f"\nOn another screen, not in the screenshot: {', '.join(apps)}"
        described = await self.describe()
        # The title in describe() has just read the windows.
        windows = self.page.windows_on_screen(size) if MACOS else ""
        return described + windows + (there if apps else "")

    async def describe(self) -> str:
        if DESKTOP:
            return f"Active window: {await self.page.title()}"
        elif len(self.pages) == 1:
            return ""
        return "Tabs: " + "  ".join(
            f"[{i + 1}] {title}{' (active)' if i == self.index else ''}"
            for i, title in enumerate(await self.titles())
        )
