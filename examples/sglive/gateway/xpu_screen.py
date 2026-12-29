"""The browser screen of the Intel XPU client: live pictures, and the user's own mouse, keyboard, tabs and addresses."""

from __future__ import annotations

import asyncio
import base64
import json
import re
from contextlib import suppress
from typing import Protocol
from urllib.parse import quote_plus, urlsplit

from fastapi import Request, WebSocket, WebSocketDisconnect
from gateway.executor.options import VIEWPORT
from gateway.session.gateway import Gateway
from playwright.async_api import CDPSession
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import Page

SEARCH_URL = "https://www.bing.com/search?q="
LOOPBACK_NAMES = ("localhost", "127.0.0.1")
NAVIGATION_TIMEOUT_MS = 20000
# A page that hangs must not hold back the mouse and the keyboard.
PAGE_ANSWER_S = 0.3
# How often the front tab, its title and its address are compared with what the client was told.
WATCH_PERIOD_S = 0.1
# These begin something in the page, so a running task stops for them; a pointer that only moves does not.
STOPPING_INPUT = ("down", "wheel", "key", "text", "choose")
NAVIGATION = ("open", "back", "forward", "reload", "tab", "new_tab", "close_tab")
BUTTONS = {"left": 1, "right": 2, "middle": 4}

# Chromium draws the list of a <select> in a window of its own, which no picture of the page shows.
FIND_LIST = """([x, y]) => {
  const list = document.elementFromPoint(x, y)?.closest("select");
  if (!list || list.disabled || list.multiple || list.size > 1) return null;
  window.sgliveList = list;
  list.focus();
  const { left, top, width, height } = list.getBoundingClientRect();
  const options = [...list.options].map(({ text, disabled }) => ({ text, disabled }));
  return { left, top, width, height, options, selected: list.selectedIndex };
}"""
CHOOSE_OPTION = """(index) => {
  const list = window.sgliveList;
  if (!list?.isConnected || list.selectedIndex === index) return;
  list.selectedIndex = index;
  for (const kind of ["input", "change"]) list.dispatchEvent(new Event(kind, { bubbles: true }));
}"""


class OwnPage(Protocol):
    def __call__(self, connection: Request | WebSocket, /) -> bool: ...


class ScreenHandler(Protocol):
    async def __call__(self, socket: WebSocket) -> None: ...


def page_address(text: str) -> str:
    """The address the user means, or a web search for anything that is not an address."""
    text = text.strip()
    if not text:
        raise ValueError("Type a web address or what to search for.")
    if re.match(r"[a-z][a-z0-9+.-]*://", text, re.IGNORECASE):
        if urlsplit(text).scheme.lower() not in ("http", "https"):
            raise ValueError("Only http and https addresses can be opened.")
        return text
    host = re.split(r"[/:?#]", text, maxsplit=1)[0]
    if re.search(r"\s", text) or not (host in LOOPBACK_NAMES or "." in host[:-1]):
        return SEARCH_URL + quote_plus(text)
    is_plain = host in LOOPBACK_NAMES or re.fullmatch(r"[\d.]+", host)
    return f"{'http' if is_plain else 'https'}://{text}"


class ScreenLink:
    """One client's view of the browser. The agent and the user work in the same tabs."""

    def __init__(self, socket: WebSocket, gateway: Gateway, home: str) -> None:
        self.socket = socket
        self.gateway = gateway
        self.home = home
        self.page: Page | None = None
        self.session: CDPSession | None = None
        self.picture: bytes | None = None
        self.has_picture = asyncio.Event()
        self.sending = asyncio.Lock()
        self.navigation: asyncio.Task[None] | None = None

    async def tell(self, **event: object) -> None:
        async with self.sending:
            await self.socket.send_text(json.dumps(event, ensure_ascii=False))

    async def run(self) -> None:
        tasks = [
            asyncio.create_task(work())
            for work in (self.follow_tab, self.send_pictures, self.receive)
        ]
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                with suppress(WebSocketDisconnect, RuntimeError):
                    task.result()
        finally:
            for task in (*tasks, self.navigation):
                if task is not None:
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await self.close_session()

    async def follow_tab(self) -> None:
        shown = None
        while True:
            tabs = self.gateway.tabs
            page = tabs.page
            if page is not self.page:
                await self.watch(page)
            state = {
                "url": page.url,
                "tabs": await tabs.titles(),
                "active": tabs.index,
                "home": page.url == self.home,
            }
            if state != shown:
                shown = state
                await self.tell(type="page", **state)
            await asyncio.sleep(WATCH_PERIOD_S)

    async def watch(self, page: Page) -> None:
        await self.close_session()
        self.page = page
        try:
            session = await page.context.new_cdp_session(page)
            session.on("Page.screencastFrame", self.keep_picture)
            self.session = session
            await session.send(
                "Page.startScreencast",
                {
                    "format": "jpeg",
                    "quality": 70,
                    "maxWidth": VIEWPORT["width"],
                    "maxHeight": VIEWPORT["height"],
                },
            )
        except PlaywrightError:
            # The tab closed or crashed; the next look finds the one that took its place.
            self.page = self.session = None

    async def close_session(self) -> None:
        session, self.session = self.session, None
        if session is not None:
            with suppress(PlaywrightError):
                await session.detach()

    def keep_picture(self, frame: dict) -> None:
        self.picture = base64.b64decode(frame["data"])
        self.has_picture.set()
        acknowledging = asyncio.ensure_future(
            self.command("Page.screencastFrameAck", sessionId=frame["sessionId"])
        )
        # The next picture is only drawn after this.
        acknowledging.add_done_callback(lambda done: done.cancelled() or done.result())

    async def send_pictures(self) -> None:
        while True:
            await self.has_picture.wait()
            self.has_picture.clear()
            # A slow connection skips to the newest picture instead of falling behind.
            picture, self.picture = self.picture, None
            if picture is not None:
                async with self.sending:
                    await self.socket.send_bytes(picture)

    async def command(self, method: str, **parameters: object) -> None:
        session = self.session
        if session is not None:
            with suppress(PlaywrightError):
                await session.send(method, parameters)

    async def ask_page(self, script: str, argument: object) -> object:
        with suppress(PlaywrightError, TimeoutError):
            return await asyncio.wait_for(
                self.gateway.tabs.page.evaluate(script, argument), PAGE_ANSWER_S
            )
        return None

    async def receive(self) -> None:
        while True:
            event = await self.socket.receive_json()
            kind = event["type"]
            if kind in STOPPING_INPUT or kind in NAVIGATION:
                await self.take_over()
            if kind in NAVIGATION:
                if self.navigation is not None:
                    self.navigation.cancel()
                self.navigation = asyncio.create_task(self.navigate(kind, event))
            else:
                await self.apply_input(kind, event)

    async def take_over(self) -> None:
        """Two hands on one mouse end in wrong clicks, so the agent stops when the user acts, as on a desktop."""
        gateway = self.gateway
        if gateway.task is not None and not gateway.task.done():
            await gateway.stop("user input")

    async def apply_input(self, kind: str, event: dict) -> None:
        if kind in ("move", "down", "up", "wheel"):
            await self.use_mouse(kind, event)
        elif kind == "key":
            await self.press_key(event)
        elif kind == "text":
            await self.command("Input.insertText", text=str(event["text"]))
        elif kind == "choose":
            await self.ask_page(CHOOSE_OPTION, int(event["index"]))

    async def use_mouse(self, kind: str, event: dict) -> None:
        x, y = float(event["x"]), float(event["y"])
        button = event.get("button", "none")
        if kind == "down" and button == "left":
            found = await self.ask_page(FIND_LIST, [x, y])
            if found:
                await self.tell(type="list", **found)
                return
        names = {
            "move": "mouseMoved",
            "down": "mousePressed",
            "up": "mouseReleased",
            "wheel": "mouseWheel",
        }
        parameters = {
            "type": names[kind],
            "x": x,
            "y": y,
            "button": button,
            "buttons": BUTTONS.get(button, 0) if kind != "up" else 0,
            "modifiers": int(event.get("modifiers", 0)),
        }
        if kind == "wheel":
            parameters |= {
                "deltaX": float(event["dx"]),
                "deltaY": float(event["dy"]),
            }
        elif kind != "move":
            parameters["clickCount"] = int(event.get("clicks", 1))
        await self.command("Input.dispatchMouseEvent", **parameters)

    async def press_key(self, event: dict) -> None:
        text = str(event.get("text", ""))
        key = {
            "key": str(event["key"]),
            "code": str(event["code"]),
            "windowsVirtualKeyCode": int(event["key_code"]),
            "modifiers": int(event.get("modifiers", 0)),
        }
        if event["is_down"]:
            kind = "keyDown" if text else "rawKeyDown"
            await self.command("Input.dispatchKeyEvent", type=kind, text=text, **key)
        else:
            await self.command("Input.dispatchKeyEvent", type="keyUp", **key)

    async def navigate(self, kind: str, event: dict) -> None:
        tabs = self.gateway.tabs
        page = tabs.page
        options = {"wait_until": "commit", "timeout": NAVIGATION_TIMEOUT_MS}
        notice = None
        await self.tell(type="opening")
        try:
            if kind == "open":
                text = str(event["url"])
                await page.goto(page_address(text) if text else self.home, **options)
            elif kind == "back":
                await page.go_back(**options)
            elif kind == "forward":
                await page.go_forward(**options)
            elif kind == "reload":
                await page.reload(**options)
            elif kind == "new_tab":
                await (await page.context.new_page()).goto(self.home, **options)
            elif kind == "tab" and 0 <= int(event["index"]) < len(tabs.pages):
                tabs.select(int(event["index"]))
                await tabs.page.bring_to_front()
            elif kind == "close_tab" and len(tabs.pages) > 1:
                await self.close_tab(int(event["index"]))
        except ValueError as exc:
            notice = str(exc)
        except PlaywrightError as exc:
            reason = exc.message.splitlines()[0].removeprefix("Page.goto: ")
            notice = f"The page did not open: {reason}"
        await self.tell(type="opened", problem=notice)

    async def close_tab(self, index: int) -> None:
        tabs = self.gateway.tabs
        if not 0 <= index < len(tabs.pages):
            return
        closing = tabs.pages[index]
        front = tabs.page
        if closing is front:
            front = tabs.pages[index - 1 if index else 1]
        # The tab must be out of the list first: the preview and the agent both read the one in front.
        tabs.pages.remove(closing)
        tabs.index = tabs.pages.index(front)
        tabs.generation += 1
        tabs.openers.pop(closing, None)
        await closing.close()
        await front.bring_to_front()


def screen_handler(gateway: Gateway, home: str, own_page: OwnPage) -> ScreenHandler:
    async def handle(socket: WebSocket) -> None:
        if not own_page(socket):
            await socket.close(code=1008)
        else:
            await socket.accept()
            await ScreenLink(socket, gateway, home).run()

    return handle
