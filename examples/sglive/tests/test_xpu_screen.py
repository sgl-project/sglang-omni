"""The browser screen of the Intel XPU client (gateway/xpu_screen.py) and the page that has the voice."""

import asyncio
import json
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi.testclient import TestClient
from gateway import server
from gateway.executor.options import VIEWPORT
from gateway.executor.tabs import Tabs
from gateway.session.gateway import Gateway
from gateway.xpu_screen import ScreenLink, page_address
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import Page, async_playwright
from starlette.websockets import WebSocketDisconnect

HOME = (server.ROOT / "testpage" / "form.html").as_uri()


@pytest.mark.parametrize(
    ("text", "address"),
    [
        (" en.wikipedia.org ", "https://en.wikipedia.org"),
        ("http://example.com/a?b=c", "http://example.com/a?b=c"),
        ("example.com:8443/a", "https://example.com:8443/a"),
        ("localhost:3000", "http://localhost:3000"),
        ("192.168.1.5/admin", "http://192.168.1.5/admin"),
        ("intel arc", "https://www.bing.com/search?q=intel+arc"),
        ("sglang", "https://www.bing.com/search?q=sglang"),
        ("what is a.b", "https://www.bing.com/search?q=what+is+a.b"),
    ],
)
def test_page_address(text: str, address: str) -> None:
    assert page_address(text) == address


@pytest.mark.parametrize("text", ["", "file:///etc/passwd", "chrome://settings"])
def test_other_addresses_are_refused(text: str) -> None:
    with pytest.raises(ValueError):
        page_address(text)


def test_other_sites_cannot_open_the_screen() -> None:
    client = TestClient(
        server.app, base_url="http://127.0.0.1:8900", client=("127.0.0.1", 50000)
    )
    with (
        pytest.raises(WebSocketDisconnect),
        client.websocket_connect(
            "/xpu/screen", headers={"origin": "http://other.example"}
        ),
    ):
        pass


class Client:
    def __init__(self) -> None:
        self.events: list[dict] = []
        self.pictures = 0
        self.inbox: asyncio.Queue[dict] = asyncio.Queue()

    async def send_text(self, text: str) -> None:
        self.events.append(json.loads(text))

    async def send_bytes(self, data: bytes) -> None:
        assert data.startswith(b"\xff\xd8")
        self.pictures += 1

    async def receive_json(self) -> dict:
        return await self.inbox.get()

    async def wait_for(self, kind: str) -> dict:
        async with asyncio.timeout(10):
            while not (found := [e for e in self.events if e["type"] == kind]):
                await asyncio.sleep(0.02)
        self.events.clear()
        return found[-1]

    def click(self, x: float, y: float) -> None:
        for kind in ("down", "up"):
            self.inbox.put_nowait({"type": kind, "x": x, "y": y, "button": "left"})

    def press(self, key: str, key_code: int, text: str = "") -> None:
        for is_down in (True, False):
            event = {"type": "key", "is_down": is_down, "key": key, "code": key}
            self.inbox.put_nowait(
                event | {"key_code": key_code, "text": text if is_down else ""}
            )


async def center(page: Page, selector: str) -> tuple[float, float]:
    box = await page.locator(selector).bounding_box()
    return box["x"] + box["width"] / 2, box["y"] + box["height"] / 2


async def use_screen() -> None:
    async with async_playwright() as playwright:
        try:
            browser = await playwright.chromium.launch()
        except PlaywrightError as exc:
            pytest.skip(f"no Chromium for Playwright: {exc}")
        context = await browser.new_context(viewport=VIEWPORT)
        page = await context.new_page()
        await page.goto(HOME)
        tabs = Tabs([page])
        tabs.watch(context)
        gateway = Mock(tabs=tabs, task=None, stop=AsyncMock())
        client = Client()
        link = asyncio.create_task(ScreenLink(client, gateway, HOME).run())

        shown = await client.wait_for("page")
        assert shown["home"] is True and shown["active"] == 0
        async with asyncio.timeout(10):
            while not client.pictures:
                await asyncio.sleep(0.02)
        client.click(*await center(page, "#name"))
        for letter in "Ada":
            client.press(letter, ord(letter.upper()), letter)
        client.inbox.put_nowait({"type": "text", "text": " 洛芙莱斯"})
        await page.wait_for_function("document.getElementById('name').value.length > 7")
        assert await page.input_value("#name") == "Ada 洛芙莱斯"
        client.press("Backspace", 8)
        await page.wait_for_function(
            "document.getElementById('name').value === 'Ada 洛芙莱'"
        )

        client.click(*await center(page, "#track"))
        options = await client.wait_for("list")
        assert [option["text"] for option in options["options"]][2] == "Training"
        client.inbox.put_nowait({"type": "choose", "index": 2})
        await page.wait_for_function(
            "document.getElementById('track').value === 'Training'"
        )

        gateway.stop.assert_not_awaited()
        gateway.task = Mock(done=Mock(return_value=False))
        client.inbox.put_nowait({"type": "move", "x": 5, "y": 5})
        client.click(*await center(page, "#submit"))
        await page.wait_for_function(
            "document.getElementById('result').textContent.startsWith('SUBMITTED')"
        )
        gateway.stop.assert_awaited_with("user input")
        gateway.task = None

        client.inbox.put_nowait({"type": "open", "url": "file:///etc/passwd"})
        assert "Only http and https" in (await client.wait_for("opened"))["problem"]
        assert page.url == HOME
        client.inbox.put_nowait({"type": "new_tab"})
        assert (await client.wait_for("opened"))["problem"] is None
        async with asyncio.timeout(10):
            while len(tabs.pages) < 2:
                tabs.follow()
                await asyncio.sleep(0.02)
        assert (await client.wait_for("page"))["active"] == 1
        opened = tabs.page
        async with context.expect_page() as popup:
            await opened.evaluate("void window.open('about:blank')")
        child = await popup.value
        async with asyncio.timeout(10):
            while child not in tabs.pages:
                tabs.follow()
                await asyncio.sleep(0.02)
        client.inbox.put_nowait({"type": "close_tab", "index": 1})
        async with asyncio.timeout(10):
            while len(tabs.pages) > 2:
                await asyncio.sleep(0.02)
        assert opened.is_closed() and tabs.page is child
        await child.close()
        tabs.follow()
        assert tabs.pages == [page]

        client.inbox.put_nowait({"type": "new_tab"})
        async with asyncio.timeout(10):
            while len(tabs.pages) < 2:
                tabs.follow()
                await asyncio.sleep(0.02)
        client.inbox.put_nowait({"type": "tab", "index": 0})
        async with asyncio.timeout(10):
            while tabs.page is not page:
                await asyncio.sleep(0.02)
        client.inbox.put_nowait({"type": "close_tab", "index": 0})
        async with asyncio.timeout(10):
            while len(tabs.pages) > 1:
                await asyncio.sleep(0.02)
        assert page.is_closed() and tabs.page.url == HOME

        link.cancel()
        await asyncio.gather(link, return_exceptions=True)
        await browser.close()


def test_screen_in_chromium() -> None:
    asyncio.run(use_screen())


def heard(client: Mock) -> list[str]:
    events = [json.loads(call.args[0]) for call in client.send_text.await_args_list]
    client.send_text.reset_mock()
    return [event["type"] for event in events]


def test_one_page_has_the_voice() -> None:
    async def run() -> None:
        gateway = Gateway()
        first, second, original = (Mock(send_text=AsyncMock()) for _ in range(3))
        gateway.clients = {first, second, original}
        audio = {"type": "front_audio", "pcm": ""}
        await gateway.broadcast(audio)
        assert all(heard(page) == ["front_audio"] for page in gateway.clients)

        await gateway.give_voice(first, "first")
        sender = gateway.browser_senders[first] = Mock()
        sender.enqueue.return_value = None
        gateway.microphone_page = first
        await gateway.give_voice(first, "first")
        await gateway.give_voice(second, "second")
        kinds = [call.args[0] for call in sender.enqueue.call_args_list]
        assert kinds == ["voice_page", "mic_control", "voice_page"]
        gateway.browser_senders.clear()
        for page in gateway.clients:
            heard(page)
        await gateway.broadcast(audio)
        await gateway.broadcast({"type": "front_text", "text": "Hello"})
        assert heard(second) == ["front_audio", "front_text"]
        assert heard(first) == heard(original) == ["front_text"]
        assert gateway.has_voice(second) and not gateway.has_voice(first)

        gateway.clients.discard(second)
        await gateway.drop_voice(second)
        await gateway.broadcast(audio)
        assert heard(first) == ["voice_page", "front_audio"]
        await gateway.drop_voice(first)
        heard(original)
        await gateway.broadcast(audio)
        assert heard(original) == ["front_audio"]

    asyncio.run(run())
