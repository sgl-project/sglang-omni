"""A site the user signed in to in the gateway's browser stays signed in only when the browser keeps a profile."""

import asyncio
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from gateway import server
from playwright.async_api import async_playwright


class SignInHandler(BaseHTTPRequestHandler):
    """Greets a browser that has its cookie, and gives one to a browser that does not."""

    def do_GET(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/html")
        self.send_header("Set-Cookie", "user=ada; Max-Age=3600")
        self.end_headers()
        known = "user=ada" in self.headers.get("Cookie", "")
        self.wfile.write(
            b"<title>signed in</title>" if known else b"<title>new</title>"
        )

    def log_message(self, format: str, *args: str) -> None:
        pass


@pytest.fixture
def site() -> Iterator[str]:
    with ThreadingHTTPServer(("127.0.0.1", 0), SignInHandler) as web:
        threading.Thread(target=web.serve_forever, daemon=True).start()
        yield f"http://127.0.0.1:{web.server_port}/"
        web.shutdown()


async def titles_of_a_session() -> list[str]:
    async with server.lifespan(server.app):
        return await server.gateway.tabs.titles()


@pytest.mark.parametrize(
    "profile, second_visit", [("profile", "signed in"), (None, "new")]
)
def test_a_sign_in_outlives_the_gateway_only_with_a_profile(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    site: str,
    profile: str | None,
    second_visit: str,
) -> None:
    monkeypatch.setattr(server, "START_URL", f"{site},{site}")
    monkeypatch.setattr(
        server, "BROWSER_PROFILE", str(tmp_path / profile) if profile else None
    )
    first = asyncio.run(titles_of_a_session())
    assert (first[0], len(first)) == ("new", 2)
    assert asyncio.run(titles_of_a_session()) == [second_visit, "signed in"]


def test_a_sign_in_of_the_full_browser_is_kept_without_a_window(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, site: str
) -> None:
    """--headed opens the full Chromium, whose cookies Playwright's headless shell does not find on macOS."""

    async def sign_in() -> str:
        async with async_playwright() as playwright:
            context = await playwright.chromium.launch_persistent_context(
                str(tmp_path), channel="chromium"
            )
            await context.pages[0].goto(site)
            title = await context.pages[0].title()
            await context.close()
            return title

    monkeypatch.setattr(server, "START_URL", site)
    monkeypatch.setattr(server, "BROWSER_PROFILE", str(tmp_path))
    assert asyncio.run(sign_in()) == "new"
    assert asyncio.run(titles_of_a_session()) == ["signed in"]
