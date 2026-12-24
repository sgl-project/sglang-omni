"""An unresponsive presentation process must never block desktop input."""

import asyncio
import sys
from unittest.mock import AsyncMock, Mock

import pytest
from playwright.async_api import Error as PlaywrightError

if sys.platform == "darwin":
    from gateway.desktop import macos

from gateway.session.gateway import Gateway
from patching import patch_all


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS pointer")
def test_click_does_not_wait_for_overlay(monkeypatch: pytest.MonkeyPatch) -> None:
    page = macos.DesktopPage.__new__(macos.DesktopPage)
    page.monitor = Mock(generation=1)
    page.check = Mock()
    target = Mock(generation=1, point=Mock(return_value=(50, 60)))
    click = AsyncMock()
    monkeypatch.setattr(macos, "click", click)
    action = {"action": "click", "x": 500, "y": 600}
    assert asyncio.run(page.act(target, action)) == {
        "execution_method": "pointer",
        "desktop_point": (50, 60),
    }
    assert click.await_count == 1
    assert click.call_args.args[:3] == (50, 60, False)
    page.check.side_effect = PlaywrightError("User took control")
    with pytest.raises(PlaywrightError, match="User took control"):
        asyncio.run(page.act(target, action))
    click.assert_called_once()


def test_unavailable_overlay_cleanup_does_not_block_gateway(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patch_all(monkeypatch, "session", "MACOS", True)
    patch_all(monkeypatch, "session", "DESKTOP", True)

    async def run() -> None:
        gateway = Gateway()
        gateway.bar = Mock(is_open=False)
        gateway.clients.add(AsyncMock())
        closed = asyncio.Event()
        release = asyncio.Event()

        async def close_bar() -> None:
            closed.set()
            await release.wait()

        gateway.close_bar = close_bar
        try:
            await asyncio.wait_for(gateway.broadcast({"type": "frame"}), 0.1)
            await closed.wait()
            assert not gateway.bar_cleanup.done()
        finally:
            release.set()
            if gateway.bar_cleanup is not None:
                await gateway.bar_cleanup
            await gateway.http.aclose()

    asyncio.run(run())
