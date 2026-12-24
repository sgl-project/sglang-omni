"""An unresponsive presentation process must never block desktop input."""

import asyncio
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest
from playwright.async_api import Error as PlaywrightError

if sys.platform == "darwin":
    import AppKit
    from gateway.bar import macos as bar_macos
    from gateway.desktop import macos, macos_input

from gateway.bar import state as bar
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


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS status bar")
def test_pointer_ack_gate_defers_until_panel_leaves_screen() -> None:
    on_screen = [True, True, False]
    sent: list[int] = []
    gate = bar_macos.PointerAckGate(lambda: on_screen.pop(0), sent.append)
    gate.set_visible(True)
    gate.record(1)
    gate.set_visible(False)

    assert gate.flush() is True
    assert sent == []
    assert gate.flush() is True
    assert sent == []
    assert gate.flush() is False
    assert sent == [1]
    assert gate.flush() is False
    assert sent == [1]


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS status bar")
def test_pointer_ack_gate_drops_pending_ack_when_panel_becomes_visible_again() -> None:
    on_screen = True
    sent: list[int] = []
    gate = bar_macos.PointerAckGate(lambda: on_screen, sent.append)
    gate.record(3)
    gate.set_visible(False)
    assert gate.flush() is True
    assert sent == []

    gate.set_visible(True)
    on_screen = False
    assert gate.flush() is False
    assert sent == []


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS status bar")
def test_pointer_ack_gate_deduplicates_and_flushes_multiple_locks_in_order() -> None:
    sent: list[int] = []
    gate = bar_macos.PointerAckGate(lambda: False, sent.append)
    gate.record(4)
    gate.record(4)
    gate.record(5)
    gate.set_visible(False)

    assert gate.flush() is False
    assert sent == [4, 5]


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS status bar")
def test_panel_is_on_screen_ignores_overlay_windows_and_other_pids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    windows = [
        {"kCGWindowOwnerPID": 99, "kCGWindowName": ""},
        {"kCGWindowOwnerPID": 42, "kCGWindowName": "SGLive Agent Pointer"},
        {"kCGWindowOwnerPID": 42, "kCGWindowName": "SGLive Agent Subtitle"},
    ]
    monkeypatch.setattr(
        bar_macos.Quartz, "CGWindowListCopyWindowInfo", lambda *args: windows
    )
    assert bar_macos.panel_is_on_screen(42) is False

    windows.append({"kCGWindowOwnerPID": 42, "kCGWindowName": ""})
    assert bar_macos.panel_is_on_screen(42) is True


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS status bar")
def test_transition_animation_behavior_disables_animation_only_for_pointer_lock() -> (
    None
):
    default = AppKit.NSWindowAnimationBehaviorDefault
    none = AppKit.NSWindowAnimationBehaviorNone

    # Normal connect and disconnect preserve default macOS window animation.
    assert bar_macos.transition_animation_behavior(True, None, True, False, False) == (
        default,
        False,
    )
    assert bar_macos.transition_animation_behavior(False, None, False, False, True) == (
        default,
        False,
    )

    # Pointer lock hides and restores without animation.
    assert bar_macos.transition_animation_behavior(False, 1, True, False, False) == (
        none,
        True,
    )
    assert bar_macos.transition_animation_behavior(True, None, True, True, False) == (
        none,
        False,
    )

    # Same-tick disconnect plus reconnect restores default animation.
    assert bar_macos.transition_animation_behavior(True, None, True, True, True) == (
        default,
        False,
    )
    # Pointer lock plus disconnect hides without animation and resets hide state.
    assert bar_macos.transition_animation_behavior(False, 1, False, False, True) == (
        none,
        False,
    )


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS status bar")
def test_pointer_guard_waits_until_macos_bar_leaves_screen() -> None:
    if not AppKit.NSScreen.screens():
        pytest.skip("No macOS display session available")

    async def run() -> None:
        sglive_root = Path(__file__).resolve().parents[1]
        process = subprocess.Popen(
            [sys.executable, "-m", "gateway.bar.macos", "--controls"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            cwd=sglive_root,
        )
        bar_process = bar.BarProcess(
            process,
            control_loop=asyncio.get_running_loop(),
            command=lambda _: None,
        )
        try:
            bar_process.send({"type": "session_state", "connected": True})
            frames: list[tuple[float, float, float, float]] = []
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                frames = macos_input.window_frames(process.pid, on_screen_only=True)
                if frames:
                    break
                await asyncio.sleep(0.02)
            assert frames, "gateway.bar.macos panel did not appear on screen"

            page = macos.DesktopPage.__new__(macos.DesktopPage)
            page.pointer_bar = bar_process
            page.check = Mock()
            page.focus = Mock(return_value=1)
            target = Mock()
            action = {"action": "click", "x": 500, "y": 500}

            for _ in range(3):
                visible_deadline = time.monotonic() + 1.5
                visible_frames: list[tuple[float, float, float, float]] = []
                while time.monotonic() < visible_deadline:
                    visible_frames = macos_input.window_frames(
                        process.pid, on_screen_only=True
                    )
                    if visible_frames:
                        break
                    await asyncio.sleep(0.01)
                assert visible_frames
                left, top, right, bottom = visible_frames[0]
                target.point = Mock(
                    return_value=((left + right) / 2.0, (top + bottom) / 2.0)
                )
                async with page.pointer_guard(target, action):
                    assert (
                        macos_input.window_frames(process.pid, on_screen_only=True)
                        == []
                    )
        finally:
            bar_process.close()

    asyncio.run(run())
