from __future__ import annotations

import asyncio
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import Mock

if sys.platform == "darwin":
    import AppKit
    from gateway.desktop import macos, macos_input

from gateway.bar import state as bar

STARTUP_TIMEOUT_SECONDS = 3.0
REAPPEAR_TIMEOUT_SECONDS = 1.5
LOCK_CYCLES = 3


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
        deadline = time.monotonic() + STARTUP_TIMEOUT_SECONDS
        while time.monotonic() < deadline:
            frames = macos_input.window_frames(process.pid, on_screen_only=True)
            if frames:
                break
            else:
                await asyncio.sleep(0.02)
        assert frames, "gateway.bar.macos panel did not appear on screen"

        page = macos.DesktopPage.__new__(macos.DesktopPage)
        page.pointer_bar = bar_process
        page.monitor = Mock()
        page.check = Mock()
        page.focus = Mock(return_value=1)
        target = Mock()
        action = {"action": "click", "x": 500, "y": 500}

        for cycle in range(1, LOCK_CYCLES + 1):
            visible_deadline = time.monotonic() + REAPPEAR_TIMEOUT_SECONDS
            visible_frames: list[tuple[float, float, float, float]] = []
            while time.monotonic() < visible_deadline:
                visible_frames = macos_input.window_frames(
                    process.pid, on_screen_only=True
                )
                if visible_frames:
                    break
                else:
                    await asyncio.sleep(0.01)
            assert visible_frames, f"panel did not reappear before cycle {cycle}"
            left, top, right, bottom = visible_frames[0]
            target.point = Mock(
                return_value=((left + right) / 2.0, (top + bottom) / 2.0)
            )
            async with page.pointer_guard(target, action):
                assert macos_input.window_frames(process.pid, on_screen_only=True) == []
            print(f"Cycle {cycle}/{LOCK_CYCLES} passed")
    finally:
        bar_process.close()


if __name__ == "__main__":
    if sys.platform != "darwin":
        raise SystemExit("Run on macOS")
    elif not AppKit.NSScreen.screens():
        raise SystemExit("No macOS display session available")
    else:
        asyncio.run(run())
