"""Opt-in disposable macOS window test; use python -m tests.macos_run --clicks-only for click checks."""

from __future__ import annotations

import asyncio
import io
import subprocess
import sys
import time

import AppKit
import Quartz as Q
from gateway import config
from PIL import Image

config.settings = config.Settings(desktop=True)
from gateway.desktop import accessibility as ax  # noqa: E402
from gateway.desktop.macos import DesktopPage  # noqa: E402
from gateway.desktop.macos import InputMonitor  # noqa: E402
from gateway.desktop.macos import front_app  # noqa: E402
from gateway.executor.executor import Executor  # noqa: E402
from gateway.executor.options import MACOS  # noqa: E402
from gateway.executor.tabs import Tabs  # noqa: E402

TITLE = "SGLive local desktop test"


def fixture() -> None:
    app = AppKit.NSApplication.sharedApplication()
    app.setActivationPolicy_(AppKit.NSApplicationActivationPolicyRegular)
    menu = AppKit.NSMenu.new()
    edit = AppKit.NSMenu.new()
    edit.addItemWithTitle_action_keyEquivalent_("Select All", "selectAll:", "a")
    edit.addItemWithTitle_action_keyEquivalent_("Paste", "paste:", "v")
    menu.addItemWithTitle_action_keyEquivalent_("Edit", None, "").setSubmenu_(edit)
    app.setMainMenu_(menu)
    window = AppKit.NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(
        ((0, 0), (610, 330)),
        AppKit.NSWindowStyleMaskTitled,
        AppKit.NSBackingStoreBuffered,
        False,
    )
    window.setTitle_(TITLE)
    window.setAnimationBehavior_(AppKit.NSWindowAnimationBehaviorNone)
    field = AppKit.NSTextField.alloc().initWithFrame_(((40, 225), (530, 35)))
    field.setPlaceholderString_("Test note")
    window.contentView().addSubview_(field)
    for row, name in enumerate(("Enable demo", "Submit")):
        button = AppKit.NSButton.checkboxWithTitle_target_action_(name, None, None)
        button.setFrame_(((40, 150 - row * 65), (200, 35)))
        button.sizeToFit()
        window.contentView().addSubview_(button)
    window.center()
    window.makeKeyAndOrderFront_(None)
    app.activateIgnoringOtherApps_(True)
    app.run()


async def run() -> None:
    previous = front_app()
    pointer = Q.CGEventGetLocation(Q.CGEventCreate(None))
    interrupted = asyncio.Event()
    loop = asyncio.get_running_loop()
    monitor = InputMonitor(
        lambda escape, bar_input=False: loop.call_soon_threadsafe(interrupted.set)
    )
    process = subprocess.Popen([sys.executable, "-m", "tests.macos_run", "--fixture"])
    try:
        page = DesktopPage(monitor, None)
        deadline = time.monotonic() + 6
        while time.monotonic() < deadline:
            target = page.foreground()
            if (
                target.pid == process.pid
                and target.window
                and TITLE in await page.title()
            ):
                await asyncio.sleep(0.1)
                if page.foreground() == target:
                    break
            await asyncio.sleep(0.1)
        else:
            raise RuntimeError("The test window did not come to the front")
        assert not monitor.generation
        image = await page.screenshot(target=target)
        assert Image.open(io.BytesIO(image)).size == target.image_size
        controls = await page.elements(target)
        print(
            "Screen and controls",
            target.image_size,
            [item["name"] for item in controls],
        )
        check = next(
            control for control in controls if control["name"] == "Enable demo"
        )
        if "--clicks-only" not in sys.argv:
            element = page.focus(target)
            assert element and ax.attribute(element, "AXRole") == "AXTextField"
            await page.act(target, {"action": "type", "text": "Hello, 世界"})
            assert ax.attribute(element, "AXValue") == "Hello, 世界"
            await page.act(target, {"action": "key", "key": "Command+a"})
            await asyncio.sleep(0.2)
            assert ax.selection(element) == (0, 9), ax.selection(element)
            print("Unicode text and Command+A passed")
        else:
            pass

        action_events: list[dict] = []

        async def emit(event: dict) -> None:
            if event["type"] == "action":
                assert event["action"]["element"] == "Enable demo"
                action_events.append(event)

        async def decline(action: dict) -> bool:
            return False

        left, top, right, bottom = check["rect"]
        width, height = target.size
        miss_x = round((right + 40) / width * 1000)
        miss_y = round((top + bottom) / 2 / height * 1000)

        class MissedClickExecutor(Executor):
            async def deltas(self, client, image: str, text: str):
                page.check(target)
                if not self.metrics:
                    yield f"click {miss_x} {miss_y} Enable demo\n"
                else:
                    yield "done inspected\n"

        runner = MissedClickExecutor("", "", Tabs([page]), emit, decline)
        runner.may_act.set()
        assert await runner.run("Toggle Enable demo") == "inspected"
        assert action_events[-1]["status"] == "failed", action_events[-1]
        assert ax.attribute(check["element"], "AXValue") == 0
        print("Missed named coordinate click failed without toggling the checkbox")

        class ScriptedExecutor(Executor):
            async def deltas(self, client, image: str, text: str):
                page.check(target)
                if not self.metrics:
                    number = (
                        self.table.index(
                            next(c for c in self.table if c["name"] == "Enable demo")
                        )
                        + 1
                    )
                    yield f"click #{number}\n"
                else:
                    yield "done ok\n"

        runner = ScriptedExecutor("", "", Tabs([page]), emit, decline)
        runner.may_act.set()
        assert await runner.run("Toggle Enable demo") == "ok"
        assert ax.attribute(check["element"], "AXValue") == 1
        assert action_events[-1]["status"] == "succeeded", action_events[-1]
        print("AX control ID passed")
        x1, y1, x2, y2 = check["rect"]
        width, height = target.size
        await page.act(
            target,
            {
                "action": "click",
                "x": round(500 * (x1 + x2) / width),
                "y": round(500 * (y1 + y2) / height),
            },
        )
        await asyncio.sleep(0.3)
        assert ax.attribute(check["element"], "AXValue") == 0, (
            check["rect"],
            Q.CGEventGetLocation(Q.CGEventCreate(None)),
            monitor.generation,
        )
        print("Quartz coordinate click passed")
        page.check(target)
        assert not interrupted.is_set()
        # An unmarked event from outside the driver must reach the input tap.
        for down in (True, False):
            event = Q.CGEventCreateKeyboardEvent(None, 53, down)
            Q.CGEventPost(Q.kCGHIDEventTap, event)
        await asyncio.wait_for(interrupted.wait(), 2)
        print("Event tap ignored our events and observed an unmarked Escape")
    finally:
        if front_app().processIdentifier() == process.pid:
            Q.CGWarpMouseCursorPosition(pointer)
            previous.activateWithOptions_(AppKit.NSApplicationActivateIgnoringOtherApps)
        process.terminate()
        process.wait(timeout=5)
        monitor.stop()


if __name__ == "__main__":
    if not MACOS:
        raise SystemExit("Run on macOS")
    if "--fixture" in sys.argv:
        fixture()
    else:
        asyncio.run(run())
