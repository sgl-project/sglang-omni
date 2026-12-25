"""Bind AX actions and screen capture to a verified application window."""

from __future__ import annotations

import asyncio
import time

import AppKit
import ApplicationServices as AX
import Quartz as Q
from gateway.desktop import accessibility as ax
from gateway.desktop import macos_input
from gateway.desktop.macos import (
    DesktopPage,
    Target,
    WindowTarget,
    active_displays,
    display_for_window,
    front_window,
    on_grid,
    on_screen_windows,
)
from gateway.executor.actions import RISKY
from gateway.executor.checks import Unanswered
from gateway.parallel.scheduler import ActionScheduler
from playwright.async_api import Error as PlaywrightError


class WindowMonitor(macos_input.InputMonitor):
    def __init__(self, callback: macos_input.OnInput) -> None:
        self.window_generations: dict[int, int] = {}
        super().__init__(callback)

    def receive(self, proxy, kind, event, context) -> None:
        previous = self.generation
        super().receive(proxy, kind, event, context)
        if self.generation != previous:
            emergency = kind in (
                Q.kCGEventTapDisabledByTimeout,
                Q.kCGEventTapDisabledByUserInput,
            ) or (
                kind == Q.kCGEventKeyDown
                and Q.CGEventGetIntegerValueField(event, Q.kCGKeyboardEventKeycode)
                == macos_input.KEYS["escape"]
            )
            self.mark_input(kind, event, emergency=emergency)

    def mark_input(self, kind: int, event: Q.CGEventRef, *, emergency: bool) -> None:
        # A click in the controller does not invalidate an unrelated background window.
        watched = self.window_generations
        if not watched:
            return
        pid = None
        if not emergency:
            try:
                if kind == Q.kCGEventKeyDown:
                    pid = Q.CGEventGetIntegerValueField(
                        event, Q.kCGEventTargetUnixProcessID
                    )
                else:
                    point = Q.CGEventGetLocation(event)
                    pid = macos_input.process_at(point.x, point.y)
            except Exception:
                # If the recipient is unknown, all pending actions need a fresh look.
                pid = None
        for target in tuple(watched):
            if (not pid or pid == target) and target in watched:
                watched[target] = self.generation


class ParallelDesktop(DesktopPage):
    @staticmethod
    def windows() -> list[dict]:
        return [
            {
                "pid": int(window["kCGWindowOwnerPID"]),
                "window": int(window["kCGWindowNumber"]),
                "name": str(window.get("kCGWindowOwnerName", "Application")),
            }
            for window in on_screen_windows()
            if window["kCGWindowLayer"] == 0 and window["kCGWindowBounds"]["Width"] > 1
        ]

    def for_task(self, target: dict, scheduler: ActionScheduler) -> DesktopPage:
        if target:
            return WindowPage(self.monitor, scheduler, target)
        page = ScheduledPage(self.monitor, self.hidden_process_id)
        page.scheduler = scheduler
        return page


class ScheduledPage(DesktopPage):
    scheduler: ActionScheduler

    async def act(self, target, action, control=None, **options):
        async with self.scheduler.acquire(None):
            self.check(target)
            return await super().act(target, action, control, **options)


class WindowPage(DesktopPage):
    """An explicitly chosen window. Never fall back to a system click, key or paste."""

    def __init__(
        self, monitor: WindowMonitor, scheduler: ActionScheduler, target: dict
    ):
        super().__init__(monitor, None)
        self.scheduler = scheduler
        self.pid, self.window = target.get("pid"), target.get("window")
        if (
            type(self.pid) is not int
            or type(self.window) is not int
            or self.pid <= 0
            or self.window <= 0
        ):
            raise PlaywrightError("Select an application window")
        self.app = AppKit.NSRunningApplication.runningApplicationWithProcessIdentifier_(
            self.pid
        )
        if not self.app:
            raise PlaywrightError("Application is no longer running")
        self.field = None
        self.window_element = None
        self.foreground()

    def foreground(self) -> Target:
        if self.app.isTerminated():
            raise PlaywrightError("Application exited")
        owned = [
            w
            for w in on_screen_windows()
            if w["kCGWindowOwnerPID"] == self.pid and w["kCGWindowLayer"] == 0
        ]
        windows = [w for w in owned if w["kCGWindowNumber"] == self.window]
        number, bounds = front_window(windows, self.pid, None)
        if not number or bounds[2] <= bounds[0] or bounds[3] <= bounds[1]:
            raise PlaywrightError("Selected window disappeared")
        app = AX.AXUIElementCreateApplication(self.pid)
        matches = [
            w for w in ax.attribute(app, "AXWindows") or [] if ax.bounds(w) == bounds
        ]
        # TextEdit can restore several documents at exactly the same bounds.
        # Require a unique title on both sides before binding an overlapping window.
        selected = windows[0]
        peers = [
            w for w in owned if w["kCGWindowBounds"] == selected["kCGWindowBounds"]
        ]
        if len(peers) > 1 or len(matches) > 1:
            title = selected.get("kCGWindowName")
            if not title or sum(w.get("kCGWindowName") == title for w in peers) != 1:
                raise PlaywrightError("Cannot identify the selected window uniquely")
            matches = [w for w in matches if ax.attribute(w, "AXTitle") == title]
        if len(matches) != 1 or (
            self.window_element is not None and self.window_element != matches[0]
        ):
            raise PlaywrightError("Cannot identify the selected window uniquely")
        self.window_element = matches[0]
        display = display_for_window(bounds, active_displays())
        return WindowTarget(
            self.pid,
            number,
            bounds,
            display,
            bounds,
            self.monitor.window_generations.get(self.pid, self.monitor.generation),
        )

    async def title(self) -> str:
        return f"{self.app.localizedName()} — {ax.attribute(self.window_element, 'AXTitle') or self.window}"

    def apps_on_other_screens(self) -> list[str]:
        return []

    async def elements(self, target):
        return await asyncio.to_thread(
            ax.controls, self.pid, target.bounds, self.window_element
        )

    def focus(self, target):
        element = self.field if self.field is not None else ax.focus(self.pid)
        if element is not None and ax.contains(self.window_element, element):
            return element
        return None

    def hit(self, target, action):
        if action["action"] != "click" or not on_grid(action):
            return None
        x, y = target.point(action["x"], action["y"])
        controls = ax.controls(self.pid, target.bounds, self.window_element)
        hits = [c for c in controls if ax.in_place(c, x, y)]
        if len(hits) != 1:
            return None
        element = hits[0]["element"]
        risky = next(
            (name for name in ax.pressed_labels(element) if RISKY.search(name)), None
        )
        return element, risky or hits[0]["name"]

    async def action_hits(self, target, action):
        return await self.settled_action_hits(target, action)

    async def act(
        self,
        target,
        action,
        control=None,
        *,
        listed_controls=(),
        may_act=None,
        stopped=None,
        expected_hits=None,
        expected_text_focus=None,
    ):
        kind = action["action"]
        if kind not in ("click", "type", "type_text"):
            raise PlaywrightError(
                "This action requires foreground control. Start a foreground task to continue."
            )
        field = self.focus(target)
        if kind != "click" and field != expected_text_focus:
            raise PlaywrightError("The background text target changed")
        async with self.scheduler.acquire(self.pid):
            self.check(target)
            hit = self.hit(target, action)
            if expected_hits is not None and (hit,) != expected_hits:
                raise PlaywrightError("The selected control changed")
            if (stopped and stopped.is_set()) or (may_act and not may_act.is_set()):
                raise PlaywrightError("Action interrupted")
            if kind == "click":
                if (
                    not hit
                    or (control and control.get("element") != hit[0])
                    or action.get("modifiers")
                    or action.get("button", "left") != "left"
                ):
                    raise PlaywrightError("Cannot safely click this background control")
                element = hit[0]
                if ax.is_text_field(element):
                    self.field = element
                    return {"execution_method": "ax_target"}
                if ax.role_of(element) != "AXButton" or ax.is_disabled(element):
                    raise PlaywrightError(
                        "Only background buttons and editable fields are supported"
                    )
                self.field = None
                error = AX.AXUIElementPerformAction(element, "AXPress")
                if error != AX.kAXErrorSuccess:
                    raise Unanswered(
                        "The app did not confirm the press; not repeating it"
                    )
                return {"execution_method": "ax_press"}
            if (
                field is None
                or field != self.focus(target)
                or not ax.is_text_field(field)
                or ax.is_disabled(field)
            ):
                raise PlaywrightError(
                    "Select a writable field in the target window first"
                )
            ax.check_input(field, for_typing=True)
            before = ax.attribute(field, "AXValue")
            if not isinstance(before, str):
                raise PlaywrightError("Cannot verify the target field")
            text = action["text"]
            if not text:
                raise PlaywrightError("No text was supplied")
            if not before and ax.is_settable(field, "AXValue"):
                expected = text
                if (
                    AX.AXUIElementSetAttributeValue(field, "AXValue", text)
                    != AX.kAXErrorSuccess
                ):
                    raise Unanswered(
                        "Could not verify the field update; not repeating it"
                    )
            else:
                selection = ax.selection(field)
                if not selection or selection[1]:
                    raise PlaywrightError(
                        "Background input needs a writable insertion point"
                    )
                offset = selection[0] * 2
                encoded = before.encode("utf-16-le")
                if offset < 0 or offset > len(encoded):
                    raise PlaywrightError("Insertion point changed")
                expected = (
                    encoded[:offset].decode("utf-16-le")
                    + text
                    + encoded[offset:].decode("utf-16-le")
                )
                if not ax.insert(field, text):
                    raise PlaywrightError(
                        "Background input needs a writable insertion point"
                    )
            if not await self.verify_insert(field, expected):
                raise Unanswered("Unverified field update; not repeating it")
            return {"execution_method": "ax_insert"}

    async def verify_insert(self, field, expected: str) -> bool:
        deadline = time.monotonic() + 0.5
        while time.monotonic() < deadline:
            after = ax.attribute(field, "AXValue")
            if after == expected and ax.contains(self.window_element, field):
                return True
            await asyncio.sleep(0.02)
        return False
