"""The macOS bar with its real views in windows that never show, for the tests of the approved design."""

from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace
from unittest.mock import Mock

import AppKit
import pytest
from gateway.bar import box as bar_box
from gateway.bar import macos as bar_macos
from gateway.bar import pointer as bar_pointer
from gateway.bar import state as bar_state
from gateway.bar.box import RequestBox, TaskBox
from test_native_confirmation_position import NativeAppKit, NativePanelSession

CONNECTED = {"type": "session_state", "connected": True}
MIC = {"type": "mic_state", "active": True}
# Another window of the desktop, away from the bar and its boxes.
ELSEWHERE = AppKit.NSMakePoint(5, 890)


class HiddenPanel:
    """What a box needs of its window."""

    def __init__(self) -> None:
        self.view = AppKit.NSView.alloc().initWithFrame_(((0, 0), (508, 256)))
        self.place = AppKit.NSMakeRect(0, 0, 508, 256)
        self.is_visible = False

    def contentView(self) -> AppKit.NSView:
        return self.view

    def frame(self) -> AppKit.NSRect:
        return self.place

    def setFrame_display_(self, frame: tuple, display: bool) -> None:
        (x, y), (width, height) = frame
        self.place = AppKit.NSMakeRect(x, y, width, height)
        self.view.setFrameSize_((width, height))

    def setFrameOrigin_(self, origin: tuple[float, float]) -> None:
        self.setFrame_display_((origin, tuple(self.place.size)), True)

    def orderFrontRegardless(self) -> None:
        self.is_visible = True

    def orderOut_(self, sender: None) -> None:
        self.is_visible = False

    def __getattr__(self, name: str) -> Mock:
        return Mock(name=name)


class Window:
    """A box as the user sees it."""

    def __init__(self, box: TaskBox | RequestBox) -> None:
        self.box = box
        self.scroll = box.content.scroll_view
        self.view = box.content.action_view
        frame = box.panel.frame()
        self.left, self.bottom = frame.origin
        self.width, self.height = frame.size
        self.top = self.bottom + self.height

    @property
    def text(self) -> str:
        return str(self.view.string())

    @property
    def shown_text(self) -> str:
        """The lines that are not scrolled away."""
        manager, container = self.view.layoutManager(), self.view.textContainer()
        bounds = self.scroll.contentView().bounds()
        # Half a point inside, so that a line that only touches the edge is not one of them.
        seen = AppKit.NSInsetRect(bounds, 0, 0.5)
        glyphs = manager.glyphRangeForBoundingRect_inTextContainer_(seen, container)
        characters, _ = manager.characterRangeForGlyphRange_actualGlyphRange_(
            glyphs, None
        )
        return str(self.view.string().substringWithRange_(characters))

    @property
    def line_count(self) -> int:
        return round(self.scroll.frame().size.height / 24)

    def scroll_up(self, lines: int) -> None:
        y = max(0, self.scroll.contentView().bounds().origin.y - 24 * lines)
        self.scroll.contentView().scrollToPoint_((0, y))


class Desktop(NativePanelSession):
    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        screen_frame: tuple[float, float, float, float] = (0, 0, 1440, 900),
    ) -> None:
        super().__init__(monkeypatch, screen_frame, 2)
        self.boxes: list[TaskBox | RequestBox] = []
        self.pointer = ELSEWHERE

        def keep(box_class: type[TaskBox] | type[RequestBox]) -> Callable[..., object]:
            def make(*arguments: object) -> TaskBox | RequestBox:
                self.boxes.append(box_class(*arguments))
                return self.boxes[-1]

            return make

        factory = Mock()
        factory.alloc.side_effect = lambda: SimpleNamespace(
            initWithContentRect_styleMask_backing_defer_=lambda *_: HiddenPanel()
        )
        events = Mock(mouseLocation=lambda: self.pointer, pressedMouseButtons=lambda: 0)
        monkeypatch.setattr(bar_box, "AppKit", NativeAppKit(NSEvent=events))
        monkeypatch.setattr(bar_box, "BoxPanel", factory)
        monkeypatch.setattr(bar_macos.AppKit, "NSEvent", events)
        # The bar asks AppKit for the screens. Without this the places depend on the screen of the machine.
        display = Mock(
            frame=lambda: AppKit.NSMakeRect(*self.screen_frame),
            visibleFrame=lambda: AppKit.NSMakeRect(*self.screen_frame),
            deviceDescription=lambda: {"NSScreenNumber": 1},
        )
        monkeypatch.setattr(
            bar_macos.AppKit,
            "NSScreen",
            Mock(screens=lambda: [display], mainScreen=lambda: display),
        )
        monkeypatch.setattr(
            bar_pointer.Quartz,
            "CGDisplayBounds",
            lambda _: AppKit.NSMakeRect(*self.screen_frame),
        )
        monkeypatch.setattr(bar_macos, "TaskBox", keep(TaskBox))
        monkeypatch.setattr(bar_macos, "RequestBox", keep(RequestBox))
        monkeypatch.setattr(
            bar_state, "time", SimpleNamespace(monotonic=lambda: self.now)
        )

    def tick(self, seconds: float = 0.02) -> None:
        self.now += seconds
        self.refresh(None)

    def settle(self) -> None:
        """Until a reply is typed out."""
        for _ in range(3):
            self.tick(60)

    @property
    def capsule(self) -> AppKit.NSView:
        return self.content.subviews()[1]

    @property
    def status(self) -> str:
        (button,) = (
            view
            for view in self.capsule.subviews()
            if isinstance(view, bar_macos.StatusButton)
        )
        return str(button.attributedTitle().string())

    @property
    def preview(self) -> AppKit.NSScrollView:
        """The live words in the bar, which are the second text of it after the one that the user types."""
        return [
            view
            for view in self.capsule.subviews()
            if isinstance(view, AppKit.NSScrollView)
        ][1]

    @property
    def bar_frame(self) -> tuple[float, float, float, float]:
        """In screen coordinates, with y up."""
        origin, size = self.capsule.frame()
        x, y = self.origin()
        return x + origin.x, y + origin.y, size.width, size.height

    def windows(self) -> list[Window]:
        return [Window(box) for box in self.boxes if box.panel.is_visible]

    @property
    def input_box(self) -> Window | None:
        """The window under the bar."""
        under = [w for w in self.windows() if w.top <= self.bar_frame[1]]
        assert len(under) <= 1
        return under[0] if under else None

    @property
    def caption(self) -> Window | None:
        """The window with what SGLive says."""
        others = [w for w in self.windows() if w.top > self.bar_frame[1]]
        assert len(others) <= 1
        return others[0] if others else None

    def speak(self, words: str) -> None:
        self.event({"type": "speech_started"})
        self.event({"type": "speech_preview", "text": words})

    def finish_speaking(self, words: str) -> None:
        self.event({"type": "speech_stopped"})
        self.event({"type": "phase", "phase": "recognizing"})
        self.event({"type": "user_text", "text": words, "partial": False})
        self.event({"type": "phase", "phase": "routing"})

    def ask(self, words: str) -> None:
        """A whole request that SGLive accepts."""
        self.speak(words)
        self.finish_speaking(words)
        self.event({"type": "task", "text": words, "route": "look"})

    def say(self, text: str) -> None:
        """A whole reply, as it is, and not a line about the progress."""
        event = {"type": "assistant_message", "kind": "progress", "text": text}
        self.event(event | {"requested": True})

    def act(self, point: tuple[float, float] = (400, 600)) -> None:
        action = {"action": "click", "element": "发送"}
        self.event({"type": "action_started", "step": 0, "action": action})
        event = {"type": "action", "step": 0, "action": action}
        self.event(event | {"desktop_point": list(point)})
