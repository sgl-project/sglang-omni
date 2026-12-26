"""Non-activating macOS session controls, with a pointer lock for model clicks."""

from __future__ import annotations

import json
import math
import os
import queue
import sys
import time
from typing import Protocol

import AppKit
import objc
import Quartz
from gateway.bar.confirmation import ConfirmationContent
from gateway.bar.pointer import POLL_SECONDS as POINTER_POLL_SECONDS
from gateway.bar.pointer import AgentPointerOverlay
from gateway.bar.state import (
    MAX_TEXT_CHARACTERS,
    READY,
    BarView,
    Phase,
    panel_anchor,
    panel_origin,
    start_reading,
)
from gateway.bar.subtitle import AgentSubtitleOverlay

MARGIN = 12
POLL_SECONDS = 0.05
POINTER_HIDE_POLL_SECONDS = 0.005
# Listing the windows on screen costs more than a redraw, so the screen in use is looked up less often.
SCREEN_POLL_SECONDS = 0.5
OVERLAY_WINDOW_NAMES = ("SGLive Agent Pointer", "SGLive Agent Subtitle")
# The material alone turns light gray over a bright window, where the colored text is hard to read.
GLASS_OPACITY = 0.95
PANEL_GLASS = "#222527"
PANEL_EDGE = "#414649"
FOREGROUND = "#edf0f2"
SECONDARY = "#a6afb5"
TEAL = "#46d5bd"
RED = "#f3a5ab"
STATUS_TINTS = {
    Phase.CONFIRMING: "#f1c479",
    Phase.FAILED: RED,
}
CARD_HEIGHT = 54
GAP = 8
# The capsule has two widths, so that it does not change with every step of a task.
WIDTH = 212
WIDE_WIDTH = 376
BAR_HEIGHT = 44
ACTION_SIZE = 28
EDGE = 8
# A click that misses the stop button must not end the session.
END_GAP = 16
TEXT_SIZE = 13
DRAG_THRESHOLD_POINTS = 4
PROGRESS_SECONDS = 8.0
STOPPED_SECONDS = 2.0
MIC_ERROR_SECONDS = 20.0
WIDTH_SECONDS = 0.22
LIMIT_NOTICE_SECONDS = 4.0
Frame = tuple[tuple[float, float], tuple[float, float]]


def capsule_width(view: BarView, editing: bool, text: str = "") -> int:
    room = WIDTH - 2 * (EDGE + ACTION_SIZE + EDGE)
    if editing or view.is_busy or text_width(text) > room:
        return WIDE_WIDTH
    else:
        return WIDTH


def width_between(start: float, end: float, progress: float) -> int:
    """Fast at first, then settling. An even width keeps a centered capsule on whole points."""
    eased = 1 - (1 - max(0.0, min(1.0, progress))) ** 3
    return 2 * round((start + (end - start) * eased) / 2)


def idle_status(view: BarView) -> str:
    """What the microphone does, which is all there is to say while no task runs."""
    if view.mic_active:
        return "正在监听" if view.chinese else "Listening"
    elif view.mic_pending:
        return "正在开启麦克风…" if view.chinese else "Starting mic…"
    else:
        return "麦克风已关闭" if view.chinese else "Mic is off"


def confirmation_panel_frame(
    anchor: tuple[float, float],
    width: float,
    card_height: float,
    screen_frame: tuple[float, float, float, float],
) -> Frame:
    base_size = width, BAR_HEIGHT
    size = (
        base_size[0],
        (
            max(base_size[1], BAR_HEIGHT + GAP + card_height)
            if card_height
            else base_size[1]
        ),
    )
    preferred = panel_origin(anchor, base_size, screen_frame)
    left, bottom, screen_width, screen_height = screen_frame
    origin = (
        max(left, min(preferred[0], left + max(0, screen_width - size[0]))),
        max(bottom, min(preferred[1], bottom + max(0, screen_height - size[1]))),
    )
    return origin, size


class PanelCallback(Protocol):
    def __call__(self) -> None:
        pass


class ScreenVisibilityCheck(Protocol):
    def __call__(self) -> bool:
        pass


class PointerAckSender(Protocol):
    def __call__(self, ack_id: int) -> None:
        pass


def panel_is_on_screen(pid: int | None = None) -> bool:
    """Whether WindowServer still lists an interactive window of this bar process on screen."""
    owner = os.getpid() if pid is None else pid
    windows = Quartz.CGWindowListCopyWindowInfo(
        Quartz.kCGWindowListOptionOnScreenOnly,
        Quartz.kCGNullWindowID,
    )
    return any(
        window.get("kCGWindowOwnerPID") == owner
        and window.get("kCGWindowName") not in OVERLAY_WINDOW_NAMES
        for window in windows or []
    )


def transition_animation_behavior(
    should_show: bool,
    pointer_lock_id: int | None,
    connected: bool,
    hidden_for_pointer_lock: bool,
    disconnected: bool,
) -> tuple[int, bool]:
    """Choose macOS window animation behavior and updated pointer-lock hide state."""
    if should_show:
        disable_animation = hidden_for_pointer_lock and not disconnected
        return (
            (
                AppKit.NSWindowAnimationBehaviorNone
                if disable_animation
                else AppKit.NSWindowAnimationBehaviorDefault
            ),
            False,
        )
    else:
        for_pointer_lock = pointer_lock_id is not None
        return (
            (
                AppKit.NSWindowAnimationBehaviorNone
                if for_pointer_lock
                else AppKit.NSWindowAnimationBehaviorDefault
            ),
            for_pointer_lock and connected,
        )


class PointerAckGate:
    """Delay pointer lock acknowledgements until WindowServer hides the panel."""

    def __init__(
        self,
        is_on_screen: ScreenVisibilityCheck,
        send_ack: PointerAckSender,
    ) -> None:
        self.is_on_screen = is_on_screen
        self.send_ack = send_ack
        self.pending_ids: list[int] = []
        self.panel_visible = False

    def record(self, ack_id: int) -> None:
        if ack_id not in self.pending_ids:
            self.pending_ids.append(ack_id)

    def set_visible(self, visible: bool) -> None:
        self.panel_visible = visible
        if visible:
            self.pending_ids.clear()

    def flush(self) -> bool:
        """Send pending acknowledgements once hidden off screen; return True while still waiting."""
        if not self.pending_ids or self.panel_visible:
            return False
        if self.is_on_screen():
            return True
        ack_ids = list(self.pending_ids)
        self.pending_ids.clear()
        for ack_id in ack_ids:
            self.send_ack(ack_id)
        return False

    def clear(self) -> None:
        self.pending_ids.clear()


SHORTCUT_MODIFIERS = (
    AppKit.NSEventModifierFlagCommand
    | AppKit.NSEventModifierFlagShift
    | AppKit.NSEventModifierFlagOption
    | AppKit.NSEventModifierFlagControl
)
EDIT_SHORTCUTS = {
    "a": "selectAll:",
    "c": "copy:",
    "v": "paste:",
    "x": "cut:",
    "z": "undo:",
}


def edit_shortcut_action(event: AppKit.NSEvent) -> str | None:
    """Map standard macOS Command editing shortcuts for the borderless input field."""
    if event.type() != AppKit.NSEventTypeKeyDown:
        return None
    flags = event.modifierFlags() & SHORTCUT_MODIFIERS
    key = (event.charactersIgnoringModifiers() or "").lower()
    if flags == AppKit.NSEventModifierFlagCommand:
        return EDIT_SHORTCUTS.get(key)
    elif (
        flags == (AppKit.NSEventModifierFlagCommand | AppKit.NSEventModifierFlagShift)
        and key == "z"
    ):
        return "redo:"
    else:
        return None


class FloatingPanel(AppKit.NSPanel):
    editing = False

    def canBecomeKeyWindow(self) -> bool:
        return self.editing

    def canBecomeMainWindow(self) -> bool:
        return False

    def performKeyEquivalent_(self, event: AppKit.NSEvent) -> bool:
        action = edit_shortcut_action(event) if self.editing else None
        if action is not None:
            responder = self.firstResponder()
            if isinstance(responder, AppKit.NSText):
                if action in ("undo:", "redo:"):
                    manager = responder.undoManager()
                    if manager is not None:
                        if action == "undo:" and manager.canUndo():
                            manager.undo()
                            return True
                        elif action == "redo:" and manager.canRedo():
                            manager.redo()
                            return True
                    return False
                if AppKit.NSApplication.sharedApplication().sendAction_to_from_(
                    action, responder, self
                ):
                    return True
        return objc.super(FloatingPanel, self).performKeyEquivalent_(event)


class ControlButton(AppKit.NSButton):
    def acceptsFirstMouse_(self, event: AppKit.NSEvent) -> bool:
        return True


class StatusButton(ControlButton):
    def mouseDown_(self, event: AppKit.NSEvent) -> None:
        if not self.isEnabled():
            return
        window = self.window()
        origin = event.locationInWindow()
        event_mask = AppKit.NSEventMaskLeftMouseDragged | AppKit.NSEventMaskLeftMouseUp
        while True:
            tracked = window.nextEventMatchingMask_(event_mask)
            if tracked is None:
                return
            point = tracked.locationInWindow()
            distance = math.hypot(point.x - origin.x, point.y - origin.y)
            if tracked.type() == AppKit.NSEventTypeLeftMouseUp:
                if distance < DRAG_THRESHOLD_POINTS:
                    self.sendAction_to_(self.action(), self.target())
                return
            if distance >= DRAG_THRESHOLD_POINTS:
                window.performWindowDragWithEvent_(event)
                return


class CapsuleBackground(AppKit.NSVisualEffectView):
    def acceptsFirstMouse_(self, event: AppKit.NSEvent) -> bool:
        return True

    def mouseDownCanMoveWindow(self) -> bool:
        return True

    def mouseDown_(self, event: AppKit.NSEvent) -> None:
        self.window().performWindowDragWithEvent_(event)


class DecorationView(AppKit.NSView):
    def hitTest_(self, point: AppKit.NSPoint) -> AppKit.NSView | None:
        return None


class BarControls(AppKit.NSObject):
    primary_action: PanelCallback
    microphone_action: PanelCallback
    begin_editing: PanelCallback
    finish_editing: PanelCallback
    cancel_editing: PanelCallback

    @objc.IBAction
    def beginEditing_(self, sender: ControlButton) -> None:
        self.begin_editing()

    @objc.IBAction
    def submitText_(self, sender: AppKit.NSTextField) -> None:
        self.finish_editing()

    def windowDidResignKey_(self, notification: AppKit.NSNotification) -> None:
        self.cancel_editing()

    @objc.IBAction
    def performAction_(self, sender: ControlButton) -> None:
        self.primary_action()

    @objc.IBAction
    def useMicrophone_(self, sender: ControlButton) -> None:
        self.microphone_action()

    @objc.typedSelector(b"Z@:@@:")
    def control_textView_doCommandBySelector_(
        self,
        control: AppKit.NSControl,
        text_view: AppKit.NSTextView,
        selector: str | bytes,
    ) -> bool:
        if selector in ("cancelOperation:", b"cancelOperation:"):
            send_command("stop")
            self.cancel_editing()
            return True
        else:
            return False

    @objc.IBAction
    def endSession_(self, sender: ControlButton) -> None:
        self.cancel_editing()
        send_command("end")


def send_message(message: dict[str, str | int]) -> None:
    try:
        sys.stdout.write(json.dumps(message) + "\n")
        sys.stdout.flush()
    except OSError:
        AppKit.NSApplication.sharedApplication().terminate_(None)


def send_command(command: str) -> None:
    send_message({"type": "bar_command", "command": command})


def components(hex_color: str) -> tuple[float, float, float]:
    red, green, blue = (int(hex_color[i : i + 2], 16) / 255 for i in (1, 3, 5))
    return red, green, blue


def text_color(hex_color: str) -> AppKit.NSColor:
    return AppKit.NSColor.colorWithSRGBRed_green_blue_alpha_(
        *components(hex_color), 1.0
    )


def layer_color(hex_color: str, alpha: float = 1.0) -> Quartz.CGColorRef:
    # Note (Yanchuan Tang): a layer color taken from an AppKit color arrives as an untyped pointer, with a warning each time.
    return Quartz.CGColorCreateSRGB(*components(hex_color), alpha)


def shape(frame: Frame, radius: float, border: float = 0) -> AppKit.NSView:
    view = DecorationView.alloc().initWithFrame_(frame)
    view.setWantsLayer_(True)
    view.layer().setCornerRadius_(radius)
    view.layer().setBorderWidth_(border)
    return view


def glass(frame: Frame, radius: float) -> AppKit.NSVisualEffectView:
    view = CapsuleBackground.alloc().initWithFrame_(frame)
    view.setMaterial_(AppKit.NSVisualEffectMaterialHUDWindow)
    view.setBlendingMode_(AppKit.NSVisualEffectBlendingModeBehindWindow)
    view.setState_(AppKit.NSVisualEffectStateActive)
    view.setWantsLayer_(True)
    view.layer().setCornerRadius_(radius)
    view.layer().setMasksToBounds_(True)
    dark = shape(((0, 0), frame[1]), radius)
    dark.setAutoresizingMask_(AppKit.NSViewWidthSizable | AppKit.NSViewHeightSizable)
    dark.layer().setBackgroundColor_(layer_color(PANEL_GLASS, GLASS_OPACITY))
    view.addSubview_(dark)
    return view


def label(frame: Frame, font: AppKit.NSFont) -> AppKit.NSTextField:
    field = AppKit.NSTextField.labelWithString_("")
    field.setFrame_(frame)
    field.setFont_(font)
    field.setLineBreakMode_(AppKit.NSLineBreakByTruncatingTail)
    return field


def button(
    frame: Frame,
    controls: BarControls,
    action: str,
    title: str = "",
    control_class: type[ControlButton] = ControlButton,
) -> ControlButton:
    control = control_class.alloc().initWithFrame_(frame)
    control.setTarget_(controls)
    control.setAction_(action)
    control.setButtonType_(AppKit.NSButtonTypeMomentaryPushIn)
    control.setBordered_(False)
    control.setWantsLayer_(True)
    control.layer().setCornerRadius_(10)
    control.setAttributedTitle_(attributed_title(title))
    return control


def attributed_title(title: str) -> AppKit.NSAttributedString:
    paragraph = AppKit.NSMutableParagraphStyle.alloc().init()
    paragraph.setLineBreakMode_(AppKit.NSLineBreakByTruncatingTail)
    return AppKit.NSAttributedString.alloc().initWithString_attributes_(
        title,
        {
            AppKit.NSFontAttributeName: AppKit.NSFont.systemFontOfSize_weight_(
                TEXT_SIZE, AppKit.NSFontWeightMedium
            ),
            AppKit.NSForegroundColorAttributeName: text_color(FOREGROUND),
            AppKit.NSParagraphStyleAttributeName: paragraph,
        },
    )


def text_width(title: str) -> float:
    # A button keeps a little space beside its title.
    return attributed_title(title).size().width + 4 if title else 0.0


def set_symbol(
    control: ControlButton, symbol: str, description: str, color: str
) -> None:
    control.setImage_(
        AppKit.NSImage.imageWithSystemSymbolName_accessibilityDescription_(
            symbol, description
        )
    )
    control.setContentTintColor_(text_color(color))
    control.setToolTip_(description)
    control.setAccessibilityLabel_(description)


def screen_in_use() -> AppKit.NSScreen | None:
    """The screen with most of the frontmost application's window, which is the one the executor captures. None if that application shows no window."""
    app = AppKit.NSWorkspace.sharedWorkspace().frontmostApplication()
    if app is None:
        return None
    windows = Quartz.CGWindowListCopyWindowInfo(
        Quartz.kCGWindowListOptionOnScreenOnly
        | Quartz.kCGWindowListExcludeDesktopElements,
        Quartz.kCGNullWindowID,
    )
    for window in windows or []:
        if (
            window["kCGWindowOwnerPID"] == app.processIdentifier()
            and window["kCGWindowLayer"] == 0
        ):
            rect = window["kCGWindowBounds"]
            x1, y1 = rect["X"], rect["Y"]
            x2, y2 = x1 + rect["Width"], y1 + rect["Height"]

            def overlap(screen: AppKit.NSScreen) -> float:
                # Note (Yanchuan Tang): a window's bounds and a display's bounds share one coordinate space; a screen's own frame is in another.
                display = Quartz.CGDisplayBounds(
                    int(screen.deviceDescription()["NSScreenNumber"])
                )
                left, top = display.origin.x, display.origin.y
                right, bottom = left + display.size.width, top + display.size.height
                return max(0, min(right, x2) - max(left, x1)) * max(
                    0, min(bottom, y2) - max(top, y1)
                )

            return max(AppKit.NSScreen.screens(), key=overlap)
    return None


def visible_frame(screen: AppKit.NSScreen) -> tuple[float, float, float, float]:
    frame = screen.visibleFrame()
    return frame.origin.x, frame.origin.y, frame.size.width, frame.size.height


def screen_key(
    screen: AppKit.NSScreen,
) -> tuple[int, tuple[float, float, float, float]]:
    return int(screen.deviceDescription()["NSScreenNumber"]), visible_frame(screen)


def main() -> None:
    has_controls = "--controls" in sys.argv
    width = WIDTH if has_controls else 468
    app = AppKit.NSApplication.sharedApplication()
    # An accessory application has no Dock icon and never becomes the foreground application the executor acts on.
    app.setActivationPolicy_(AppKit.NSApplicationActivationPolicyAccessory)

    start_screen = screen_in_use() or AppKit.NSScreen.mainScreen()
    if start_screen is None:
        print("No display available for status bar", file=sys.stderr)
        return
    views = start_reading()
    _, _, _, screen_height = visible_frame(start_screen)
    panel_width = width
    panel_height = BAR_HEIGHT if has_controls else BAR_HEIGHT + GAP + CARD_HEIGHT
    anchor = (0.5, min(1.0, MARGIN / max(1, screen_height - panel_height)))
    placed = panel_origin(
        anchor, (panel_width, panel_height), visible_frame(start_screen)
    )
    tracked_screen = screen_key(start_screen)
    checked_at = time.monotonic()
    panel = FloatingPanel.alloc().initWithContentRect_styleMask_backing_defer_(
        (placed, (panel_width, panel_height)),
        AppKit.NSWindowStyleMaskBorderless | AppKit.NSWindowStyleMaskNonactivatingPanel,
        AppKit.NSBackingStoreBuffered,
        False,
    )
    actual_origin = panel.frame().origin
    placed = actual_origin.x, actual_origin.y
    last_layout = width, 0.0, tracked_screen
    panel.setLevel_(AppKit.NSStatusWindowLevel)
    panel.setCollectionBehavior_(
        AppKit.NSWindowCollectionBehaviorCanJoinAllSpaces
        | AppKit.NSWindowCollectionBehaviorFullScreenAuxiliary
        | AppKit.NSWindowCollectionBehaviorStationary
        | AppKit.NSWindowCollectionBehaviorIgnoresCycle
    )
    # Pointer locks temporarily return clicks to the underlying application.
    panel.setIgnoresMouseEvents_(True)
    panel.setMovableByWindowBackground_(True)
    panel.setBecomesKeyOnlyIfNeeded_(True)
    panel.setHidesOnDeactivate_(False)
    panel.setOpaque_(False)
    panel.setBackgroundColor_(AppKit.NSColor.clearColor())
    panel.setHasShadow_(False)
    panel.setAppearance_(
        AppKit.NSAppearance.appearanceNamed_(AppKit.NSAppearanceNameVibrantDark)
    )
    small = AppKit.NSFont.systemFontOfSize_weight_(11, AppKit.NSFontWeightMedium)
    body = AppKit.NSFont.systemFontOfSize_(13.5)
    card = glass(((0, BAR_HEIGHT + GAP), (width, CARD_HEIGHT)), 16)
    card_outline = shape(((0, 0), (width, CARD_HEIGHT)), 16, 1.4)
    card_outline.layer().setBorderColor_(layer_color(PANEL_EDGE))
    dot = shape(((14, CARD_HEIGHT - 21), (6, 6)), 3)
    dot.layer().setBackgroundColor_(layer_color(TEAL))
    title = label(((26, CARD_HEIGHT - 25), (160, 14)), small)
    title.setStringValue_("LIVE VOICE")
    title.setTextColor_(text_color(TEAL))
    voice = label(((14, 9), (width - 28, 19)), body)
    voice.setTextColor_(text_color(FOREGROUND))
    for part in (card_outline, dot, title, voice):
        card.addSubview_(part)
    confirmation = (
        ConfirmationContent(card, body, text_color(FOREGROUND), text_color(SECONDARY))
        if has_controls
        else None
    )
    if has_controls:
        for part in (dot, title, voice):
            part.setHidden_(True)

    bar = glass(((0, 0), (width, BAR_HEIGHT)), BAR_HEIGHT / 2)
    bar_outline = shape(((0, 0), (width, BAR_HEIGHT)), BAR_HEIGHT / 2, 1.0)
    bar_outline.layer().setBorderColor_(layer_color(PANEL_EDGE))
    bar.addSubview_(bar_outline)
    controls = BarControls.alloc().init()
    status = label(((16, 12), (width - 32, 21)), body)
    status.setTextColor_(text_color(FOREGROUND))
    status_button = button(
        ((0, 0), (ACTION_SIZE, ACTION_SIZE)),
        controls,
        "beginEditing:",
        control_class=StatusButton,
    )
    status_button.setAlignment_(AppKit.NSTextAlignmentLeft)
    command_field = AppKit.NSTextField.alloc().initWithFrame_(((0, 0), (1, 1)))
    command_field.setFont_(AppKit.NSFont.systemFontOfSize_(TEXT_SIZE))
    command_field.setUsesSingleLineMode_(True)
    # Without it a longer text wraps, and the one line shows half of it.
    command_field.cell().setScrollable_(True)
    command_field.setBezeled_(False)
    command_field.setFocusRingType_(AppKit.NSFocusRingTypeNone)
    command_field.setDrawsBackground_(False)
    command_field.setTextColor_(text_color(FOREGROUND))
    command_field.setTarget_(controls)
    command_field.setAction_("submitText:")
    command_field.setDelegate_(controls)
    command_field.cell().setSendsActionOnEndEditing_(False)
    command_field.setHidden_(True)
    square = ((0, 0), (ACTION_SIZE, ACTION_SIZE))
    microphone_button = button(square, controls, "useMicrophone:")
    action_button = button(square, controls, "performAction:")
    end_button = button(square, controls, "endSession:")
    icon_buttons = microphone_button, action_button, end_button
    for part in icon_buttons:
        part.setImagePosition_(AppKit.NSImageOnly)
    for part in (status, status_button, command_field, *icon_buttons):
        bar.addSubview_(part)
    panel.contentView().addSubview_(card)
    panel.contentView().addSubview_(bar)
    status_button.setHidden_(not has_controls)
    for part in icon_buttons:
        part.setHidden_(not has_controls)
    status.setHidden_(has_controls)
    card.setHidden_(True)
    panel.setDelegate_(controls)
    current_view = BarView(voice="", status=READY, phase=Phase.IDLE, connected=False)

    progress_until = 0.0
    assistant_revision = 0
    editing_question_id: int | None = None

    ended_until = 0.0
    mic_error_until = 0.0
    shown_status = ""

    def current_width() -> int:
        return capsule_width(
            current_view, panel.editing or bool(mic_error_until), shown_status
        )

    def place_controls() -> None:
        """Microphone, text, then send or stop, and last the button that ends the session."""
        y = (BAR_HEIGHT - ACTION_SIZE) / 2
        right = width - EDGE
        end_button.setHidden_(panel.editing)
        action_button.setHidden_(not (panel.editing or current_view.is_busy))
        for part in (end_button, action_button):
            if not part.isHidden():
                right -= ACTION_SIZE
                part.setFrameOrigin_((right, y))
                if part is end_button and not action_button.isHidden():
                    right -= END_GAP
        microphone_button.setFrameOrigin_((EDGE, y))
        left = EDGE + ACTION_SIZE + EDGE
        room = right - EDGE - left
        status_button.setFrame_(((left, y), (room, ACTION_SIZE)))
        # A text field draws at the top of its frame, so the frame is as high as the line.
        line = command_field.cell().cellSize().height
        command_field.setFrame_(((left - 2, (BAR_HEIGHT - line) / 2), (room, line)))

    def remember_position() -> None:
        nonlocal anchor, placed
        screen = panel.screen() or AppKit.NSScreen.mainScreen()
        frame = panel.frame()
        placed = frame.origin.x, frame.origin.y
        anchor = panel_anchor(
            placed,
            (
                (width, BAR_HEIGHT)
                if has_controls
                else (frame.size.width, frame.size.height)
            ),
            visible_frame(screen),
        )

    goal_width = width
    # The width it grows or shrinks from, and since when.
    width_motion: tuple[float, float] | None = None

    def resize_capsule(
        capsule_width: float, target_screen: AppKit.NSScreen | None = None
    ) -> None:
        nonlocal goal_width, width_motion
        workspace = AppKit.NSWorkspace.sharedWorkspace()
        if (
            not panel_visible
            or current_view.confirming
            or mic_error_until
            or target_screen is not None
            or workspace.accessibilityDisplayShouldReduceMotion()
        ):
            width_motion = None
        elif capsule_width != goal_width:
            width_motion = width, time.monotonic()
        else:
            pass
        goal_width = capsule_width
        draw_capsule(width if width_motion else goal_width, target_screen)

    def step_width(now: float) -> None:
        nonlocal width_motion
        if width_motion is None:
            return
        start, started_at = width_motion
        progress = (now - started_at) / WIDTH_SECONDS
        if progress >= 1:
            width_motion = None
        draw_capsule(width_between(start, goal_width, progress))

    def draw_capsule(
        capsule_width: float, target_screen: AppKit.NSScreen | None = None
    ) -> None:
        nonlocal width, placed, last_layout
        actual_origin = panel.frame().origin
        if (actual_origin.x, actual_origin.y) != placed:
            remember_position()
        width = capsule_width
        if has_controls:
            place_controls()
        screen = target_screen or panel.screen() or AppKit.NSScreen.mainScreen()
        screen_frame = visible_frame(screen)
        card_height = 0.0
        if confirmation is not None and current_view.confirming:
            card_height = confirmation.layout(
                current_view.confirmation_action,
                width,
                max(1, screen_frame[3] - BAR_HEIGHT - GAP),
                (
                    "请说“确认”或“取消”"
                    if current_view.chinese
                    else 'Say "confirm" or "cancel"'
                ),
            )
            card.setFrameOrigin_((0, BAR_HEIGHT + GAP))
            card_outline.setFrameSize_((width, card_height))
            card.setHidden_(False)
        elif confirmation is not None and mic_error_until:
            # The capsule has one line, which cuts off what to do about it.
            card_height = confirmation.layout(
                current_view.mic_message,
                width,
                max(1, screen_frame[3] - BAR_HEIGHT - GAP),
                "",
            )
            card.setFrameOrigin_((0, BAR_HEIGHT + GAP))
            card_outline.setFrameSize_((width, card_height))
            card.setHidden_(False)
        else:
            card.setHidden_(True)
        layout = width, card_height, screen_key(screen)
        # State updates must leave a manually parked capsule where the user put it.
        if layout == last_layout:
            return
        last_layout = layout
        placed, size = confirmation_panel_frame(
            anchor, width, card_height, screen_frame
        )
        frame = panel.frame()
        if (frame.origin.x, frame.origin.y) != placed or (
            frame.size.width,
            frame.size.height,
        ) != size:
            panel.setFrame_display_((placed, size), True)
        # AppKit may align fractional coordinates to whole points; this is not a drag.
        actual_origin = panel.frame().origin
        placed = actual_origin.x, actual_origin.y
        bar.setFrameSize_((width, BAR_HEIGHT))
        bar_outline.setFrameSize_((width, BAR_HEIGHT))

    def refresh_action() -> None:
        chinese = current_view.chinese
        connected = current_view.connected
        if panel.editing:
            set_symbol(
                action_button, "arrow.up", "发送" if chinese else "Send", FOREGROUND
            )
            controls.primary_action = controls.finish_editing
        else:
            stop = "停止当前任务（Esc）" if chinese else "Stop the current task (Esc)"
            set_symbol(action_button, "stop.fill", stop, FOREGROUND)
            controls.primary_action = lambda: send_command("stop")
        action_button.setEnabled_(connected)

        color = TEAL if current_view.mic_active else FOREGROUND
        if current_view.mic_pending:
            symbol = "ellipsis"
            description = "正在切换麦克风" if chinese else "Switching the microphone…"
        elif panel.editing:
            symbol = "mic.fill"
            description = "返回语音" if chinese else "Back to speaking"
        elif current_view.mic_active:
            symbol, description = "mic.fill", "静音" if chinese else "Mute"
        else:
            symbol, color = "mic.slash.fill", RED
            description = "取消静音" if chinese else "Unmute"
        set_symbol(microphone_button, symbol, description, color)
        microphone_button.setToolTip_(current_view.mic_message or description)
        if panel.editing:
            # Back to speech, with the microphone on; what was typed stays for the next time.
            controls.microphone_action = return_to_speech
        else:
            controls.microphone_action = lambda: send_command("toggle_mic")
        microphone_button.setEnabled_(
            connected and (panel.editing or not current_view.mic_pending)
        )

    def return_to_speech() -> None:
        end_editing(False)
        if not (current_view.mic_active or current_view.mic_pending):
            send_command("toggle_mic")

    limit_notice_until = 0.0

    def show_status(text: str) -> None:
        nonlocal shown_status
        shown_status = text
        status_button.setAttributedTitle_(attributed_title(text))
        resize_capsule(current_width())

    def refresh_status(now: float | None = None) -> None:
        nonlocal limit_notice_until
        if now is None:
            now = time.monotonic()
        else:
            pass
        chinese = current_view.chinese
        if limit_notice_until and (
            not current_view.connected
            or current_view.confirming
            or now >= limit_notice_until
        ):
            limit_notice_until = 0.0
        else:
            pass
        if limit_notice_until:
            limit_notice = (
                f"输入不能超过 {MAX_TEXT_CHARACTERS} 字"
                if chinese
                else f"Max {MAX_TEXT_CHARACTERS:,} characters"
            )
            show_status(limit_notice)
            status_button.setToolTip_(limit_notice)
            status_button.setAccessibilityLabel_(limit_notice)
            return
        else:
            pass
        if current_view.confirming:
            task_status = "等待确认" if chinese else "Waiting for your confirmation"
        elif current_view.question_id is not None:
            task_status = "等待回复" if chinese else "Waiting for your reply"
        else:
            task_status = current_view.status
        if current_view.phase is Phase.HEARING and not current_view.confirming:
            task_status = "正在听取指令…" if chinese else "Listening to you…"
        elif (
            current_view.phase in (Phase.IDLE, Phase.STOPPED)
            and not current_view.is_busy
            and now >= ended_until
        ):
            task_status = idle_status(current_view)
        else:
            pass
        # A square here would look like a second stop button.
        show_status(task_status.removeprefix("■ "))
        usage = (
            "点击输入指令，拖动背景移动"
            if chinese
            else "Click to type a command, drag the background to move"
        )
        status_button.setToolTip_(
            f"{current_view.confirmation_action or current_view.assistant_text or task_status} · {usage}"
        )
        status_button.setAccessibilityLabel_(
            task_status + ("，点击输入指令" if chinese else ", click to type a command")
        )

    def end_editing(submit: bool) -> None:
        nonlocal editing_question_id, limit_notice_until
        if not panel.editing:
            return
        editor = command_field.currentEditor()
        if submit and editor is not None and editor.hasMarkedText():
            editor.unmarkText()
            return
        panel.editing = False
        text = command_field.stringValue().strip()
        reply_id, editing_question_id = editing_question_id, None
        panel.makeFirstResponder_(None)
        command_field.setHidden_(True)
        status_button.setHidden_(False)
        panel.resignKeyWindow()
        resize_capsule(current_width())
        refresh_action()
        if submit and text and len(text) <= MAX_TEXT_CHARACTERS:
            if limit_notice_until:
                limit_notice_until = 0.0
                refresh_status()
            else:
                pass
            command_field.setStringValue_("")
            if reply_id is not None:
                send_message(
                    {"type": "question_response", "id": reply_id, "text": text}
                )
            else:
                send_message({"type": "bar_text", "text": text})
        else:
            if submit and len(text) > MAX_TEXT_CHARACTERS:
                now = time.monotonic()
                limit_notice_until = now + LIMIT_NOTICE_SECONDS
                refresh_status(now)
            elif limit_notice_until:
                limit_notice_until = 0.0
                refresh_status()
            else:
                pass
            send_command("cancel_compose")

    def begin_editing() -> None:
        nonlocal editing_question_id
        if panel.editing:
            return
        editing_question_id = (
            None if current_view.confirming else current_view.question_id
        )
        if editing_question_id is not None:
            placeholder = "输入回复…" if current_view.chinese else "Type your reply…"
        else:
            placeholder = "输入指令…" if current_view.chinese else "Type a command…"
        command_field.setPlaceholderString_(placeholder)
        send_command("compose")
        panel.editing = True
        resize_capsule(current_width())
        status_button.setHidden_(True)
        command_field.setHidden_(False)
        panel.makeKeyWindow()
        panel.makeFirstResponder_(command_field)
        refresh_action()

    controls.begin_editing = begin_editing
    controls.finish_editing = lambda: end_editing(True)
    controls.cancel_editing = lambda: end_editing(False)
    refresh_action()
    panel_visible = not has_controls
    if panel_visible:
        panel.orderFrontRegardless()
    ack_gate = PointerAckGate(
        panel_is_on_screen,
        lambda ack_id: send_message({"type": "bar_ack", "id": ack_id}),
    )
    ack_gate.set_visible(panel_visible)
    hidden_for_pointer_lock = False
    ack_timer_scheduled = False

    def schedule_ack_flush(timer: AppKit.NSTimer | None = None) -> None:
        nonlocal ack_timer_scheduled
        if timer is not None:
            ack_timer_scheduled = False
        if ack_gate.flush() and not ack_timer_scheduled:
            ack_timer_scheduled = True
            AppKit.NSTimer.scheduledTimerWithTimeInterval_repeats_block_(
                POINTER_HIDE_POLL_SECONDS, False, schedule_ack_flush
            )

    pointer = (
        AgentPointerOverlay(panel.collectionBehavior())
        if "--cursor" in sys.argv
        else None
    )
    subtitle = (
        AgentSubtitleOverlay(panel.collectionBehavior()) if has_controls else None
    )

    def refresh(timer: AppKit.NSTimer) -> None:
        nonlocal panel_visible, hidden_for_pointer_lock, placed, tracked_screen
        nonlocal checked_at, current_view, progress_until, limit_notice_until
        nonlocal assistant_revision, ended_until, mic_error_until
        now = time.monotonic()
        if has_controls and progress_until and now >= progress_until:
            progress_until = 0.0
        else:
            pass
        limit_notice_expired = bool(
            has_controls and limit_notice_until and now >= limit_notice_until
        )
        if limit_notice_expired:
            limit_notice_until = 0.0
        else:
            pass
        ended_expired = bool(ended_until and now >= ended_until)
        if ended_expired:
            ended_until = 0.0
        else:
            pass
        mic_error_expired = bool(mic_error_until and now >= mic_error_until)
        if mic_error_expired:
            mic_error_until = 0.0
        else:
            pass
        step_width(now)

        if now - checked_at >= SCREEN_POLL_SECONDS:
            checked_at = now
            actual_origin = panel.frame().origin
            if (actual_origin.x, actual_origin.y) != placed:
                remember_position()
            screen = screen_in_use()
            if screen is not None and screen_key(screen) != tracked_screen:
                tracked_screen = screen_key(screen)
                if has_controls:
                    resize_capsule(current_width(), screen)
                else:
                    size = panel.frame().size
                    placed = panel_origin(
                        anchor, (size.width, size.height), visible_frame(screen)
                    )
                    panel.setFrameOrigin_(placed)
                    actual_origin = panel.frame().origin
                    placed = actual_origin.x, actual_origin.y
            if pointer is not None:
                pointer.refresh_display()
        got_controls_view = False
        disconnected = False
        while True:
            try:
                view = views.get_nowait()
            except queue.Empty:
                break
            if view is None:
                ack_gate.clear()
                app.terminate_(None)
                return
            if pointer is not None:
                pointer.apply(view)
            if not has_controls:
                card.setHidden_(not view.voice)
                voice.setStringValue_(view.voice)
                status.setStringValue_(view.status)
                status.setTextColor_(
                    text_color(STATUS_TINTS.get(view.phase, FOREGROUND))
                )
                continue

            got_controls_view = True
            if view.mic_message != current_view.mic_message:
                mic_error_until = now + MIC_ERROR_SECONDS if view.mic_message else 0.0
            else:
                pass
            if view.status != current_view.status:
                # How a task ended gives way to what the microphone does.
                if view.status in (READY, "等待指令"):
                    ended_until = 0.0
                elif view.phase is Phase.STOPPED:
                    ended_until = now + STOPPED_SECONDS
                elif view.phase is Phase.IDLE:
                    ended_until = now + PROGRESS_SECONDS
                else:
                    pass
            current_view = view
            if view.assistant_revision != assistant_revision:
                assistant_revision = view.assistant_revision
                progress_until = (
                    now + PROGRESS_SECONDS if view.assistant_kind == "progress" else 0.0
                )
            if view.pointer_ack_id is not None:
                ack_gate.record(view.pointer_ack_id)
            elif view.pointer_lock_id is None:
                ack_gate.clear()
            if not view.connected:
                disconnected = True

        if has_controls and got_controls_view:
            if disconnected:
                limit_notice_until = 0.0
            else:
                pass
            refresh_status(now)
            panel.setIgnoresMouseEvents_(not current_view.interactive)
            should_show = current_view.connected and current_view.interactive
            if should_show != panel_visible:
                panel_visible = should_show
                behavior, hidden_for_pointer_lock = transition_animation_behavior(
                    panel_visible,
                    current_view.pointer_lock_id,
                    current_view.connected,
                    hidden_for_pointer_lock,
                    disconnected,
                )
                panel.setAnimationBehavior_(behavior)
                if panel_visible:
                    panel.orderFrontRegardless()
                else:
                    panel.orderOut_(None)
            elif disconnected or not current_view.connected:
                hidden_for_pointer_lock = False
            ack_gate.set_visible(panel_visible)
            schedule_ack_flush()
            chinese = current_view.chinese
            end_button.setEnabled_(current_view.connected)
            set_symbol(
                end_button,
                "xmark",
                (
                    "结束会话并关闭麦克风"
                    if chinese
                    else "End the session and turn off the microphone"
                ),
                SECONDARY,
            )
            bar_outline.layer().setBorderColor_(
                layer_color(
                    STATUS_TINTS.get(
                        current_view.phase,
                        TEAL if current_view.mic_active else PANEL_EDGE,
                    )
                )
            )
            refresh_action()
            if disconnected:
                end_editing(False)
            else:
                pass
        elif limit_notice_expired or ended_expired or mic_error_expired:
            refresh_status(now)
        else:
            pass

        if pointer is not None:
            pointer.refresh()
        if subtitle is not None:
            message, guidance = "", ""
            chinese = current_view.chinese
            if current_view.connected and not current_view.confirming:
                if current_view.assistant_kind == "question":
                    message = current_view.assistant_text
                    if current_view.mic_active:
                        guidance = (
                            "直接说出答案，或点击输入条回复"
                            if chinese
                            else "Say your answer, or click the bar to type it"
                        )
                    else:
                        guidance = (
                            "点击输入条回复" if chinese else "Click the bar to reply"
                        )
                elif current_view.assistant_kind == "progress" and now < progress_until:
                    message = current_view.assistant_text
            if message:
                frame = panel.frame()
                subtitle.show(
                    message,
                    guidance,
                    (
                        pointer.shown_cursor_point
                        if pointer is not None
                        else current_view.cursor_point
                    ),
                    overflow_hint=(
                        "悬停输入条可查看全文"
                        if chinese
                        else "Hover over the bar to read all of it"
                    ),
                    avoid_frame=(
                        frame.origin.x,
                        frame.origin.y,
                        frame.size.width,
                        frame.size.height,
                    ),
                )
            else:
                subtitle.hide()

    AppKit.NSTimer.scheduledTimerWithTimeInterval_repeats_block_(
        POINTER_POLL_SECONDS if pointer is not None else POLL_SECONDS, True, refresh
    )
    app.run()


if __name__ == "__main__":
    main()
