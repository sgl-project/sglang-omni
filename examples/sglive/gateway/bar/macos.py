"""Non-activating macOS session controls, with a pointer lock for model clicks."""

from __future__ import annotations

import json
import math
import os
import queue
import sys
import time
from dataclasses import replace
from typing import Protocol

import AppKit
import objc
import Quartz
from gateway.bar.box import APPEARANCE, TaskBox, is_draggable
from gateway.bar.colors import COLORS, components
from gateway.bar.confirmation import ConfirmationContent
from gateway.bar.fonts import BAR_SCALE, bar_font, bar_points
from gateway.bar.input import LINE_POINTS, TextInput
from gateway.bar.pointer import POLL_SECONDS as POINTER_POLL_SECONDS
from gateway.bar.pointer import (
    AgentPointerOverlay,
    StepLine,
    marker_location,
    user_pointer,
)
from gateway.bar.state import (
    BOX_HEIGHT,
    BOX_WIDTH,
    GLASS_OPACITY,
    INPUT_LINES,
    INPUT_WIDTH,
    MAX_TEXT_CHARACTERS,
    READY,
    TEXT_SIZE,
    BarView,
    Phase,
    Rectangle,
    ReplyTimer,
    box_content,
    held_view,
    is_inside,
    overlap_area,
    panel_anchor,
    panel_origin,
    reply_view,
    start_reading,
)

MARGIN = 12
POLL_SECONDS = 0.05
POINTER_HIDE_POLL_SECONDS = 0.005
# Listing the windows on screen costs more than a redraw, so the screen in use is looked up less often.
SCREEN_POLL_SECONDS = 0.5
OVERLAY_WINDOW_NAME = "SGLive Agent Pointer"
CAPSULE_INK = "#112941"
CAPSULE_TINT = "#cbe3fa"
LARGE_BAR = BAR_SCALE > 1
COMPACT_WIDTH_POINTS = 152 if LARGE_BAR else 96
SPEECH_WIDTH_POINTS = bar_points(244)
COMPACT_HEIGHT_POINTS = bar_points(32)
SPEECH_HEIGHT_POINTS = bar_points(40)
RESIZE_SECONDS = 0.24
CARD_HEIGHT = 54
GAP = 8
WIDTH = bar_points(340)
MAX_COMMAND_WIDTH_POINTS = 956
COMMAND_FONT_POINTS = 17 if LARGE_BAR else 12
BAR_HEIGHT = 64 if LARGE_BAR else 44
ACTION_SIZE = bar_points(28)
STATUS_INSET_POINTS = ACTION_SIZE + bar_points(34)
INPUT_INSET_POINTS = ACTION_SIZE + 38
CLOSE_SIZE = bar_points(18)
CLOSE_OVERHANG = bar_points(7)
ACTION_RIGHT_INSET = CLOSE_SIZE - CLOSE_OVERHANG
DRAG_THRESHOLD_POINTS = 4
LIMIT_NOTICE_SECONDS = 4.0
Frame = tuple[tuple[float, float], tuple[float, float]]


def confirmation_panel_frame(
    anchor: tuple[float, float],
    width: float,
    card_height: float,
    screen_frame: tuple[float, float, float, float],
    growth: float = 0,
) -> Frame:
    """The lower end of the capsule stays in place when a card or its own growth makes the panel higher."""
    base_size = width + CLOSE_OVERHANG, BAR_HEIGHT + CLOSE_OVERHANG
    size = (
        base_size[0],
        (
            max(base_size[1], BAR_HEIGHT + GAP + card_height)
            if card_height
            else base_size[1]
        )
        + growth,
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
        and window.get("kCGWindowName") != OVERLAY_WINDOW_NAME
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
    card: AppKit.NSView | None = None
    drag_start: tuple[float, float] | None = None

    def performWindowDragWithEvent_(self, event: AppKit.NSEvent) -> None:
        self.drag_start = tuple(self.frame().origin)
        objc.super(FloatingPanel, self).performWindowDragWithEvent_(event)

    @objc.python_method
    def is_card_press(self, event: AppKit.NSEvent) -> bool:
        return (
            event.type() == AppKit.NSEventTypeLeftMouseDown
            and self.card is not None
            and is_draggable(self.contentView(), event, self.card)
        )

    def sendEvent_(self, event: AppKit.NSEvent) -> None:
        # Note (Jiaxin Deng): the scrolled text of the card keeps the press to itself.
        if self.is_card_press(event):
            self.performWindowDragWithEvent_(event)
        else:
            objc.super(FloatingPanel, self).sendEvent_(event)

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


class CapsuleView(AppKit.NSView):
    def acceptsFirstMouse_(self, event: AppKit.NSEvent) -> bool:
        return True

    def mouseDown_(self, event: AppKit.NSEvent) -> None:
        self.window().performWindowDragWithEvent_(event)


class FrostView(AppKit.NSVisualEffectView):
    def hitTest_(self, point: AppKit.NSPoint) -> None:
        return None


class BarControls(AppKit.NSObject):
    primary_action: PanelCallback
    dismiss_box: PanelCallback
    begin_editing: PanelCallback
    finish_editing: PanelCallback
    cancel_editing: PanelCallback
    escape_stops = True

    @objc.IBAction
    def beginEditing_(self, sender: ControlButton) -> None:
        self.begin_editing()

    def windowDidResignKey_(self, notification: AppKit.NSNotification) -> None:
        self.cancel_editing()

    @objc.IBAction
    def performAction_(self, sender: ControlButton) -> None:
        self.primary_action()

    @objc.IBAction
    def toggleMic_(self, sender: ControlButton) -> None:
        send_command("toggle_mic")

    @objc.IBAction
    def dismissBox_(self, sender: ControlButton) -> None:
        self.dismiss_box()

    @objc.typedSelector(b"Z@:@:")
    def textView_doCommandBySelector_(
        self, text_view: AppKit.NSTextView, selector: str | bytes
    ) -> bool:
        if selector in ("insertNewline:", b"insertNewline:"):
            self.finish_editing()
            return True
        elif selector in ("cancelOperation:", b"cancelOperation:"):
            if self.escape_stops:
                send_command("stop")
            else:
                pass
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
    # The material alone takes the color of the window behind it, where the text is hard to read.
    dark.layer().setBackgroundColor_(layer_color(COLORS.face, GLASS_OPACITY))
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
    title: str,
    background: str | None,
    control_class: type[ControlButton] = ControlButton,
) -> ControlButton:
    control = control_class.alloc().initWithFrame_(frame)
    control.setTarget_(controls)
    control.setAction_(action)
    control.setButtonType_(AppKit.NSButtonTypeMomentaryPushIn)
    control.setBordered_(False)
    control.setWantsLayer_(True)
    control.layer().setCornerRadius_(10)
    # Note (Jiaxin Deng): a title that wraps loses all but its first line here, without an ellipsis.
    control.cell().setLineBreakMode_(AppKit.NSLineBreakByTruncatingTail)
    style_button(control, title, background)
    return control


def style_button(
    control: ControlButton,
    title: str,
    background: str | None,
    size: float = bar_points(12),
    color: str = COLORS.text,
) -> None:
    """Without a background of its own the button lets the glass show."""
    control.layer().setBackgroundColor_(
        layer_color(background) if background is not None else None
    )
    paragraph = AppKit.NSMutableParagraphStyle.alloc().init()
    paragraph.setLineBreakMode_(AppKit.NSLineBreakByTruncatingTail)
    paragraph.setAlignment_(control.alignment())
    control.setAttributedTitle_(
        AppKit.NSAttributedString.alloc().initWithString_attributes_(
            title,
            {
                AppKit.NSFontAttributeName: bar_font(size / BAR_SCALE, True),
                AppKit.NSForegroundColorAttributeName: text_color(color),
                AppKit.NSParagraphStyleAttributeName: paragraph,
            },
        )
    )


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
    _, _, screen_width, screen_height = visible_frame(start_screen)
    if has_controls:
        width = min(width, screen_width - CLOSE_OVERHANG)
    panel_width = width + CLOSE_OVERHANG if has_controls else width
    panel_height = (
        BAR_HEIGHT + CLOSE_OVERHANG if has_controls else BAR_HEIGHT + GAP + CARD_HEIGHT
    )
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
    last_layout = None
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
    panel.setAppearance_(AppKit.NSAppearance.appearanceNamed_(APPEARANCE))
    small = bar_font(11, True)
    body = bar_font(TEXT_SIZE)
    card = glass(((0, BAR_HEIGHT + GAP), (width, CARD_HEIGHT)), 16)
    card_outline = shape(((0, 0), (width, CARD_HEIGHT)), 16, 1.4)
    card_outline.layer().setBorderColor_(layer_color(COLORS.edge))
    dot = shape(((14, CARD_HEIGHT - 21), (6, 6)), 3)
    dot.layer().setBackgroundColor_(layer_color(COLORS.accent))
    title = label(((26, CARD_HEIGHT - 25), (160, 14)), small)
    title.setStringValue_("LIVE VOICE")
    title.setTextColor_(text_color(COLORS.accent))
    voice = label(((14, 9), (width - 28, 19)), body)
    voice.setTextColor_(text_color(COLORS.text))
    for part in (card_outline, dot, title, voice):
        card.addSubview_(part)
    confirmation = (
        ConfirmationContent(
            card, body, text_color(COLORS.text), text_color(COLORS.secondary)
        )
        if has_controls
        else None
    )
    if has_controls:
        for part in (dot, title, voice):
            part.setHidden_(True)

    bar = CapsuleView.alloc().initWithFrame_(((0, 0), (width, BAR_HEIGHT)))
    bar.setWantsLayer_(True)
    bar.layer().setMasksToBounds_(True)
    bar.layer().setCornerRadius_(BAR_HEIGHT / 2)
    bar.setAppearance_(
        AppKit.NSAppearance.appearanceNamed_(AppKit.NSAppearanceNameVibrantLight)
    )
    frost = FrostView.alloc().initWithFrame_(bar.bounds())
    frost.setMaterial_(AppKit.NSVisualEffectMaterialPopover)
    frost.setBlendingMode_(AppKit.NSVisualEffectBlendingModeBehindWindow)
    frost.setState_(AppKit.NSVisualEffectStateActive)
    frost.setAutoresizingMask_(AppKit.NSViewWidthSizable | AppKit.NSViewHeightSizable)
    bar.addSubview_(frost)
    tint = shape(bar.bounds(), BAR_HEIGHT / 2)
    tint.setAutoresizingMask_(AppKit.NSViewWidthSizable | AppKit.NSViewHeightSizable)
    bar.addSubview_(tint)
    bar_outline = shape(((0, 0), (width, BAR_HEIGHT)), BAR_HEIGHT / 2, 1.0)
    workspace = AppKit.NSWorkspace.sharedWorkspace()

    material: tuple[bool, bool, bool, bool] | None = None

    def refresh_material() -> None:
        nonlocal material
        contrast = workspace.accessibilityDisplayShouldIncreaseContrast()
        opaque = contrast or workspace.accessibilityDisplayShouldReduceTransparency()
        speaking = current_view.phase is Phase.HEARING and current_view.mic_active
        animate = speaking and not workspace.accessibilityDisplayShouldReduceMotion()
        if material == (contrast, opaque, speaking, animate):
            return
        material = contrast, opaque, speaking, animate
        for index, line in enumerate(waveform):
            layer = line.layer()
            layer.removeAnimationForKey_("speech")
            if animate:
                pulse = Quartz.CABasicAnimation.animationWithKeyPath_(
                    "transform.scale.y"
                )
                pulse.setFromValue_(0.45)
                pulse.setToValue_(1.0)
                pulse.setDuration_((0.31, 0.23, 0.36, 0.27)[index])
                pulse.setAutoreverses_(True)
                pulse.setRepeatCount_(float("inf"))
                layer.addAnimation_forKey_(pulse, "speech")
            else:
                pass
        frost.setAlphaValue_(0 if opaque else 0.49)
        color = "#badcfc" if speaking else CAPSULE_TINT
        tint.layer().setBackgroundColor_(layer_color(color, 1 if opaque else 0.61))
        bar_outline.layer().setBorderWidth_(1 if contrast else 0.5)
        bar_outline.layer().setBorderColor_(
            layer_color(
                CAPSULE_INK if contrast else "#ffffff", 0.7 if contrast else 0.24
            )
        )

    bar.addSubview_(bar_outline)
    controls = BarControls.alloc().init()
    status = label(
        ((16, 12), (width - 32, 21)), AppKit.NSFont.systemFontOfSize_(TEXT_SIZE)
    )
    status.setTextColor_(text_color(CAPSULE_INK))
    status_button = button(
        ((12, 8), (width - STATUS_INSET_POINTS, 28)),
        controls,
        "beginEditing:",
        "",
        None,
        control_class=StatusButton,
    )
    status_button.setAlignment_(AppKit.NSTextAlignmentLeft)
    command_button = button(
        ((12, 5), (width - STATUS_INSET_POINTS, 20)),
        controls,
        "beginEditing:",
        "",
        None,
        control_class=StatusButton,
    )
    command_button.setAlignment_(AppKit.NSTextAlignmentLeft)
    # Rounding the corners of a button this low cuts into its first letter.
    for line_button in (status_button, command_button):
        line_button.layer().setCornerRadius_(0)
    command_button.setHidden_(True)
    text_input = TextInput(
        AppKit.NSFont.systemFontOfSize_(bar_points(TEXT_SIZE)),
        text_color(CAPSULE_INK),
        controls,
        lambda: resize_capsule(),
    )
    action_button = button(
        ((width - ACTION_SIZE - ACTION_RIGHT_INSET, 8), (ACTION_SIZE, ACTION_SIZE)),
        controls,
        "performAction:",
        "",
        None,
    )
    action_button.setImagePosition_(AppKit.NSImageOnly)
    action_button.setContentTintColor_(text_color(CAPSULE_INK))
    action_button.layer().setBackgroundColor_(layer_color("#ffffff", 0.22))
    voice_button = button(
        ((0, 0), (bar_points(26), bar_points(26))), controls, "toggleMic:", "", None
    )
    voice_button.setBoundsSize_((26, 26))
    voice_button.setImagePosition_(AppKit.NSImageOnly)
    voice_button.setContentTintColor_(text_color(CAPSULE_INK))
    voice_button.setHidden_(True)
    waveform: list[AppKit.NSView] = []
    for index, height_points in enumerate((5, 10, 13, 7)):
        line = shape(
            ((6 + 4 * index, (26 - height_points) / 2), (1.65, height_points)), 0.825
        )
        line.layer().setBackgroundColor_(layer_color(CAPSULE_INK))
        voice_button.addSubview_(line)
        waveform.append(line)
    bar.addSubview_(voice_button)
    end_button = button(
        (
            (
                width - CLOSE_SIZE + CLOSE_OVERHANG,
                BAR_HEIGHT - CLOSE_SIZE + CLOSE_OVERHANG,
            ),
            (CLOSE_SIZE, CLOSE_SIZE),
        ),
        controls,
        "endSession:",
        "×",
        COLORS.control,
    )
    end_button.layer().setCornerRadius_(CLOSE_SIZE / 2)
    end_button.setHidden_(True)
    for part in (
        status,
        status_button,
        command_button,
        # Under the text, so that a click reaches that.
        text_input.placeholder,
        text_input.scroll_view,
        action_button,
    ):
        bar.addSubview_(part)
    panel.contentView().addSubview_(card)
    panel.contentView().addSubview_(bar)
    panel.contentView().addSubview_(end_button)
    status_button.setHidden_(not has_controls)
    action_button.setHidden_(not has_controls)
    status.setHidden_(has_controls)
    card.setHidden_(True)
    panel.card = card
    panel.setDelegate_(controls)
    current_view = BarView(voice="", status=READY, phase=Phase.IDLE, connected=False)

    refresh_material()
    panel.drag_start = None
    dock: float | None = None
    resize_timer: AppKit.NSTimer | None = None
    destination = width
    dismissed_revision = -1
    reply_timer = ReplyTimer(sys.argv)
    command_text = ""
    bar_offset_points = command_offset = 0.0
    # What the typed text adds to the height of the capsule.
    growth_points = 0.0
    command_font = bar_font(COMMAND_FONT_POINTS / BAR_SCALE, True)
    editing_question_id: int | None = None

    def remember_position() -> None:
        nonlocal anchor, placed
        screen = panel.screen() or AppKit.NSScreen.mainScreen()
        frame = panel.frame()
        placed = frame.origin.x, frame.origin.y
        # Dragging the confirmation also moves the command that will replace it.
        anchor = panel_anchor(
            (placed[0], placed[1] + bar_offset_points - command_offset),
            (
                (
                    width + CLOSE_OVERHANG,
                    command_offset + BAR_HEIGHT + CLOSE_OVERHANG,
                )
                if has_controls
                else (frame.size.width, frame.size.height)
            ),
            visible_frame(screen),
        )

    def place_status() -> None:
        """The state moves up while there is a command to show under it."""
        if destination != WIDTH:
            inset = 8 if width < SPEECH_WIDTH_POINTS else 14
            room = max(
                0,
                width
                - inset
                - bar_points(68 if destination == SPEECH_WIDTH_POINTS else 35),
            )
        else:
            inset, room = (16 if LARGE_BAR else 12), width - STATUS_INSET_POINTS
        height = bar.frame().size.height
        line_height = 28 if LARGE_BAR else 26
        status_button.setFrame_(
            ((inset, 31 if LARGE_BAR else 24), (room, 28 if LARGE_BAR else 15))
            if command_text
            else ((inset, (height - line_height) / 2), (room, line_height))
        )
        command_button.setFrame_(((inset, 5), (room, 25 if LARGE_BAR else 20)))
        command_button.setHidden_(panel.editing or not command_text)

    def dismiss_box() -> None:
        nonlocal dismissed_revision
        dismissed_revision = current_view.assistant_revision

    def resize_capsule(
        target_screen: AppKit.NSScreen | None = None,
        animated_width: float | None = None,
    ) -> None:
        nonlocal resize_timer, destination
        nonlocal placed, last_layout, width, bar_offset_points, command_offset
        nonlocal growth_points
        actual_origin = panel.frame().origin
        if (actual_origin.x, actual_origin.y) != placed:
            remember_position()
        screen = target_screen or panel.screen() or AppKit.NSScreen.mainScreen()
        screen_frame = visible_frame(screen)
        command = "" if panel.editing else current_view.command
        text = AppKit.NSString.stringWithString_(command)
        size_points = text.sizeWithAttributes_(
            {AppKit.NSFontAttributeName: command_font}
        )
        desired_width = (
            min(bar_points(INPUT_WIDTH), text_input.wanted_width()) + INPUT_INSET_POINTS
            if panel.editing
            else math.ceil(size_points.width) + STATUS_INSET_POINTS
        )
        # Preserve a deliberately offscreen position through ordinary status updates.
        simple = (
            screen_frame[0] - 1 <= placed[0]
            and placed[0] + width <= screen_frame[0] + screen_frame[2]
            and not (
                panel.editing
                or command
                or current_view.confirming
                or current_view.notice
                or current_view.question_id is not None
                or limit_notice_until
                or current_view.mic_message
                or current_view.assistant_text
            )
        )
        target = WIDTH
        if (
            simple
            and current_view.phase is Phase.HEARING
            and current_view.brief in ("正在听", "Listening to you")
        ):
            target = SPEECH_WIDTH_POINTS
        elif (
            simple
            and current_view.mic_active
            and current_view.brief in ("正在监听", "Listening", "已停止", "Stopped")
        ):
            target = COMPACT_WIDTH_POINTS
        else:
            pass
        if animated_width is None:
            if resize_timer is not None and target != destination:
                resize_timer.invalidate()
                resize_timer = None
            else:
                pass
            destination = target
            if (
                width <= SPEECH_WIDTH_POINTS
                and target <= SPEECH_WIDTH_POINTS
                and width != target
                and panel.isVisible()
                and target_screen is None
                and panel.drag_start is None
                and not workspace.accessibilityDisplayShouldReduceMotion()
            ):
                if resize_timer is not None:
                    return
                refresh_status()
                start_width = width
                started = time.monotonic()

                def step(timer: AppKit.NSTimer) -> None:
                    nonlocal resize_timer
                    fraction = min(1.0, (time.monotonic() - started) / RESIZE_SECONDS)
                    if (
                        fraction >= 1
                        or not panel.isVisible()
                        or panel.drag_start is not None
                    ):
                        timer.invalidate()
                        resize_timer = None
                        fraction = 1
                    else:
                        pass
                    resize_capsule(
                        animated_width=round(
                            target + (start_width - target) * (1 - fraction) ** 3
                        )
                    )

                resize_timer = (
                    AppKit.NSTimer.scheduledTimerWithTimeInterval_repeats_block_(
                        1 / 60, True, step
                    )
                )
                return
            elif resize_timer is not None:
                resize_timer.invalidate()
                resize_timer = None
            else:
                pass
        else:
            pass
        width = min(
            max(
                animated_width if animated_width is not None else target, desired_width
            ),
            MAX_COMMAND_WIDTH_POINTS,
            screen_frame[2] - CLOSE_OVERHANG,
        )
        if panel.editing:
            half_screen = max(1, int(screen_frame[3] / 2 / LINE_POINTS))
            input_height = text_input.fit(
                max(1, width - INPUT_INSET_POINTS), min(INPUT_LINES, half_screen)
            )
            # On the line of a usual capsule, also when the outer frame stays as it is.
            text_input.move(16, (BAR_HEIGHT - LINE_POINTS) / 2)
            growth_points = input_height - LINE_POINTS
        else:
            growth_points = 0.0
        # A confirmation replaces the command card. Keep the stop button where it was.
        pin = (
            current_view.confirming
            and bool(command)
            and last_layout is not None
            and width == last_layout[0]
            and screen_key(screen) == last_layout[-1]
        )
        bar_bottom = actual_origin.y + bar_offset_points
        bar_offset_points = card_height = 0.0
        if confirmation is not None and current_view.confirming:
            below = bar_bottom - screen_frame[1] - GAP
            above = screen_frame[1] + screen_frame[3] - bar_bottom - BAR_HEIGHT - GAP
            available = (
                max(below, above)
                if pin
                else screen_frame[3] - BAR_HEIGHT - growth_points - GAP
            )
            card_height = confirmation.layout(
                current_view.confirmation_action,
                width,
                max(1, available),
                (
                    "请说“确认”或“取消”"
                    if current_view.chinese
                    else 'Say "confirm" or "cancel"'
                ),
            )
            if pin and below > above:
                bar_offset_points = card_height + GAP
            else:
                pass
        elif (
            confirmation is not None
            and command
            and (desired_width > width or len(command.splitlines()) > 1)
        ):
            card_height = confirmation.layout(
                command,
                width,
                min(
                    BOX_HEIGHT,
                    max(1, (screen_frame[3] - BAR_HEIGHT - GAP - CLOSE_OVERHANG) // 2),
                ),
                "",
                first_character=len(command) - 1,
            )
            bar_offset_points = card_height + GAP
        else:
            pass
        if not current_view.confirming:
            command_offset = bar_offset_points
        else:
            pass
        card.setHidden_(not card_height)
        if card_height:
            card.setFrameOrigin_(
                (0, 0 if bar_offset_points else BAR_HEIGHT + growth_points + GAP)
            )
            card_outline.setFrameSize_((width, card_height))
        else:
            pass
        if animated_width is None:
            refresh_status()
        else:
            pass
        layout = (
            width,
            card_height,
            bool(bar_offset_points),
            growth_points,
            screen_key(screen),
        )
        # State updates must leave a manually parked capsule where the user put it.
        if layout == last_layout:
            return
        last_layout = layout
        if pin:
            size = (
                width + CLOSE_OVERHANG,
                BAR_HEIGHT
                + GAP
                + card_height
                + (CLOSE_OVERHANG if bar_offset_points else 0),
            )
            placed = actual_origin.x, bar_bottom - bar_offset_points
        elif bar_offset_points:
            size = (
                width + CLOSE_OVERHANG,
                bar_offset_points + BAR_HEIGHT + CLOSE_OVERHANG,
            )
            placed = panel_origin(anchor, size, screen_frame)
        else:
            placed, size = confirmation_panel_frame(
                anchor, width, card_height, screen_frame, growth_points
            )
        if dock is not None and not pin:
            room = max(0, screen_frame[2] - size[0])
            inset = min(MARGIN, room / 2)
            placed = screen_frame[0] + inset + dock * (room - 2 * inset), placed[1]
        else:
            pass
        frame = panel.frame()
        if (frame.origin.x, frame.origin.y) != placed or (
            frame.size.width,
            frame.size.height,
        ) != size:
            panel.setFrame_display_((placed, size), True)
        # AppKit may align fractional coordinates to whole points; this is not a drag.
        actual_origin = panel.frame().origin
        placed = actual_origin.x, actual_origin.y
        blend = min(
            1,
            max(
                0,
                (width - COMPACT_WIDTH_POINTS)
                / (SPEECH_WIDTH_POINTS - COMPACT_WIDTH_POINTS),
            ),
        )
        height = (
            COMPACT_HEIGHT_POINTS
            + (SPEECH_HEIGHT_POINTS - COMPACT_HEIGHT_POINTS) * blend
            if destination != WIDTH
            else BAR_HEIGHT
        )
        side = bar_points(22) + 2 * blend if destination != WIDTH else ACTION_SIZE
        bar.setFrame_(
            (
                (0, bar_offset_points + (BAR_HEIGHT - height) / 2),
                (width, height + growth_points),
            )
        )
        bar_outline.setFrameSize_((width, height + growth_points))
        for part in (bar, bar_outline, tint):
            part.layer().setCornerRadius_(height / 2)
        place_status()
        right = width - side - ACTION_RIGHT_INSET
        action_button.setFrame_(((right, (height - side) / 2), (side, side)))
        action_button.layer().setCornerRadius_(side / 2)
        voice_button.setFrameOrigin_(
            (right - bar_points(31), (height - bar_points(26)) / 2)
        )
        voice_button.setHidden_(destination != SPEECH_WIDTH_POINTS or blend < 0.9)
        end_button.setFrameOrigin_(
            (
                width - CLOSE_SIZE + CLOSE_OVERHANG,
                bar_offset_points
                + BAR_HEIGHT
                + growth_points
                - CLOSE_SIZE
                + CLOSE_OVERHANG,
            )
        )

    def refresh_action() -> None:
        chinese = current_view.chinese
        stop_keys = current_view.stop_keys
        controls.escape_stops = stop_keys == "Esc"
        active = current_view.question_id is not None or current_view.phase in (
            Phase.WORKING,
            Phase.CONFIRMING,
            Phase.HEARING,
            Phase.DICTATING,
            Phase.PAUSED,
        )
        if panel.editing:
            symbol, description = "arrow.up", "发送指令" if chinese else "Send"
            controls.primary_action = controls.finish_editing
            enabled = current_view.connected
        elif current_view.is_paused:
            symbol = "play.fill"
            description = "继续当前任务" if chinese else "Go on with the task"
            controls.primary_action = lambda: send_command("resume")
            enabled = current_view.connected
        elif current_view.can_pause:
            symbol = "pause.fill"
            description = "暂停当前任务" if chinese else "Pause the current task"
            controls.primary_action = lambda: send_command("pause")
            enabled = current_view.connected
        elif active:
            symbol = "stop.fill"
            description = "停止当前任务" if chinese else "Stop the current task"
            if stop_keys:
                description += f"（{stop_keys}）" if chinese else f" ({stop_keys})"
            else:
                pass
            controls.primary_action = lambda: send_command("stop")
            enabled = current_view.connected
        elif current_view.mic_pending:
            symbol = "ellipsis"
            description = "正在切换麦克风" if chinese else "Switching the microphone…"
            controls.primary_action = lambda: send_command("toggle_mic")
            enabled = False
        elif current_view.mic_active:
            symbol = "mic.fill"
            description = "停止监听" if chinese else "Stop listening"
            controls.primary_action = lambda: send_command("toggle_mic")
            enabled = current_view.connected
        else:
            symbol = "mic.slash.fill"
            description = "开启麦克风" if chinese else "Turn on the microphone"
            controls.primary_action = lambda: send_command("toggle_mic")
            enabled = current_view.connected
        image = AppKit.NSImage.imageWithSystemSymbolName_accessibilityDescription_(
            symbol, description
        )
        mic_label = (
            ("静音" if chinese else "Mute")
            if current_view.mic_active
            else ("开启麦克风" if chinese else "Unmute")
        )
        voice_button.setEnabled_(
            current_view.connected and not current_view.mic_pending
        )
        for line in waveform:
            line.setHidden_(not current_view.mic_active)
        voice_button.setToolTip_(mic_label)
        voice_button.setAccessibilityLabel_(mic_label)
        voice_button.setImage_(
            None
            if current_view.mic_active
            else AppKit.NSImage.imageWithSystemSymbolName_accessibilityDescription_(
                "mic.slash", mic_label
            )
        )
        if destination != WIDTH or BAR_SCALE > 1:
            symbol_size = 13 if destination == WIDTH else 9 if active else 10.5
            config = (
                AppKit.NSImageSymbolConfiguration.configurationWithPointSize_weight_(
                    symbol_size * BAR_SCALE, AppKit.NSFontWeightMedium
                )
            )
            image = image.imageWithSymbolConfiguration_(config)
        else:
            pass
        action_button.setImage_(image)
        action_button.setToolTip_(current_view.mic_message or description)
        action_button.setAccessibilityLabel_(description)
        action_button.setEnabled_(enabled)

    limit_notice_until = 0.0

    def refresh_status(now: float | None = None) -> None:
        nonlocal limit_notice_until, command_text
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
        # A long command has the card under the capsule, unless a confirmation is there.
        is_in_card = bool(bar_offset_points) and not current_view.confirming
        command_text = "" if is_in_card else current_view.command
        style_button(
            command_button, command_text, None, COMMAND_FONT_POINTS, CAPSULE_INK
        )
        if LARGE_BAR:
            brief_font, brief_color = 20, CAPSULE_INK
        elif command_text:
            brief_font, brief_color = 11, "#304d69"
        else:
            brief_font = 11 if destination == COMPACT_WIDTH_POINTS else 12
            brief_color = CAPSULE_INK
        place_status()
        if limit_notice_until:
            limit_notice = (
                f"输入不能超过 {MAX_TEXT_CHARACTERS} 字"
                if chinese
                else f"Max {MAX_TEXT_CHARACTERS:,} characters"
            )
            style_button(status_button, limit_notice, None, brief_font, brief_color)
            status_button.setToolTip_(limit_notice)
            status_button.setAccessibilityLabel_(limit_notice)
            return
        else:
            pass
        brief, command = current_view.brief, current_view.command
        if destination == SPEECH_WIDTH_POINTS:
            brief = "说话或输入" if chinese else "Speak or type"
        else:
            pass
        style_button(status_button, brief, None, brief_font, brief_color)
        usage = (
            "点击输入指令，拖动背景移动"
            if chinese
            else "Click to type a command, drag the background to move"
        )
        status_button.setToolTip_(
            f"{current_view.confirmation_action or current_view.notice or current_view.assistant_text or brief} · {usage}"
        )
        status_button.setAccessibilityLabel_(
            (f"{command} · {brief}" if command else brief)
            + ("，点击输入指令" if chinese else ", click to type a command")
        )

    def end_editing(submit: bool) -> None:
        nonlocal editing_question_id, limit_notice_until
        if not panel.editing:
            return
        if submit and text_input.view.hasMarkedText():
            text_input.view.unmarkText()
            return
        panel.editing = False
        text = text_input.text().strip()
        reply_id, editing_question_id = editing_question_id, None
        panel.makeFirstResponder_(None)
        text_input.close()
        status_button.setHidden_(False)
        panel.resignKeyWindow()
        resize_capsule()
        refresh_action()
        if submit and text and len(text) <= MAX_TEXT_CHARACTERS:
            if limit_notice_until:
                limit_notice_until = 0.0
                refresh_status()
            else:
                pass
            text_input.clear()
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
                resize_capsule()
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
        send_command("compose")
        panel.editing = True
        resize_capsule()
        status_button.setHidden_(True)
        text_input.open(placeholder)
        panel.makeKeyWindow()
        panel.makeFirstResponder_(text_input.view)
        refresh_action()

    controls.dismiss_box = dismiss_box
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

    def make_box(is_free: bool) -> TaskBox:
        box_glass = glass(((0, 0), (BOX_WIDTH, BOX_HEIGHT)), 16)
        close_box_button = button(
            ((0, 0), (CLOSE_SIZE, CLOSE_SIZE)),
            controls,
            "dismissBox:",
            "×",
            COLORS.control,
        )
        close_box_button.layer().setCornerRadius_(CLOSE_SIZE / 2)
        box_glass.layer().setBorderWidth_(0.5)
        box_glass.layer().setBorderColor_(layer_color(COLORS.edge))
        return TaskBox(
            panel.collectionBehavior(),
            box_glass,
            close_box_button,
            ConfirmationContent(
                box_glass, body, text_color(COLORS.text), text_color(COLORS.secondary)
            ),
            None if is_free else panel,
        )

    if has_controls:
        task_box = make_box(False)
        reply_box = make_box(True)
        step_line = StepLine(panel.collectionBehavior())
    else:
        task_box = reply_box = step_line = None

    def reply_screen() -> Rectangle:
        """The usable part of the display that an open reply is on now."""
        mark = reply_box.display_mark()

        def overlap(screen: AppKit.NSScreen) -> float:
            origin, size = screen.frame().origin, screen.frame().size
            return overlap_area(mark, (origin.x, origin.y, size.width, size.height))

        own_screen = max(AppKit.NSScreen.screens(), key=overlap, default=None)
        return visible_frame(own_screen) if own_screen else reply_box.screen

    def shown_frames(*boxes: TaskBox) -> tuple[Rectangle, ...]:
        return tuple((*box.placed[0], *box.placed[1]) for box in boxes if box.is_shown)

    def is_reading() -> bool:
        """Whether the pointer is at a box."""
        pointer = AppKit.NSEvent.mouseLocation()
        return any(
            box.drag is not None or is_inside((pointer.x, pointer.y), frame)
            for box in (task_box, reply_box)
            for frame in shown_frames(box)
        )

    def refresh(timer: AppKit.NSTimer) -> None:
        nonlocal panel_visible, hidden_for_pointer_lock, placed, tracked_screen
        nonlocal checked_at, current_view, limit_notice_until, anchor, dock, last_layout
        now = time.monotonic()
        limit_notice_expired = bool(
            has_controls and limit_notice_until and now >= limit_notice_until
        )
        if limit_notice_expired:
            limit_notice_until = 0.0
        else:
            pass
        if has_controls:
            hovered = bool(
                panel.isVisible()
                and AppKit.NSMouseInRect(
                    AppKit.NSEvent.mouseLocation(), panel.frame(), False
                )
            )
            end_button.setHidden_(not hovered)

        if (
            has_controls
            and panel.drag_start is not None
            and not AppKit.NSEvent.pressedMouseButtons() & 1
        ):
            start = panel.drag_start
            panel.drag_start = None
            remember_position()
            if math.dist(start, placed) >= DRAG_THRESHOLD_POINTS:
                screen = panel.screen() or AppKit.NSScreen.mainScreen()
                room = max(1, visible_frame(screen)[3] - BAR_HEIGHT - CLOSE_OVERHANG)
                x, y = anchor
                if min(y, 1 - y) * room <= min(2 * BAR_HEIGHT, room * 0.22):
                    dock = 0.0 if x < 1 / 3 else 1.0 if x > 2 / 3 else 0.5
                    margin = min(0.5, MARGIN / room)
                    anchor = dock, margin if y < 0.5 else 1 - margin
                    last_layout = None
                    resize_capsule(screen)
                else:
                    dock = None
            else:
                pass
        else:
            pass
        if panel.drag_start is None and now - checked_at >= SCREEN_POLL_SECONDS:
            refresh_material()
            checked_at = now
            actual_origin = panel.frame().origin
            if (actual_origin.x, actual_origin.y) != placed:
                remember_position()
            screen = screen_in_use()
            if screen is not None and screen_key(screen) != tracked_screen:
                tracked_screen = screen_key(screen)
                if has_controls:
                    resize_capsule(screen)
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
                    text_color(
                        {Phase.CONFIRMING: "#784508", Phase.FAILED: "#9a2534"}.get(
                            view.phase, CAPSULE_INK
                        )
                    )
                )
                continue

            got_controls_view = True
            current_view = view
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
            resize_capsule()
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
            for box in (task_box, reply_box):
                box.close_button.setToolTip_("关闭" if chinese else "Close")
                box.close_button.setAccessibilityLabel_(
                    "关闭进展和回复" if chinese else "Close the progress and the reply"
                )
            end_button.setEnabled_(current_view.connected)
            end_button.setToolTip_("结束会话" if chinese else "End session")
            end_button.setAccessibilityLabel_(
                "结束会话并关闭麦克风"
                if chinese
                else "End the session and turn off the microphone"
            )
            refresh_material()
            refresh_action()
            if disconnected:
                end_editing(False)
            else:
                pass
        elif limit_notice_expired:
            resize_capsule()
        else:
            pass

        if pointer is not None:
            pointer.refresh()
        if task_box is not None:
            frame = panel.frame()
            capsule = (
                frame.origin.x,
                frame.origin.y,
                # Without the room the window keeps for the end button.
                frame.size.width - CLOSE_OVERHANG,
                bar_offset_points + BAR_HEIGHT + growth_points,
            )
            if reply_timer.is_over(current_view, now, is_reading):
                dismiss_box()
            else:
                pass
            is_question = current_view.question_id is not None
            is_open = current_view.interactive and (
                is_question or current_view.assistant_revision != dismissed_revision
            )
            # Note (Jiaxin Deng): hiding the window under the pointer would end the drag.
            view = held_view(
                current_view,
                task_box.is_in_hand(),
                reply_box.placed[0] if reply_box.is_in_hand() else None,
            )
            reply = reply_view(view) if is_open else None
            place = None
            if reply is not None:
                place = marker_location(view.reply_point, True)
                if (
                    place is None and reply.box_id == reply_box.box_id
                ) or not reply_box.follows(
                    reply.box_id, place[0] if place is not None else (0, 0)
                ):
                    # Once open it stays, even when the display it opened on is gone.
                    place = None, reply_screen()
                elif place is None:
                    # The display it belongs to is gone, so it goes over the capsule.
                    view = replace(view, reply_point=None)
                else:
                    pass
            else:
                pass
            content = box_content(view) if is_open else None
            if content is not None:
                task_box.show(
                    content,
                    current_view.assistant_revision,
                    not is_question,
                    capsule,
                    visible_frame(panel.screen() or AppKit.NSScreen.mainScreen()),
                )
            else:
                task_box.hide()
            reply_content = box_content(reply) if place is not None else None
            if reply_content is not None:
                point, reply_area = place
                reply_box.show(
                    reply_content,
                    reply.assistant_revision,
                    not is_question,
                    capsule,
                    reply_area,
                    point,
                    shown_frames(task_box),
                    reply.box_id,
                )
            else:
                reply_box.hide()
            if not current_view.has_acted:
                step_point = user_pointer() if current_view.step else None
            elif pointer is not None:
                step_point = pointer.shown_cursor_point
            else:
                step_point = current_view.cursor_point
            step_line.show(
                current_view.step,
                step_point,
                capsule,
                shown_frames(task_box, reply_box),
            )

    AppKit.NSTimer.scheduledTimerWithTimeInterval_repeats_block_(
        POINTER_POLL_SECONDS if pointer is not None else POLL_SECONDS, True, refresh
    )
    app.run()


if __name__ == "__main__":
    main()
