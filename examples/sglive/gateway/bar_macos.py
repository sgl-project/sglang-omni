"""Non-activating macOS session controls, with a pointer lock for model clicks."""

from __future__ import annotations

import json
import queue
import sys
import time
from typing import Protocol

import AppKit
import objc
import Quartz
from gateway.bar import Phase, panel_anchor, panel_origin, start_reading

MARGIN = 12
POLL_SECONDS = 0.05
# Listing the windows on screen costs more than a redraw, so the screen in use is looked up less often.
SCREEN_POLL_SECONDS = 0.5
# The material alone turns light gray over a bright window, where the colored text is hard to read.
GLASS_OPACITY = 0.95
PANEL_GLASS = "#222527"
PANEL_EDGE = "#414649"
FOREGROUND = "#edf0f2"
SECONDARY = "#a6afb5"
TEAL = "#46d5bd"
CONTROL_BACKGROUND = "#33383b"
STATUS_TINTS = {
    Phase.CONFIRMING: "#f1c479",
    Phase.FAILED: "#f3a5ab",
}
CARD_HEIGHT = 54
GAP = 8
WIDTH = 358
BAR_HEIGHT = 44
MIC_WIDTH = 32
BUTTON_WIDTH = 28
DETAILS_WIDTH = 26
GRIP_WIDTH = 16
BUTTON_GAP = 4
Frame = tuple[tuple[float, float], tuple[float, float]]


class PanelCallback(Protocol):
    def __call__(self) -> None:
        pass


class FloatingPanel(AppKit.NSPanel):
    editing = False

    def canBecomeKeyWindow(self) -> bool:
        return self.editing

    def canBecomeMainWindow(self) -> bool:
        return False


class DragGrip(AppKit.NSView):
    on_dragged: PanelCallback

    def acceptsFirstMouse_(self, event: AppKit.NSEvent) -> bool:
        return True

    def hitTest_(self, point: AppKit.NSPoint) -> AppKit.NSView | None:
        if objc.super(DragGrip, self).hitTest_(point) is not None:
            return self
        return None

    def mouseDown_(self, event: AppKit.NSEvent) -> None:
        self.window().performWindowDragWithEvent_(event)
        self.on_dragged()


class ControlButton(AppKit.NSButton):
    def acceptsFirstMouse_(self, event: AppKit.NSEvent) -> bool:
        return True


class BarControls(AppKit.NSObject):
    toggle_details: PanelCallback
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
    def toggleDetails_(self, sender: ControlButton) -> None:
        self.toggle_details()

    @objc.IBAction
    def toggleMic_(self, sender: ControlButton) -> None:
        send_command("toggle_mic")

    @objc.IBAction
    def stopTask_(self, sender: ControlButton) -> None:
        send_command("stop")

    @objc.IBAction
    def endSession_(self, sender: ControlButton) -> None:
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
    view = AppKit.NSView.alloc().initWithFrame_(frame)
    view.setWantsLayer_(True)
    view.layer().setCornerRadius_(radius)
    view.layer().setBorderWidth_(border)
    return view


def glass(frame: Frame, radius: float) -> AppKit.NSVisualEffectView:
    view = AppKit.NSVisualEffectView.alloc().initWithFrame_(frame)
    view.setMaterial_(AppKit.NSVisualEffectMaterialHUDWindow)
    view.setBlendingMode_(AppKit.NSVisualEffectBlendingModeBehindWindow)
    view.setState_(AppKit.NSVisualEffectStateActive)
    view.setWantsLayer_(True)
    view.layer().setCornerRadius_(radius)
    view.layer().setMasksToBounds_(True)
    dark = shape(((0, 0), frame[1]), radius)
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
    frame: Frame, controls: BarControls, action: str, title: str, background: str
) -> ControlButton:
    control = ControlButton.alloc().initWithFrame_(frame)
    control.setTarget_(controls)
    control.setAction_(action)
    control.setButtonType_(AppKit.NSButtonTypeMomentaryPushIn)
    control.setBordered_(False)
    control.setWantsLayer_(True)
    control.layer().setCornerRadius_(10)
    style_button(control, title, background)
    return control


def style_button(control: ControlButton, title: str, background: str) -> None:
    control.layer().setBackgroundColor_(layer_color(background))
    control.setAttributedTitle_(
        AppKit.NSAttributedString.alloc().initWithString_attributes_(
            title,
            {
                AppKit.NSFontAttributeName: AppKit.NSFont.systemFontOfSize_weight_(
                    12, AppKit.NSFontWeightMedium
                ),
                AppKit.NSForegroundColorAttributeName: text_color(FOREGROUND),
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
    views = start_reading(chinese=has_controls)
    _, _, _, screen_height = visible_frame(start_screen)
    details_expanded = not has_controls
    expanded_height = BAR_HEIGHT + GAP + CARD_HEIGHT
    initial_height = expanded_height if details_expanded else BAR_HEIGHT
    anchor = (0.5, min(1.0, MARGIN / max(1, screen_height - initial_height)))
    placed = panel_origin(anchor, (width, initial_height), visible_frame(start_screen))
    tracked_screen = screen_key(start_screen)
    checked_at = time.monotonic()
    panel = FloatingPanel.alloc().initWithContentRect_styleMask_backing_defer_(
        (placed, (width, initial_height)),
        AppKit.NSWindowStyleMaskBorderless | AppKit.NSWindowStyleMaskNonactivatingPanel,
        AppKit.NSBackingStoreBuffered,
        False,
    )
    panel.setLevel_(AppKit.NSStatusWindowLevel)
    panel.setCollectionBehavior_(
        AppKit.NSWindowCollectionBehaviorCanJoinAllSpaces
        | AppKit.NSWindowCollectionBehaviorFullScreenAuxiliary
        | AppKit.NSWindowCollectionBehaviorStationary
        | AppKit.NSWindowCollectionBehaviorIgnoresCycle
    )
    # The session is hidden until the controller connects. Pointer locks temporarily return clicks to the underlying app.
    panel.setIgnoresMouseEvents_(True)
    panel.setMovableByWindowBackground_(True)
    panel.setBecomesKeyOnlyIfNeeded_(True)
    panel.setHidesOnDeactivate_(False)
    panel.setOpaque_(False)
    panel.setBackgroundColor_(AppKit.NSColor.clearColor())
    panel.setHasShadow_(False)
    # The glass is dark whatever the system appearance is, so its text is always the light one.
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
    title.setStringValue_("实时字幕" if has_controls else "LIVE VOICE")
    title.setTextColor_(text_color(TEAL))
    voice = label(((14, 9), (width - 28, 19)), body)
    voice.setTextColor_(text_color(FOREGROUND))
    for part in (card_outline, dot, title, voice):
        card.addSubview_(part)

    bar = glass(((0, 0), (width, BAR_HEIGHT)), BAR_HEIGHT / 2)
    bar_outline = shape(((0, 0), (width, BAR_HEIGHT)), BAR_HEIGHT / 2, 1.0)
    bar_outline.layer().setBorderColor_(layer_color(PANEL_EDGE))
    bar.addSubview_(bar_outline)
    controls = BarControls.alloc().init()
    mic_button = button(
        ((8, 7), (MIC_WIDTH, 30)), controls, "toggleMic:", "○", CONTROL_BACKGROUND
    )
    mic_button.setToolTip_("开始或停止语音监听")
    bar.addSubview_(mic_button)

    right_column = width - GRIP_WIDTH - 7
    close_x = right_column - BUTTON_GAP - DETAILS_WIDTH
    details_x = close_x - BUTTON_GAP - DETAILS_WIDTH
    stop_x = details_x - BUTTON_GAP - BUTTON_WIDTH
    task_x = MIC_WIDTH + 17 if has_controls else 16
    task_width = stop_x - task_x - 5 if has_controls else width - 32
    status = label(((task_x, 12), (task_width, 21)), body)
    status.setTextColor_(text_color(FOREGROUND))
    status_button = button(
        ((task_x - 4, 7), (task_width + 6, 30)),
        controls,
        "beginEditing:",
        "等待指令",
        PANEL_GLASS,
    )
    status_button.setAlignment_(AppKit.NSTextAlignmentLeft)
    status_button.setToolTip_("点击输入文字指令")
    command_field = AppKit.NSTextField.alloc().initWithFrame_(
        ((task_x, 9), (task_width, 26))
    )
    command_field.setFont_(body)
    command_field.setPlaceholderString_("输入指令，回车发送")
    command_field.setBezeled_(False)
    command_field.setDrawsBackground_(False)
    command_field.setTextColor_(text_color(FOREGROUND))
    command_field.setTarget_(controls)
    command_field.setAction_("submitText:")
    command_field.cell().setSendsActionOnEndEditing_(False)
    command_field.setHidden_(True)
    stop_button = button(
        ((stop_x, 8), (BUTTON_WIDTH, 28)),
        controls,
        "stopTask:",
        "■",
        CONTROL_BACKGROUND,
    )
    stop_button.setToolTip_("停止当前任务（Esc）")
    stop_button.setAccessibilityLabel_("停止当前任务")
    end_button = button(
        ((close_x, 8), (DETAILS_WIDTH, 28)),
        controls,
        "endSession:",
        "×",
        CONTROL_BACKGROUND,
    )
    end_button.setToolTip_("结束会话并关闭麦克风")
    end_button.setAccessibilityLabel_("结束会话")
    end_button.setHidden_(True)
    details_button = button(
        ((details_x, 8), (DETAILS_WIDTH, 28)),
        controls,
        "toggleDetails:",
        "⌄",
        CONTROL_BACKGROUND,
    )
    details_button.setToolTip_("显示或收起实时字幕")
    details_button.setAccessibilityLabel_("实时字幕")
    details_button.setHidden_(True)
    for part in (
        status,
        status_button,
        command_field,
        stop_button,
        end_button,
        details_button,
    ):
        bar.addSubview_(part)
    status_button.setHidden_(not has_controls)
    status.setHidden_(has_controls)
    stop_button.setHidden_(True)
    panel.setDelegate_(controls)

    def end_editing(submit: bool) -> None:
        if not panel.editing:
            return
        panel.editing = False
        text = command_field.stringValue().strip()
        panel.makeFirstResponder_(None)
        command_field.setHidden_(True)
        status_button.setHidden_(False)
        panel.resignKeyWindow()
        if submit and text:
            command_field.setStringValue_("")
            send_message({"type": "bar_text", "text": text})
        else:
            send_command("cancel_compose")

    def begin_editing() -> None:
        if panel.editing:
            return
        send_command("compose")
        panel.editing = True
        status_button.setHidden_(True)
        command_field.setHidden_(False)
        panel.makeKeyWindow()
        panel.makeFirstResponder_(command_field)

    controls.begin_editing = begin_editing
    controls.finish_editing = lambda: end_editing(True)
    controls.cancel_editing = lambda: end_editing(False)

    grip = DragGrip.alloc().initWithFrame_(
        ((right_column, (BAR_HEIGHT - 32) / 2), (GRIP_WIDTH, 32))
    )
    grip.setToolTip_("拖动以移动控制条")
    grip.setAccessibilityLabel_("拖动 SGLive 控制条")
    for column in range(2):
        for row in range(3):
            dot = shape(((5 + column * 6, 8 + row * 6), (3, 3)), 1.5)
            dot.layer().setBackgroundColor_(layer_color(SECONDARY))
            grip.addSubview_(dot)
    bar.addSubview_(grip)
    panel.contentView().addSubview_(card)
    panel.contentView().addSubview_(bar)
    card.setHidden_(True)
    if has_controls:
        voice.setStringValue_("等待语音输入…")
    if not has_controls:
        for control in (mic_button, stop_button, end_button, details_button, grip):
            control.setHidden_(True)

    def remember_position() -> None:
        nonlocal anchor, placed
        screen = panel.screen() or AppKit.NSScreen.mainScreen()
        frame = panel.frame()
        placed = frame.origin.x, frame.origin.y
        anchor = panel_anchor(
            placed,
            (frame.size.width, frame.size.height),
            visible_frame(screen),
        )

    def toggle_details() -> None:
        nonlocal details_expanded
        details_expanded = not details_expanded
        card.setHidden_(not details_expanded)
        style_button(
            details_button, "⌃" if details_expanded else "⌄", CONTROL_BACKGROUND
        )
        screen = panel.screen() or AppKit.NSScreen.mainScreen()
        frame = panel.frame()
        left, bottom, screen_width, height = visible_frame(screen)
        panel_height = expanded_height if details_expanded else BAR_HEIGHT
        # When expanding at an edge, keep the whole bar within the visible screen.
        origin = (
            max(left, min(frame.origin.x, left + screen_width - width)),
            max(bottom, min(frame.origin.y, bottom + height - panel_height)),
        )
        panel.setFrame_display_((origin, (width, panel_height)), True)
        remember_position()

    grip.on_dragged = remember_position
    controls.toggle_details = toggle_details

    panel_visible = not has_controls
    if panel_visible:
        panel.orderFrontRegardless()

    def refresh(timer: AppKit.NSTimer) -> None:
        nonlocal panel_visible, placed, tracked_screen, checked_at
        now = time.monotonic()
        if has_controls:
            hovered = bool(
                panel.isVisible()
                and AppKit.NSMouseInRect(
                    AppKit.NSEvent.mouseLocation(), panel.frame(), False
                )
            )
            end_button.setHidden_(not hovered)
            details_button.setHidden_(not hovered and not details_expanded)

        if now - checked_at >= SCREEN_POLL_SECONDS:
            checked_at = now
            actual_origin = panel.frame().origin
            if (actual_origin.x, actual_origin.y) != placed:
                remember_position()
            screen = screen_in_use()
            if screen is not None and screen_key(screen) != tracked_screen:
                tracked_screen = screen_key(screen)
                size = panel.frame().size
                placed = panel_origin(
                    anchor, (size.width, size.height), visible_frame(screen)
                )
                panel.setFrameOrigin_(placed)
        while True:
            try:
                view = views.get_nowait()
            except queue.Empty:
                break
            if view is None:
                app.terminate_(None)
                return
            if not has_controls:
                card.setHidden_(not view.voice)
                voice.setStringValue_(view.voice)
                status.setStringValue_(view.status)
                status.setTextColor_(
                    text_color(STATUS_TINTS.get(view.phase, FOREGROUND))
                )
                continue

            panel.setIgnoresMouseEvents_(not view.interactive)
            should_show = view.connected and view.interactive
            if should_show != panel_visible:
                panel_visible = should_show
                if panel_visible:
                    panel.orderFrontRegardless()
                else:
                    panel.orderOut_(None)

            if view.pointer_ack_id is not None:
                send_message({"type": "bar_ack", "id": view.pointer_ack_id})

            mic_button.setEnabled_(view.connected and not view.mic_pending)
            if view.mic_pending:
                mic_action = "…"
                mic_background = CONTROL_BACKGROUND
                mic_text = "正在确认麦克风状态"
            elif view.mic_active:
                mic_text = "麦克风已开启，点击静音"
                mic_action = "●"
                mic_background = "#27584e"
            else:
                mic_text = "麦克风已关闭，点击监听"
                mic_action = "○"
                mic_background = CONTROL_BACKGROUND
            mic_button.setToolTip_(view.mic_message or mic_text)
            style_button(mic_button, mic_action, mic_background)
            for control in (stop_button, end_button, details_button):
                control.setEnabled_(view.connected)
            grip.setAlphaValue_(1.0 if view.interactive else 0.4)
            voice.setStringValue_(view.voice or "等待语音输入…")
            task_status = view.status
            if view.phase is Phase.HEARING:
                task_status = "正在听取指令…"
            elif view.phase is Phase.IDLE and view.mic_message and not view.mic_active:
                task_status = view.mic_message
            if view.phase is Phase.IDLE and view.mic_active and task_status == "等待指令":
                task_status = "正在监听"
            active = view.phase in (
                Phase.WORKING,
                Phase.CONFIRMING,
                Phase.HEARING,
                Phase.DICTATING,
            )
            stop_button.setHidden_(not active)
            style_button(status_button, task_status, PANEL_GLASS)
            status_button.setToolTip_(f"{task_status} · 点击输入文字指令")
            status_button.setAccessibilityLabel_(task_status + "，点击输入指令")
            bar_outline.layer().setBorderColor_(
                layer_color(
                    STATUS_TINTS.get(
                        view.phase, TEAL if view.mic_active else PANEL_EDGE
                    )
                )
            )
            if not view.connected:
                end_editing(False)

    AppKit.NSTimer.scheduledTimerWithTimeInterval_repeats_block_(
        POLL_SECONDS, True, refresh
    )
    app.run()


if __name__ == "__main__":
    main()
