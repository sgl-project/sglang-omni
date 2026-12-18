"""The status bar of desktop mode on macOS: glass above every window that takes no click and no focus."""

from __future__ import annotations

import os
import queue
import time

import AppKit
import Quartz
from gateway.bar import (
    BAR_HEIGHT,
    CARD_HEIGHT,
    CIRCLE,
    GAP,
    GLASS,
    PHASE_COLORS,
    PILL_HEIGHT,
    PILL_WIDTH,
    VOICE_COLOR,
    VOICE_TITLE,
    WAVE_BAR_GAP,
    WAVE_BAR_WIDTH,
    WAVE_WEIGHTS,
    WIDTH,
    Phase,
    start_reading,
    wave_heights,
)

MARGIN = 12
POLL_SECONDS = 0.05
# Listing the windows on screen costs more than a redraw, so the screen in use is looked up less often.
SCREEN_POLL_SECONDS = 0.5
# Seconds a finished request stays in view; 0 keeps the bar up for the whole session.
HIDE_AFTER_SECONDS = float(os.environ.get("STATUS_BAR_HIDE_SECONDS", "6"))
# The material alone turns light gray over a bright window, where the colored text is hard to read.
GLASS_OPACITY = float(os.environ.get("STATUS_BAR_OPACITY", "0.5"))
# The capsule and the card shrink to their text, down to these widths, so a short status covers little of the screen.
MIN_BAR_WIDTH, MIN_CARD_WIDTH = PILL_WIDTH + 60, 160
Frame = tuple[tuple[float, float], tuple[float, float]]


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
    dark.setAutoresizingMask_(AppKit.NSViewWidthSizable)
    dark.layer().setBackgroundColor_(layer_color(GLASS, GLASS_OPACITY))
    view.addSubview_(dark)
    return view


def label(frame: Frame, font: AppKit.NSFont) -> AppKit.NSTextField:
    field = AppKit.NSTextField.labelWithString_("")
    field.setFrame_(frame)
    field.setFont_(font)
    field.setLineBreakMode_(AppKit.NSLineBreakByTruncatingTail)
    return field


def text_width(text: str, font: AppKit.NSFont) -> float:
    attributes = {AppKit.NSFontAttributeName: font}
    return (
        AppKit.NSAttributedString.alloc()
        .initWithString_attributes_(text, attributes)
        .size()
        .width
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


def main() -> None:
    views = start_reading()
    app = AppKit.NSApplication.sharedApplication()
    # An accessory application has no Dock icon and never becomes the foreground application the executor acts on.
    app.setActivationPolicy_(AppKit.NSApplicationActivationPolicyAccessory)

    def bar_origin(screen: AppKit.NSScreen) -> tuple[float, float]:
        # The visible frame leaves out the Dock, so the bar sits just above it.
        visible = screen.visibleFrame()
        return (
            visible.origin.x + (visible.size.width - WIDTH) / 2,
            visible.origin.y + MARGIN,
        )

    placed = bar_origin(screen_in_use() or AppKit.NSScreen.mainScreen())
    checked_at = time.monotonic()
    panel = AppKit.NSPanel.alloc().initWithContentRect_styleMask_backing_defer_(
        (placed, (WIDTH, BAR_HEIGHT + GAP + CARD_HEIGHT)),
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
    # Clicks fall through to the window below, so the bar never takes the focus from the application being operated.
    panel.setIgnoresMouseEvents_(True)
    panel.setHidesOnDeactivate_(False)
    panel.setOpaque_(False)
    panel.setBackgroundColor_(AppKit.NSColor.clearColor())
    panel.setHasShadow_(False)
    # The glass is dark whatever the system appearance is, so its text is always the light one.
    panel.setAppearance_(
        AppKit.NSAppearance.appearanceNamed_(AppKit.NSAppearanceNameVibrantDark)
    )
    small = AppKit.NSFont.monospacedSystemFontOfSize_weight_(
        10, AppKit.NSFontWeightBold
    )
    body = AppKit.NSFont.systemFontOfSize_(13.5)

    card = glass(((0, BAR_HEIGHT + GAP), (WIDTH, CARD_HEIGHT)), 16)
    card_outline = shape(((0, 0), (WIDTH, CARD_HEIGHT)), 16, 1.4)
    card_outline.setAutoresizingMask_(AppKit.NSViewWidthSizable)
    card_outline.layer().setBorderColor_(layer_color(VOICE_COLOR, 0.72))
    dot = shape(((14, CARD_HEIGHT - 21), (6, 6)), 3)
    dot.layer().setBackgroundColor_(layer_color(VOICE_COLOR))
    title = label(((26, CARD_HEIGHT - 25), (160, 14)), small)
    title.setStringValue_(VOICE_TITLE)
    title.setTextColor_(text_color(VOICE_COLOR))
    voice = label(((14, 9), (WIDTH - 28, 19)), body)
    voice.setTextColor_(AppKit.NSColor.secondaryLabelColor())
    voice.setAutoresizingMask_(AppKit.NSViewWidthSizable)
    for part in (card_outline, dot, title, voice):
        card.addSubview_(part)

    bar = glass(((0, 0), (WIDTH, BAR_HEIGHT)), BAR_HEIGHT / 2)
    bar_outline = shape(((0, 0), (WIDTH, BAR_HEIGHT)), BAR_HEIGHT / 2, 1.5)
    bar_outline.setAutoresizingMask_(AppKit.NSViewWidthSizable)
    pill = shape(
        ((7, (BAR_HEIGHT - PILL_HEIGHT) / 2), (PILL_WIDTH, PILL_HEIGHT)),
        PILL_HEIGHT / 2,
        1.2,
    )
    circle = shape(((3, 3), (CIRCLE, CIRCLE)), CIRCLE / 2)
    waves = [shape(((0, 0), (0, 0)), WAVE_BAR_WIDTH / 2) for _ in WAVE_WEIGHTS]
    for wave in waves:
        circle.addSubview_(wave)
    wave_left = (
        CIRCLE - len(waves) * WAVE_BAR_WIDTH - (len(waves) - 1) * WAVE_BAR_GAP
    ) / 2
    phase_label = label(
        ((CIRCLE + 10, (PILL_HEIGHT - 14) / 2), (PILL_WIDTH - CIRCLE - 16, 14)), small
    )
    pill.addSubview_(circle)
    pill.addSubview_(phase_label)
    status = label(
        ((PILL_WIDTH + 19, (BAR_HEIGHT - 19) / 2), (WIDTH - PILL_WIDTH - 37, 19)), body
    )
    status.setTextColor_(AppKit.NSColor.labelColor())
    status.setAutoresizingMask_(AppKit.NSViewWidthSizable)
    for part in (bar_outline, pill, status):
        bar.addSubview_(part)
    panel.contentView().addSubview_(card)
    panel.contentView().addSubview_(bar)
    phase = Phase.IDLE
    shown_at = time.monotonic()

    def fit(
        view: AppKit.NSView, width: float, least: float, y: float, height: float
    ) -> None:
        # The panel keeps its full width and lets clicks through, so a narrower piece is centered in it.
        width = min(WIDTH, max(least, round(width)))
        view.setFrame_((((WIDTH - width) / 2, y), (width, height)))

    fit(bar, MIN_BAR_WIDTH, MIN_BAR_WIDTH, 0, BAR_HEIGHT)
    fit(card, MIN_CARD_WIDTH, MIN_CARD_WIDTH, BAR_HEIGHT + GAP, CARD_HEIGHT)

    def refresh(timer: AppKit.NSTimer) -> None:
        nonlocal phase, placed, checked_at, shown_at
        now = time.monotonic()
        if now - checked_at >= SCREEN_POLL_SECONDS:
            checked_at = now
            screen = screen_in_use()
            if screen is not None and bar_origin(screen) != placed:
                placed = bar_origin(screen)
                panel.setFrameOrigin_(placed)
        while True:
            try:
                view = views.get_nowait()
            except queue.Empty:
                break
            if view is None:
                app.terminate_(None)
                return
            phase, tint = view.phase, PHASE_COLORS[view.phase]
            shown_at = now
            panel.orderFrontRegardless()
            card.setHidden_(not view.voice)
            voice.setStringValue_(view.voice)
            status.setStringValue_(view.status)
            fit(
                bar,
                PILL_WIDTH + 37 + text_width(view.status, body),
                MIN_BAR_WIDTH,
                0,
                BAR_HEIGHT,
            )
            fit(
                card,
                28
                + max(
                    text_width(view.voice, body), text_width(VOICE_TITLE, small) + 12
                ),
                MIN_CARD_WIDTH,
                BAR_HEIGHT + GAP,
                CARD_HEIGHT,
            )
            phase_label.setStringValue_(phase.value)
            phase_label.setTextColor_(text_color(tint))
            bar_outline.layer().setBorderColor_(layer_color(tint, 0.72))
            pill.layer().setBorderColor_(layer_color(tint, 0.72))
            pill.layer().setBackgroundColor_(layer_color(tint, 0.15))
            circle.layer().setBackgroundColor_(layer_color(tint, 0.18))
            for wave in waves:
                wave.layer().setBackgroundColor_(layer_color(tint))
        if (
            HIDE_AFTER_SECONDS
            and phase is Phase.IDLE
            and now - shown_at > HIDE_AFTER_SECONDS
            and panel.isVisible()
        ):
            panel.orderOut_(None)
        for index, height in enumerate(wave_heights(phase, now)):
            waves[index].setFrame_(
                (
                    (
                        wave_left + index * (WAVE_BAR_WIDTH + WAVE_BAR_GAP),
                        (CIRCLE - height) / 2,
                    ),
                    (WAVE_BAR_WIDTH, height),
                )
            )

    AppKit.NSTimer.scheduledTimerWithTimeInterval_repeats_block_(
        POLL_SECONDS, True, refresh
    )
    panel.orderFrontRegardless()
    app.run()


if __name__ == "__main__":
    main()
