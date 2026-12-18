"""The status bar of desktop mode on macOS: a panel above every window that takes no click and no focus."""

from __future__ import annotations

import queue

import AppKit
from gateway.bar import (
    BACKGROUND,
    LABEL,
    PHASE_COLORS,
    STATUS_LABEL,
    TEXT,
    VOICE_LABEL,
    start_reading,
)

WIDTH, HEIGHT = 760, 60
MARGIN = 12
LABEL_WIDTH = 40
ROW_HEIGHT = 20
POLL_SECONDS = 0.05


def color(hex_color: str, alpha: float = 1.0) -> AppKit.NSColor:
    red, green, blue = (int(hex_color[i : i + 2], 16) / 255 for i in (1, 3, 5))
    return AppKit.NSColor.colorWithSRGBRed_green_blue_alpha_(red, green, blue, alpha)


def label(text: str, x: float, y: float, width: float) -> AppKit.NSTextField:
    field = AppKit.NSTextField.labelWithString_(text)
    field.setFrame_(((x, y), (width, ROW_HEIGHT)))
    field.setFont_(AppKit.NSFont.systemFontOfSize_(14))
    field.setTextColor_(color(TEXT))
    field.setLineBreakMode_(AppKit.NSLineBreakByTruncatingTail)
    return field


def main() -> None:
    views = start_reading()
    app = AppKit.NSApplication.sharedApplication()
    # An accessory application has no Dock icon and never becomes the foreground application the executor acts on.
    app.setActivationPolicy_(AppKit.NSApplicationActivationPolicyAccessory)
    # The visible frame leaves out the Dock, so the bar sits just above it.
    visible = AppKit.NSScreen.mainScreen().visibleFrame()
    panel = AppKit.NSPanel.alloc().initWithContentRect_styleMask_backing_defer_(
        (
            (
                visible.origin.x + (visible.size.width - WIDTH) / 2,
                visible.origin.y + MARGIN,
            ),
            (WIDTH, HEIGHT),
        ),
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
    content = panel.contentView()
    content.setWantsLayer_(True)
    content.layer().setCornerRadius_(14)
    content.layer().setBackgroundColor_(color(BACKGROUND, 0.9).CGColor())
    text_x = MARGIN + LABEL_WIDTH
    text_width = WIDTH - text_x - MARGIN
    voice_label = label(VOICE_LABEL, MARGIN, 32, LABEL_WIDTH)
    voice_label.setTextColor_(color(LABEL))
    status_label = label(STATUS_LABEL, MARGIN, 8, LABEL_WIDTH)
    voice = label("", text_x, 32, text_width)
    status = label("", text_x, 8, text_width)
    for field in (voice_label, status_label, voice, status):
        content.addSubview_(field)

    def refresh(timer: AppKit.NSTimer) -> None:
        while True:
            try:
                view = views.get_nowait()
            except queue.Empty:
                return
            if view is None:
                app.terminate_(None)
                return
            voice.setStringValue_(view.voice)
            status.setStringValue_(view.status)
            status_label.setTextColor_(color(PHASE_COLORS[view.phase]))

    AppKit.NSTimer.scheduledTimerWithTimeInterval_repeats_block_(
        POLL_SECONDS, True, refresh
    )
    panel.orderFrontRegardless()
    app.run()


if __name__ == "__main__":
    main()
