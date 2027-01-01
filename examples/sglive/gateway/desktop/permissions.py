"""Which permissions macOS gives this process, read without a dialog, a screenshot or an event."""

from __future__ import annotations

import ApplicationServices as AX
import Quartz as Q


def read_permissions() -> dict[str, bool]:
    return {
        "accessibility": bool(AX.AXIsProcessTrusted()),
        "screen_recording": bool(Q.CGPreflightScreenCaptureAccess()),
        "input_monitoring": bool(Q.CGPreflightListenEventAccess()),
    }
