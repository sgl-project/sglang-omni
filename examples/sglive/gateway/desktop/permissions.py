"""Which permissions macOS gives this process, read without a dialog, a screenshot or an event."""

from __future__ import annotations

from playwright.async_api import Error as PlaywrightError

# SCStreamErrorUserDeclined of ScreenCaptureKit.
SCREEN_DECLINED = -3801


def read_permissions() -> dict[str, bool]:
    import ApplicationServices as AX
    import Quartz as Q

    return {
        "accessibility": bool(AX.AXIsProcessTrusted()),
        "screen_recording": bool(Q.CGPreflightScreenCaptureAccess()),
        "input_monitoring": bool(Q.CGPreflightListenEventAccess()),
    }


def control_error(permissions: dict[str, bool]) -> PlaywrightError:
    """Why SGLive cannot see the input of the user or work in an app any more."""
    if all(permissions.values()):
        return PlaywrightError("Input monitoring stopped, though it is allowed")
    else:
        return PlaywrightError("Lost desktop control permission or input monitoring")


def capture_error(error: object) -> PlaywrightError:
    """The error of ScreenCaptureKit, which also knows of a permission that this process still reads as given."""
    if hasattr(error, "code") and error.code() == SCREEN_DECLINED:
        return PlaywrightError("Lost desktop control permission: screen recording")
    else:
        return PlaywrightError(f"Screen capture failed: {error}")
