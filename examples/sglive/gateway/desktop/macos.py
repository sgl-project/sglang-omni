"""The foreground macOS display and its controls, behind --desktop."""

from __future__ import annotations

import asyncio
import re
import time
import unicodedata
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Sequence
from concurrent.futures import Future
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path
from types import EllipsisType
from typing import Protocol

import AppKit
import ApplicationServices as AX
import CoreMedia as CM
import objc
import Quartz as Q
import ScreenCaptureKit as SC
from gateway.bar.state import BarProcess
from gateway.desktop import accessibility as ax
from gateway.desktop.beside_user import wait_beside_user
from gateway.desktop.macos_app_lookup import (
    APP_LOOKUP_TIMEOUT_S,
    find_app_by_display_name,
)
from gateway.desktop.macos_input import (
    DELIVERY,
    FAST_HOLD_S,
    FAST_HOVER_S,
    NATIVE_DISPATCH,
    PAGE_HOLD_S,
    Delivery,
    InputMonitor,
    click,
    delivers_to_windows,
    drag,
    hold,
    hover,
    is_system_shortcut,
    keypress,
    mark_dispatch,
    modifier_flags,
    scroll,
    type_characters,
    type_keys,
    user_holds_button,
    window_frames,
    windows_at,
)
from gateway.desktop.macos_volume import set_muted, set_volume
from gateway.desktop.observation import NativeCapture
from gateway.desktop.page_answer import (
    PAGE_HANG_S,
    ClickedPage,
    focus_web_pages,
    page_answers,
)
from gateway.desktop.screen_stream import STREAM_FPS, ScreenStream
from gateway.desktop.system_prompts import SYSTEM_PROMPT_MESSAGE, system_asks
from gateway.desktop.window_list import describe_windows
from gateway.executor.actions import (
    DELETE,
    LEAVES,
    LOSSES,
    PLAN,
    contextual_risk,
    is_checkout,
    is_generic,
    is_harmless_button,
    one_word,
    opens_only,
    presses_enter,
    presses_focused,
    risky_control,
    shortcut_tokens,
)
from gateway.executor.browser import (
    NativeObservationInvalidated,
    UserActed,
    check_hold_time,
)
from gateway.executor.checks import Unanswered, is_bar_field, listed_at
from gateway.executor.requests import TURN
from gateway.executor.screen import ScreenSample
from gateway.executor.settings_risk import SECURITY, SETTINGS_APP, changes_security
from gateway.executor.targets import CHINESE_ROLES
from PIL import Image
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import TimeoutError as PlaywrightTimeoutError

APP_IDS = {
    "textedit": "com.apple.TextEdit",
    "finder": "com.apple.finder",
    "calculator": "com.apple.calculator",
    "safari": "com.apple.Safari",
    "notes": "com.apple.Notes",
    "preview": "com.apple.Preview",
    "chrome": "com.google.Chrome",
}
IPHONE_MIRRORING = "com.apple.ScreenContinuity"
IMAGE_WIDTH = 1280
CAPTURE_TRIES = 3
APP_OPEN_TIMEOUT_S = 8
APP_FRONT_TIMEOUT_S = 4
# Note (Jiaxin Deng): an app that the user switches to may take this long to come to the front.
USER_SWITCH_S = 1
# The same waits as the Windows backend: a screenshot or a click right after an action would meet the old screen.
SETTLE_S = 0.4
KEY_SETTLE_S = 0.12
# Keys that can open or close something; any other single key (a game's number or arrow) settles fast.
SLOW_KEYS = ("enter", "return", "numpadenter", "tab", "escape", "esc")
# Keyboard keys that activate a control or delete content on a hanging Chromium page; arrows, Escape and Command shortcuts pass through.
WAIT_KEYS = frozenset(
    (
        "enter",
        "return",
        "numpadenter",
        "space",
        " ",
        "tab",
        "backspace",
        "delete",
        "forwarddelete",
    )
)
COMMAND_MODIFIERS = frozenset(("cmd", "command", "meta"))
# Note (Jiaxin Deng): Chromium shows text set through accessibility in its address bar but does not take it as
# input, so Return opens nothing; a paste goes through its own editing path.
# How long a cancelled paste keeps its text on the clipboard for a Command+V still in flight.
PASTE_GRACE_S = 0.5
# Nothing confirms a paste into an app that hides its focus, and a slow app would paste the restored clipboard.
UNSEEN_PASTE_GRACE_S = 2
# The time from a click to the text typed there includes a look at the screen and one reply of the model.
TYPING_TARGET_S = 10
# Letters stay out: outside a text field an app takes them as shortcuts. A space would press the focused button.
ARITHMETIC = re.compile(r"[0-9+\-*/.=()]+")
COMMIT_BUTTON = re.compile(
    r"approve|allow|accept|authorize|confirm|apply|grant|merge|overwrite|discard|clear|unsubscribe|reset|install|save|share|upload|deploy|commit|destroy|"
    r"批准|同意|接受|授[权權]|允[许許]|保存|覆[盖蓋]|合并|合併|取消|安装|安裝|上[传傳]|分享|部署|[销銷][毁毀]",
    re.IGNORECASE,
)
CHROMIUM_PREFIXES = (
    "com.google.chrome",
    "com.microsoft.edgemac",
    "com.brave.browser",
    "company.thebrowser.browser",
    "org.chromium.chromium",
)
# Chromium builds a page's accessibility tree about 2 s after it is asked.
PAGE_WAIT_S = 3
# Long enough for the gateway to read a stop that is already in its socket.
READ_STOP_S = 0.001
USER_ELSEWHERE_MESSAGE = (
    "The user is working in another app, and this cannot be done behind it, so nothing was done. "
    "Do it another way, or ask the user to bring this app to the front"
)
# The fields that had the focus lately; an approval reads the focus again before the text is typed.
FOCUSED_FIELDS = 8


TARGET_ROLE_MAP = {
    "button": {"button", "link", "menu", "tab", "item"},
    "link": {"link"},
    "checkbox": {"checkbox"},
    "radio": {"radio"},
    "dropdown": {"dropdown"},
    "field": {"field", "text"},
    "input": {"field", "text"},
    "textbox": {"field", "text"},
    "textarea": {"text", "field"},
    "menu": {"menu"},
    "tab": {"tab", "tabs"},
}
TARGET_ROLE_MAP |= {word: TARGET_ROLE_MAP[role] for word, role in CHINESE_ROLES.items()}
CHINESE_ROLE_SUFFIX = re.compile(rf"({'|'.join(CHINESE_ROLES)})(?=\W*$)")
ROLE_SUFFIX = re.compile(rf"(.*?)\s*\b({'|'.join(TARGET_ROLE_MAP)})\W*")
CONTROL_WORD = re.compile(r"[a-z0-9]+|[\u4e00-\u9fff]+")
# These can be all that tells two controls apart, as in C# and C++ or A+ and A-. The hyphen of Sign-in is not one.
CONTROL_SYMBOL = re.compile(r"[+#<>]|(?<!\w)-|-(?!\w)")
# A symbol that stands alone at either end is often an icon, as in + New and Next >.
EDGE_SYMBOL = re.compile(r"^[+#<>-]+ | [+#<>-]+$")
DASHES = str.maketrans("\u2212\u2013\u2014", "---")
# NFKC would spell the trademark and service marks out as letters.
MARKS = str.maketrans("", "", "\u2122\u2120")


def comparable_name(name: str) -> str:
    """Fold case, spaces, full-width forms and the kinds of dash, and keep every other symbol."""
    folded = unicodedata.normalize("NFKC", name.translate(MARKS)).translate(DASHES)
    return " ".join(folded.split()).casefold()


def compatible_symbols(first: str, second: str) -> bool:
    """Whether two names have the same symbols, or one has none or only an icon more."""
    symbols, other = CONTROL_SYMBOL.findall(first), CONTROL_SYMBOL.findall(second)
    return (
        not symbols
        or not other
        or symbols == other
        or first == EDGE_SYMBOL.sub("", second)
        or second == EDGE_SYMBOL.sub("", first)
    )


def parse_target_name(name: str) -> tuple[str, str | None, set[str] | None]:
    """Return the literal name plus optional (described name, compatible roles) for a trailing role word."""
    literal = name.removeprefix("the ")
    normalized = (
        literal.replace("radio button", "radio")
        .replace("text box", "textbox")
        .replace("text area", "textarea")
    )
    described = ROLE_SUFFIX.fullmatch(CHINESE_ROLE_SUFFIX.sub(r" \1", normalized))
    if described and described[1]:
        return literal, described[1], TARGET_ROLE_MAP[described[2]]
    else:
        return literal, None, None


def matching_controls(name: str, controls: Sequence[dict]) -> list[dict]:
    """Prefer a literal control name before interpreting a trailing role word."""
    name = comparable_name(name)
    if not name:
        return []
    exact = [entry for entry in controls if comparable_name(entry["name"]) == name]
    if exact:
        return exact
    literal, described, roles = parse_target_name(name)
    for wanted, wanted_roles in ((literal, None), (described, roles)):
        if wanted is None:
            continue
        words = CONTROL_WORD.findall(wanted)
        same_name = []
        same_words = []
        for entry in controls:
            if wanted_roles and entry["role"] not in wanted_roles:
                continue
            listed = comparable_name(entry["name"])
            if listed == wanted:
                same_name.append(entry)
            elif (
                words
                and CONTROL_WORD.findall(listed) == words
                and compatible_symbols(wanted, listed)
            ):
                same_words.append(entry)
            else:
                pass
        if same_name or same_words:
            return same_name or same_words
    return []


@dataclass(frozen=True)
class Target:
    pid: int
    window: int
    bounds: ax.Rectangle
    display_id: int
    display: ax.Rectangle
    generation: int

    @property
    def size(self) -> tuple[float, float]:
        left, top, right, bottom = self.display
        return right - left, bottom - top

    @property
    def image_size(self) -> tuple[int, int]:
        width, height = self.size
        return IMAGE_WIDTH, round(IMAGE_WIDTH * height / width)

    def point(self, x: int, y: int) -> tuple[float, float]:
        if not (0 <= x <= 1000 and 0 <= y <= 1000):
            raise PlaywrightError("Click outside the captured display")
        left, top, right, bottom = self.display
        width, height = self.size
        return min(right - 1, left + x * width / 1000), min(
            bottom - 1, top + y * height / 1000
        )

    def contains(self, point: tuple[float, float]) -> bool:
        left, top, right, bottom = self.display
        x, y = point
        return left <= x < right and top <= y < bottom

    def image_point(self, point: tuple[float, float]) -> tuple[float, float]:
        """Map a global desktop point to the corresponding screenshot pixel."""
        left, top, _, _ = self.display
        width, height = self.size
        image_width, image_height = self.image_size
        return (
            (point[0] - left) / width * image_width,
            (point[1] - top) / height * image_height,
        )


def on_grid(action: dict) -> bool:
    axes = ("x", "y", "to_x", "to_y") if action["action"] == "drag" else ("x", "y")
    return all(0 <= action[name] <= 1000 for name in axes if name in action)


def display_for_window(window: ax.Rectangle, displays: dict[int, ax.Rectangle]) -> int:
    x1, y1, x2, y2 = window

    def area(display_id: int) -> float:
        left, top, right, bottom = displays[display_id]
        return max(0, min(right, x2) - max(left, x1)) * max(
            0, min(bottom, y2) - max(top, y1)
        )

    return max(displays, key=area)


def overlaps(a: ax.Rectangle, b: ax.Rectangle) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def front_window(
    windows: list[dict],
    pid: int,
    focused: ax.Rectangle | None,
    displays: Iterable[ax.Rectangle] = (),
) -> tuple[int, ax.Rectangle]:
    """The app's window at its focused window's bounds, else its frontmost normal window."""
    # Note (Suning Zhao): Chrome's address bar suggestions are a window of their own above the page, so the
    # frontmost window changed with every typed URL and the next step was skipped as a window change.
    candidates = []
    raised = []
    for item in windows:
        if item["kCGWindowOwnerPID"] == pid:
            rect = item["kCGWindowBounds"]
            x, y = rect["X"], rect["Y"]
            bounds = (x, y, x + rect["Width"], y + rect["Height"])
            if bounds[2] > bounds[0] and bounds[3] > bounds[1]:
                (candidates if item["kCGWindowLayer"] == 0 else raised).append(
                    (item["kCGWindowNumber"], bounds)
                )
    if not candidates:
        # Note (Jiaxin Deng): an alert is above the normal windows, and an app can show nothing else. Steam keeps a
        # focused 1x1 window far off every display, which is not one to follow.
        candidates = [
            window
            for window in raised
            if window[1] == focused
            and any(overlaps(focused, display) for display in displays)
        ]
    return next(
        (candidate for candidate in candidates if candidate[1] == focused),
        candidates[0] if candidates else (0, (0, 0, 0, 0)),
    )


def on_screen_windows() -> list[dict]:
    return Q.CGWindowListCopyWindowInfo(
        Q.kCGWindowListOptionOnScreenOnly | Q.kCGWindowListExcludeDesktopElements,
        Q.kCGNullWindowID,
    )


def has_window(pid: int, windows: list[dict]) -> bool:
    return any(
        window["kCGWindowOwnerPID"] == pid and window["kCGWindowLayer"] == 0
        for window in windows
    )


def active_displays() -> dict[int, ax.Rectangle]:
    error, ids, _ = Q.CGGetActiveDisplayList(32, None, None)
    if error or not ids:
        raise PlaywrightError("No active display")
    displays = {}
    for display_id in ids:
        rect = Q.CGDisplayBounds(display_id)
        x, y = rect.origin
        displays[display_id] = x, y, x + rect.size.width, y + rect.size.height
    return displays


class NativeSample(ScreenSample):
    """Keep the acquired image until a consumer needs JPEG or comparison pixels."""

    def __init__(self, image, acquired_at: float, quality: int, timestamp_kind: str):
        self.image = image
        self.acquired_at = acquired_at
        self.quality = quality
        self.timestamp_kind = timestamp_kind

    @cached_property
    def comparison_image(self) -> Image.Image:
        width = Q.CGImageGetWidth(self.image)
        height = Q.CGImageGetHeight(self.image)
        context = Q.CGBitmapContextCreate(
            None,
            width,
            height,
            8,
            width * 4,
            Q.CGColorSpaceCreateDeviceRGB(),
            Q.kCGImageAlphaPremultipliedLast | Q.kCGBitmapByteOrder32Big,
        )
        Q.CGContextDrawImage(context, ((0, 0), (width, height)), self.image)
        raw = Q.CGBitmapContextGetData(context).as_buffer(width * height * 4)
        return Image.frombytes("RGBA", (width, height), bytes(raw)).convert("RGB")

    @cached_property
    def gray_image(self) -> Image.Image:
        return self.comparison_image.convert("L")

    def same_image(self, other: ScreenSample) -> bool:
        if (
            self is other
            or isinstance(other, NativeSample)
            and self.image is other.image
        ):
            return True
        if isinstance(other, NativeSample):
            a, b = self.comparison_image, other.comparison_image
            return a.size == b.size and a.tobytes() == b.tobytes()
        return False

    def encode(self) -> bytes:
        started = time.monotonic()
        output = AppKit.NSMutableData.data()
        encoder = Q.CGImageDestinationCreateWithData(output, "public.jpeg", 1, None)
        Q.CGImageDestinationAddImage(
            encoder,
            self.image,
            {Q.kCGImageDestinationLossyCompressionQuality: self.quality / 100},
        )
        if not Q.CGImageDestinationFinalize(encoder):
            raise PlaywrightError("JPEG encoding failed")
        self.encoding_ms = (time.monotonic() - started) * 1000
        return bytes(output)

    @cached_property
    def data(self) -> bytes:
        encoded = self.encode()
        turn = TURN.get()
        if turn is not None:
            try:
                asyncio.get_running_loop().create_task(
                    turn.emit(
                        {
                            "type": "capture_timing",
                            "encoding_ms": self.encoding_ms,
                            "encoding_count": 1,
                        }
                    )
                )
            except RuntimeError:
                pass
        return encoded

    @cached_property
    def pacing_thumbnail(self) -> Image.Image:
        width, height = 128, 80
        context = Q.CGBitmapContextCreate(
            None,
            width,
            height,
            8,
            width * 4,
            Q.CGColorSpaceCreateDeviceRGB(),
            Q.kCGImageAlphaPremultipliedLast | Q.kCGBitmapByteOrder32Big,
        )
        Q.CGContextDrawImage(context, ((0, 0), (width, height)), self.image)
        raw = Q.CGBitmapContextGetData(context).as_buffer(width * height * 4)
        return Image.frombytes("RGBA", (width, height), bytes(raw)).convert("RGB")

    @cached_property
    def thumbnail(self) -> Image.Image:
        return self.pacing_thumbnail.convert("L")

    def inherit_features_from(self, source):
        if source is self:
            return self
        if isinstance(source, NativeSample) and self.image is source.image:
            for name in ("thumbnail", "pacing_thumbnail"):
                if name in vars(source) and name not in vars(self):
                    vars(self)[name] = vars(source)[name]
        return self


def screenshot(
    target: Target,
    quality: int,
    *,
    hidden_process_id: int | None,
    only_process_id: int | None = None,
    timeout: float = 0,
    stream: ScreenStream | None = None,
    not_before: float = 0,
    timings: dict[str, float] | None = None,
    deadline: float | None = None,
    generation: int | None = None,
    sample: bool = False,
):
    deadline = (
        deadline
        if deadline is not None
        else time.monotonic() + (timeout / 1000 if timeout else 2)
    )
    generation = (
        stream.generation if stream is not None and generation is None else generation
    )
    started = time.monotonic()

    def wait(result, until=deadline):
        try:
            return result.result(timeout=max(0, until - time.monotonic()))
        except TimeoutError as exc:
            raise PlaywrightTimeoutError("Screen capture timed out") from exc

    def discover(until):
        content_result = Future()
        SC.SCShareableContent.getShareableContentExcludingDesktopWindows_onScreenWindowsOnly_completionHandler_(
            True,
            True,
            lambda content, error: content_result.set_result((content, error)),
        )
        content, error = wait(content_result, until)
        if error:
            raise PlaywrightError(str(error))
        display = next(
            (d for d in content.displays() if d.displayID() == target.display_id), None
        )
        if display is None:
            raise PlaywrightError("Display disconnected during capture")
        if only_process_id is not None:
            shown = [
                app
                for app in content.applications()
                if app.processID() == only_process_id
            ]
            # Note (Jiaxin Deng): the picture keeps the size of the display, so its coordinates stay the same.
            capture = SC.SCContentFilter.alloc().initWithDisplay_includingApplications_exceptingWindows_(
                display, shown, []
            )
        else:
            hidden = [
                w
                for w in content.windows()
                if w.owningApplication() is not None
                and w.owningApplication().processID() == hidden_process_id
            ]
            capture = SC.SCContentFilter.alloc().initWithDisplay_excludingWindows_(
                display, hidden
            )
        config = SC.SCStreamConfiguration.new()
        width, height = target.image_size
        config.setWidth_(width)
        config.setHeight_(height)
        config.setShowsCursor_(False)
        config.setMinimumFrameInterval_(CM.CMTimeMake(1, STREAM_FPS))
        config.setQueueDepth_(3)
        return capture, config

    with objc.autorelease_pool():
        image = None
        key = None
        if stream is not None:
            if timings is not None:
                timings.update(stream_frame_hit=0, stream_miss=0, one_shot_count=0)
            # Window IDs are cheap to query and determine the exclusion filter.
            hidden_ids = tuple(
                sorted(
                    w["kCGWindowNumber"]
                    for w in on_screen_windows()
                    if w["kCGWindowOwnerPID"] == hidden_process_id
                )
            )
            key = (
                target.display_id,
                target.display,
                target.image_size,
                only_process_id,
                hidden_ids,
            )
            # Leave time for a single screenshot fallback if stream startup or reading misses.
            stream_deadline = deadline - min(
                0.25, max(0, deadline - time.monotonic()) / 2
            )
            try:
                image, acquired = stream.frame(
                    key, discover, not_before, stream_deadline, generation, timings
                )
            except (RuntimeError, TimeoutError, PlaywrightTimeoutError, objc.error):
                if timings is not None:
                    timings["stream_miss"] = 1
                if generation != stream.generation or time.monotonic() >= deadline:
                    raise PlaywrightTimeoutError("Capture session ended or timed out")
        if image is None:
            if stream is not None and generation != stream.generation:
                raise PlaywrightTimeoutError("Capture session ended")
            try:
                configuration = (
                    stream.configuration_for(key, generation, deadline)
                    if stream
                    else None
                )
            except TimeoutError as exc:
                raise PlaywrightTimeoutError(
                    "Capture session ended or timed out"
                ) from exc
            capture, config = configuration or discover(deadline)
            if timings is not None:
                timings["one_shot_count"] = 1
                timings["capture_source"] = "one_shot"
            one_shot = time.monotonic()
            result = Future()
            acquired = time.monotonic()
            try:
                SC.SCScreenshotManager.captureImageWithFilter_configuration_completionHandler_(
                    capture,
                    config,
                    lambda image, error: result.set_result((image, error)),
                )
                image, error = wait(result)
            finally:
                if timings is not None:
                    timings["one_shot_ms"] = (time.monotonic() - one_shot) * 1000
            if error or image is None:
                raise PlaywrightError(f"Screen capture failed: {error}")
            image_sample = NativeSample(image, acquired, quality, "capture_started")
        else:
            image_sample = NativeSample(image, acquired, quality, "screen_frame")
            if timings is not None:
                timings["capture_source"] = "stream"
        if timings is not None:
            timings["capture_ms"] = (time.monotonic() - started) * 1000
            timings[
                (
                    "frame_acquired_ns"
                    if image_sample.timestamp_kind == "screen_frame"
                    else "capture_started_ns"
                )
            ] = int(acquired * 1e9)
            if stream is not None:
                timings.update(
                    stream_starts=stream.starts,
                    stream_stops=stream.stops,
                    stream_reads=stream.reads,
                )
        if sample:
            return image_sample
        encoded = image_sample.encode()
        if timings is not None:
            timings.update(
                encoding_ms=image_sample.encoding_ms,
                encoding_count=1,
                capture_to_jpeg_ready_ms=(time.monotonic() - started) * 1000,
            )
        return encoded


def bundle_id(pid: int) -> str | None:
    app = AppKit.NSRunningApplication.runningApplicationWithProcessIdentifier_(pid)
    return app.bundleIdentifier() if app else None


def takes_keys_only(pid: int) -> bool:
    """Whether text must be typed key by key.

    iPhone Mirroring sends the phone the place of each key. A Unicode key event has the place of A, whatever its text, and the Command+V of a paste arrives as a V.
    """
    return bundle_id(pid) == IPHONE_MIRRORING


def is_chromium(pid: int) -> bool:
    return (bundle_id(pid) or "").lower().startswith(CHROMIUM_PREFIXES)


def is_electron(pid: int) -> bool:
    app = AppKit.NSRunningApplication.runningApplicationWithProcessIdentifier_(pid)
    bundle = app.bundleURL() if app else None
    return (
        bundle is not None
        and Path(
            bundle.path(), "Contents/Frameworks/Electron Framework.framework"
        ).exists()
    )


def has_chromium_pages(pid: int) -> bool:
    """Whether the app draws web pages with Chromium: a browser, or an Electron app such as Slack."""
    return is_chromium(pid) or is_electron(pid)


def front_app() -> AppKit.NSRunningApplication:
    # NSWorkspace caches the front app until the main CFRunLoop processes activation changes.
    Q.CFRunLoopRunInMode(Q.kCFRunLoopDefaultMode, 0, False)
    app = AppKit.NSWorkspace.sharedWorkspace().frontmostApplication()
    if app is None:
        raise PlaywrightError("No foreground application")
    return app


async def open_app(
    name: str, still_ours: Callable[[], Awaitable[None]], *, behind: bool = False
) -> int:
    """Opens an app, or brings it to the front, and gives its process. behind: under the app that the user works in."""
    workspace = AppKit.NSWorkspace.sharedWorkspace()
    bundle = APP_IDS.get(name.casefold())
    url = workspace.URLForApplicationWithBundleIdentifier_(bundle) if bundle else None
    # Note (Jiaxin Deng): game bundles such as SlayTheSpire2.app drop the spaces of the name the user says.
    for candidate in dict.fromkeys((name, name.replace(" ", ""))):
        if url or not candidate or "/" in candidate:
            break
        path = workspace.fullPathForApplication_(candidate)
        if path:
            url = AppKit.NSURL.fileURLWithPath_(path)
    if not url:
        try:
            path = await asyncio.wait_for(
                asyncio.to_thread(find_app_by_display_name, name),
                timeout=APP_LOOKUP_TIMEOUT_S,
            )
        except asyncio.TimeoutError:
            await still_ours()
            raise PlaywrightError(f"Application lookup timed out: {name!r}")
        await still_ours()
        if path:
            url = AppKit.NSURL.fileURLWithPath_(path)
    if not url or url.pathExtension() != "app":
        raise PlaywrightError(f"Application not found: {name!r}")
    result = Future()
    config = AppKit.NSWorkspaceOpenConfiguration.configuration()
    config.setActivates_(not behind)
    mark_dispatch()
    workspace.openApplicationAtURL_configuration_completionHandler_(
        url, config, lambda app, error: result.set_result((app, error))
    )
    try:
        app, error = await asyncio.wait_for(
            asyncio.shield(asyncio.wrap_future(result)), APP_OPEN_TIMEOUT_S
        )
    except asyncio.TimeoutError as exc:
        # Note (Jiaxin Deng): a big app is often still loading here; the bare timeout ended the whole task.
        raise Unanswered(f"{name} is still opening") from exc
    if error:
        raise PlaywrightError(str(error))
    deadline = time.monotonic() + APP_FRONT_TIMEOUT_S
    while time.monotonic() < deadline:
        pid = app.processIdentifier()
        if front_app().processIdentifier() == pid or (
            behind and has_window(pid, on_screen_windows())
        ):
            return pid
        if app.isTerminated():
            raise PlaywrightError(f"{name} quit right after it was opened")
        await asyncio.sleep(0.05)
    # Note (Jiaxin Deng): an app can register with macOS at once and then load for long before it comes to the front.
    raise Unanswered(f"{name} is open but has not come to the front yet")


class CheckInput(Protocol):
    def __call__(self) -> None: ...


def waits_for_page_answer(action: dict[str, object]) -> bool:
    """Whether a keyboard action should wait for a recently clicked Chromium page to answer."""
    kind = action["action"]
    if kind == "enter":
        return True
    elif kind in ("key", "press_key", "hold"):
        tokens = shortcut_tokens(str(action.get("key", "")))
        if not tokens:
            return False
        elif any(token in COMMAND_MODIFIERS for token in tokens[:-1]):
            return False
        else:
            return bool(set(tokens) & WAIT_KEYS)
    else:
        return False


class DesktopPage:
    url = "desktop://macos"
    permissions_valid = True
    pointer_bar: BarProcess | None = None
    last_display_id: int | None = None
    # What the last foreground() read, so that the list of windows needs no read of its own.
    last_look: tuple[Target, list[dict]] | None = None
    last_dispatch: float = 0.0
    action_generation: int = 0
    dispatching: bool = False
    # The target of the last click, while nothing but typing has followed it.
    typing_target: Target | None = None
    typing_deadline: float = 0
    # The last web page that was seen to replace a control with an equal one.
    rebuilt_page: ax.WebPage | None = None
    task_pid: int | None = None
    front_pid: int | None = None
    acting_since: float = 0
    # Note (Jiaxin Deng): the pointer is the user's, so SGLive keeps the place of its own last click or scroll.
    last_point: tuple[float, float] | None = None

    def __init__(self, monitor: InputMonitor, hidden_process_id: int | None) -> None:
        self.monitor = monitor
        self.hidden_process_id = hidden_process_id
        self.screen_stream = ScreenStream()
        self.last_dispatch = 0.0
        self.action_generation = 0
        self.dispatching = False
        self.dispatch_timing = {}
        self.controls_work = None
        self.asked: set[int] = set()
        self.building: set[int] = set()
        self.focused_fields: deque[ax.TextFieldPlace] = deque(maxlen=FOCUSED_FIELDS)
        self.clicked: dict[tuple[int, int], ClickedPage] = {}
        if not AX.AXIsProcessTrusted():
            raise RuntimeError("Allow Accessibility for the launching app and restart")
        if not Q.CGPreflightScreenCaptureAccess():
            raise RuntimeError(
                "Allow Screen Recording for the launching app and restart"
            )
        if not hasattr(SC, "SCScreenshotManager"):
            raise RuntimeError("Desktop capture requires macOS 14 or later")
        AX.AXUIElementSetMessagingTimeout(AX.AXUIElementCreateSystemWide(), 0.15)

    @staticmethod
    def has_task() -> bool:
        """Whether a task is running. The gateway sets it."""
        return False

    def observation(
        self, target: Target, permission: int, is_current: Callable[[], bool]
    ) -> NativeCapture:
        return NativeCapture(
            self,
            target,
            permission,
            is_current,
            accessibility_ready=target.pid not in self.building,
        )

    def stop_capture(self, generation: int | None = None):
        expired = self.screen_stream.invalidate(generation)
        return self.finish_capture(expired)

    async def finish_capture(self, expired: int | None) -> None:
        if expired is None:
            return
        await asyncio.to_thread(self.screen_stream.close, expired)
        turn = TURN.get()
        if turn:
            asyncio.create_task(
                turn.emit(
                    {
                        "type": "capture_timing",
                        "stream_starts": self.screen_stream.starts,
                        "stream_stops": self.screen_stream.stops,
                        "stream_reads": self.screen_stream.reads,
                    }
                )
            )

    def has_user_acted(self, target: Target) -> bool:
        return target.generation != self.monitor.generation

    def is_same_window(self, target: Target) -> bool:
        """Whether nothing but the user's input tells this target from the window in front."""
        current = self.foreground()
        return replace(target, generation=current.generation) == current

    async def wait_for_user(self, *, shares_keys: bool) -> None:
        self.followed_app(front_app().processIdentifier(), on_screen_windows())
        # Note (Jiaxin Deng): in another app the user has the pointer and the keys to themselves.
        if not self.is_behind:
            await wait_beside_user(
                self.monitor, user_holds_button, shares_keys=shares_keys
            )
        else:
            pass

    def followed_app(self, front: int, windows: list[dict]) -> int:
        """The app in front, or that of the running task if the user has put another one in front of it."""
        if not delivers_to_windows():
            return front
        else:
            is_new = front != self.front_pid
            self.front_pid = front
        # Note (Jiaxin Deng): a click of SGLive can open another app, which the task goes on in. An app that comes to the
        # front after input of the user is theirs.
        is_opened = is_new and self.monitor.acted_at < self.acting_since - USER_SWITCH_S
        if not self.has_task():
            self.task_pid = None
        elif (
            self.task_pid is None or is_opened or not has_window(self.task_pid, windows)
        ):
            self.task_pid = front
        else:
            pass
        pid = front if self.task_pid is None else self.task_pid
        ax.hit_pid = self.monitor.task_process_id = pid if pid != front else None
        return pid

    @property
    def is_behind(self) -> bool:
        """Whether the user works in another app than the task."""
        return self.task_pid is not None and self.front_pid != self.task_pid

    def delivery_at(
        self,
        target: Target,
        point: tuple[float, float],
        flags: int = 0,
        *,
        is_drag: bool = False,
    ) -> Delivery | None:
        """Takes pointer events at a point to the window there. None: only the system pointer gets there, as to the Dock."""
        if not delivers_to_windows():
            return None
        elif self.is_behind:
            window = next(
                (
                    window
                    for window in windows_at(*point)
                    if window["kCGWindowOwnerPID"] == target.pid
                ),
                None,
            )
            if window is None:
                raise PlaywrightError(USER_ELSEWHERE_MESSAGE)
            else:
                pass
        else:
            window = next(windows_at(*point), None)
            if window is None or (
                window["kCGWindowOwnerPID"] != target.pid
                and window["kCGWindowLayer"] != 0
            ):
                return None
            else:
                pass
        rect = window["kCGWindowBounds"]
        return Delivery(
            window["kCGWindowOwnerPID"],
            window["kCGWindowNumber"],
            (rect["X"], rect["Y"]),
            point,
            flags,
            is_drag,
        )

    @asynccontextmanager
    async def key_delivery(self, target: Target, action: dict) -> AsyncIterator[None]:
        """Keys go to the app of the target alone. One behind the user's app counts itself active meanwhile."""
        if not delivers_to_windows() or action["action"] == "open_app":
            yield
            return
        else:
            # Note (Jiaxin Deng): the user may have switched apps since the last look.
            self.foreground()
            behind = self.is_behind
        if action["action"] in ("key", "press_key") and is_system_shortcut(
            action["key"]
        ):
            if behind:
                raise PlaywrightError(USER_ELSEWHERE_MESSAGE)
            else:
                yield
                return
        else:
            delivery = Delivery(target.pid, target.window, target.bounds[:2])
        takes_keys = behind and action["action"] not in (
            "click",
            "double_click",
            "drag",
            "scroll",
        )
        token = DELIVERY.set(delivery)
        try:
            if takes_keys:
                await delivery.take_keys()
            else:
                pass
            yield
        finally:
            DELIVERY.reset(token)
            # Note (Jiaxin Deng): the user may have come back to the app, which is then active.
            if takes_keys and front_app().processIdentifier() != target.pid:
                delivery.release_keys()
            else:
                pass

    def foreground(self) -> Target:
        generation = self.monitor.generation
        windows = on_screen_windows()
        pid = self.followed_app(front_app().processIdentifier(), windows)
        if self.typing_target is not None and self.typing_target.pid != pid:
            # Coming back to the app does not tell where its focus is now.
            self.typing_target = None
        else:
            pass
        if pid not in self.asked:
            self.asked.add(pid)
            if is_chromium(pid):
                ax.ask_for_page(pid)
                self.building.add(pid)
        focused = ax.attribute(AX.AXUIElementCreateApplication(pid), "AXFocusedWindow")
        displays = active_displays()
        window_id, bounds = front_window(
            windows,
            pid,
            ax.bounds(focused) if focused else None,
            displays.values(),
        )
        selected = display_for_window(bounds, displays)
        if not window_id and self.last_display_id in displays:
            # Note (Jiaxin Deng): a click on the wallpaper brings Finder to the front with no window, which overlaps no
            # display. The first listed one can be another screen, where the window the model worked in seems gone.
            selected = self.last_display_id
        display_id = selected
        if window_id and not overlaps(bounds, displays[selected]):
            # Note (Shuo Huang): a new window on the second display slides in for ~400 ms, and a window keeps its bounds
            # after its display is unplugged; display 0 marks it so nothing captures or clicks the first display instead.
            display_id = 0
        self.last_display_id = display_id or self.last_display_id
        target = Target(
            pid, window_id, bounds, display_id, displays[selected], generation
        )
        self.last_look = target, windows
        return target

    def windows_on_screen(self, size: tuple[int, int]) -> str:
        """The windows that the last foreground() saw, with places in coordinates from 0 to size."""
        target, windows = self.last_look
        if self.is_behind:
            return "\nThe user is working in another app, so the screenshot shows only the windows of this one."
        else:
            pass
        regular = AppKit.NSApplicationActivationPolicyRegular
        apps = {
            app.processIdentifier(): app.localizedName()
            for app in AppKit.NSWorkspace.sharedWorkspace().runningApplications()
            if app.activationPolicy() == regular
        }
        return describe_windows(windows, target.window, target.display, size, apps)

    def apps_on_other_screens(self) -> list[str]:
        """The other applications with a window on a display that the screenshot does not show, front to back."""
        displays = active_displays()
        if len(displays) == 1:
            return []
        target = self.foreground()
        names = []
        for item in on_screen_windows():
            pid, rect = item["kCGWindowOwnerPID"], item["kCGWindowBounds"]
            x, y = rect["X"], rect["Y"]
            bounds = (x, y, x + rect["Width"], y + rect["Height"])
            if (
                item["kCGWindowLayer"] == 0
                and pid != target.pid
                and display_for_window(bounds, displays) != target.display_id
            ):
                app = AppKit.NSRunningApplication.runningApplicationWithProcessIdentifier_(
                    pid
                )
                # Helpers without a Dock icon also own windows, often invisible ones.
                if (
                    app
                    and app.activationPolicy()
                    == AppKit.NSApplicationActivationPolicyRegular
                ):
                    names.append(app.localizedName())
        return list(dict.fromkeys(names))

    async def page_ready(self, target: Target) -> bool:
        """Waits once per browser for the page that foreground() asked for; until then it has no controls and no focus."""
        if target.pid not in self.building:
            return False
        deadline = time.monotonic() + PAGE_WAIT_S
        while not await asyncio.to_thread(ax.has_page, target.pid):
            if time.monotonic() >= deadline:
                break
            await asyncio.sleep(0.05)
        self.building.discard(target.pid)
        return True

    async def title(self) -> str:
        app, target = front_app(), self.foreground()
        if self.is_behind:
            app = (
                AppKit.NSRunningApplication.runningApplicationWithProcessIdentifier_(
                    target.pid
                )
                or app
            )
        else:
            pass
        window = ax.attribute(
            AX.AXUIElementCreateApplication(app.processIdentifier()), "AXFocusedWindow"
        )
        title = ax.attribute(window, "AXTitle") if window else None
        if not target.window:
            return f"{app.localizedName()} (no window on screen)"
        return f"{app.localizedName()} — {title}" if title else app.localizedName()

    def leave_system_prompts(self) -> None:
        """A permission, a password and the keychain are for the user alone: no picture and no act while macOS asks."""
        front = AppKit.NSWorkspace.sharedWorkspace().frontmostApplication()
        pid = front.processIdentifier() if front else 0
        if system_asks(pid, on_screen_windows(), bundle_id):
            raise PlaywrightError(SYSTEM_PROMPT_MESSAGE)

    def set_system_volume(self, percent: int, *, relative: bool = False) -> int:
        self.leave_system_prompts()
        try:
            return set_volume(percent, relative=relative)
        except RuntimeError as error:
            raise PlaywrightError(
                "Could not set the default macOS output volume"
            ) from error

    def set_system_mute(self, muted: bool) -> bool:
        self.leave_system_prompts()
        try:
            actual = set_muted(muted)
        except RuntimeError as error:
            raise PlaywrightError("Could not set macOS system mute") from error
        if actual != muted:
            raise PlaywrightError("macOS system mute did not reach the requested state")
        return actual

    async def screenshot(
        self,
        type: str = "jpeg",
        quality: int = 70,
        timeout: float = 0,
        *,
        target: Target | None = None,
    ) -> bytes:
        target = target or self.foreground()
        # Note (Jiaxin Deng): macOS sometimes answers too late, and one late answer ended the whole task.
        # A caller with its own timeout has no time for another try.
        tries = 1 if timeout else CAPTURE_TRIES
        generation = self.screen_stream.generation
        self.leave_system_prompts()
        while True:
            if generation != self.screen_stream.generation:
                raise PlaywrightTimeoutError("Capture session ended")
            tries -= 1
            timings: dict[str, float] = {}
            started = time.monotonic()
            succeeded = False
            try:
                image = await asyncio.to_thread(
                    screenshot,
                    target,
                    quality,
                    hidden_process_id=self.hidden_process_id,
                    only_process_id=target.pid if self.is_behind else None,
                    timeout=timeout,
                    stream=self.screen_stream,
                    generation=generation,
                    not_before=self.last_dispatch,
                    timings=timings,
                )
                succeeded = True
            except PlaywrightTimeoutError:
                timings["capture_timeout"] = 1
                if not tries:
                    raise
            else:
                # One that came meanwhile can be in the picture.
                self.leave_system_prompts()
                return image
            finally:
                turn = TURN.get()
                if turn:
                    await turn.emit(
                        {
                            "type": "capture_timing",
                            "count": 1,
                            "capture_failed": not succeeded,
                            "capture_ms": (time.monotonic() - started) * 1000,
                            **timings,
                        }
                    )

    async def capture_sample(
        self, target: Target, deadline: float, *, not_before: float = 0
    ) -> NativeSample:
        generation = self.screen_stream.generation
        action_generation = self.action_generation
        self.leave_system_prompts()
        timings = {}
        started = time.monotonic()
        try:
            async with asyncio.timeout(deadline - time.monotonic()):
                sample = await asyncio.to_thread(
                    screenshot,
                    target,
                    70,
                    hidden_process_id=self.hidden_process_id,
                    only_process_id=target.pid if self.is_behind else None,
                    stream=self.screen_stream,
                    not_before=max(self.last_dispatch, not_before),
                    deadline=deadline,
                    generation=generation,
                    sample=True,
                    timings=timings,
                )
        except (TimeoutError, PlaywrightTimeoutError):
            timings["capture_timeout"] = 1
            raise
        finally:
            turn = TURN.get()
            if turn:
                await turn.emit(
                    {
                        "type": "capture_timing",
                        "count": 1,
                        "capture_ms": (time.monotonic() - started) * 1000,
                        **timings,
                    }
                )
        if self.dispatching or action_generation != self.action_generation:
            raise NativeObservationInvalidated("Input changed during capture")
        return sample

    async def capture_controls(
        self, target: Target, deadline: float
    ) -> list[ax.Control]:
        async with asyncio.timeout(deadline - time.monotonic()):
            while self.controls_work is not None:
                previous_target, work = self.controls_work
                try:
                    await asyncio.shield(work)
                except Exception:
                    pass
                finally:
                    if work.done() and self.controls_work == (previous_target, work):
                        self.controls_work = None
            work = asyncio.create_task(self.elements(target, deadline=deadline))
            self.controls_work = target, work
            try:
                return await asyncio.shield(work)
            finally:
                if work.done() and self.controls_work == (target, work):
                    self.controls_work = None

    async def elements(
        self, target: Target, *, deadline: float | None = None
    ) -> list[ax.Control]:
        window_key = (target.pid, target.window)
        if window_key in self.clicked:
            self.clicked[window_key].seen = True
        else:
            pass
        started = time.monotonic()
        calls = [0]
        token = ax.AX_CALLS.set(calls)
        try:
            if deadline is None:
                controls = await asyncio.to_thread(
                    ax.controls, target.pid, target.display
                )
            else:
                controls = await asyncio.to_thread(
                    ax.controls, target.pid, target.display, deadline
                )
        finally:
            ax.AX_CALLS.reset(token)
        turn = TURN.get()
        if turn is not None:
            await turn.emit(
                {
                    "type": "ax_timing",
                    "count": 1,
                    "attribute_ipc_count": calls[0],
                    "traversal_ms": (time.monotonic() - started) * 1000,
                }
            )
        else:
            pass
        return controls

    def in_place(self, target: Target, control: ax.Control, action: dict) -> bool:
        """Whether a listed control is at a point. For a click also an equal one that its page rebuilt, which act() accepts
        only if the page still has the same text."""
        return ax.in_place(control, *target.point(action["x"], action["y"])) or (
            action["action"] == "click"
            and "pages" in control
            and (hit := self.hit(target, action)) is not None
            and ax.rebuilt_control(control, hit[0], target.display) is not None
        )

    async def page_text(self, page: ax.WebPage) -> str | None:
        return await asyncio.to_thread(ax.page_text, page)

    async def keep_text(
        self, controls: list[ax.Control], page: ax.WebPage, text: str | None
    ) -> None:
        """Keep the text from before a screenshot with the controls of its page, if it is still the same after it."""
        in_page = [entry for entry in controls if page in entry.get("pages", ())]
        if not in_page:
            self.rebuilt_page = None
        elif text is not None and await self.page_text(page) == text:
            for entry in in_page:
                leads_to = str(ax.attribute(entry["element"], "AXURL"))
                entry["page_text"] = page, text, leads_to
        else:
            pass

    def focus(self, target: Target) -> AX.AXUIElementRef | None:
        element = ax.focus(target.pid)
        place = ax.text_field_place(element) if element is not None else None
        if place is not None:
            self.focused_fields.append(place)
        else:
            pass
        return element

    def is_rebuilt_focus(
        self, before: AX.AXUIElementRef | None, now: AX.AXUIElementRef | None
    ) -> bool:
        """Whether the focus is another element only because the page rebuilt the text field that focus() found."""
        # The latest read of the field has the text that was in it before the page replaced it.
        place = next(
            (
                place
                for place in reversed(self.focused_fields)
                if place.element == before
            ),
            None,
        )
        return now is not None and place is not None and ax.is_rebuilt_field(place, now)

    def is_text_field(self, element: AX.AXUIElementRef | None) -> bool:
        return ax.is_text_field(element)

    def is_bar_field(self, element: AX.AXUIElementRef | None) -> bool:
        return is_bar_field(element, ax.attribute)

    @staticmethod
    def pointer_location() -> tuple[float, float] | None:
        event = Q.CGEventCreate(None)
        if event is None:
            return None
        x, y = Q.CGEventGetLocation(event)
        return float(x), float(y)

    def pointer_position(self, target: Target) -> tuple[float, float] | None:
        """Where a scroll without a place lands: at the pointer if the captured display contains it. SGLive that leaves
        the pointer alone has its own last place, or else the middle of the window."""
        if delivers_to_windows():
            left, top, right, bottom = target.bounds
            x, y = self.last_point or (left, top)
            is_inside = left < x < right and top < y < bottom
            return (x, y) if is_inside else ((left + right) / 2, (top + bottom) / 2)
        else:
            point = self.pointer_location()
        return point if point is not None and target.contains(point) else None

    def initial_pointer(self) -> dict[str, tuple[float, float]]:
        """Seed the agent's independent cursor once, without capturing a screenshot."""
        point = self.pointer_location()
        if point is None:
            return {}
        location = {"desktop_point": point}
        try:
            target = self.foreground()
        except (PlaywrightError, RuntimeError, OSError):
            return location
        if target.contains(point):
            location["px"] = target.image_point(point)
        return location

    def hit(self, target: Target, action: dict) -> tuple[AX.AXUIElementRef, str] | None:
        if action["action"] in ("click", "double_click", "drag"):
            # Note (Jiaxin Deng): a point off the grid fails in act, where the model sees the error and corrects it.
            if not on_grid(action):
                return None
            element = ax.hit(*target.point(action["x"], action["y"]))
        elif presses_focused(action):
            element = ax.focus(target.pid)
        else:
            return None
        if element is None:
            return None
        return element, self.pressed_label(element)

    async def surrounding_text(self, action: dict) -> tuple[str, str, bool] | None:
        """The label at the point of an action, what is written around it and whether that is all; None if it cannot be read."""
        hit = self.hit(self.foreground(), action)
        if hit is None:
            return None

        def read() -> tuple[str | None, bool]:
            # Note (Jiaxin Deng): a native window may draw an amount itself, which is not in its tree.
            return ax.surrounding_text(hit[0]), any(True for _ in ax.web_pages(hit[0]))

        text, is_page = await asyncio.to_thread(read)
        return None if text is None else (hit[1], text, is_page)

    @staticmethod
    def pressed_label(element: AX.AXUIElementRef) -> str:
        labels = ax.pressed_labels(element)
        role, control = ax.control_around(element)
        if role in ("row", "checkbox"):
            return next((text for text in labels if not risky_control(text)), "")
        if role == "link":
            return next(
                (text for text in labels if risky_control(text, content=True)), ""
            )
        if role == "button":
            labels.extend(
                str(ax.attribute(control, key) or "")
                for key in ("AXTitle", "AXDescription", "AXHelp")
            )
        risky = (text for text in labels if risky_control(text))
        return next(risky, labels[0] if labels else "")

    @staticmethod
    def may_lose(element: AX.AXUIElementRef, activates: bool, named: str) -> bool:
        """Whether a press may lose something: on a button that does not say otherwise, or in a dialog outside a text field."""
        role, control = ax.control_around(element)
        if role in ("button", "menu"):
            labels = ax.pressed_labels(element) + [
                str(ax.attribute(control, key) or "")
                for key in ("AXTitle", "AXDescription", "AXHelp")
            ]
            if not is_harmless_button(labels, named):
                return True
            else:
                pass
        else:
            pass
        is_caret = not activates and ax.attribute(element, "AXRole") in ax.TEXT_ROLES
        return not is_caret and ax.is_in_dialog(element)

    @staticmethod
    def is_named_choice(element: AX.AXUIElementRef, name: str) -> bool:
        """A plain native choice with no conflicting label, dialog or web form."""
        if (
            not re.fullmatch(r"\w+", name)
            or is_generic(name)
            or LOSSES.search(name)
            or not opens_only(name, name)
            or COMMIT_BUTTON.search(name)
            or ax.role_of(element) != "AXButton"
            or ax.is_in_dialog(element)
            or any(True for _ in ax.web_pages(element))
        ):
            return False
        else:
            title, description, help_text = ax.attributes(
                element, ("AXTitle", "AXDescription", "AXHelp")
            )
            return bool(
                title == name
                and all(not text or text == name for text in (description, help_text))
            )

    @staticmethod
    def presses_checkout(
        hit: tuple[AX.AXUIElementRef, str], enter: bool = False
    ) -> bool:
        """Whether a hit presses a button of a checkout page, other than one that leaves it, or Enter in a field."""
        if enter and ax.attribute(hit[0], "AXRole") in ax.LINE_ROLES:
            return any(map(is_checkout, ax.page_urls(hit[0])))
        button = ax.pressed_button(hit[0])
        name = one_word(hit[1])
        if button is not None and (PLAN.match(name) or DELETE.match(name)):
            parent = ax.attribute(button, "AXParent")
            nearby = (
                [
                    (
                        str(ax.attribute(child, "AXValue") or ax.label(child))
                        if ax.role_of(child) == "AXStaticText"
                        else ax.label(child)
                    )
                    for child in ax.visible_children(parent)[:24]
                ]
                if parent
                else []
            )
            window = ax.attribute(button, "AXWindow")
            if window:
                nearby.append(ax.label(window))
            if contextual_risk(name, "\n".join(nearby)):
                return True
        return (
            button is not None
            and not LEAVES.search(ax.label(button))
            and any(map(is_checkout, ax.page_urls(button)))
        )

    def security_switch(
        self,
        target: Target,
        action: dict,
        hits: tuple,
        controls: Sequence[ax.Control],
        entry: dict | None,
    ) -> str | None:
        """What an action presses in System Settings that protects or shares the Mac, as the question names it."""
        points = action["action"] in ("click", "double_click", "drag")
        if not points and not presses_focused(action):
            return None
        app = AppKit.NSRunningApplication.runningApplicationWithProcessIdentifier_(
            target.pid
        )
        app_name = str(app.localizedName() or "") if app else ""
        if app and app.bundleIdentifier() == "com.apple.systempreferences":
            app_name = "System Settings"
        if not SETTINGS_APP.fullmatch(app_name):
            return None
        root = AX.AXUIElementCreateApplication(target.pid)
        window = ax.attribute(root, "AXFocusedWindow")
        windows = filter(None, (window, ax.attribute(root, "AXMainWindow")))
        titles = (ax.attribute(shown, "AXTitle") for shown in windows)
        title = " ".join(str(next(filter(None, titles), "")).split())
        said = str(action.get("element") or "")
        pressed = self.pressed_kinds(target, action, hits, controls, entry)
        # Note (Jiaxin Deng): in a sheet, Return presses the default button wherever the focus is.
        if window and presses_enter(action):
            default = ax.attribute(window, "AXDefaultButton")
            if default is not None:
                pressed = [(role, names) for role, names in pressed if role]
                pressed.append(("button", [ax.label(default)]))
        for role, names in pressed:
            if changes_security(app_name, title, role, names, said):
                shown = next(filter(None, (*names, said)), "a control without a name")
                named = not title or SECURITY.search(shown)
                return shown if named else f"{shown} ({title})"
        return None

    def pressed_kinds(
        self,
        target: Target,
        action: dict,
        hits: tuple,
        controls: Sequence[ax.Control],
        entry: dict | None,
    ) -> list[tuple[str, list[str]]]:
        """The kind and the names of each control that an action presses. See changes_security for the kind."""
        # Note (Jiaxin Deng): a listed control that moved is found again and pressed, whatever is at its old place now.
        if entry is not None:
            within = [entry]
        else:
            # Note (Jiaxin Deng): the hit test can answer with the group around a listed switch, which is still pressed.
            within = self.listed_within(
                target, action, hits, controls, tuple(ax.ROLES.values())
            )
        found = [
            (control["role"], [ax.switch_name(control["element"]), control["name"]])
            for control in within
        ]
        if entry is not None:
            return found
        # Note (Jiaxin Deng): a list that was cut can have a row and not the switch in it.
        judged = any(role in ("checkbox", "radio", "button") for role, _ in found)
        if not judged and any(ax.holds_switch(row["element"]) for row in within):
            found.append(("", [control["name"] for control in within]))
        for hit in hits:
            if hit is None:
                found.append(("", []))
                continue
            role, element = ax.control_around(hit[0])
            if self.is_page(hit):
                if not within and presses_focused(action):
                    found.append(("", [hit[1]]))
            elif role in ("row", "tabs") and ax.holds_switch(hit[0]):
                if not judged:
                    found.append(("", [hit[1]]))
            elif role:
                found.append(
                    (role, [ax.switch_name(element), ax.label(element), hit[1]])
                )
            elif not within:
                kind = "" if ax.holds_switch(hit[0]) else "group"
                found.append((kind, [hit[1]]))
        return found

    @classmethod
    def buttons_within(
        cls, target: Target, action: dict, hits: tuple, controls: Sequence[ax.Control]
    ) -> list[tuple[AX.AXUIElementRef, str]]:
        """The listed buttons at a clicked point that lie inside the element the hit test answered with."""
        within = cls.listed_within(target, action, hits, controls, ("button",))
        return [(control["element"], control["name"]) for control in within]

    @staticmethod
    def listed_within(
        target: Target,
        action: dict,
        hits: tuple,
        controls: Sequence[ax.Control],
        roles: tuple[str, ...],
    ) -> list[ax.Control]:
        if action["action"] not in ("click", "double_click") or not on_grid(action):
            return []
        found = []
        for control in controls:
            if control["role"] in roles and hits and hits[0]:
                x, y = target.point(action["x"], action["y"])
                left, top, right, bottom = control["rect"]
                x, y = x - target.display[0], y - target.display[1]
                if left <= x < right and top <= y < bottom:
                    if ax.contains(hits[0][0], control["element"]):
                        found.append(control)
        return found

    def check(self, target: Target) -> None:
        if (
            not Q.CGEventTapIsEnabled(self.monitor.tap)
            or not AX.AXIsProcessTrusted()
            or not Q.CGPreflightScreenCaptureAccess()
        ):
            if self.permissions_valid:
                self.permissions_valid = False
                try:
                    asyncio.get_running_loop().create_task(self.stop_capture())
                except RuntimeError:
                    pass
            raise PlaywrightError("Lost desktop control permission or input monitoring")
        self.permissions_valid = True
        if not target.display_id:
            raise PlaywrightError("The front window is on no display; action cancelled")
        self.leave_system_prompts()
        if self.foreground() != target:
            raise NativeObservationInvalidated(
                "Foreground window or display changed; action cancelled"
            )

    def paste(self, target: Target, text: str) -> ax.Paste:
        # Note (Jiaxin Deng): a menu takes no Command+V behind another app, and the user may copy or paste meanwhile.
        if self.is_behind and not re.search(r"[\r\n]", text):
            return ax.Paste(text, use_unicode=True)
        else:
            return ax.Paste(text)

    async def type_text(
        self,
        target: Target,
        text: str,
        expected_text_focus: AX.AXUIElementRef | None = None,
        accept_rebuilt_field: bool = False,
        *,
        check_input: CheckInput,
    ) -> bool:
        """Whether the text went into a field that the page rebuilt after the approval."""
        element = ax.focus(target.pid)
        ax.check_input(element, for_typing=True)
        if expected_text_focus is None:
            approved_focus = element
        else:
            approved_focus = expected_text_focus
        if element != approved_focus and not (
            accept_rebuilt_field and self.is_rebuilt_focus(approved_focus, element)
        ):
            raise PlaywrightError("Keyboard focus changed; action cancelled")
        elif element is None or not target.window:
            raise PlaywrightError("No focused text target")
        else:
            chromium = is_chromium(target.pid)
        pending_insert = None

        previous_count = None
        previous_value = None

        def check_typing_target() -> None:
            ax.check_input(element, for_typing=True)
            if ax.focus(target.pid) != element:
                raise PlaywrightError(
                    "Text focus changed while typing; action cancelled"
                )
            else:
                pass

        async def check_typing() -> None:
            nonlocal previous_count, previous_value
            check_input()
            self.check(target)
            check_typing_target()
            if previous_count is None:
                previous_count = ax.attribute(element, "AXNumberOfCharacters")
                previous_value = ax.attribute(element, "AXValue")
                check_typing_target()
                return
            else:
                deadline = time.monotonic() + 1.0
            while True:
                if ax.focus(target.pid) != element:
                    raise PlaywrightError(
                        "Text focus changed while typing; action cancelled"
                    )
                value = ax.attribute(element, "AXValue")
                count = ax.attribute(element, "AXNumberOfCharacters")
                if value is not None and previous_value is not None:
                    # Replacing a selection can leave the count unchanged.
                    if value != previous_value:
                        previous_value = value
                        previous_count = count
                        return
                elif count is not None and previous_count is not None:
                    if count != previous_count:
                        previous_count = count
                        return
                else:
                    return
                if time.monotonic() >= deadline:
                    raise PlaywrightError(
                        "Text did not change while typing; action cancelled"
                    )
                await asyncio.sleep(0.01)

        def check_keys() -> None:
            check_input()
            self.check(target)
            check_typing_target()

        _, role = ax.optional_attribute(element, "AXRole", for_typing=True)
        if role in (
            *ax.PRESSED_ROLES,
            *ax.TEXT_ROLES,
            "AXWebArea",
            "AXList",
            "AXStaticText",
            "AXOutline",
            "AXCheckBox",
            "AXRadioButton",
        ) and not ax.accepts_text(
            element, role, for_typing=True, allow_paste_only=not chromium
        ):
            raise PlaywrightError(
                "No editable field has focus. Check the app and click the intended field before typing."
            )
        elif takes_keys_only(target.pid):
            await type_keys(text, check_keys)
            return element != approved_focus
        elif not chromium and not ax.is_in_page(element):
            # Note (Jiaxin Deng): a field of a page in Safari answers that it inserted the text and drops it.
            state = ax.text_state(element)
            original = (
                ax.attribute(element, "AXValue") if state != (None, None) else None
            )
            if ax.insert(element, text):
                pending_insert = ax.PendingInsert(
                    element=element,
                    state=state,
                    text=original if isinstance(original, str) else None,
                )
                if await ax.wait_for_insert(pending_insert):
                    return element != approved_focus
                else:
                    check_input()
                    self.check(target)
                if not pending_insert.needs_paste(ax.focus(target.pid), text):
                    return element != approved_focus
                else:
                    pass
            else:
                pass
        else:
            pass
        if (
            pending_insert is None
            and ax.selection(element) is None
            and ARITHMETIC.fullmatch(text)
        ):
            # Note (cosekii): Calculator has no text field. It ignores a pasted "=" and a pasted "12*34=", so the result never shows.
            self.check(target)
            await type_characters(text, check_typing)
            return element != approved_focus
        else:
            pass
        with self.paste(target, text) as paste:
            if pending_insert is not None:
                await asyncio.sleep(READ_STOP_S)
                check_input()
            else:
                pass
            self.check(target)
            element = ax.focus(target.pid)
            if pending_insert is not None:
                # Note (ethanzhao): A slow app can finish the write while we prepare the paste.
                if not pending_insert.needs_paste(element, text):
                    return element != approved_focus
                else:
                    before = pending_insert.state[1]
                    check_input()
            else:
                ax.check_input(element, for_typing=True)
                if element != approved_focus and not (
                    accept_rebuilt_field
                    and self.is_rebuilt_focus(approved_focus, element)
                ):
                    raise PlaywrightError("Text focus changed before paste")
                else:
                    before = ax.selection(element)
            if getattr(paste, "use_unicode", False) is True:
                # The original clipboard is untouched because it was unreadable
                # or could not be backed up. Unicode key events avoid both a
                # false permission failure and an empty clipboard after paste.
                await type_characters(text, check_typing)
                await ax.wait_for_paste(element, before)
            elif not paste.owns_clipboard():
                raise PlaywrightError(
                    f"Clipboard changed before paste. {ax.PASTE_PERMISSION_GUIDANCE}"
                )
            else:
                keypress("Command+v")
                try:
                    await ax.wait_for_paste(element, before)
                except asyncio.CancelledError:
                    # Note (Jiaxin Deng): the posted Command+V can still be queued in a busy app; restoring the clipboard at
                    # once would have it paste the user's own clipboard into the page.
                    await asyncio.sleep(PASTE_GRACE_S)
                    raise
        return element != approved_focus

    def accepts_unseen_paste(self, target: Target) -> bool:
        """Whether text can go to the place just clicked in an app that does not say what has the focus."""
        # The target has the input generation, so any input of the user since the click makes it another one.
        return (
            bool(target.window)
            and self.typing_target == target
            and time.monotonic() < self.typing_deadline
            and not is_chromium(target.pid)
            # An Electron app reports its focus, but only some time after it is first asked for its page.
            and not is_electron(target.pid)
            and ax.hides_focus(target.pid)
        )

    async def paste_unseen(
        self, target: Target, text: str, check_input: CheckInput
    ) -> None:
        """Paste into an app such as WeChat, which draws its own text fields and reports none of them."""

        def check_typing() -> None:
            check_input()
            self.check(target)
            ax.check_input(None, for_typing=True)

        if takes_keys_only(target.pid):
            if not self.accepts_unseen_paste(target):
                raise PlaywrightError("Text focus changed before typing")
            else:
                await type_keys(text, check_typing)
            raise Unanswered("The app does not say whether the text was entered")
        else:
            pass
        with self.paste(target, text) as paste:
            check_typing()
            if not self.accepts_unseen_paste(target):
                raise PlaywrightError("Text focus changed before paste")
            elif paste.use_unicode:
                # As in type_text: the clipboard could not be backed up, so it is left alone.
                await type_characters(text, check_typing)
            elif not paste.owns_clipboard():
                raise PlaywrightError("Clipboard changed before paste")
            else:
                keypress("Command+v")
                restore_at = time.monotonic() + UNSEEN_PASTE_GRACE_S
                try:
                    await asyncio.sleep(UNSEEN_PASTE_GRACE_S)
                except asyncio.CancelledError:
                    # As in type_text: the Command+V can still be queued.
                    await asyncio.sleep(max(0, restore_at - time.monotonic()))
                    raise
        # Nothing tells whether the text arrived. This ends the step, so the model looks before it presses Return.
        raise Unanswered("The app does not say whether the text was entered")

    async def press_listed(
        self,
        target: Target,
        action: dict,
        control: ax.Control,
        double: bool,
        held: bool,
        still_ours: Callable[[], Awaitable[None]],
    ) -> bool:
        """Press a listed control, reading its place once more when it moved since the screenshot."""
        chromium = has_chromium_pages(target.pid)
        point = target.point(action["x"], action["y"])
        try:
            if bundle_id(target.pid) == APP_IDS["safari"]:
                await still_ours()
            if chromium:
                if not ax.press_control(
                    control, *point, double, held, chromium=True, check_only=True
                ):
                    return False
                await still_ours()
            return ax.press_control(control, *point, double, held, chromium=chromium)
        except ax.ControlMoved:
            found = await asyncio.to_thread(ax.controls, target.pid, target.display)
            # Note (Jiaxin Deng): only the same element counts. Another one of that role and name can be the Delete of the
            # next row, or a button of a page the model has not seen.
            same = [
                item
                for item in found
                if (item["element"], item["role"])
                == (control["element"], control["role"])
                and (
                    item["name"] == control["name"]
                    or ax.is_named_by_placeholder(item["element"])
                )
            ]
            if not same:
                raise
        await still_ours()
        left, top, right, bottom = same[0]["rect"]
        width, height = target.size
        action.update(
            x=round((left + right) / 2 / width * 1000),
            y=round((top + bottom) / 2 / height * 1000),
        )
        return ax.press_control(
            same[0],
            *target.point(action["x"], action["y"]),
            double,
            held,
            chromium=chromium,
        )

    def panel_overlaps(
        self, target: Target, action: dict, *, on_screen_only: bool = False
    ) -> bool:
        bar = self.pointer_bar
        if bar is None:
            return False
        if action["action"] == "scroll" and "x" not in action:
            point = (
                self.pointer_position(target)
                if delivers_to_windows()
                else self.pointer_location()
            )
            if point is None:
                return False
            start = end = point
        else:
            if not on_grid(action):
                return False
            start = target.point(action["x"], action["y"])
            end = (
                target.point(action["to_x"], action["to_y"])
                if action["action"] == "drag"
                else start
            )
        # A drag may cross the panel even when both endpoints are outside.
        return any(
            min(start[0], end[0]) < right
            and max(start[0], end[0]) >= left
            and min(start[1], end[1]) < bottom
            and max(start[1], end[1]) >= top
            for left, top, right, bottom in window_frames(
                bar.process.pid, on_screen_only=on_screen_only
            )
        )

    @asynccontextmanager
    async def pointer_guard(self, target: Target, action: dict) -> AsyncIterator[None]:
        bar = self.pointer_bar
        if (
            bar is None
            or action["action"] not in ("click", "double_click", "drag", "scroll")
            or not self.panel_overlaps(target, action)
        ):
            yield
            return
        self.check(target)
        focus_before_lock = self.focus(target)
        try:
            pointer_id = await bar.lock_pointer()
        except TimeoutError as exc:
            raise PlaywrightError(
                "Desktop panel did not release pointer control"
            ) from exc
        try:
            self.check(target)
            if self.focus(target) != focus_before_lock:
                raise PlaywrightError("Focused control or action target changed")
            if self.panel_overlaps(target, action, on_screen_only=True):
                raise PlaywrightError("Desktop panel is still visible")
            yield
        finally:
            bar.unlock_pointer(pointer_id)

    async def settled_hits(
        self,
        target: Target,
        entries: tuple[dict, ...],
        expected: tuple[tuple[AX.AXUIElementRef, str] | None, ...] | None = None,
    ) -> tuple[tuple[AX.AXUIElementRef, str] | None, ...]:
        """Chromium first guesses what is at a point of a page, often the button around a text, one behind it or the
        whole page, and answers with the text itself 5-35 ms later. So wait until the answer changes or is the expected
        one, and longer while it is the whole page, which says nothing about the target.
        """
        first = hits = tuple(self.hit(target, entry) for entry in entries)
        if has_chromium_pages(target.pid):
            for asked in range(5):
                # Note (Jiaxin Deng): Chrome's own answer came after 8-20 ms, so the same one after 20 ms is not a guess.
                if not any(hit and self.is_page(hit) for hit in hits) and (
                    "x" not in entries[0]
                    or asked == 2
                    or hits != first
                    or (expected is not None and self.same_hits(target, expected, hits))
                ):
                    break
                await asyncio.sleep(0.01)
                hits = tuple(self.hit(target, entry) for entry in entries)
        return hits

    @staticmethod
    def is_page(hit: tuple[AX.AXUIElementRef, str]) -> bool:
        return ax.attribute(hit[0], "AXRole") in ax.PAGE_ROLES

    def same_hits(self, target: Target, before: tuple, after: tuple) -> bool:
        """In Chromium, a button and the text in it are the same target. A page and a control in it are not, and
        neither is a risky control, or a button of a checkout page, that the check before did not see.
        """

        in_browser = is_chromium(target.pid)

        def is_same_field(a, b) -> bool:
            return bool(a and b and a[0] == b[0] and ax.is_named_by_placeholder(b[0]))

        def is_same(a, b) -> bool:
            if a == b:
                return True
            if not (a and b) or self.is_page(a) or self.is_page(b):
                return False
            if is_same_field(a, b):
                return True
            if risky_control(b[1]) and not risky_control(a[1]):
                return False
            if self.presses_checkout(b) and not self.presses_checkout(a):
                return False
            if not in_browser and any(
                ax.is_control(part) for part in ax.pressable_parts(b[0], a[0]) or ()
            ):
                return False
            return ax.contains(a[0], b[0]) or ax.contains(b[0], a[0])

        same = is_same if has_chromium_pages(target.pid) else is_same_field
        return before == after or all(
            a == b or same(a, b) for a, b in zip(before, after, strict=True)
        )

    async def settled_action_hits(
        self,
        target: Target,
        action: dict,
        expected: tuple[tuple[AX.AXUIElementRef, str] | None, ...] | None = None,
    ) -> tuple[tuple[AX.AXUIElementRef, str] | None, ...]:
        if action["action"] == "scroll":
            # Note (Jiaxin Deng): it presses nothing, and a point off the grid fails in act, where the model sees the error.
            return (None,)
        if action["action"] in ("click", "double_click", "drag") and not on_grid(
            action
        ):
            return (None, None) if action["action"] == "drag" else (None,)
        hit_actions = (
            (action, {"action": "click", "x": action["to_x"], "y": action["to_y"]})
            if action["action"] == "drag"
            else (action,)
        )
        # Note (Jiaxin Deng): each end waits by itself, as Chromium can still be guessing at one when the other has settled.
        hits = []
        for i, entry in enumerate(hit_actions):
            hits += await self.settled_hits(
                target, (entry,), expected and expected[i : i + 1]
            )
        return tuple(hits)

    async def action_hits(
        self, target: Target, action: dict
    ) -> tuple[tuple[AX.AXUIElementRef, str] | None, ...]:
        async with self.pointer_guard(target, action):
            return await self.settled_action_hits(target, action)

    async def act(self, target: Target, action: dict, *args, **kwargs):
        # Even failed or partially completed input invalidates earlier observations.
        if self.dispatching:
            raise PlaywrightError("Another native action is in progress")
        self.action_generation += 1
        self.dispatching = True
        times = []
        token = NATIVE_DISPATCH.set(times)
        entered = time.monotonic_ns()
        try:
            return await self._act(target, action, *args, **kwargs)
        finally:
            NATIVE_DISPATCH.reset(token)
            self.last_dispatch = time.monotonic()
            self.dispatch_timing = {
                "action_entry_ns": entered,
                "os_dispatch_ns": times[0] if times else None,
                "dispatch_completed_ns": int(self.last_dispatch * 1e9),
            }
            self.action_generation += 1
            self.dispatching = False

    async def _act(
        self,
        target: Target,
        action: dict,
        control: ax.Control | None = None,
        *,
        listed_controls: Sequence[ax.Control] = (),
        may_act: asyncio.Event | None = None,
        stopped: asyncio.Event | None = None,
        expected_hits: tuple[tuple[AX.AXUIElementRef, str] | None, ...] | None = None,
        expected_text_focus: AX.AXUIElementRef | None | EllipsisType = ...,
        accept_rebuilt_field: bool = False,
    ) -> dict[str, str | bool | tuple[float, float] | None] | None:
        kind = action["action"]
        is_typing = kind in ("type", "type_text")
        # A routed type_text has no next look at the screen, so it needs a field that it can check.
        is_unseen = (
            kind == "type"
            and expected_text_focus is None
            and self.accepts_unseen_paste(target)
        )
        if not is_typing:
            self.typing_target = None
        else:
            pass
        if is_unseen or expected_text_focus is ...:
            expected_text_focus = None
        elif is_typing and expected_text_focus is None:
            raise PlaywrightError("No focused text target")
        else:
            pass

        def check_target() -> None:
            if kind != "open_app" and target.generation != self.monitor.generation:
                raise UserActed()
            # An app opens over any window.
            self.check(self.foreground() if kind == "open_app" else target)

        def check_input() -> None:
            if (stopped is not None and stopped.is_set()) or (
                may_act is not None and not may_act.is_set()
            ):
                raise PlaywrightError("Action interrupted by user input")
            elif kind != "open_app" and target.generation != self.monitor.generation:
                raise UserActed()
            else:
                pass

        listed = control
        if kind == "click" and listed is None and listed_controls:
            listed = listed_at(listed_controls, action, target.size)
        can_follow = kind == "click" and listed is not None and "pages" in listed

        async def follow_rebuilt() -> None:
            """Go on with the control that replaced the listed one, if its page has the text that the model saw."""
            nonlocal expected_hits
            hits = await self.settled_action_hits(target, action)
            rebuilt = hits[0] and ax.rebuilt_control(listed, hits[0][0], target.display)
            if rebuilt is not None:
                element, page = rebuilt
                # From the next look on, its text is kept.
                self.rebuilt_page = page
                # Note (Jiaxin Deng): the element is there before and after the text is read, so they belong together.
                if listed.get("page_text") == (
                    page,
                    await self.page_text(page),
                    str(ax.attribute(element, "AXURL")),
                ) and not ax.is_gone(element):
                    listed["element"], expected_hits = element, hits
                    check_target()
                    return
            raise PlaywrightError("Action target changed before dispatch")

        async def still_ours() -> None:
            check_target()
            if kind != "open_app" and not self.is_behind and user_holds_button():
                raise UserActed()
            else:
                pass
            if expected_hits is not None:
                hits = await self.settled_action_hits(target, action, expected_hits)
                if (
                    can_follow
                    and not (hits[0] and hits[0][0] == listed["element"])
                    and ax.is_gone(listed["element"])
                ):
                    await follow_rebuilt()
                elif not self.same_hits(target, expected_hits, hits):
                    raise PlaywrightError("Action target changed before dispatch")
            if expected_text_focus is not None and not is_typing:
                current_focus = ax.focus(target.pid)
                if current_focus != expected_text_focus or not ax.is_text_field(
                    current_focus
                ):
                    raise PlaywrightError("Keyboard focus changed; action cancelled")
                else:
                    pass
            else:
                pass
            # The checks above block the event loop. A stop that came in meanwhile is unread until the loop runs.
            await asyncio.sleep(READ_STOP_S)
            check_input()

        def safari_answers_point(
            point: tuple[float, float], verb: str = "pressed"
        ) -> None:
            error, _ = AX.AXUIElementCopyElementAtPosition(ax.hit_root(), *point, None)
            if error == AX.kAXErrorCannotComplete:
                raise PlaywrightError(
                    f"Safari did not answer, so nothing was {verb}. Wait, then look again."
                )
            else:
                pass

        def safari_answers_keyboard(verb: str) -> None:
            if bundle_id(target.pid) != APP_IDS["safari"]:
                return
            else:
                pass
            error, _ = AX.AXUIElementCopyAttributeValue(
                AX.AXUIElementCreateApplication(target.pid), "AXFocusedUIElement", None
            )
            if error == AX.kAXErrorCannotComplete:
                raise PlaywrightError(
                    f"Safari did not answer, so nothing was {verb}. Wait, then look again."
                )
            else:
                pass
            check_input()

        listed_parts = None

        async def listed_control_is_ours() -> None:
            """The hover can show another button inside the listed control, such as Delete in a row."""
            for _ in range(5):
                hit = ax.hit(*target.point(action["x"], action["y"]))
                parts = ax.pressable_parts(hit, control["element"])
                if parts is not None:
                    break
                await asyncio.sleep(0.01)
            check_input()
            if parts is None or any(part not in listed_parts for part in parts):
                raise PlaywrightError(
                    "Another control is at this point now, so nothing was pressed; look again"
                )

        async def page_is_ours() -> None:
            """Check the browser after the hover, before dispatching the press."""
            page = None
            if has_chromium_pages(target.pid):
                page = self.clicked.setdefault(
                    (target.pid, target.window), ClickedPage()
                )
                point = target.point(action["x"], action["y"])
                answers = await page_answers(target.pid, point, page, check_input)
                expired = page.pressed_at < time.monotonic() - PAGE_HANG_S
                if answers is False and expired:
                    answers = page.telling = None
                else:
                    pass
                if not (answers or (answers is None and (seen or expired))):
                    raise PlaywrightError(
                        "The page has not reacted since the last click, so nothing was pressed; wait, then look again"
                    )
                else:
                    pass
            elif bundle_id(target.pid) == APP_IDS["safari"]:
                safari_answers_point(target.point(action["x"], action["y"]), "pressed")
            else:
                pass
            await still_ours()
            if listed_parts is not None:
                await listed_control_is_ours()
            else:
                pass
            if page is not None:
                # Before the press, as the app may not confirm one that it did.
                page.pressed_at, page.seen = time.monotonic(), False
            else:
                pass

        def drag_control(
            element: AX.AXUIElementRef | None,
        ) -> tuple[AX.AXUIElementRef, str, str] | None:
            if element is None:
                return None
            else:
                role, control = ax.control_around(element)
            if role not in ax.SAME_ANYWHERE or not any(ax.web_pages(control)):
                return None
            else:
                name = ax.explicit_label(control)
                return (control, role, name) if name else None

        async def drag_is_ours() -> None:
            """A page can answer after recovering but put a different control under the pointer."""
            page = None
            if has_chromium_pages(target.pid):
                page = self.clicked.setdefault(
                    (target.pid, target.window), ClickedPage()
                )
                start = target.point(action["x"], action["y"])
                end = target.point(action["to_x"], action["to_y"])
                answers = await page_answers(
                    target.pid,
                    start,
                    page,
                    check_input,
                    fallback_point=end,
                )
                if (
                    answers is False
                    and page.pressed_at < time.monotonic() - PAGE_HANG_S
                ):
                    answers = page.telling = None
                else:
                    pass
                if answers is False:
                    raise PlaywrightError(
                        "The page has not reacted since the last click, so nothing was pressed; wait, then look again"
                    )
                elif drag_origin is not None:
                    (hit,) = await self.settled_hits(target, (action,))
                    # Chromium can return the cached button until the event loop runs.
                    await asyncio.sleep(READ_STOP_S)
                    check_input()
                    for element in (hit[0] if hit else None, ax.hit(*start)):
                        if element == drag_origin[0]:
                            continue
                        else:
                            current = drag_control(element)
                        if (
                            current
                            and current[0] != drag_origin[0]
                            and current[1:] != drag_origin[1:]
                        ):
                            raise PlaywrightError("Drag target changed before dispatch")
                        else:
                            pass
                else:
                    pass
            elif bundle_id(target.pid) == APP_IDS["safari"]:
                for point in (
                    target.point(action["x"], action["y"]),
                    target.point(action["to_x"], action["to_y"]),
                ):
                    safari_answers_point(point, "dragged")
            else:
                pass
            await still_ours()
            if page is not None:
                page.pressed_at, page.seen = time.monotonic(), False
            else:
                pass

        async def key_page_is_ours(record_press: bool, verb: str) -> ClickedPage | None:
            """Wait until a recently clicked Chromium web page with a known control has reacted."""
            if not has_chromium_pages(target.pid):
                return None
            else:
                pass
            page = self.clicked.get((target.pid, target.window))
            if (
                page is None
                or page.telling is None
                or page.pressed_at < time.monotonic() - PAGE_HANG_S
            ):
                return None
            else:
                pass
            focus_before = ax.focus(target.pid)
            focus_pages: list[AX.AXUIElementRef] = []
            if focus_before is not None:
                focus_pages, is_chrome = focus_web_pages(focus_before)
                if not focus_pages and is_chrome:
                    return None
                else:
                    pass
            else:
                pass
            answers = await page_answers(
                target.pid,
                None,
                page,
                check_input,
                focus=focus_before,
                focus_pages=focus_pages,
                window_bounds=target.bounds,
                for_keyboard=True,
            )
            if answers is False and page.pressed_at < time.monotonic() - PAGE_HANG_S:
                answers = page.telling = None
            else:
                pass
            if answers is False:
                raise PlaywrightError(
                    f"The page has not reacted since the last click, so nothing was {verb}; wait, then look again"
                )
            else:
                pass
            await still_ours()
            current_focus = ax.focus(target.pid)
            approved_focus = (
                expected_text_focus if expected_text_focus is not None else focus_before
            )
            if current_focus != approved_focus and not (
                accept_rebuilt_field
                and approved_focus is not None
                and self.is_rebuilt_focus(approved_focus, current_focus)
            ):
                raise PlaywrightError("Keyboard focus changed; action cancelled")
            else:
                pass
            return page if record_press else None

        async with (
            self.pointer_guard(target, action),
            self.key_delivery(target, action),
        ):
            await still_ours()
            self.acting_since = time.monotonic()
            if kind == "open_app":
                opened = await open_app(
                    action["name"], still_ours, behind=self.is_behind
                )
                if self.task_pid is not None:
                    self.task_pid = opened
                else:
                    pass
            elif is_unseen:
                await self.paste_unseen(target, action["text"], check_input)
            elif is_typing:
                safari_answers_keyboard("typed")
                await key_page_is_ours(record_press=False, verb="typed")
                was_rebuilt = await self.type_text(
                    target,
                    action["text"],
                    expected_text_focus,
                    accept_rebuilt_field,
                    check_input=check_input,
                )
                return {"typed_in_rebuilt_field": was_rebuilt}
            elif kind in ("key", "press_key", "enter"):
                safari_answers_keyboard("pressed")
                pressed_page = (
                    await key_page_is_ours(
                        record_press=presses_focused(action), verb="pressed"
                    )
                    if waits_for_page_answer(action)
                    else None
                )
                current_focus = ax.focus(target.pid)
                ax.check_input(current_focus)
                if (
                    expected_text_focus is not None
                    and current_focus != expected_text_focus
                ):
                    raise PlaywrightError("Keyboard focus changed; action cancelled")
                else:
                    pass
                key = "Enter" if kind == "enter" else action["key"]
                keypress(key)
                if pressed_page is not None:
                    pressed_page.pressed_at = time.monotonic()
                    pressed_page.seen = kind == "press_key"
                else:
                    pass
            elif kind == "hold":
                check_hold_time(action["ms"])
                safari_answers_keyboard("pressed")
                pressed_page = (
                    await key_page_is_ours(
                        record_press=presses_focused(action), verb="pressed"
                    )
                    if waits_for_page_answer(action)
                    else None
                )
                ax.check_input(ax.focus(target.pid))
                recorded_hold = False

                def record_hold_press() -> None:
                    nonlocal recorded_hold
                    if pressed_page is not None and not recorded_hold:
                        recorded_hold = True
                        pressed_page.pressed_at, pressed_page.seen = (
                            time.monotonic(),
                            False,
                        )
                    else:
                        pass

                def check_hold_target() -> None:
                    record_hold_press()
                    check_target()

                await hold(action["key"], action["ms"], check_hold_target)
                record_hold_press()
            elif kind in ("click", "double_click"):
                # From before this click, which can check twice.
                window_key = (target.pid, target.window)
                seen = window_key not in self.clicked or self.clicked[window_key].seen
                double = kind == "double_click"
                # Control means "add this one" as in the browser: a real Control-click is a right click on a Mac.
                held = [
                    "command" if key in ("control", "ctrl") else key
                    for key in action.get("modifiers", "").lower().split("+")
                    if key
                ]
                if control is None and listed_controls:
                    matches = matching_controls(
                        action.get("element", ""), listed_controls
                    )
                    screen_x, screen_y = target.point(action["x"], action["y"])
                    local_x = screen_x - target.display[0]
                    local_y = screen_y - target.display[1]
                    if matches and not any(
                        left <= local_x < right and top <= local_y < bottom
                        for entry in matches
                        for left, top, right, bottom in [entry["rect"]]
                    ):
                        hit = self.hit(target, action)
                        element = hit[0] if hit is not None else None
                        background = element is not None and ax.attribute(
                            element, "AXRole"
                        ) in (*ax.PAGE_ROLES, "AXGroup")
                        if background and ax.attribute(element, "AXRole") == "AXGroup":
                            children = ax.attribute(element, "AXChildren")
                            if (
                                children
                                and len(children) == 1
                                and ax.attribute(children[0], "AXRole")
                                in ("AXStaticText", "AXImage")
                            ):
                                background = False
                            else:
                                pass
                        else:
                            pass
                        wrong_control = ""
                        for _ in range(ax.MAX_DEPTH):
                            if element is None:
                                background = False
                                break
                            else:
                                role = ax.attribute(element, "AXRole")
                            if role in (
                                *ax.PRESSED_ROLES,
                                "AXCheckBox",
                                "AXRadioButton",
                                "AXTextField",
                                "AXTextArea",
                                "AXComboBox",
                            ):
                                hit_name = (
                                    ax.explicit_label(element)
                                    if role in ax.UNNAMED
                                    else ax.label(element)
                                )
                                label = " ".join(hit_name.split()).casefold()
                                if label and not any(
                                    " ".join(entry["name"].split()).casefold() == label
                                    for entry in matches
                                ):
                                    wrong_control = hit_name
                                else:
                                    pass
                                background = False
                                break
                            elif role in ax.PAGE_ROLES:
                                break
                            elif background:
                                error, actions = AX.AXUIElementCopyActionNames(
                                    element, None
                                )
                                if error or "AXPress" in (actions or ()):
                                    background = False
                                    break
                                else:
                                    pass
                            else:
                                pass
                            element = ax.attribute(element, "AXParent")
                        else:
                            background = False
                        if background or wrong_control:
                            hit_description = (
                                f"hits {wrong_control!r}"
                                if wrong_control
                                else "hits background"
                            )
                            raise PlaywrightError(
                                f"Click missed {action['element']!r}: the point is outside its listed bounds and {hit_description}; look again"
                            )
                        else:
                            pass
                    elif matches and not double:
                        hit = self.hit(target, action)
                        element = hit[0] if hit is not None else None
                        if element is not None and ax.attribute(element, "AXRole") in (
                            "AXStaticText",
                            "AXImage",
                        ):
                            element = ax.attribute(element, "AXParent")
                        else:
                            pass
                        control = next(
                            (
                                entry
                                for entry in matches
                                if entry["role"] in ax.SAME_ANYWHERE
                                and entry["element"] == element
                            ),
                            None,
                        )
                    else:
                        pass
                else:
                    pass
                listed_point = action["x"], action["y"]
                if control is None or not await self.press_listed(
                    target, action, control, double, bool(held), page_is_ours
                ):
                    if target.generation != self.monitor.generation:
                        raise UserActed()
                    if (
                        control is not None
                        and control.get("in_page")
                        and has_chromium_pages(target.pid)
                    ):
                        listed_parts = ax.pressable_parts(
                            ax.hit(*target.point(action["x"], action["y"])),
                            control["element"],
                        )
                    if (
                        expected_hits is not None
                        and listed_parts is not None
                        and listed_point != (action["x"], action["y"])
                        and not any(ax.is_control(part) for part in listed_parts)
                    ):
                        # press_listed checked the old place and found the same control here.
                        expected_hits = await self.settled_action_hits(target, action)
                    await still_ours()
                    fast = (
                        kind == "click"
                        and not held
                        and control is not None
                        and expected_hits is not None
                        and bool(expected_hits)
                        and expected_hits[0] is not None
                        and control["role"] in ax.SAME_ANYWHERE
                        and bool(control["name"])
                        and control["element"]
                        in (
                            expected_hits[0][0],
                            # A browser answers with the text in a button.
                            control.get("in_page")
                            and ax.control_around(expected_hits[0][0])[1],
                        )
                    )
                    point = target.point(action["x"], action["y"])
                    delivery = self.delivery_at(target, point, modifier_flags(held))
                    DELIVERY.set(delivery)
                    await click(
                        *point,
                        double,
                        page_is_ours,
                        modifier_flags(held),
                        **(
                            {
                                "hover_s": FAST_HOVER_S,
                                "hold_s": (
                                    PAGE_HOLD_S
                                    if control.get("in_page")
                                    else FAST_HOLD_S
                                ),
                            }
                            if fast
                            else {}
                        ),
                    )
                    execution_method = "pointer"
                    self.last_point = point
                    if self.task_pid is not None and delivery is not None:
                        # Note (Jiaxin Deng): the window of another app does not come to the front, so nothing else says that the
                        # task goes on in it.
                        self.task_pid = delivery.pid
                    else:
                        pass
                    # A click on a listed control or one that adds to a selection does not choose a place to type.
                    self.typing_target = (
                        target if control is None and not held else None
                    )
                    self.typing_deadline = time.monotonic() + TYPING_TARGET_S
                else:
                    execution_method = "accessibility"
                return {
                    "execution_method": execution_method,
                    "desktop_point": target.point(action["x"], action["y"]),
                }
            elif kind == "drag":
                start_x, start_y = target.point(action["x"], action["y"])
                end_x, end_y = target.point(action["to_x"], action["to_y"])
                drag_origin = (
                    drag_control(ax.hit(start_x, start_y))
                    if has_chromium_pages(target.pid)
                    else None
                )
                check_input()
                start, end = (
                    self.delivery_at(target, point, is_drag=True)
                    for point in ((start_x, start_y), (end_x, end_y))
                )
                if start and end and start.window == end.window:
                    DELIVERY.set(start)
                elif self.is_behind:
                    raise PlaywrightError(USER_ELSEWHERE_MESSAGE)
                else:
                    DELIVERY.set(None)
                await drag(start_x, start_y, end_x, end_y, drag_is_ours)
                return {"execution_method": "pointer"}
            elif kind == "scroll":
                if "x" in action:
                    point = target.point(action["x"], action["y"])
                else:
                    point = self.pointer_position(target)
                if "x" in action or delivers_to_windows():
                    DELIVERY.set(self.delivery_at(target, point))
                    await hover(*point)
                    await still_ours()
                    self.last_point = point
                else:
                    pass
                scroll(action["dy"])
                return {"execution_method": "pointer", "desktop_point": point}
            else:
                raise PlaywrightError(f"Unsupported macOS action {kind!r}")
