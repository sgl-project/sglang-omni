"""Event-driven Windows digitizer input for an active desktop task."""

from __future__ import annotations

import asyncio
import ctypes
import logging
import os
import threading
from ctypes import byref, c_ubyte, sizeof
from ctypes.wintypes import (
    BOOL,
    DWORD,
    HANDLE,
    HWND,
    INT,
    LPARAM,
    LPCWSTR,
    LPVOID,
    LPWSTR,
    MSG,
    RECT,
    USHORT,
    WCHAR,
    WPARAM,
)
from typing import Protocol

from gateway.desktop.windows import InputListeners, process_at, window_process_id

logger = logging.getLogger(__name__)

USER = ctypes.WinDLL("user32", use_last_error=True)
KERNEL = ctypes.WinDLL("kernel32", use_last_error=True)
HID = ctypes.WinDLL("hid", use_last_error=True)
DIGITIZER, TIP = 0x0D, 0x42
GENERIC_DESKTOP, AXIS_X, AXIS_Y = 0x01, 0x30, 0x31
USAGES = (1, 2, 4)  # Digitizer, Pen, Touch Screen. Excludes touchpads.
RID_INPUT = 0x10000003
RIDI_PREPARSEDDATA = 0x20000005
HIDP_STATUS_SUCCESS = 0x110000
ERROR_INSUFFICIENT_BUFFER = 122
MAX_PACKET_BYTES = 1 << 20
HWND_MESSAGE = -3
SM_DIGITIZER = 94
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
RIM_TYPEHID = 2
NID_READY, NID_TOUCH_OR_PEN = 0x80, 0x0F
WM_DEVICE, WM_INPUT, WM_STOP = 0xFE, 0xFF, 0x8001
INPUTSINK, DEVNOTIFY, REMOVE = 0x100, 0x2000, 1


def bind(
    library: ctypes.WinDLL,
    name: str,
    result: type[ctypes._SimpleCData],
    *args: type[ctypes._SimpleCData],
) -> ctypes._CFuncPtr:
    function = getattr(library, name)
    function.restype, function.argtypes = result, args
    return function


class Registration(ctypes.Structure):
    _fields_ = [("page", USHORT), ("usage", USHORT), ("flags", DWORD), ("target", HWND)]


class PointerDevice(ctypes.Structure):
    # POINTER_DEVICE_INFO
    _fields_ = [
        ("orientation", DWORD),
        ("device", HANDLE),
        ("kind", DWORD),
        ("monitor", HANDLE),
        ("cursor", DWORD),
        ("contacts", USHORT),
        ("product", WCHAR * 520),
    ]


class PointerProperty(ctypes.Structure):
    # POINTER_DEVICE_PROPERTY
    _fields_ = [
        ("minimum", ctypes.c_long),
        ("maximum", ctypes.c_long),
        ("physical_and_units", DWORD * 4),
        ("page", USHORT),
        ("usage", USHORT),
    ]


class Header(ctypes.Structure):
    _fields_ = [
        ("kind", DWORD),
        ("size", DWORD),
        ("device", HANDLE),
        ("param", ctypes.c_size_t),
    ]


class Caps(ctypes.Structure):
    # HIDP_CAPS
    _fields_ = [
        ("usage", USHORT),
        ("page", USHORT),
        ("length", USHORT),
        ("unused", USHORT * 20),
        ("buttons", USHORT),
        ("values", USHORT),
        ("indices", USHORT),
        ("other", USHORT * 6),
    ]


class Button(ctypes.Structure):
    # HIDP_BUTTON_CAPS, including the Range / NotRange union at offset 56.
    _fields_ = [
        ("page", USHORT),
        ("report", c_ubyte),
        ("alias", c_ubyte),
        ("bit_field", USHORT),
        ("link", USHORT),
        ("link_usage", USHORT),
        ("link_page", USHORT),
        ("ranged", c_ubyte),
        ("flags", c_ubyte * 3),
        ("reserved", DWORD * 10),
        ("low", USHORT),
        ("high", USHORT),
        ("other", USHORT * 6),
    ]


foreground = bind(USER, "GetForegroundWindow", LPVOID)
open_process = bind(KERNEL, "OpenProcess", HANDLE, DWORD, BOOL, DWORD)
query_image = bind(
    KERNEL, "QueryFullProcessImageNameW", BOOL, HANDLE, DWORD, LPWSTR, LPVOID
)
close_handle = bind(KERNEL, "CloseHandle", BOOL, HANDLE)
create_window = bind(
    USER,
    "CreateWindowExW",
    HWND,
    DWORD,
    LPCWSTR,
    LPCWSTR,
    DWORD,
    INT,
    INT,
    INT,
    INT,
    LPVOID,
    LPVOID,
    LPVOID,
    LPVOID,
)
destroy_window = bind(USER, "DestroyWindow", BOOL, HWND)
get_message = bind(USER, "GetMessageW", INT, LPVOID, HWND, DWORD, DWORD)
post_message = bind(USER, "PostMessageW", BOOL, HWND, DWORD, WPARAM, LPARAM)
post_thread_message = bind(
    USER, "PostThreadMessageW", BOOL, DWORD, DWORD, WPARAM, LPARAM
)
dispatch_message = bind(USER, "DispatchMessageW", LPARAM, LPVOID)
read_input = bind(USER, "GetRawInputData", DWORD, LPVOID, DWORD, LPVOID, LPVOID, DWORD)
get_device_info = bind(
    USER, "GetRawInputDeviceInfoW", DWORD, LPVOID, DWORD, LPVOID, LPVOID
)
get_pointer = bind(USER, "GetPointerDevice", BOOL, HANDLE, LPVOID)
get_rects = bind(USER, "GetPointerDeviceRects", BOOL, HANDLE, LPVOID, LPVOID)
get_properties = bind(USER, "GetPointerDeviceProperties", BOOL, HANDLE, LPVOID, LPVOID)
get_value = bind(
    HID,
    "HidP_GetUsageValue",
    DWORD,
    INT,
    USHORT,
    USHORT,
    USHORT,
    LPVOID,
    LPVOID,
    LPVOID,
    DWORD,
)
get_caps = bind(HID, "HidP_GetCaps", DWORD, LPVOID, LPVOID)
get_buttons = bind(HID, "HidP_GetButtonCaps", DWORD, INT, LPVOID, LPVOID, LPVOID)
get_usages = bind(
    HID, "HidP_GetUsagesEx", DWORD, INT, USHORT, LPVOID, LPVOID, LPVOID, LPVOID, DWORD
)
registered_devices = bind(
    USER, "GetRegisteredRawInputDevices", DWORD, LPVOID, LPVOID, DWORD
)
register_devices = bind(USER, "RegisterRawInputDevices", BOOL, LPVOID, DWORD, DWORD)


def browser_window(hwnd: int, allowed: frozenset[str]) -> bool:
    process_id = window_process_id(hwnd)
    if not process_id:
        return False
    handle = open_process(PROCESS_QUERY_LIMITED_INFORMATION, False, process_id)
    if not handle:
        return False
    try:
        capacity = DWORD(2048)
        path = ctypes.create_unicode_buffer(capacity.value)
        return bool(
            query_image(handle, 0, path, byref(capacity))
            and os.path.basename(path.value).lower() in allowed
        )
    finally:
        close_handle(handle)


def check_result(value: int) -> int:
    if value == 0xFFFFFFFF:
        raise ctypes.WinError(ctypes.get_last_error())
    return value


def registrations() -> dict[int, int | None]:
    capacity = DWORD(len(USAGES))
    for attempt in range(3):
        entries = (Registration * capacity.value)()
        try:
            count = check_result(
                registered_devices(entries, byref(capacity), sizeof(Registration))
            )
            break
        except OSError as error:
            if error.winerror != ERROR_INSUFFICIENT_BUFFER or attempt == 2:
                raise
    return {
        registration.usage: registration.target
        for registration in entries[:count]
        if registration.page == DIGITIZER
    }


def configure(usages: tuple[int, ...], hwnd: int | None) -> None:
    flags = INPUTSINK | DEVNOTIFY if hwnd else REMOVE
    items = (Registration * len(usages))(
        *(Registration(DIGITIZER, usage, flags, hwnd) for usage in usages)
    )
    if usages and not register_devices(items, len(items), sizeof(Registration)):
        raise ctypes.WinError(ctypes.get_last_error())


def check_hid(status: int) -> None:
    if status != HIDP_STATUS_SUCCESS:
        raise ValueError(f"HID status {status:#x}")


class Device:
    """Decode only report IDs that expose a digitizer Tip Switch."""

    def __init__(self, handle: int) -> None:
        capacity = DWORD()
        check_result(get_device_info(handle, RIDI_PREPARSEDDATA, None, byref(capacity)))
        if not 0 < capacity.value <= MAX_PACKET_BYTES:
            raise ValueError("Invalid descriptor size")
        self.data = ctypes.create_string_buffer(capacity.value)
        check_result(
            get_device_info(handle, RIDI_PREPARSEDDATA, self.data, byref(capacity))
        )
        caps = Caps()
        check_hid(get_caps(self.data, byref(caps)))
        if caps.page != DIGITIZER or caps.usage not in USAGES:
            raise ValueError("Unsupported digitizer collection")
        self.usage, self.length = caps.usage, caps.length
        count = USHORT(caps.buttons)
        buttons = (Button * count.value)()
        if count.value:
            check_hid(get_buttons(0, buttons, byref(count), self.data))
        self.handle = handle
        self.ids: dict[int, list[int]] = {}
        for button in buttons[: count.value]:
            high = button.high if button.ranged else button.low
            if button.page == DIGITIZER and button.low <= TIP <= high:
                self.ids.setdefault(button.report, []).append(button.link)
        self.axes: dict[int, tuple[int, int]] = {}
        self.pairs = ((USHORT * 2) * max(32, caps.indices + 1))()
        self.down: set[int] = set()

    def decode(self, address: int, length: int, link: int = 0) -> set[int]:
        capacity = DWORD(len(self.pairs))
        check_hid(
            get_usages(0, link, self.pairs, byref(capacity), self.data, address, length)
        )
        return {
            usage for usage, page in self.pairs[: capacity.value] if page == DIGITIZER
        }

    def target_process(self, address: int, length: int) -> int | None:
        """Identify the window under a new tip even when the bar leaves focus in the browser."""
        if not self.axes:
            count = DWORD()
            if not get_properties(self.handle, byref(count), None) or not count.value:
                return None
            properties = (PointerProperty * count.value)()
            if not get_properties(self.handle, byref(count), properties):
                return None
            self.axes = {
                p.usage: (p.minimum, p.maximum)
                for p in properties[: count.value]
                if p.page == GENERIC_DESKTOP and p.usage in (AXIS_X, AXIS_Y)
            }
        links = self.ids[c_ubyte.from_address(address).value]
        # Multiple fingers can occupy different link collections in the same report.
        for link in links:
            if len(links) > 1 and TIP not in self.decode(address, length, link):
                continue
            position: list[float] = []
            for axis in (AXIS_X, AXIS_Y):
                low, high = self.axes.get(axis, (0, 0))
                value = DWORD()
                status = get_value(
                    0,
                    GENERIC_DESKTOP,
                    link,
                    axis,
                    byref(value),
                    self.data,
                    address,
                    length,
                )
                if (
                    status != HIDP_STATUS_SUCCESS
                    or not 0 <= low <= value.value <= high
                    or high == low
                ):
                    return None
                position.append((value.value - low) / (high - low))
            break
        else:
            return None
        info, physical, display = PointerDevice(), RECT(), RECT()
        if not get_pointer(self.handle, byref(info)) or not get_rects(
            self.handle, byref(physical), byref(display)
        ):
            return None
        width, height = display.right - display.left, display.bottom - display.top
        if width <= 0 or height <= 0 or not 1 <= info.orientation <= 4:
            return None
        x, y = position
        # Undo the clockwise display rotation to map digitizer axes to desktop pixels.
        for _ in range(info.orientation - 1):
            x, y = y, 1 - x
        return process_at(
            display.left + round(x * (width - 1)), display.top + round(y * (height - 1))
        )

    def pressed(self, address: int, length: int) -> bool:
        report = c_ubyte.from_address(address).value
        if length != self.length or report not in self.ids:
            return False
        if TIP not in self.decode(address, length):
            self.down.discard(report)
        elif report not in self.down:
            self.down.add(report)
            return True
        return False


class ActiveTask(Protocol):
    def __call__(self) -> asyncio.Task | None: ...


class Contact(Protocol):
    def __call__(self, task: asyncio.Task, window: int) -> None: ...


class Receiver(threading.Thread):
    """One message-only window. Registration and cleanup belong to its thread."""

    def __init__(
        self, current: ActiveTask, contact: Contact, allowed: frozenset[str]
    ) -> None:
        super().__init__(name="sglive-digitizer", daemon=True)
        self.current, self.contact, self.allowed = current, contact, allowed
        self.ready = threading.Event()
        self.closing = threading.Event()
        self.hwnd: int | None = None
        self.monitor: InputListeners | None = None
        self.devices: dict[int, Device] = {}
        self.buffer = ctypes.create_string_buffer(512)

    def matches(self, window: int) -> bool:
        return (
            not self.closing.is_set()
            and window == foreground()
            and browser_window(window, self.allowed)
        )

    def packet(self, handle: int) -> None:
        task = self.current()
        offset = sizeof(Header) + 8  # RAWHID.dwSizeHid, dwCount
        capacity = DWORD(sizeof(self.buffer))
        count = read_input(
            handle, RID_INPUT, self.buffer, byref(capacity), sizeof(Header)
        )
        if (
            count == 0xFFFFFFFF
            and ctypes.get_last_error() == ERROR_INSUFFICIENT_BUFFER
            and sizeof(self.buffer) < capacity.value <= MAX_PACKET_BYTES
        ):
            self.buffer = ctypes.create_string_buffer(capacity.value)
            count = read_input(
                handle, RID_INPUT, self.buffer, byref(capacity), sizeof(Header)
            )
        if check_result(count) < offset:
            return
        head = Header.from_buffer(self.buffer)
        length, total = (DWORD * 2).from_buffer(self.buffer, sizeof(Header))
        if (
            head.kind != RIM_TYPEHID
            or not head.device
            or count != head.size
            or not length
            or length * total > count - offset
        ):
            return
        if head.device not in self.devices:
            self.devices[head.device] = Device(head.device)
        device = self.devices[head.device]
        for index in range(total):
            address = ctypes.addressof(self.buffer) + offset + index * length
            # Track releases and presses even while idle so a held tip cannot stop the next task.
            if device.pressed(address, length) and task is not None:
                window = foreground()
                if not window or not self.matches(window):
                    continue
                bar = self.monitor.bar if self.monitor is not None else None
                if bar is not None:
                    # A missing hit leaves the decision to the native hook, which knows its target.
                    target = device.target_process(address, length)
                    if target is None or target == bar.window_process_id:
                        continue
                self.contact(task, window)

    def run(self) -> None:
        # A process has one Raw Input target per collection. Respect other owners.
        try:
            if registrations().keys() & {0, *USAGES}:
                logger.warning(
                    "Skipping browser touch and pen input because a digitizer is already registered"
                )
                return
            if self.closing.is_set():
                return
            hwnd = create_window(
                0, "STATIC", "", 0, 0, 0, 0, 0, HWND_MESSAGE, None, None, None
            )
            if not hwnd:
                raise ctypes.WinError(ctypes.get_last_error())
            if self.closing.is_set():
                destroy_window(hwnd)
                return
            try:
                configure(USAGES, hwnd)
                self.hwnd = hwnd
                self.ready.set()
                msg = MSG()
                while not self.closing.is_set():
                    result = get_message(byref(msg), None, 0, 0)
                    if result == -1:
                        raise ctypes.WinError(ctypes.get_last_error())
                    if not result or msg.message == WM_STOP:
                        break
                    if msg.message == WM_DEVICE:
                        self.devices.pop(msg.lParam, None)
                    if msg.message == WM_INPUT:
                        try:
                            self.packet(msg.lParam)
                        except (OSError, ValueError):
                            logger.debug("Unsupported HID packet", exc_info=True)
                    dispatch_message(byref(msg))
            finally:
                self.hwnd = None
                try:
                    owned = registrations()
                    configure(
                        tuple(usage for usage in USAGES if owned.get(usage) == hwnd),
                        None,
                    )
                finally:
                    destroy_window(hwnd)
        except OSError:
            logger.warning("Windows digitizer unavailable", exc_info=True)
        finally:
            self.closing.set()
            self.ready.set()

    def stop(self, timeout: float = 1) -> None:
        self.closing.set()
        hwnd = self.hwnd
        if hwnd and not post_message(hwnd, WM_STOP, 0, 0):
            thread_id = self.native_id
            if thread_id is None or not post_thread_message(thread_id, WM_STOP, 0, 0):
                logger.warning("Could not wake the Windows digitizer thread")
        self.join(timeout)
        if self.is_alive():
            logger.warning("Windows digitizer thread did not stop in time")


def is_ready() -> bool:
    try:
        flags = USER.GetSystemMetrics(SM_DIGITIZER)
    except (OSError, RuntimeError):
        logger.warning("Windows digitizer unavailable", exc_info=True)
        return False
    return bool(flags & NID_READY and flags & NID_TOUCH_OR_PEN)


def start_receiver(
    current: ActiveTask, contact: Contact, allowed: frozenset[str]
) -> Receiver | None:
    receiver = Receiver(current, contact, allowed)
    receiver.start()
    if not receiver.ready.wait(timeout=1):
        receiver.stop(timeout=0)
        return None
    return receiver if receiver.hwnd else None
