"""Check Windows UIA against a real overlay and bound the lifetime of its helper processes."""

from __future__ import annotations

import asyncio
import ctypes
import queue
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest

if sys.platform == "win32":
    from gateway.desktop import uia
    from gateway.desktop import windows as windows_desktop

ON_WINDOWS = pytest.mark.skipif(sys.platform != "win32", reason="Windows desktop")
_PROBE_TIMEOUT_S = 10.0

_TARGET_APP_PROBE_SCRIPT = """
import ctypes, sys, threading
from ctypes import wintypes

ctypes.windll.shcore.SetProcessDpiAwareness(2)
user32 = ctypes.windll.user32
WNDPROC = ctypes.WINFUNCTYPE(
    ctypes.c_longlong, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM
)
user32.DefWindowProcW.argtypes = [
    wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM
]
user32.DefWindowProcW.restype = ctypes.c_longlong

class WNDCLASSW(ctypes.Structure):
    _fields_ = [
        ("style", wintypes.UINT),
        ("lpfnWndProc", WNDPROC),
        ("cbClsExtra", ctypes.c_int),
        ("cbWndExtra", ctypes.c_int),
        ("hInstance", wintypes.HINSTANCE),
        ("hIcon", wintypes.HICON),
        ("hCursor", wintypes.HANDLE),
        ("hbrBackground", wintypes.HBRUSH),
        ("lpszMenuName", wintypes.LPCWSTR),
        ("lpszClassName", wintypes.LPCWSTR),
    ]

proc = WNDPROC(lambda h, m, w, l: user32.DefWindowProcW(h, m, w, l))
hinst = ctypes.windll.kernel32.GetModuleHandleW(None)
wc = WNDCLASSW(0, proc, 0, 0, hinst, None, None, None, None, "SGLiveTargetAppProbe")
user32.RegisterClassW(ctypes.byref(wc))
hwnd = user32.CreateWindowExW(
    0x00000008,
    "SGLiveTargetAppProbe",
    "Checkout",
    0x10CF0000,
    140,
    140,
    340,
    180,
    0,
    0,
    hinst,
    0,
)
btn = user32.CreateWindowExW(
    0, "BUTTON", "Pay now", 0x50000000, 20, 20, 220, 80, hwnd, 101, hinst, 0
)
rect = wintypes.RECT()
user32.GetWindowRect(btn, ctypes.byref(rect))
cx, cy = (rect.left + rect.right) // 2, (rect.top + rect.bottom) // 2
print(
    f"READY {hwnd} {rect.left} {rect.top} {rect.right - rect.left} {rect.bottom - rect.top} {cx} {cy}",
    flush=True,
)

quit_flag = threading.Event()
def reader():
    for line in sys.stdin:
        if line.strip() == "quit":
            quit_flag.set()
            user32.PostMessageW(hwnd, 0x0010, 0, 0)
            return
threading.Thread(target=reader, daemon=True).start()

msg = wintypes.MSG()
while not quit_flag.is_set() and user32.GetMessageW(ctypes.byref(msg), 0, 0, 0) > 0:
    user32.TranslateMessage(ctypes.byref(msg))
    user32.DispatchMessageW(ctypes.byref(msg))
"""

_BAR_PROBE_SCRIPT = """
import ctypes, os, queue, sys, threading, tkinter
from PIL import Image
from gateway.bar.windows import PictureWindow, TextField, user32

ctypes.windll.shcore.SetProcessDpiAwareness(2)
target_hwnd, left, top, width, height = map(int, sys.argv[1:6])
root = tkinter.Tk()
panel = PictureWindow(root, f"{width}x{height}+{left}+{top}", is_shown=True)
if not panel.is_excluded:
    panel.close()
    root.destroy()
    print("SKIP no_capture_exclusion", flush=True)
    raise SystemExit(0)
panel.show(Image.new("RGBA", (width, height), (30, 30, 30, 230)), left, top)
panel.set_click_through(False)
field = TextField(root, 1.0)
field.changed = lambda: field.place(left, top, width, height)
root.update()
print(f"READY {os.getpid()}", flush=True)

commands = queue.Queue()
threading.Thread(
    target=lambda: [commands.put(line.strip()) for line in sys.stdin], daemon=True
).start()

def poll():
    try:
        cmd = commands.get_nowait()
    except queue.Empty:
        root.after(10, poll)
        return
    if cmd == "lock":
        panel.set_click_through(True)
        field.close(submit=False)
        root.update()
        print("OK lock", flush=True)
    elif cmd == "unlock":
        panel.set_click_through(False)
        root.update()
        print("OK unlock", flush=True)
    elif cmd == "open_field":
        user32.SetForegroundWindow(target_hwnd)
        root.update()
        field.open(None)
        root.update()
        print("OK open_field", flush=True)
    elif cmd == "quit":
        panel.close()
        root.destroy()
        return
    root.after(10, poll)

root.after(10, poll)
root.mainloop()
"""


class _ProbeProcess:
    """Subprocess wrapper with bounded timeouts for line-based probe protocols."""

    def __init__(self, script: str, *args: str) -> None:
        self.proc = subprocess.Popen(
            [sys.executable, "-c", script, *args],
            cwd=Path(__file__).resolve().parents[1],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self._lines: queue.Queue[str | None] = queue.Queue()
        self._stderr: list[str] = []
        self.readers = [
            threading.Thread(target=read, daemon=True)
            for read in (self._read_stdout, self._read_stderr)
        ]
        for reader in self.readers:
            reader.start()

    def _read_stdout(self) -> None:
        assert self.proc.stdout is not None
        try:
            for line in self.proc.stdout:
                self._lines.put(line.strip())
        finally:
            self._lines.put(None)

    def _read_stderr(self) -> None:
        assert self.proc.stderr is not None
        for line in self.proc.stderr:
            self._stderr.append(line.rstrip())

    def read_until(
        self,
        predicate: Callable[[str], bool],
        waiting_for: str,
        timeout_s: float = _PROBE_TIMEOUT_S,
    ) -> str:
        deadline = time.monotonic() + timeout_s
        seen: list[str] = []
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise AssertionError(
                    f"Timed out after {timeout_s}s waiting for {waiting_for} "
                    f"(returncode={self.proc.poll()}, seen={seen!r}, stderr={self._stderr!r})"
                )
            try:
                line = self._lines.get(timeout=remaining)
            except queue.Empty:
                raise AssertionError(
                    f"Timed out after {timeout_s}s waiting for {waiting_for} "
                    f"(returncode={self.proc.poll()}, seen={seen!r}, stderr={self._stderr!r})"
                ) from None
            if line is None:
                raise AssertionError(
                    f"Probe process exited before {waiting_for} "
                    f"(returncode={self.proc.poll()}, seen={seen!r}, stderr={self._stderr!r})"
                )
            seen.append(line)
            if predicate(line):
                return line

    def send_command(self, command: str, timeout_s: float = _PROBE_TIMEOUT_S) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(command + "\n")
        self.proc.stdin.flush()
        self.read_until(
            lambda line: line == f"OK {command}",
            f"OK {command}",
            timeout_s=timeout_s,
        )

    def close(self) -> None:
        if self.proc.poll() is None and self.proc.stdin is not None:
            try:
                self.proc.stdin.write("quit\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=3)
            except (OSError, subprocess.TimeoutExpired):
                pass
        if self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait(timeout=5)
        for reader in self.readers:
            reader.join(timeout=1)
        for stream in (self.proc.stdin, self.proc.stdout, self.proc.stderr):
            if stream is not None:
                stream.close()


def _has_interactive_windows_desktop() -> bool:
    """Whether this process runs on an active, non-secure interactive Windows desktop."""
    station = windows_desktop.user_object_name(
        windows_desktop.user32.GetProcessWindowStation()
    )
    if not station or station.lower() != "winsta0":
        return False
    if windows_desktop.is_secure_desktop():
        return False
    return (
        windows_desktop.user32.GetSystemMetrics(0) > 0
        and windows_desktop.user32.GetSystemMetrics(1) > 0
    )


@ON_WINDOWS
def test_real_windows_uia_hit_point_sees_control_behind_bar_after_pointer_lock() -> (
    None
):
    pytest.importorskip("tkinter")
    if not _has_interactive_windows_desktop():
        pytest.skip("Interactive Windows desktop is unavailable in this session")

    ctypes.windll.shcore.SetProcessDpiAwareness(2)
    app_probe = _ProbeProcess(_TARGET_APP_PROBE_SCRIPT)
    bar_probe: _ProbeProcess | None = None
    try:
        ready = app_probe.read_until(
            lambda line: line.startswith("READY "), "target app READY"
        )
        _, hwnd_s, left_s, top_s, width_s, height_s, cx_s, cy_s = ready.split()
        cx, cy = int(cx_s), int(cy_s)

        bar_probe = _ProbeProcess(
            _BAR_PROBE_SCRIPT, hwnd_s, left_s, top_s, width_s, height_s
        )
        bar_ready = bar_probe.read_until(
            lambda line: line.startswith(("READY ", "SKIP ")), "bar probe READY"
        )
        if bar_ready.startswith("SKIP "):
            pytest.skip("WDA_EXCLUDEFROMCAPTURE is unavailable in this session")
        bar_pid = int(bar_ready.split()[1])

        # Without pointer lock, the interactive PictureWindow obscures the button below.
        assert windows_desktop.process_at(cx, cy) == bar_pid
        blocked = uia.THREAD.submit(uia.hit_point, cx, cy).result(timeout=5)
        assert blocked is not None
        assert blocked["labels"] == ()
        assert blocked["is_page"] is True

        # With DesktopPage.action_hits locking the real bar process, UIA sees Pay now.
        page = windows_desktop.DesktopPage.__new__(windows_desktop.DesktopPage)
        page.mouse = windows_desktop.DesktopMouse()

        async def lock_pointer() -> int:
            assert bar_probe is not None
            bar_probe.send_command("lock")
            return 1

        def unlock_pointer(pointer_id: int) -> None:
            assert bar_probe is not None
            bar_probe.send_command("unlock")

        page.pointer_bar = Mock(
            window_process_id=bar_pid,
            lock_pointer=AsyncMock(side_effect=lock_pointer),
            unlock_pointer=Mock(side_effect=unlock_pointer),
        )
        width, height = page.mouse.size
        gx = (cx + 0.5) / width * 1000
        gy = (cy + 0.5) / height * 1000

        async def run() -> None:
            # First test interactive PictureWindow covering Pay now.
            (hit,) = await page.action_hits(0, {"action": "click", "x": gx, "y": gy})
            assert hit is not None and hit[1] == "Pay now"

            # Next test an open TextField covering Pay now as well.
            assert bar_probe is not None
            bar_probe.send_command("open_field")
            assert windows_desktop.process_at(cx, cy) == bar_pid
            (hit_after_field,) = await page.action_hits(
                0, {"action": "click", "x": gx, "y": gy}
            )
            assert hit_after_field is not None and hit_after_field[1] == "Pay now"

        asyncio.run(run())
    finally:
        try:
            if bar_probe is not None:
                bar_probe.close()
        finally:
            app_probe.close()


def test_probe_reports_missing_ack_and_reaps_child() -> None:
    probe = _ProbeProcess(
        "import sys; print('READY', flush=True); "
        "next(line for line in sys.stdin if line.strip() == 'quit')"
    )
    try:
        probe.read_until(lambda line: line == "READY", "startup")
        with pytest.raises(
            AssertionError, match="Timed out .*OK lock .*returncode=None"
        ):
            probe.send_command("lock", timeout_s=0.1)
    finally:
        probe.close()
    assert probe.proc.poll() is not None


@ON_WINDOWS
@pytest.mark.parametrize("station, secure", [("Service", False), ("WinSta0", True)])
def test_probe_skips_noninteractive_desktops(
    monkeypatch: pytest.MonkeyPatch, station: str, secure: bool
) -> None:
    monkeypatch.setattr(windows_desktop, "user_object_name", lambda handle: station)
    monkeypatch.setattr(windows_desktop, "is_secure_desktop", lambda: secure)
    assert not _has_interactive_windows_desktop()
