"""Record the default Windows microphone: 16 kHz mono 16-bit PCM on standard output, READY or ERROR on standard error."""

from __future__ import annotations

import ctypes
import sys
from ctypes import wintypes
from typing import BinaryIO, TextIO

SAMPLE_RATE = 16000
FRAME_BYTES = 4096
BUFFER_COUNT = 8
# A frame is 128 ms long, so a second without one means that the device is gone.
FRAME_TIMEOUT_MILLISECONDS = 1000
# A Bluetooth headset needs longer to turn its microphone on.
STARTUP_TIMEOUT_MILLISECONDS = 4000
WAVE_FORMAT_PCM = 1
# Windows picks the default device and converts its format to the one asked for.
WAVE_MAPPER = 0xFFFFFFFF
CALLBACK_EVENT = 0x00050000
WHDR_DONE = 0x00000001
WAIT_OBJECT_0 = 0


class WAVEFORMATEX(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("wFormatTag", wintypes.WORD),
        ("nChannels", wintypes.WORD),
        ("nSamplesPerSec", wintypes.DWORD),
        ("nAvgBytesPerSec", wintypes.DWORD),
        ("nBlockAlign", wintypes.WORD),
        ("wBitsPerSample", wintypes.WORD),
        ("cbSize", wintypes.WORD),
    ]


class WAVEHDR(ctypes.Structure):
    _fields_ = [
        ("lpData", ctypes.c_void_p),
        ("dwBufferLength", wintypes.DWORD),
        ("dwBytesRecorded", wintypes.DWORD),
        ("dwUser", ctypes.c_size_t),
        ("dwFlags", wintypes.DWORD),
        ("dwLoops", wintypes.DWORD),
        ("lpNext", ctypes.c_void_p),
        ("reserved", ctypes.c_size_t),
    ]


def check(result: int, chinese: bool) -> None:
    if result:
        raise OSError(
            f"无法打开麦克风，请检查设备与系统麦克风权限（{result}）。"
            if chinese
            else f"The microphone could not be opened ({result}). Check the device and its permission in Settings."
        )
    else:
        pass


def record(
    winmm: ctypes.CDLL,
    kernel32: ctypes.CDLL,
    audio: BinaryIO,
    status: TextIO,
    chinese: bool,
) -> None:
    """Copy the microphone to audio until writing or recording fails."""
    device = wintypes.HANDLE()
    filled = kernel32.CreateEventW(None, False, False, None)
    wave_format = WAVEFORMATEX(
        WAVE_FORMAT_PCM, 1, SAMPLE_RATE, SAMPLE_RATE * 2, 2, 16, 0
    )
    check(
        winmm.waveInOpen(
            ctypes.byref(device),
            WAVE_MAPPER,
            ctypes.byref(wave_format),
            filled,
            None,
            CALLBACK_EVENT,
        ),
        chinese,
    )
    size = ctypes.sizeof(WAVEHDR)
    buffers = [ctypes.create_string_buffer(FRAME_BYTES) for _ in range(BUFFER_COUNT)]
    headers = [
        WAVEHDR(lpData=ctypes.addressof(buffer), dwBufferLength=FRAME_BYTES)
        for buffer in buffers
    ]
    try:
        for header in headers:
            check(
                winmm.waveInPrepareHeader(device, ctypes.byref(header), size), chinese
            )
            check(winmm.waveInAddBuffer(device, ctypes.byref(header), size), chinese)
        check(winmm.waveInStart(device), chinese)
        # Windows fills the buffers in the order they were added.
        index = 0
        timeout_milliseconds = STARTUP_TIMEOUT_MILLISECONDS
        while True:
            header, buffer = headers[index], buffers[index]
            while not header.dwFlags & WHDR_DONE:
                waited = kernel32.WaitForSingleObject(filled, timeout_milliseconds)
                if waited != WAIT_OBJECT_0 and not header.dwFlags & WHDR_DONE:
                    raise OSError(
                        "麦克风已断开，请检查设备与系统麦克风权限。"
                        if chinese
                        else "The microphone was disconnected. Check the device and its permission in Settings."
                    )
                else:
                    pass
            if timeout_milliseconds == STARTUP_TIMEOUT_MILLISECONDS:
                status.write("READY\n")
                status.flush()
                timeout_milliseconds = FRAME_TIMEOUT_MILLISECONDS
            else:
                pass
            audio.write(buffer.raw[: header.dwBytesRecorded])
            audio.flush()
            header.dwFlags &= ~WHDR_DONE
            check(winmm.waveInAddBuffer(device, ctypes.byref(header), size), chinese)
            index = (index + 1) % BUFFER_COUNT
    finally:
        winmm.waveInReset(device)
        for header in headers:
            winmm.waveInUnprepareHeader(device, ctypes.byref(header), size)
        winmm.waveInClose(device)
        kernel32.CloseHandle(filled)


def main() -> None:
    winmm, kernel32 = ctypes.WinDLL("winmm"), ctypes.WinDLL("kernel32")
    kernel32.CreateEventW.restype = wintypes.HANDLE
    kernel32.CreateEventW.argtypes = [
        ctypes.c_void_p,
        wintypes.BOOL,
        wintypes.BOOL,
        wintypes.LPCWSTR,
    ]
    kernel32.WaitForSingleObject.restype = wintypes.DWORD
    kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    winmm.waveInOpen.argtypes = [
        ctypes.POINTER(wintypes.HANDLE),
        wintypes.UINT,
        ctypes.POINTER(WAVEFORMATEX),
        wintypes.HANDLE,
        ctypes.c_void_p,
        wintypes.DWORD,
    ]
    for name in ("waveInPrepareHeader", "waveInUnprepareHeader", "waveInAddBuffer"):
        getattr(winmm, name).argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(WAVEHDR),
            wintypes.UINT,
        ]
    for name in ("waveInStart", "waveInReset", "waveInClose"):
        getattr(winmm, name).argtypes = [wintypes.HANDLE]
    # The gateway reads the messages as UTF-8, whatever the console's code page.
    sys.stderr.reconfigure(encoding="utf-8")
    try:
        record(winmm, kernel32, sys.stdout.buffer, sys.stderr, "--chinese" in sys.argv)
    except BrokenPipeError:
        # The gateway is gone.
        pass
    except OSError as error:
        sys.stderr.write(f"ERROR {error}\n")
        sys.stderr.flush()


if __name__ == "__main__":
    main()
