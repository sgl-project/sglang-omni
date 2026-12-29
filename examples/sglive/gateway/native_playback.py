"""Play spoken replies for the floating controls, which have no browser to play them."""

from __future__ import annotations

import base64
import ctypes
import queue
import sys
import threading
import time
from collections import deque
from collections.abc import Callable
from ctypes import wintypes
from typing import Literal, NamedTuple, Protocol

from gateway.native_mic_windows import (
    CALLBACK_EVENT,
    WAVE_FORMAT_PCM,
    WAVE_MAPPER,
    WAVEFORMATEX,
    WAVEHDR,
    WHDR_DONE,
)

SAMPLE_BYTES = 2
FRONT_SAMPLE_RATE = 24000
# The device holds 0.2 s, enough to bridge a busy moment. A stop clears it too.
BLOCK_SECONDS = 0.05
BUFFER_COUNT = 4
# The next reply after a pause opens the speaker that is the default by then.
IDLE_SECONDS = 5.0
WAIT_SECONDS = 0.5
AudioKind = Literal["tts", "front"]


class AudioFormat(NamedTuple):
    sample_rate: int
    channels: int

    @property
    def block_bytes(self) -> int:
        frames = int(self.sample_rate * BLOCK_SECONDS)
        return frames * self.channels * SAMPLE_BYTES


class Speaker(Protocol):
    """An output device. Its two threads never call it at once, except that room() may wait during a clear()."""

    def room(self, seconds: float, *, wait_for_all: bool = False) -> bool:
        """Wait for one free buffer, or for all buffers when switching voices."""
        ...

    def write(self, pcm: bytes) -> None: ...

    def clear(self) -> None:
        """Silences what is written and has not been heard."""
        ...

    def close(self) -> None: ...


def check(result: int, step: str) -> None:
    if result:
        raise OSError(f"{step} failed ({result})")
    else:
        pass


class AudioStreamBasicDescription(ctypes.Structure):
    _fields_ = [
        ("mSampleRate", ctypes.c_double),
        ("mFormatID", ctypes.c_uint32),
        ("mFormatFlags", ctypes.c_uint32),
        ("mBytesPerPacket", ctypes.c_uint32),
        ("mFramesPerPacket", ctypes.c_uint32),
        ("mBytesPerFrame", ctypes.c_uint32),
        ("mChannelsPerFrame", ctypes.c_uint32),
        ("mBitsPerChannel", ctypes.c_uint32),
        ("mReserved", ctypes.c_uint32),
    ]


class AudioQueueBuffer(ctypes.Structure):
    _fields_ = [
        ("mAudioDataBytesCapacity", ctypes.c_uint32),
        ("mAudioData", ctypes.c_void_p),
        ("mAudioDataByteSize", ctypes.c_uint32),
        ("mUserData", ctypes.c_void_p),
        ("mPacketDescriptionCapacity", ctypes.c_uint32),
        ("mPacketDescriptions", ctypes.c_void_p),
        ("mPacketDescriptionCount", ctypes.c_uint32),
    ]


BufferPointer = ctypes.POINTER(AudioQueueBuffer)
BufferPlayed = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, BufferPointer)
LINEAR_PCM = int.from_bytes(b"lpcm", "big")
SIGNED_PACKED = 4 | 8


def load_audio_toolbox() -> ctypes.CDLL:
    toolbox = ctypes.CDLL(
        "/System/Library/Frameworks/AudioToolbox.framework/AudioToolbox"
    )
    toolbox.AudioQueueNewOutput.argtypes = [
        ctypes.POINTER(AudioStreamBasicDescription),
        BufferPlayed,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    toolbox.AudioQueueAllocateBuffer.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.POINTER(BufferPointer),
    ]
    toolbox.AudioQueueEnqueueBuffer.argtypes = [
        ctypes.c_void_p,
        BufferPointer,
        ctypes.c_uint32,
        ctypes.c_void_p,
    ]
    toolbox.AudioQueueStart.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    for name in ("AudioQueueStop", "AudioQueueDispose"):
        getattr(toolbox, name).argtypes = [ctypes.c_void_p, ctypes.c_ubyte]
    return toolbox


class MacSpeaker:
    def __init__(self, toolbox: ctypes.CDLL, audio_format: AudioFormat) -> None:
        self.toolbox = toolbox
        self.free: queue.SimpleQueue[BufferPointer] = queue.SimpleQueue()
        self.is_started = False
        # macOS calls this from a thread of its own, so the object must live as long as the queue.
        self.played = BufferPlayed(lambda user, output, buffer: self.free.put(buffer))
        frame_bytes = audio_format.channels * SAMPLE_BYTES
        description = AudioStreamBasicDescription(
            audio_format.sample_rate,
            LINEAR_PCM,
            SIGNED_PACKED,
            frame_bytes,
            1,
            frame_bytes,
            audio_format.channels,
            SAMPLE_BYTES * 8,
            0,
        )
        self.queue = ctypes.c_void_p()
        check(
            toolbox.AudioQueueNewOutput(
                ctypes.byref(description),
                self.played,
                None,
                None,
                None,
                0,
                ctypes.byref(self.queue),
            ),
            "AudioQueueNewOutput",
        )
        for _ in range(BUFFER_COUNT):
            buffer = BufferPointer()
            result = toolbox.AudioQueueAllocateBuffer(
                self.queue, audio_format.block_bytes, ctypes.byref(buffer)
            )
            if result:
                self.close()
            else:
                pass
            check(result, "AudioQueueAllocateBuffer")
            self.free.put(buffer)

    def room(self, seconds: float, *, wait_for_all: bool = False) -> bool:
        deadline = time.monotonic() + seconds
        available = []
        try:
            for _ in range(BUFFER_COUNT if wait_for_all else 1):
                remaining = max(0.0, deadline - time.monotonic())
                available.append(self.free.get(timeout=remaining))
            return True
        except queue.Empty:
            return False
        finally:
            for buffer in available:
                self.free.put(buffer)

    def write(self, pcm: bytes) -> None:
        buffer = self.free.get_nowait()
        ctypes.memmove(buffer.contents.mAudioData, pcm, len(pcm))
        buffer.contents.mAudioDataByteSize = len(pcm)
        check(
            self.toolbox.AudioQueueEnqueueBuffer(self.queue, buffer, 0, None),
            "AudioQueueEnqueueBuffer",
        )
        if not self.is_started:
            check(self.toolbox.AudioQueueStart(self.queue, None), "AudioQueueStart")
            self.is_started = True
        else:
            pass

    def clear(self) -> None:
        # Stopping at once hands every buffer back through the callback.
        self.toolbox.AudioQueueStop(self.queue, True)
        self.is_started = False

    def close(self) -> None:
        self.toolbox.AudioQueueDispose(self.queue, True)


def load_wave_out() -> tuple[ctypes.CDLL, ctypes.CDLL]:
    winmm, kernel32 = ctypes.WinDLL("winmm"), ctypes.WinDLL("kernel32")
    winmm.waveOutOpen.argtypes = [
        ctypes.POINTER(wintypes.HANDLE),
        wintypes.UINT,
        ctypes.POINTER(WAVEFORMATEX),
        wintypes.HANDLE,
        ctypes.c_void_p,
        wintypes.DWORD,
    ]
    for name in ("waveOutPrepareHeader", "waveOutUnprepareHeader", "waveOutWrite"):
        getattr(winmm, name).argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(WAVEHDR),
            wintypes.UINT,
        ]
    for name in ("waveOutReset", "waveOutClose"):
        getattr(winmm, name).argtypes = [wintypes.HANDLE]
    kernel32.CreateEventW.restype = wintypes.HANDLE
    kernel32.CreateEventW.argtypes = [
        ctypes.c_void_p,
        wintypes.BOOL,
        wintypes.BOOL,
        wintypes.LPCWSTR,
    ]
    kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    return winmm, kernel32


class WindowsSpeaker:
    def __init__(
        self, winmm: ctypes.CDLL, kernel32: ctypes.CDLL, audio_format: AudioFormat
    ) -> None:
        self.winmm, self.kernel32 = winmm, kernel32
        self.device = wintypes.HANDLE()
        self.played = kernel32.CreateEventW(None, False, False, None)
        frame_bytes = audio_format.channels * SAMPLE_BYTES
        wave_format = WAVEFORMATEX(
            WAVE_FORMAT_PCM,
            audio_format.channels,
            audio_format.sample_rate,
            audio_format.sample_rate * frame_bytes,
            frame_bytes,
            SAMPLE_BYTES * 8,
            0,
        )
        result = winmm.waveOutOpen(
            ctypes.byref(self.device),
            WAVE_MAPPER,
            ctypes.byref(wave_format),
            self.played,
            None,
            CALLBACK_EVENT,
        )
        if result:
            kernel32.CloseHandle(self.played)
        else:
            pass
        check(result, "waveOutOpen")
        self.buffers = [
            ctypes.create_string_buffer(audio_format.block_bytes)
            for _ in range(BUFFER_COUNT)
        ]
        self.headers = [
            WAVEHDR(
                lpData=ctypes.addressof(buffer), dwBufferLength=audio_format.block_bytes
            )
            for buffer in self.buffers
        ]
        for header in self.headers:
            winmm.waveOutPrepareHeader(
                self.device, ctypes.byref(header), ctypes.sizeof(WAVEHDR)
            )
            header.dwFlags |= WHDR_DONE

    def room(self, seconds: float, *, wait_for_all: bool = False) -> bool:
        deadline = time.monotonic() + seconds
        ready = all if wait_for_all else any
        while not ready(header.dwFlags & WHDR_DONE for header in self.headers):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            else:
                self.kernel32.WaitForSingleObject(
                    self.played, max(1, int(remaining * 1000))
                )
        return True

    def write(self, pcm: bytes) -> None:
        header = next(header for header in self.headers if header.dwFlags & WHDR_DONE)
        ctypes.memmove(header.lpData, pcm, len(pcm))
        header.dwBufferLength = len(pcm)
        header.dwFlags &= ~WHDR_DONE
        result = self.winmm.waveOutWrite(
            self.device, ctypes.byref(header), ctypes.sizeof(WAVEHDR)
        )
        check(result, "waveOutWrite")

    def clear(self) -> None:
        self.winmm.waveOutReset(self.device)

    def close(self) -> None:
        self.winmm.waveOutReset(self.device)
        for header in self.headers:
            self.winmm.waveOutUnprepareHeader(
                self.device, ctypes.byref(header), ctypes.sizeof(WAVEHDR)
            )
        self.winmm.waveOutClose(self.device)
        self.kernel32.CloseHandle(self.played)


def open_speaker(audio_format: AudioFormat) -> Speaker:
    if sys.platform == "win32":
        return WindowsSpeaker(*load_wave_out(), audio_format)
    else:
        return MacSpeaker(load_audio_toolbox(), audio_format)


class Playback:
    """Follows the events of the gateway as the browser page does, and plays from a thread of its own."""

    def __init__(
        self, open_device: Callable[[AudioFormat], Speaker] = open_speaker
    ) -> None:
        self.open_device = open_device
        self.changed = threading.Condition()
        self.waiting: deque[tuple[AudioKind, bytes]] = deque()
        self.wanted_format = AudioFormat(FRONT_SAMPLE_RATE, 1)
        self.speaker: Speaker | None = None
        self.written_kind: AudioKind | None = None
        self.active_speech_id = self.stopped_speech_id = 0
        self.is_closed = False
        self.thread: threading.Thread | None = None

    def handle(self, event: dict[str, str | int | bool | None]) -> None:
        kind = event.get("type")
        if kind == "front_audio":
            self.play("front", event["pcm"], AudioFormat(FRONT_SAMPLE_RATE, 1))
        elif kind == "tts_audio":
            speech_id = event["speech_id"]
            if speech_id > self.stopped_speech_id:
                self.active_speech_id = max(self.active_speech_id, speech_id)
                self.play(
                    "tts",
                    event["pcm"],
                    AudioFormat(event["sample_rate"], event["channels"]),
                )
            else:
                pass
        elif kind == "tts_stop":
            self.stopped_speech_id = max(self.stopped_speech_id, event["speech_id"])
            if self.stopped_speech_id >= self.active_speech_id:
                self.stop(
                    keeps_front=event.get("reason")
                    in ("speech_started", "superseded", "other conversation")
                )
            else:
                pass
        elif kind == "stopped":
            self.stopped_speech_id = max(self.stopped_speech_id, self.active_speech_id)
            self.stop(keeps_front=False)
        else:
            pass

    def play(self, kind: AudioKind, encoded: str, audio_format: AudioFormat) -> None:
        pcm = base64.b64decode(encoded)
        with self.changed:
            if audio_format != self.wanted_format:
                # One device plays one format, so the newer sound replaces the older one.
                self.silence()
                self.wanted_format = audio_format
            else:
                pass
            size = audio_format.block_bytes
            self.waiting.extend(
                (kind, pcm[start : start + size]) for start in range(0, len(pcm), size)
            )
            if self.thread is None:
                self.thread = threading.Thread(target=self.run, daemon=True)
                self.thread.start()
            else:
                pass
            self.changed.notify_all()

    def stop(self, keeps_front: bool) -> None:
        with self.changed:
            front = [item for item in self.waiting if item[0] == "front"]
            if keeps_front and self.written_kind == "front":
                self.waiting = deque(front)
            elif keeps_front:
                self.silence()
                self.waiting.extend(front)
            else:
                self.silence()

    def silence(self) -> None:
        self.waiting.clear()
        if self.speaker is not None and self.written_kind is not None:
            self.speaker.clear()
        else:
            pass
        self.written_kind = None

    def close(self) -> None:
        with self.changed:
            self.is_closed = True
            self.silence()
            # The thread closes the device.
            self.changed.notify_all()

    def run(self) -> None:
        opened: AudioFormat | None = None
        while not self.is_closed:
            with self.changed:
                has_audio = self.changed.wait_for(
                    lambda: bool(self.waiting) or self.is_closed, IDLE_SECONDS
                )
                wanted = self.wanted_format
                kind = self.waiting[0][0] if self.waiting else None
                # Note (Zihao Wang): the device clears all buffers at once, but barge-in must silence only TTS.
                wait_for_all = (
                    self.written_kind is not None and self.written_kind != kind
                )
            try:
                if not has_audio or wanted != opened:
                    self.release_speaker()
                    opened = None
                else:
                    pass
                if self.is_closed or not has_audio:
                    continue
                elif self.speaker is None:
                    # Opening a device can take long, and must not hold up a stop.
                    speaker = self.open_device(wanted)
                    with self.changed:
                        self.speaker, opened = speaker, wanted
                else:
                    pass
                if self.speaker.room(WAIT_SECONDS, wait_for_all=wait_for_all):
                    with self.changed:
                        if (
                            self.waiting
                            and self.wanted_format == opened
                            and self.waiting[0][0] == kind
                        ):
                            self.speaker.write(self.next_block())
                        else:
                            pass
                else:
                    pass
            except OSError as error:
                print(f"Could not play a spoken reply: {error}", file=sys.stderr)
                with self.changed:
                    self.waiting.clear()
                self.release_speaker()
                opened = None
        self.release_speaker()

    def next_block(self) -> bytes:
        """Joins small pieces of one kind, or a few of them would be all that the device holds."""
        self.written_kind, block = self.waiting.popleft()
        while (
            self.waiting
            and self.waiting[0][0] == self.written_kind
            and len(block) + len(self.waiting[0][1]) <= self.wanted_format.block_bytes
        ):
            block += self.waiting.popleft()[1]
        return block

    def release_speaker(self) -> None:
        with self.changed:
            speaker, self.speaker = self.speaker, None
            self.written_kind = None
        if speaker is not None:
            speaker.close()
        else:
            pass
