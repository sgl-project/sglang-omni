"""What the floating controls play, on stand-ins for the audio libraries of macOS and Windows."""

from __future__ import annotations

import asyncio
import base64
import ctypes
import json
import threading
import time
from collections.abc import Callable
from unittest.mock import AsyncMock, Mock

import pytest
from gateway import native_client, native_playback
from gateway.native_client import NativeDesktopClient
from gateway.native_mic_windows import WHDR_DONE
from gateway.native_playback import (
    BUFFER_COUNT,
    AudioFormat,
    BufferPointer,
    MacSpeaker,
    Playback,
    WindowsSpeaker,
)

MONO = AudioFormat(24000, 1)
BLOCK = MONO.block_bytes


def wait_until(condition: Callable[[], bool]) -> None:
    deadline = time.monotonic() + 5
    while not condition():
        assert time.monotonic() < deadline, "The playback did not get there"
        time.sleep(0.005)


def sound(letter: str, blocks: float = 1) -> bytes:
    return letter.encode() * int(BLOCK * blocks)


def tts(
    speech_id: int, pcm: bytes, audio_format: AudioFormat = MONO
) -> dict[str, str | int | bool | None]:
    return {
        "type": "tts_audio",
        "speech_id": speech_id,
        "pcm": base64.b64encode(pcm).decode(),
        "sample_rate": audio_format.sample_rate,
        "channels": audio_format.channels,
    }


def front(pcm: bytes) -> dict[str, str | int | bool | None]:
    return {"type": "front_audio", "pcm": base64.b64encode(pcm).decode()}


class FakeSpeaker:
    """Holds what is written until the test lets a block be heard."""

    def __init__(self, audio_format: AudioFormat) -> None:
        self.audio_format = audio_format
        self.held: list[bytes] = []
        self.heard: list[bytes] = []
        self.is_closed = False
        self.changed = threading.Condition()
        self.blocked = threading.Event()

    def room(self, seconds: float, *, wait_for_all: bool = False) -> bool:
        limit = 1 if wait_for_all else BUFFER_COUNT
        with self.changed:
            if len(self.held) >= limit:
                self.blocked.set()
            else:
                pass
            return self.changed.wait_for(
                lambda: len(self.held) < limit, min(seconds, 0.02)
            )

    def write(self, pcm: bytes) -> None:
        assert not self.is_closed
        self.held.append(pcm)

    def clear(self) -> None:
        with self.changed:
            self.held.clear()
            self.changed.notify_all()

    def close(self) -> None:
        self.is_closed = True

    def hear(self, count: int = 1) -> None:
        for _ in range(count):
            wait_until(lambda: bool(self.held))
            with self.changed:
                self.heard.append(self.held.pop(0))
                self.changed.notify_all()

    def letters(self) -> str:
        return "".join(chr(block[0]) for block in self.heard)


class Room:
    """A playback and the speakers that it opened."""

    def __init__(self) -> None:
        self.speakers: list[FakeSpeaker] = []
        self.playback = Playback(self.open)

    def open(self, audio_format: AudioFormat) -> FakeSpeaker:
        self.speakers.append(FakeSpeaker(audio_format))
        return self.speakers[-1]

    def is_full(self) -> bool:
        return bool(self.speakers) and len(self.speakers[-1].held) == BUFFER_COUNT


@pytest.fixture
def room() -> Room:
    room = Room()
    yield room
    room.playback.close()


def test_a_reply_is_played_whole_and_in_order(room: Room) -> None:
    letters = "abcdefghij"
    for letter in letters:
        room.playback.handle(tts(1, sound(letter)))
    # The end of a reply is shorter than a block.
    room.playback.handle(tts(1, b"zz"))
    wait_until(room.is_full)
    room.speakers[0].hear(len(letters) + 1)
    assert room.speakers[0].letters() == letters + "z"
    assert room.speakers[0].heard[-1] == b"zz"
    assert room.speakers[0].audio_format == MONO


@pytest.mark.parametrize(
    "event",
    [
        {"type": "tts_stop", "speech_id": 1, "reason": "speech_started"},
        {"type": "stopped", "reason": "bar"},
    ],
)
def test_a_stop_silences_the_reply_and_what_is_late_of_it(
    room: Room, event: dict[str, str | int]
) -> None:
    """The stop must reach what the device already holds, and the next reply must still be heard."""
    for letter in "abcdefghij":
        room.playback.handle(tts(1, sound(letter)))
    wait_until(room.is_full)
    speaker = room.speakers[0]
    room.playback.handle(event)
    assert speaker.held == [] and not room.playback.waiting
    room.playback.handle(tts(1, sound("x")))
    room.playback.handle(tts(2, sound("n")))
    speaker.hear()
    assert speaker.letters() == "n"


def test_a_late_stop_leaves_the_next_reply(room: Room) -> None:
    room.playback.handle(tts(2, sound("n")))
    room.playback.handle({"type": "tts_stop", "speech_id": 1, "reason": "superseded"})
    wait_until(lambda: bool(room.speakers))
    room.speakers[0].hear()
    assert room.speakers[0].letters() == "n"


def test_speech_of_the_user_ends_the_reply_but_not_the_front(room: Room) -> None:
    room.playback.handle(front(sound("f", 6)))
    wait_until(room.is_full)
    room.playback.handle(tts(1, sound("t", 3)))
    room.playback.handle(
        {"type": "tts_stop", "speech_id": 1, "reason": "speech_started"}
    )
    room.speakers[0].hear(6)
    assert room.speakers[0].letters() == "ffffff" and not room.playback.waiting


@pytest.mark.parametrize(
    "reason", ["speech_started", "superseded", "other conversation"]
)
@pytest.mark.parametrize("order", ["ttabc", "abctt"])
def test_tts_stop_keeps_only_the_front_across_a_source_change(
    room: Room, order: str, reason: str
) -> None:
    """Replacing a spoken reply could also silence the front, whichever voice played first."""
    for letter in order:
        room.playback.handle(
            tts(1, sound("t")) if letter == "t" else front(sound(letter))
        )
    wait_until(lambda: bool(room.speakers))
    speaker = room.speakers[0]
    assert speaker.blocked.wait(5)
    room.playback.handle({"type": "tts_stop", "speech_id": 1, "reason": reason})
    room.playback.handle(tts(2, sound("n", BUFFER_COUNT)))
    speaker.hear(4)
    assert speaker.letters() == "abcn"


@pytest.mark.parametrize(
    "event",
    [
        {"type": "tts_stop", "speech_id": 1, "reason": "button"},
        {"type": "stopped", "reason": "superseded"},
    ],
)
def test_explicit_or_global_stop_silences_both_voices(
    room: Room, event: dict[str, str | int | bool | None]
) -> None:
    room.playback.handle(front(sound("f", BUFFER_COUNT)))
    wait_until(room.is_full)
    room.playback.handle(tts(1, sound("t")))
    room.playback.handle(event)
    assert not room.speakers[0].held and not room.playback.waiting


def test_small_pieces_fill_a_block(room: Room) -> None:
    """Four buffers of 10 ms would run dry at the first busy moment."""
    pieces = [sound(letter, 0.2) for letter in "abcdefghijklmnopqrstuvwxyz"]
    with room.playback.changed:
        for piece in pieces:
            room.playback.handle(tts(1, piece))
    wait_until(lambda: bool(room.speakers))
    speaker = room.speakers[0]
    while sum(map(len, speaker.heard)) < sum(map(len, pieces)):
        speaker.hear()
    assert b"".join(speaker.heard) == b"".join(pieces)
    assert {len(block) for block in speaker.heard[:-1]} == {BLOCK}


@pytest.mark.parametrize("audio_format", [AudioFormat(48000, 1), AudioFormat(24000, 2)])
def test_a_format_change_opens_another_speaker(
    room: Room, audio_format: AudioFormat
) -> None:
    room.playback.handle(front(sound("f")))
    wait_until(lambda: bool(room.speakers) and bool(room.speakers[0].held))
    pcm = b"\x00\x20\x00\xc0" * 256
    room.playback.handle(tts(1, pcm, audio_format))
    wait_until(lambda: len(room.speakers) == 2)
    room.speakers[1].hear()
    assert room.speakers[0].is_closed
    assert room.speakers[1].audio_format == audio_format
    assert room.speakers[1].heard == [pcm]


def test_a_missing_speaker_costs_one_reply_and_not_the_session(
    capsys: pytest.CaptureFixture[str],
) -> None:
    speaker = FakeSpeaker(MONO)
    playback = Playback(Mock(side_effect=[OSError("no device"), speaker]))
    playback.handle(tts(1, sound("a")))
    wait_until(lambda: not playback.waiting)
    playback.handle(tts(2, sound("b")))
    speaker.hear()
    playback.close()
    wait_until(lambda: speaker.is_closed)
    assert speaker.letters() == "b"
    assert "no device" in capsys.readouterr().err


def test_the_speaker_is_given_back_between_replies(
    monkeypatch: pytest.MonkeyPatch, room: Room
) -> None:
    """The user may plug in headphones between two replies."""
    monkeypatch.setattr(native_playback, "IDLE_SECONDS", 0.02)
    room.playback.handle(tts(1, sound("a")))
    wait_until(lambda: bool(room.speakers) and room.speakers[0].is_closed)
    room.playback.handle(tts(2, sound("b")))
    wait_until(lambda: len(room.speakers) == 2)


class FakeAudioToolbox:
    """An audio queue that hands its buffers back through the callback, as macOS does."""

    def __init__(self) -> None:
        self.memory: list[ctypes.Array[ctypes.c_char]] = []
        self.buffers: list[native_playback.AudioQueueBuffer] = []
        self.queued: list[native_playback.AudioQueueBuffer] = []
        self.calls: list[str] = []

    def AudioQueueNewOutput(self, description, played, *_) -> int:  # noqa: ANN001
        self.description, self.played = description._obj, played
        return 0

    def AudioQueueAllocateBuffer(self, output, size, pointer) -> int:  # noqa: ANN001
        self.memory.append(ctypes.create_string_buffer(size))
        self.buffers.append(
            native_playback.AudioQueueBuffer(
                size, ctypes.addressof(self.memory[-1]), 0, None, 0, None, 0
            )
        )
        pointer._obj.contents = self.buffers[-1]
        return 0

    def AudioQueueEnqueueBuffer(self, output, buffer, *_) -> int:  # noqa: ANN001
        self.queued.append(buffer.contents)
        return 0

    def AudioQueueStart(self, *_: int | None) -> int:
        self.calls.append("start")
        return 0

    def AudioQueueStop(self, *_: int | None) -> int:
        self.calls.append("stop")
        while self.queued:
            self.play()
        return 0

    def AudioQueueDispose(self, *_: int | None) -> int:
        self.calls.append("dispose")
        return 0

    def play(self) -> bytes:
        buffer = self.queued.pop(0)
        pcm = ctypes.string_at(buffer.mAudioData, buffer.mAudioDataByteSize)
        self.played(None, None, BufferPointer(buffer))
        return pcm


def test_the_mac_speaker_reuses_its_buffers_and_starts_again_after_a_stop() -> None:
    toolbox = FakeAudioToolbox()
    speaker = MacSpeaker(toolbox, AudioFormat(24000, 2))
    description = toolbox.description
    assert (description.mSampleRate, description.mBytesPerFrame) == (24000, 4)
    for letter in "abcd":
        assert speaker.room(0)
        speaker.write(sound(letter, 0.5))
    assert not speaker.room(0)
    assert toolbox.play() == sound("a", 0.5)
    assert not speaker.room(0, wait_for_all=True)
    assert speaker.room(0)
    speaker.write(sound("e"))
    assert [toolbox.play()[:1] for _ in range(4)] == [b"b", b"c", b"d", b"e"]
    assert speaker.room(0, wait_for_all=True)
    speaker.write(sound("f"))
    speaker.clear()
    for _ in range(BUFFER_COUNT):
        assert speaker.room(0)
        speaker.write(sound("g"))
    assert not speaker.room(0)
    speaker.close()
    assert toolbox.calls == ["start", "stop", "start", "dispose"]


class FakeWaveOut:
    def __init__(self) -> None:
        self.queued: list[ctypes.Structure] = []
        self.calls: list[str] = []

    def __getattr__(self, name: str) -> Callable[..., int]:
        def call(*arguments: ctypes.c_void_p | int | None) -> int:
            self.calls.append(name)
            return 0

        return call

    def waveOutWrite(self, device: int, header, size: int) -> int:  # noqa: ANN001
        assert not header._obj.dwFlags & WHDR_DONE
        self.queued.append(header._obj)
        return 0

    def waveOutReset(self, device: int) -> int:
        while self.queued:
            self.play()
        return 0

    def play(self) -> bytes:
        header = self.queued.pop(0)
        header.dwFlags |= WHDR_DONE
        return ctypes.string_at(header.lpData, header.dwBufferLength)


def test_the_windows_speaker_reuses_its_buffers_and_gives_the_device_back() -> None:
    winmm, kernel = FakeWaveOut(), Mock()
    speaker = WindowsSpeaker(winmm, kernel, MONO)
    for letter in "abcd":
        assert speaker.room(0)
        speaker.write(sound(letter, 0.5))
    assert not speaker.room(0.001)
    assert winmm.play() == sound("a", 0.5)
    assert not speaker.room(0, wait_for_all=True)
    assert speaker.room(0)
    speaker.write(sound("e"))
    assert [winmm.play()[:1] for _ in range(4)] == [b"b", b"c", b"d", b"e"]
    assert speaker.room(0, wait_for_all=True)
    speaker.write(sound("f"))
    speaker.clear()
    for _ in range(BUFFER_COUNT):
        assert speaker.room(0)
        speaker.write(sound("g"))
    speaker.close()
    assert winmm.calls[-1] == "waveOutClose" and not winmm.queued
    kernel.CloseHandle.assert_called_once()


def test_the_native_client_plays_and_asks_for_no_preview(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events = [tts(1, sound("a")), {"type": "session_end"}]
    socket = AsyncMock()
    socket.__aiter__.return_value = [json.dumps(event) for event in events]
    monkeypatch.setattr(native_client, "connect", AsyncMock(return_value=socket))
    monkeypatch.setattr(native_client, "settings", Mock(front_ws="ws://front"))
    client = NativeDesktopClient("ws://127.0.0.1:8900/ws")
    client.playback = Mock()
    asyncio.run(client.run())
    client.playback.handle.assert_called_once_with(events[0])
    client.playback.close.assert_called_once()
    assert json.loads(socket.send.await_args_list[0].args[0]) == {
        "type": "hello",
        "frames": False,
    }
