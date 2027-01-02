"""The voice of the MiniCPM-o front (gateway/front_voice.py)."""

import asyncio
import base64
import io
import wave
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest
from gateway import front_hooks, front_voice
from gateway.session.front import FRONT_INSTRUCTIONS


def recording(
    seconds: float = 1.0, channels: int = 1, sample_bytes: int = 2, rate: int = 16000
) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as writer:
        writer.setnchannels(channels)
        writer.setsampwidth(sample_bytes)
        writer.setframerate(rate)
        writer.writeframes(bytes(int(seconds * rate) * channels * sample_bytes))
    return buffer.getvalue()


@pytest.fixture(autouse=True)
def no_voice(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FRONT_VOICE", raising=False)
    monkeypatch.delenv("FRONT_VOICE_DIR", raising=False)


def test_session_opens_with_the_chosen_recording(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "nezha.wav").write_bytes(recording())
    monkeypatch.setenv("FRONT_VOICE", str(tmp_path / "nezha.wav"))
    monkeypatch.setattr(front_hooks, "HOOKS", "gateway.front_voice:VoiceFront")
    hooks = front_hooks.load(Mock())
    assert isinstance(hooks, front_voice.VoiceFront) and hooks.voice == "nezha"
    session = hooks.session_update()["session"]
    assert session["instructions"] == FRONT_INSTRUCTIONS
    assert session["sglang"]["max_slice_nums"] == 1
    reference = session["sglang"]["reference_audio"]
    assert reference["media_type"] == "audio/wav"
    assert base64.b64decode(reference["data"]) == recording()


def test_missing_recording_stops_the_start(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FRONT_VOICE", "/missing/voice.wav")
    with pytest.raises(FileNotFoundError):
        front_voice.VoiceFront(Mock())


def test_folder_offers_its_usable_recordings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "bajie.wav").write_bytes(recording())
    (tmp_path / "long.wav").write_bytes(recording(seconds=31, rate=8000))
    monkeypatch.setenv("FRONT_VOICE_DIR", str(tmp_path))
    hooks = front_voice.VoiceFront(Mock())
    assert list(hooks.recordings) == ["bajie"]
    assert hooks.session_update() is None


def test_another_voice_reopens_the_front_session() -> None:
    gateway = Mock(close_front=AsyncMock())
    hooks = front_voice.VoiceFront(gateway)
    hooks.add_recording("bajie", recording())
    asyncio.run(hooks.select_voice("bajie"))
    assert [call[0] for call in gateway.method_calls] == ["close_front", "start_front"]
    reference = hooks.session_update()["session"]["sglang"]["reference_audio"]
    assert base64.b64decode(reference["data"]) == recording()


@pytest.mark.parametrize(
    ("wav", "message"),
    [
        (b"not a recording", "not a WAV file"),
        (recording(seconds=0), "empty or longer"),
        (recording(seconds=31, rate=8000), "empty or longer"),
        (recording(channels=3), "mono or stereo PCM16"),
        (recording(sample_bytes=1), "mono or stereo PCM16"),
        (recording(rate=4000), "mono or stereo PCM16"),
        (bytes(front_voice.MAX_RECORDING_BYTES + 1), "larger than 1 MiB"),
    ],
)
def test_unusable_recording_is_refused(wav: bytes, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        front_voice.check_recording(wav)
