"""The voice of the MiniCPM-o front (gateway/front_voice.py)."""

import base64
from pathlib import Path
from unittest.mock import Mock

import pytest
from gateway import front_hooks, front_voice
from gateway.session.front import FRONT_INSTRUCTIONS


def test_session_opens_with_the_chosen_recording(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording = tmp_path / "voice.wav"
    recording.write_bytes(b"RIFF recording")
    monkeypatch.setenv("FRONT_VOICE", str(recording))
    monkeypatch.setattr(front_hooks, "HOOKS", "gateway.front_voice:VoiceFront")
    hooks = front_hooks.load(Mock())
    assert isinstance(hooks, front_voice.VoiceFront)
    session = hooks.session_update()["session"]
    assert session["instructions"] == FRONT_INSTRUCTIONS
    assert session["sglang"]["max_slice_nums"] == 1
    reference = session["sglang"]["reference_audio"]
    assert reference["media_type"] == "audio/wav"
    assert base64.b64decode(reference["data"]) == b"RIFF recording"


def test_missing_recording_stops_the_start(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FRONT_VOICE", "/missing/voice.wav")
    with pytest.raises(FileNotFoundError):
        front_voice.VoiceFront(Mock())
