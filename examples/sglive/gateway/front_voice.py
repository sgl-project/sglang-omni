"""Give a MiniCPM-o front the voice of a recording (--front-hooks gateway.front_voice:VoiceFront)."""

from __future__ import annotations

import base64
import io
import os
import wave
from pathlib import Path

from gateway.front_hooks import FrontHooks
from gateway.session.front import FRONT_INSTRUCTIONS
from gateway.session.gateway import Gateway

# The front server's limits for a reference recording.
MAX_RECORDING_BYTES = 1024 * 1024
MAX_RECORDING_SECONDS = 30


def check_recording(recording: bytes) -> None:
    """Raise ValueError for a recording that the front server would refuse."""
    if len(recording) > MAX_RECORDING_BYTES:
        raise ValueError("the recording is larger than 1 MiB")
    try:
        with wave.open(io.BytesIO(recording)) as reader:
            sample_rate = reader.getframerate()
            is_readable = (
                reader.getsampwidth() == 2
                and reader.getnchannels() in (1, 2)
                and 8000 <= sample_rate <= 48000
            )
            seconds = reader.getnframes() / sample_rate if sample_rate else 0.0
    except (wave.Error, EOFError) as exc:
        raise ValueError(f"the recording is not a WAV file: {exc}") from exc
    if not is_readable:
        raise ValueError("the recording is not mono or stereo PCM16 at 8 to 48 kHz")
    if not 0 < seconds <= MAX_RECORDING_SECONDS:
        raise ValueError("the recording is empty or longer than 30 seconds")


class VoiceFront(FrontHooks):
    def __init__(self, gateway: Gateway) -> None:
        super().__init__(gateway)
        self.recordings: dict[str, bytes] = {}
        # The front speaks in the model's own voice while this is empty.
        self.voice = ""
        folder = os.environ.get("FRONT_VOICE_DIR")
        for path in sorted(Path(folder).glob("*.wav")) if folder else []:
            try:
                self.add_recording(path.stem, path.read_bytes())
            except ValueError as exc:
                print(f"Voice {path.name} left out: {exc}")
        if starting := os.environ.get("FRONT_VOICE"):
            self.voice = Path(starting).stem
            self.add_recording(self.voice, Path(starting).read_bytes())

    def add_recording(self, voice: str, recording: bytes) -> None:
        check_recording(recording)
        self.recordings[voice] = recording

    async def select_voice(self, voice: str) -> None:
        """Reopen the front session, because MiniCPM-o reads its voice only when a session opens."""
        self.voice = voice
        await self.gateway.close_front()
        self.gateway.start_front()

    def session_update(self) -> dict | None:
        if not self.voice:
            return None
        recording = base64.b64encode(self.recordings[self.voice]).decode()
        return {
            "type": "session.update",
            "event_id": "gw-cfg",
            "session": {
                "instructions": FRONT_INSTRUCTIONS,
                "sglang": {
                    "max_slice_nums": 1,
                    "reference_audio": {"media_type": "audio/wav", "data": recording},
                },
            },
        }
