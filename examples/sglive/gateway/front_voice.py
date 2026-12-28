"""Give a MiniCPM-o front the voice of the recording FRONT_VOICE (--front-hooks gateway.front_voice:VoiceFront)."""

from __future__ import annotations

import base64
import os
from pathlib import Path

from gateway.front_hooks import FrontHooks
from gateway.session.front import FRONT_INSTRUCTIONS
from gateway.session.gateway import Gateway


class VoiceFront(FrontHooks):
    def __init__(self, gateway: Gateway) -> None:
        super().__init__(gateway)
        self.recording = base64.b64encode(
            Path(os.environ["FRONT_VOICE"]).read_bytes()
        ).decode()

    def session_update(self) -> dict:
        return {
            "type": "session.update",
            "event_id": "gw-cfg",
            "session": {
                "instructions": FRONT_INSTRUCTIONS,
                "sglang": {
                    "max_slice_nums": 1,
                    "reference_audio": {
                        "media_type": "audio/wav",
                        "data": self.recording,
                    },
                },
            },
        }
