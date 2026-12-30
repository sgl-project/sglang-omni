"""What every test of SGLive starts from."""

from __future__ import annotations

import sys

import pytest


@pytest.fixture(autouse=True)
def without_speaker_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """A gateway that starts downloads the speaker model."""
    speaker = sys.modules.get("gateway.session.speaker")
    if speaker is not None:
        monkeypatch.setattr(speaker, "load_speaker_model", lambda: None)
    else:
        pass
