"""What every test of SGLive starts from."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def without_speaker_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """A gateway that starts downloads the speaker model."""
    speaker = sys.modules.get("gateway.session.speaker")
    if speaker is not None:
        monkeypatch.setattr(speaker, "load_speaker_model", lambda: None)
    else:
        pass


@pytest.fixture(autouse=True)
def downloads(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """What a test downloads must not land in the user's own folder."""
    folder = tmp_path / "Downloads"
    tabs = sys.modules.get("gateway.executor.tabs")
    if tabs is not None:
        monkeypatch.setattr(tabs, "DOWNLOADS", folder)
    else:
        pass
    return folder
