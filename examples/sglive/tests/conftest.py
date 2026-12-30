"""What every test of SGLive starts from."""

from __future__ import annotations

import sys
from unittest.mock import AsyncMock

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
def ordinary_tasks(monkeypatch: pytest.MonkeyPatch) -> None:
    """No task works with what is heard, unless a test says so: nothing else may differ from before that question was asked."""
    # Imported here, the gateway would read its settings before the tests that set them.
    if routing := sys.modules.get("gateway.session.routing"):
        monkeypatch.setattr(routing, "is_listening_task", AsyncMock(return_value=False))
    else:
        pass
