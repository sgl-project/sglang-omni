"""Settings that every test starts from."""

import sys

import pytest


@pytest.fixture(autouse=True)
def without_check(monkeypatch: pytest.MonkeyPatch) -> None:
    """Scripted replies count the model's turns, so the turn that checks a done is only on where a test asks for it."""
    if module := sys.modules.get("gateway.executor.executor"):
        monkeypatch.setattr(module, "CHECKS", False)
    else:
        pass
