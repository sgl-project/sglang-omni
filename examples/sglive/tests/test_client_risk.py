"""Voxt judges a click by the same words as the gateway. Voxt's TestRisk reads the same table."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from gateway.executor.actions import RISKY

TABLE = json.loads(
    (
        Path(__file__).resolve().parents[3] / "Voxt/internal/sglive/testdata/risk.json"
    ).read_text(encoding="utf-8")
)


@pytest.mark.parametrize("label", TABLE["asks"])
def test_asks(label: str) -> None:
    assert RISKY.search(label)


@pytest.mark.parametrize("label", TABLE["does_not_ask"])
def test_does_not_ask(label: str) -> None:
    assert not RISKY.search(label)
