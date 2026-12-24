"""Voxt judges a click by the same words as the gateway. Voxt's TestRisk reads the same table."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from gateway.executor.actions import RISKY
from gateway.executor.settings_risk import changes_security

TESTDATA = Path(__file__).resolve().parents[3] / "Voxt/internal/sglive/testdata"
TABLE = json.loads((TESTDATA / "risk.json").read_text(encoding="utf-8"))
SETTINGS = json.loads((TESTDATA / "risk_settings.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("label", TABLE["asks"])
def test_asks(label: str) -> None:
    assert RISKY.search(label)


@pytest.mark.parametrize("label", TABLE["does_not_ask"])
def test_does_not_ask(label: str) -> None:
    assert not RISKY.search(label)


@pytest.mark.parametrize("press", SETTINGS["asks"], ids=" ".join)
def test_a_security_switch_asks(press: list[str]) -> None:
    assert changes_security(*press[:3], press[3:])


@pytest.mark.parametrize("press", SETTINGS["does_not_ask"], ids=" ".join)
def test_another_control_of_settings_does_not_ask(press: list[str]) -> None:
    assert not changes_security(*press[:3], press[3:])
