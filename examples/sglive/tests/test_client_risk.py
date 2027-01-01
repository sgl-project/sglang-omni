"""Voxt judges a click as the gateway does. Voxt's TestRisk and TestCheckout read the same tables."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from gateway.executor.actions import LEAVES, RISKY, is_checkout, one_word
from gateway.executor.settings_risk import changes_security

DATA = Path(__file__).resolve().parents[3] / "Voxt/internal/sglive/testdata"
TABLE = json.loads((DATA / "risk.json").read_text(encoding="utf-8"))
CHECKOUT = json.loads((DATA / "risk_checkout.json").read_text(encoding="utf-8"))
SETTINGS = json.loads((DATA / "risk_settings.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("label", TABLE["asks"])
def test_asks(label: str) -> None:
    assert RISKY.search(one_word(label))


@pytest.mark.parametrize("label", TABLE["does_not_ask"])
def test_does_not_ask(label: str) -> None:
    assert not RISKY.search(one_word(label))


@pytest.mark.parametrize("url", CHECKOUT["asks"])
def test_a_button_of_the_page_asks(url: str) -> None:
    assert is_checkout(url)


@pytest.mark.parametrize("url", CHECKOUT["does_not_ask"])
def test_a_button_of_the_page_does_not_ask(url: str) -> None:
    assert not is_checkout(url)


def test_a_button_that_leaves_the_page() -> None:
    assert all(map(LEAVES.search, CHECKOUT["leaves"]))
    assert not any(map(LEAVES.search, CHECKOUT["goes_on"]))


@pytest.mark.parametrize("press", SETTINGS["asks"], ids=" ".join)
def test_a_security_switch_asks(press: list[str]) -> None:
    assert changes_security(*press[:3], press[3:])


@pytest.mark.parametrize("press", SETTINGS["does_not_ask"], ids=" ".join)
def test_another_control_of_settings_does_not_ask(press: list[str]) -> None:
    assert not changes_security(*press[:3], press[3:])
