"""Voxt judges clicks and keys as the gateway does. Voxt's TestRisk, TestRiskKeys and TestCheckout read the same tables."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from gateway.executor.actions import (
    LEAVES,
    RISKY,
    is_checkout,
    is_line_delete_key,
    is_risky_key,
)
from gateway.executor.settings_risk import changes_security

DATA = Path(__file__).resolve().parents[3] / "Voxt/internal/sglive/testdata"
TABLE = json.loads((DATA / "risk.json").read_text(encoding="utf-8"))
KEYS = json.loads((DATA / "risk_keys.json").read_text(encoding="utf-8"))
CHECKOUT = json.loads((DATA / "risk_checkout.json").read_text(encoding="utf-8"))
SETTINGS = json.loads((DATA / "risk_settings.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("label", TABLE["asks"])
def test_asks(label: str) -> None:
    assert RISKY.search(label)


@pytest.mark.parametrize("label", TABLE["does_not_ask"])
def test_does_not_ask(label: str) -> None:
    assert not RISKY.search(label)


@pytest.mark.parametrize("key", KEYS["asks"])
def test_a_key_asks(key: str) -> None:
    assert is_risky_key(key)


@pytest.mark.parametrize("key", KEYS["does_not_ask"])
def test_a_key_does_not_ask(key: str) -> None:
    assert not is_risky_key(key)


def test_only_command_backspace_deletes_a_line() -> None:
    assert all(map(is_line_delete_key, KEYS["deletes_a_line"]))
    assert not any(map(is_line_delete_key, KEYS["deletes_no_line"]))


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
