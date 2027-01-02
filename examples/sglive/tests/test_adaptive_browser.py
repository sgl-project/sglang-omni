"""Check the observation gate and the parser used by the browser benchmark."""

import pytest
from bench.adaptive_browser import action_from_reply, text_sufficient


def control(
    name: str,
    *,
    role: str = "button",
    focused: bool = False,
    disabled: bool = False,
    options: list[str] | None = None,
) -> dict:
    return dict(
        name=name,
        role=role,
        focused=focused,
        disabled=disabled,
        options=options or [],
        x=500,
        y=500,
    )


def test_only_unambiguous_visible_controls_skip_the_image() -> None:
    assert text_sufficient("Click Save.", [control("Save")])
    assert not text_sufficient("Click Save.", [control("Save"), control("Save")])
    assert not text_sufficient("Click Save.", [control("Save", disabled=True)])
    assert not text_sufficient(
        "Click the button with the green dot above it.", [control("Save")]
    )
    assert not text_sufficient("Type Hello", [control("Save", focused=True)])
    assert text_sufficient("Type Hello", [control("Name", role="text", focused=True)])
    assert text_sufficient(
        "Select Dark",
        [control("Theme", role="select", focused=True, options=["Light", "Dark"])],
    )
    assert not text_sufficient(
        "Select Blue",
        [control("Theme", role="select", focused=True, options=["Light", "Dark"])],
    )


def test_invalid_reply_is_rejected_before_any_effect() -> None:
    controls = [control("Save"), control("Delete", disabled=True)]
    assert action_from_reply("click #1 button Save", controls)["element"] == "Save"
    for reply in ("no", "click #0", "click #2", "click #3", "goto https://example.org"):
        with pytest.raises((ValueError, AttributeError, StopIteration)):
            action_from_reply(reply, controls)
