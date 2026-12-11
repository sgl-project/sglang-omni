# SPDX-License-Identifier: Apache-2.0
"""A deployment names the session options its model defines and which of them stay hot."""

import pytest

from sglang_omni.serve.realtime.types import Capabilities, ProtocolError
from tests.unit_test.serve.test_realtime_duplex_negotiation import build_negotiation

CAPABILITIES = Capabilities(
    model_options=("description", "reset_generation"),
    hot_model_options=("reset_generation",),
)
DESCRIPTION = {"appearance": "a person", "environment": "a room"}


def test_declared_options_reach_the_session_and_the_grant() -> None:
    config, granted = build_negotiation(CAPABILITIES).negotiate(
        {}, "CREATED", {"sglang": {"model_options": {"description": DESCRIPTION}}}
    )
    assert config["sglang"]["model_options"] == {"description": DESCRIPTION}
    assert granted["model_options"] == ["description", "reset_generation"]
    assert granted["hot_model_options"] == ["reset_generation"]


@pytest.mark.parametrize("capabilities", [Capabilities(), CAPABILITIES])
def test_undeclared_option_is_rejected(capabilities: Capabilities) -> None:
    with pytest.raises(ProtocolError) as exc_info:
        build_negotiation(capabilities).negotiate(
            {}, "CREATED", {"sglang": {"model_options": {"seed": 1}}}
        )
    assert (exc_info.value.code, exc_info.value.param) == (
        "not_applicable",
        "session.sglang.model_options",
    )


def test_deployment_without_options_grants_none() -> None:
    _, granted = build_negotiation().negotiate({}, "CREATED", {})
    assert "model_options" not in granted
    assert "hot_model_options" not in granted


@pytest.mark.parametrize("has_options_at_open", [True, False])
def test_only_hot_options_change_while_open(has_options_at_open: bool) -> None:
    negotiation = build_negotiation(CAPABILITIES)
    opening_patch = (
        {"sglang": {"model_options": {"description": DESCRIPTION}}}
        if has_options_at_open
        else {}
    )
    current, _ = negotiation.negotiate({}, "CREATED", opening_patch)
    updated, _ = negotiation.negotiate(
        current, "OPEN", {"sglang": {"model_options": {"reset_generation": 1}}}
    )
    assert updated["sglang"]["model_options"]["reset_generation"] == 1
    with pytest.raises(ProtocolError, match="frozen"):
        negotiation.negotiate(
            updated,
            "OPEN",
            {"sglang": {"model_options": {"description": {"appearance": "a cat"}}}},
        )
