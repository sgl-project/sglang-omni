# SPDX-License-Identifier: Apache-2.0
"""sglang.say is a client event of /v1/realtime; a session that does not speak given text refuses it. session.sglang.engine is taken only by a deployment that names its options."""

import asyncio

import pytest
from pydantic import ValidationError

from sglang_omni.serve.realtime.negotiation import SessionNegotiation
from sglang_omni.serve.realtime.schema import CLIENT_EVENT, SayEvent
from sglang_omni.serve.realtime.types import (
    Capabilities,
    InteractionAdapter,
    ProtocolError,
    RuntimeLimits,
)


def test_the_say_event_parses() -> None:
    say = CLIENT_EVENT.validate_python(
        {"type": "sglang.say", "event_id": "e1", "text": "Sent."}
    )
    assert isinstance(say, SayEvent) and say.text == "Sent."
    with pytest.raises(ValidationError):
        CLIENT_EVENT.validate_python(
            {"type": "sglang.say", "event_id": "e2", "text": ""}
        )


def test_a_session_that_does_not_speak_given_text_refuses_it() -> None:
    with pytest.raises(ProtocolError):
        asyncio.run(InteractionAdapter().say("hi"))


def test_engine_options_are_refused_unless_the_deployment_takes_them() -> None:
    def negotiate(capabilities: Capabilities):
        return SessionNegotiation(
            model="m", capabilities=capabilities, limits=RuntimeLimits()
        ).negotiate({}, "CREATED", {"sglang": {"engine": {"twait": 5}}})

    with pytest.raises(ProtocolError) as exc_info:
        negotiate(Capabilities())
    assert exc_info.value.code == "not_applicable"
    config, _ = negotiate(Capabilities(engine_options=("twait",)))
    assert config["sglang"]["engine"] == {"twait": 5}
