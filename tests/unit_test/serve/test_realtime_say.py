# SPDX-License-Identifier: Apache-2.0
"""sglang.say is a client event of /v1/realtime; a session that does not speak given text refuses it."""

import asyncio

import pytest
from pydantic import ValidationError

from sglang_omni.serve.realtime.schema import CLIENT_EVENT, SayEvent
from sglang_omni.serve.realtime.types import InteractionAdapter, ProtocolError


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
