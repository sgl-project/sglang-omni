# SPDX-License-Identifier: Apache-2.0
"""sglang.say, sglang.note and a spoken function call answer are client events of /v1/realtime; a session that does not take them refuses them."""

import asyncio

import pytest
from pydantic import ValidationError

from sglang_omni.serve.realtime.schema import (
    CLIENT_EVENT,
    ConversationItemCreateEvent,
    NoteEvent,
    SayEvent,
)
from sglang_omni.serve.realtime.types import InteractionAdapter, ProtocolError


def test_say_and_note_events_parse() -> None:
    say = CLIENT_EVENT.validate_python(
        {"type": "sglang.say", "event_id": "e1", "text": "Sent."}
    )
    note = CLIENT_EVENT.validate_python(
        {"type": "sglang.note", "event_id": "e2", "text": "clicked Submit"}
    )
    assert isinstance(say, SayEvent) and say.text == "Sent."
    assert isinstance(note, NoteEvent) and note.text == "clicked Submit"
    with pytest.raises(ValidationError):
        CLIENT_EVENT.validate_python(
            {"type": "sglang.say", "event_id": "e3", "text": ""}
        )


def test_a_call_output_may_say_how_it_is_answered() -> None:
    event = CLIENT_EVENT.validate_python(
        {
            "type": "conversation.item.create",
            "event_id": "e4",
            "item": {
                "type": "function_call_output",
                "call_id": "call_1",
                "output": "submitted",
                "sglang": {"say": "Sent.", "speak": True},
            },
        }
    )
    assert isinstance(event, ConversationItemCreateEvent)
    assert event.item.sglang is not None and event.item.sglang.say == "Sent."
    plain = CLIENT_EVENT.validate_python(
        {
            "type": "conversation.item.create",
            "event_id": "e5",
            "item": {"type": "function_call_output", "call_id": "c", "output": "x"},
        }
    )
    assert plain.item.sglang is None


def test_a_session_without_them_refuses_them() -> None:
    adapter = InteractionAdapter()
    for coroutine in (
        adapter.say("hi"),
        adapter.note("hi"),
        adapter.answer_call_spoken("c", "x", "hi", True),
    ):
        with pytest.raises(ProtocolError):
            asyncio.run(coroutine)
