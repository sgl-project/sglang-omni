"""Only an idle native session accepts a reviewed system-audio request."""

import asyncio
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from gateway.session.gateway import Gateway
from gateway.supervised import Command, SupervisedServer
from pydantic import ValidationError


@pytest.mark.parametrize(
    "text",
    [
        "",
        "  ",
        "字" * 241,
        "one\ntwo",
        "one\u2028two",
        "one\u2029two",
        "one\u202etwo",
        "one\x00two",
        "是的！",
        "确认",
        "YES.",
        "Yes. Go ahead.",
        "好的，确认发送",
        "allow  once!",
    ],
)
def test_invalid_meeting_request(text: str) -> None:
    with pytest.raises(ValidationError):
        Command(meeting_command=text)


def test_meeting_request_is_exclusive_to_native_supervision() -> None:
    with pytest.raises(ValidationError):
        Command(meeting_command="打开字幕", stop=True)
    application = SimpleNamespace(app=Mock(), gateway=Mock(), NATIVE_CLIENT=False)
    server = SupervisedServer(application, Mock(), "test")
    with pytest.raises(ValueError, match="native-client"):
        server.receive(Command(meeting_command="打开字幕"))


def test_reviewed_meeting_speech_cannot_answer_a_question_or_approval() -> None:
    async def check() -> None:
        gateway = Gateway()
        try:
            application = SimpleNamespace(
                app=Mock(), gateway=gateway, NATIVE_CLIENT=True
            )
            server = SupervisedServer(
                application, SimpleNamespace(has_ended=False), "test"
            )
            gateway.start_text = Mock()
            gateway.desktop_connected = gateway.native_controls_active = True
            gateway.clients.add(Mock())
            text = Command(meeting_command="字" * 240).meeting_command
            server.submit_meeting_command(text)
            server.is_ready = True
            gateway.desktop_ending = True
            server.submit_meeting_command(text)
            gateway.desktop_ending = False
            for state, value in (
                ("composing", True),
                ("pending_change", Mock()),
                ("held_change", Mock()),
                ("pending_question", asyncio.Future()),
                ("pending_confirm", asyncio.Future()),
                ("speech", [b"pcm"]),
                ("input_stop", asyncio.Future()),
                ("running_stop", Mock()),
                ("offer", (Mock(), time.monotonic() + 60)),
            ):
                previous = getattr(gateway, state)
                setattr(gateway, state, value)
                server.submit_meeting_command(text)
                setattr(gateway, state, previous)
            gateway.start_text.assert_not_called()
            server.submit_meeting_command(text)
            gateway.start_text.assert_called_once()
            assert gateway.start_text.call_args.args[0] == text
        finally:
            await gateway.http.aclose()

    asyncio.run(check())
