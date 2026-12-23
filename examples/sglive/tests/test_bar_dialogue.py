"""Assistant cards preserve pending questions and the confirmation boundary."""

import asyncio
import json
from unittest.mock import Mock

import pytest
from gateway.bar import Bar, BarProcess, Phase


def test_question_survives_noise_and_ignores_progress_and_stale_answers() -> None:
    bar = Bar(chinese=True)
    text = "请说明完整目标 👨‍👩‍👧‍👦\n" * 30 + "最终问题"
    question = bar.apply(
        {"type": "assistant_message", "kind": "question", "id": 2, "text": text}
    )
    for event in (
        {"type": "speech_started"},
        {"type": "phase", "phase": "recognizing"},
        {"type": "assistant_message", "kind": "progress", "text": "Working"},
        {"type": "question_answered", "id": 1, "text": "old answer"},
        {"type": "error", "message": "No clear speech"},
    ):
        view = bar.apply(event)
        assert (
            view.question_id == 2
            and view.assistant_text == question.assistant_text == text
        )
        assert bar.phase is Phase.WORKING
    answered = bar.apply({"type": "question_answered", "id": 2, "text": "answer"})
    assert answered.question_id is None and answered.assistant_text == ""
    assert answered.status == "继续执行…" and bar.phase is Phase.WORKING
    assert answered.phase is Phase.HEARING


def test_repeated_progress_is_new_and_confirmation_keeps_priority() -> None:
    bar = Bar()
    message = {"type": "assistant_message", "kind": "progress", "text": "Working\ud800"}
    first, second = bar.apply(message), bar.apply(message)
    assert second.assistant_revision > first.assistant_revision
    assert second.assistant_text == "Working"
    confirm = bar.apply(
        {"type": "confirm_request", "action": {"action": "click", "target": "Send"}}
    )
    question = bar.apply(
        {"type": "assistant_message", "kind": "question", "id": 3, "text": "Which?"}
    )
    assert (
        question.confirming
        and question.confirmation_action == confirm.confirmation_action == "click Send"
    )
    assert question.question_id is None and question.assistant_text == ""


@pytest.mark.parametrize(
    "ending",
    [
        {"type": "stopped", "reason": "key"},
        {"type": "session_state", "connected": False},
        {"type": "error", "message": "Failed", "terminal": True},
    ],
)
def test_terminal_events_clear_question(ending: dict[str, object]) -> None:
    bar = Bar()
    bar.apply(
        {"type": "assistant_message", "kind": "question", "id": 1, "text": "Which?"}
    )
    view = bar.apply(ending)
    assert view.question_id is None and view.assistant_kind is None


def test_done_answer_becomes_transient_assistant_text() -> None:
    view = Bar().apply({"type": "done", "answer": "All finished"})
    assert view.phase is Phase.IDLE and view.assistant_kind == "progress"
    assert view.assistant_text == "All finished" and not view.confirming


def test_native_reply_protocol_carries_question_identity_and_keeps_plain_text() -> None:
    async def run() -> None:
        panel = object.__new__(BarProcess)
        panel.control_loop = asyncio.get_running_loop()
        panel.reply, panel.text, panel.command = Mock(), Mock(), None
        for event in (
            {"type": "question_response", "id": True, "text": "invalid"},
            {"type": "question_response", "id": 1, "text": " "},
            {"type": "question_response", "id": 1, "text": " answer A "},
            {"type": "bar_text", "text": "ordinary command"},
        ):
            panel.receive(json.dumps(event).encode())
        await asyncio.sleep(0)
        panel.reply.assert_called_once_with(1, "answer A")
        panel.text.assert_called_once_with("ordinary command")

    asyncio.run(run())
