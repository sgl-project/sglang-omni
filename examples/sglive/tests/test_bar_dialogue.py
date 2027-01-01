"""Assistant cards preserve pending questions and the confirmation boundary."""

import asyncio
import json
from unittest.mock import Mock

import pytest
from gateway.bar.state import Bar, BarProcess, Phase, box_content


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


def test_repeated_status_reply_is_new_and_confirmation_keeps_priority() -> None:
    bar = Bar()
    message = {
        "type": "assistant_message",
        "kind": "progress",
        "text": "Working\ud800",
        "requested": True,
    }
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
    assert question.question_id is None and box_content(question) is None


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


@pytest.mark.parametrize("status", [None, "completed"])
def test_done_answer_becomes_assistant_text(status: str | None) -> None:
    event = {"type": "done", "answer": "已找到包含 error 的记录。"}
    if status is not None:
        event["status"] = status
    bar = Bar(chinese=True)
    view = bar.apply(event)
    assert view.phase is Phase.IDLE and view.assistant_kind == "progress"
    assert view.assistant_text == event["answer"] and not view.confirming
    assert bar.apply({"type": "ignored", "reason": "stale_progress"}) == view


@pytest.mark.parametrize(
    "ending",
    [
        {
            "type": "done",
            "status": "failed",
            "answer": "The model gave no usable step. Say it again, or choose another model.",
        },
        {
            "type": "done",
            "answer": "The model gave no usable step. Say it again, or choose another model.",
        },
        {
            "type": "done",
            "status": "completed",
            "answer": "The model gave no usable step. Say it again, or choose another model.",
        },
        {"type": "done", "answer": "Stuck: click had no effect."},
        {"type": "done", "status": "stuck", "answer": "No visible change"},
        {
            "type": "done",
            "answer": "The action limit was reached before the task was completed.",
        },
        {"type": "done", "answer": "The model stopped without completing the task."},
        {
            "type": "done",
            "status": "failed",
            "answer": "RuntimeError: internal details",
        },
        {"type": "error", "message": "ReadTimeout: internal details", "terminal": True},
        {
            "type": "error",
            "message": "ReadTimeout: internal details",
            "terminal": False,
        },
    ],
)
def test_failures_never_show_as_a_reply(ending: dict[str, object]) -> None:
    """Internal failure results stay out of the box, which keeps what got done before."""
    bar = Bar(chinese=True)
    bar.apply({"type": "task", "text": "查找报告", "route": "look"})
    bar.apply(
        {"type": "assistant_message", "kind": "progress", "text": "正在查找报告。"}
    )
    view = bar.apply(ending)
    assert view.assistant_text == "" and view.assistant_kind is None
    assert view.question_id is None and view.rows == ("正在查找报告。",)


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
