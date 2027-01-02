"""Speech during a task is judged with the requests of the user before that task."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock

import pytest
from gateway.executor.task_speech import TaskSpeech
from gateway.session.gateway import Gateway
from gateway.session.memory import EventKind


def test_the_step_that_hears_speech_gets_the_requests_before_its_task(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        gateway = Gateway()
        try:
            for number in range(5):
                gateway.memory.record(EventKind.INSTRUCTION, f"request {number}")
                gateway.memory.record(EventKind.RESULT, f"result {number}")
            speech = gateway.make_executor(True, AsyncMock()).may_act.speech
            assert speech.earlier == ["request 2", "request 3", "request 4"]
            speech.pending.append("那个也删掉")
            prompt = speech.observe()
            assert '"request 2", "request 3", "request 4"' in prompt
            assert "result 4" not in prompt
        finally:
            await gateway.http.aclose()

    asyncio.run(run())


def test_the_first_task_has_no_earlier_requests() -> None:
    speech = TaskSpeech(pending=["Skip the third one."])
    assert "earlier requests" not in speech.observe()
