"""Clarification barriers and progress updates without model or desktop access."""

from __future__ import annotations

import asyncio
import io
import json
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from gateway import executor
from gateway.executor import Ask, Executor, Tabs
from PIL import Image


def test_cli_main_enables_execution_and_asks_free_text_separately_from_confirmation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    page = AsyncMock()
    page.context = Mock()
    browser = AsyncMock()
    browser.new_page.return_value = page
    playwright = Mock()
    playwright.chromium.launch = AsyncMock(return_value=browser)
    entered = Mock()
    read_answer = Mock(return_value="Use Downloads")

    @asynccontextmanager
    async def fake_playwright() -> AsyncIterator[Mock]:
        yield playwright

    async def run(agent: Executor, task: str) -> str:
        entered(task)
        assert agent.may_act.is_set() and agent.ask is not None
        assert await agent.ask("Which folder?") == "Use Downloads"
        assert not await agent.confirm({"action": "click", "target": "Send"})
        return "Finished"

    monkeypatch.setattr(executor, "async_playwright", fake_playwright)
    monkeypatch.setattr(Executor, "run", run)
    monkeypatch.setattr("builtins.input", read_answer)
    monkeypatch.setattr(
        sys,
        "argv",
        ["executor", "Find the report", "--model", "test", "--confirm", "no"],
    )
    asyncio.run(executor.main())
    entered.assert_called_once_with("Find the report")
    read_answer.assert_called_once_with("Which folder?\n> ")
    browser.close.assert_awaited_once()


def line_executor(
    monkeypatch: pytest.MonkeyPatch, replies: list[str], ask: Ask | None = None
) -> tuple[Executor, list[str], list[asyncio.Event]]:
    monkeypatch.setattr(executor, "DESKTOP", True)
    monkeypatch.setattr(executor, "MACOS", False)
    monkeypatch.setattr(executor, "STYLE", "line")
    monkeypatch.setattr(executor, "PREFILL", False)
    monkeypatch.setattr(executor, "DUMP_DIR", None)
    monkeypatch.setattr(executor, "MAX_STEPS", 30)
    page = Mock()
    page.foreground.return_value = "window"
    page.elements = AsyncMock(return_value=[])
    page.title = AsyncMock(return_value="Test window")
    agent = Executor(
        "https://example.test/v1",
        "test",
        Tabs([page]),
        AsyncMock(),
        AsyncMock(),
        ask=ask,
    )
    screenshot = io.BytesIO()
    Image.new("RGB", (16, 10)).save(screenshot, "PNG")
    agent.screenshot = AsyncMock(return_value=screenshot.getvalue())
    agent.execute = AsyncMock()
    agent.is_risky = AsyncMock(return_value=False)
    prompts: list[str] = []
    closed = [asyncio.Event() for _ in range(len(replies))]

    async def deltas(
        client: httpx.AsyncClient, image: str, text: str
    ) -> AsyncIterator[str]:
        index = len(prompts)
        prompts.append(text)
        try:
            yield replies[index]
        finally:
            closed[index].set()

    monkeypatch.setattr(agent, "deltas", deltas)
    return agent, prompts, closed


def test_progress_is_not_a_screen_action_or_an_unverified_done(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        agent, prompts, closed = line_executor(
            monkeypatch, ["progress Found the requested report\ndone Report is ready\n"]
        )
        agent.may_act.set()
        assert await agent.run("Find the report") == "Report is ready"
        assert len(prompts) == 1 and closed[0].is_set()
        events = [call.args[0] for call in agent.emit.await_args_list]
        assert events[0] == {
            "type": "assistant_message",
            "kind": "progress",
            "text": "Found the requested report",
        }
        assert events[-1]["type"] == "done"
        assert not agent.metrics
        agent.execute.assert_not_awaited()
        agent.confirm.assert_not_awaited()

    asyncio.run(run())


def test_question_closes_stream_then_waits_for_adoption_and_refreshes_after_reply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        entered = asyncio.Event()
        reply = asyncio.get_running_loop().create_future()

        async def ask(text: str) -> str:
            assert text == "Which folder?"
            assert closed[0].is_set()
            assert agent.screenshot.await_count == 1
            entered.set()
            return await reply

        agent, prompts, closed = line_executor(
            monkeypatch,
            ["question Which folder?\nkey ArrowRight\n", "done Finished\n"],
            ask,
        )
        task = asyncio.create_task(agent.run("Save the report"))
        try:
            await asyncio.wait_for(closed[0].wait(), 2)
            assert not entered.is_set()
            agent.may_act.set()
            await asyncio.wait_for(entered.wait(), 2)
            assert len(prompts) == 1
            agent.execute.assert_not_awaited()
            reply.set_result("Use Downloads")
            assert await asyncio.wait_for(task, 2) == "Finished"
            assert agent.screenshot.await_count == 2
            assert "Which folder?" in prompts[1] and "Use Downloads" in prompts[1]
            agent.execute.assert_not_awaited()
            agent.confirm.assert_not_awaited()
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(run())


@pytest.mark.parametrize("adopted", [False, True])
def test_cancellation_does_not_resume_an_unanswered_question(
    monkeypatch: pytest.MonkeyPatch, adopted: bool
) -> None:
    async def run() -> None:
        entered = asyncio.Event()
        reply = asyncio.get_running_loop().create_future()

        async def ask(text: str) -> str:
            entered.set()
            return await reply

        agent, prompts, closed = line_executor(
            monkeypatch, ["question Which account?\nkey Enter\n"], ask
        )
        if adopted:
            agent.may_act.set()
        task = asyncio.create_task(agent.run("Open the report"))
        await asyncio.wait_for(closed[0].wait(), 2)
        if adopted:
            await asyncio.wait_for(entered.wait(), 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert len(prompts) == 1 and entered.is_set() is adopted
        agent.execute.assert_not_awaited()
        agent.confirm.assert_not_awaited()
        if adopted:
            assert reply.cancelled()

    asyncio.run(run())


def test_clarification_outlives_the_rolling_action_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        replies = ["question Which account?\n"]
        replies += [f"progress Important checkpoint {index}\n" for index in range(13)]
        replies += ["done Complete\n"]
        ask = AsyncMock(return_value="Personal")
        agent, prompts, closed = line_executor(monkeypatch, replies, ask)
        agent.may_act.set()
        assert await agent.run("Prepare the report") == "Complete"
        assert len(prompts) == len(replies)
        assert "Which account?" in prompts[-1] and "Personal" in prompts[-1]
        ask.assert_awaited_once_with("Which account?")

    asyncio.run(run())


def test_progress_does_not_replace_or_duplicate_a_following_screen_action(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        agent, prompts, closed = line_executor(
            monkeypatch,
            [
                "progress Found the target\nkey ArrowRight\ndone Finished\n",
                "done Finished\n",
            ],
        )
        agent.may_act.set()
        assert await agent.run("Move right") == "Finished"
        agent.execute.assert_awaited_once_with({"action": "key", "key": "ArrowRight"})
        assert len(agent.metrics) == 1 and len(prompts) == 2
        events = [call.args[0] for call in agent.emit.await_args_list]
        assert sum(event["type"] == "assistant_message" for event in events) == 1
        assert sum(event["type"] == "action" for event in events) == 1

    asyncio.run(run())


def test_answering_a_question_does_not_authorize_a_sensitive_action(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        agent, prompts, closed = line_executor(
            monkeypatch,
            ["question Which report?\n", "key Enter\n"],
            AsyncMock(return_value="Yes"),
        )
        agent.is_risky = AsyncMock(return_value=True)
        agent.confirm.return_value = False
        agent.may_act.set()
        assert await agent.run("Send a report") is None
        agent.confirm.assert_awaited_once()
        agent.execute.assert_not_awaited()
        assert not agent.irreversible

    asyncio.run(run())


@pytest.mark.parametrize("action", ["type", "append"])
def test_communication_words_inside_typed_text_remain_literal(
    monkeypatch: pytest.MonkeyPatch, action: str
) -> None:
    async def run() -> None:
        literal = (
            "First line\nprogress is a document heading\nquestion is a literal word"
        )
        ask = AsyncMock(return_value="Do not ask this")
        agent, prompts, closed = line_executor(
            monkeypatch, [f"{action} {literal}", "done Finished\n"], ask
        )
        agent.may_act.set()
        assert await agent.run("Write the supplied text") == "Finished"
        agent.execute.assert_awaited_once_with({"action": action, "text": literal})
        ask.assert_not_awaited()
        events = [call.args[0] for call in agent.emit.await_args_list]
        assert not any(event["type"] == "assistant_message" for event in events)

    asyncio.run(run())


class ModelStream(httpx.AsyncByteStream):
    def __init__(self, payload: str) -> None:
        self.payload = payload
        self.closed = asyncio.Event()

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield self.payload.encode()

    async def aclose(self) -> None:
        self.closed.set()


def test_native_question_reply_is_paired_with_its_call_id_and_kept_in_task_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        bodies: list[dict] = []
        streams: list[ModelStream] = []

        def respond(request: httpx.Request) -> httpx.Response:
            bodies.append(json.loads(request.content))
            functions = (
                [
                    ("question", {"text": "Which account?"}, "question-id"),
                    ("key", {"key": "Enter"}, "stale-id"),
                ]
                if len(bodies) == 1
                else [("answer", {"content": "Finished"}, "done-id")]
            )
            calls = [
                {
                    "index": index,
                    "id": identifier,
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(arguments)},
                }
                for index, (name, arguments, identifier) in enumerate(functions)
            ]
            event = {
                "choices": [
                    {
                        "index": 0,
                        "delta": {"tool_calls": calls},
                        "finish_reason": "tool_calls",
                    }
                ]
            }
            stream = ModelStream("data: " + json.dumps(event) + "\n\n")
            streams.append(stream)
            return httpx.Response(200, stream=stream)

        async def ask(text: str) -> str:
            assert streams[0].closed.is_set()
            return "Personal account"

        agent, prompts, closed = line_executor(monkeypatch, [], ask)
        monkeypatch.setattr(executor, "STYLE", "tools")
        agent.may_act.set()
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            agent.http = client
            assert await agent.run("Find a report") == "Finished"
        messages = bodies[1]["messages"]
        results = [message for message in messages if message["role"] == "tool"]
        assert len(results) == 1 and results[0]["tool_call_id"] == "question-id"
        assert json.loads(results[0]["content"])["answer"] == "Personal account"
        assert "Personal account" in messages[1]["content"]
        calls = next(
            message["tool_calls"] for message in messages if "tool_calls" in message
        )
        assert [call["id"] for call in calls] == ["question-id"]
        agent.execute.assert_not_awaited()
        agent.confirm.assert_not_awaited()

    asyncio.run(run())


def test_xml_question_resumes_with_its_reply_and_discards_later_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        bodies: list[dict] = []
        streams: list[ModelStream] = []

        def respond(request: httpx.Request) -> httpx.Response:
            bodies.append(json.loads(request.content))
            content = (
                "<function=question><parameter=text>Which region?</parameter></function>"
                "<function=key><parameter=key>Enter</parameter></function>"
                if len(bodies) == 1
                else "<function=answer><parameter=content>Finished</parameter></function>"
            )
            event = {"choices": [{"index": 0, "delta": {"content": content}}]}
            stream = ModelStream("data: " + json.dumps(event) + "\n\ndata: [DONE]\n\n")
            streams.append(stream)
            return httpx.Response(200, stream=stream)

        async def ask(text: str) -> str:
            assert streams[0].closed.is_set()
            return "Europe"

        agent, prompts, closed = line_executor(monkeypatch, [], ask)
        monkeypatch.setattr(executor, "STYLE", "tools")
        agent.may_act.set()
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            agent.http = client
            assert await agent.run("Find a report") == "Finished"
        messages = bodies[1]["messages"]
        result = next(message for message in messages if message["role"] == "tool")
        assert json.loads(result["content"])["answer"] == "Europe"
        previous_calls = next(
            message["content"] for message in messages if message["role"] == "assistant"
        )
        assert "question" in previous_calls and "<function=key>" not in previous_calls
        assert "Europe" in messages[1]["content"]
        agent.execute.assert_not_awaited()

    asyncio.run(run())


@pytest.mark.parametrize("native_calls", [False, True], ids=["xml", "native"])
def test_progress_after_gui_keeps_screen_feedback_on_its_matching_result(
    monkeypatch: pytest.MonkeyPatch, native_calls: bool
) -> None:
    async def run() -> None:
        bodies: list[dict] = []

        def respond(request: httpx.Request) -> httpx.Response:
            bodies.append(json.loads(request.content))
            functions = (
                [
                    ("key", {"key": "ArrowRight"}, "screen-id"),
                    ("progress", {"text": "Checked the report"}, "progress-id"),
                ]
                if len(bodies) == 1
                else [("answer", {"content": "Finished"}, "done-id")]
            )
            if native_calls:
                delta = {
                    "tool_calls": [
                        {
                            "index": index,
                            "id": identifier,
                            "type": "function",
                            "function": {
                                "name": name,
                                "arguments": json.dumps(arguments),
                            },
                        }
                        for index, (name, arguments, identifier) in enumerate(functions)
                    ]
                }
            else:
                delta = {
                    "content": "".join(
                        f"<function={name}>"
                        + "".join(
                            f"<parameter={name}>{value}</parameter>"
                            for name, value in arguments.items()
                        )
                        + "</function>"
                        for name, arguments, identifier in functions
                    )
                }
            event = {
                "choices": [{"index": 0, "delta": delta, "finish_reason": "tool_calls"}]
            }
            return httpx.Response(
                200, text="data: " + json.dumps(event) + "\n\ndata: [DONE]\n\n"
            )

        agent, prompts, closed = line_executor(monkeypatch, [])
        monkeypatch.setattr(executor, "STYLE", "tools")
        agent.may_act.set()
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            agent.http = client
            assert await agent.run("Check the report") == "Finished"
        results = [
            message for message in bodies[1]["messages"] if message["role"] == "tool"
        ]
        if native_calls:
            by_id = {message["tool_call_id"]: message["content"] for message in results}
            assert "NO EFFECT:" in by_id["screen-id"]
            assert "NO EFFECT:" not in by_id["progress-id"]
        else:
            assert (
                "Screen feedback for key ArrowRight: NO EFFECT:"
                in results[0]["content"]
            )
        agent.execute.assert_awaited_once_with({"action": "key", "key": "ArrowRight"})

    asyncio.run(run())
