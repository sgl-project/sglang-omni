"""Clarification replies resume one owner and never become unrelated actions."""

import asyncio
from array import array
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, Mock

import pytest
from gateway import listen_ahead, server
from gateway.memory import EventKind, SessionMemory

LOUD = array("h", [2000] * 2048).tobytes()
QUIET = bytes(4096)


@asynccontextmanager
async def dialogue(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[server.Gateway]:
    monkeypatch.setattr(server, "DESKTOP", False)
    monkeypatch.setattr(server, "MACOS", False)
    monkeypatch.setattr(server, "LISTEN_AHEAD", False)
    gateway = server.Gateway()
    gateway.broadcast = AsyncMock()
    gateway.clients.add(Mock())
    gateway.executor = Mock(
        stopped=asyncio.Event(), may_act=asyncio.Event(), stop_loading=AsyncMock()
    )
    gateway.executor.may_act.set()
    gateway.task = asyncio.current_task()
    gateway.task_text = "Prepare the report"
    gateway.memory.record(EventKind.INSTRUCTION, gateway.task_text)
    try:
        yield gateway
    finally:
        gateway.cancel_question()
        if gateway.pending and gateway.pending is not asyncio.current_task():
            gateway.pending.cancel()
            await asyncio.gather(gateway.pending, return_exceptions=True)
        await gateway.http.aclose()


async def speak(gateway: server.Gateway) -> asyncio.Task[None]:
    await gateway.on_mic(LOUD)
    for chunk in range(5):
        await gateway.on_mic(QUIET)
    assert gateway.pending is not None
    return gateway.pending


@pytest.mark.parametrize("source", ["text", "voice", "explicit", "native"])
def test_reply_resumes_the_same_task_without_routing_or_typing(
    monkeypatch: pytest.MonkeyPatch, source: str
) -> None:
    """A clarification answer belongs to the suspended executor, not a new task."""

    async def run() -> None:
        async with dialogue(monkeypatch) as gateway:
            owner, task = gateway.executor, gateway.task
            question = asyncio.create_task(gateway.ask_user("Which day?", owner))
            await asyncio.sleep(0)
            question_id = gateway.question_id
            router = AsyncMock(side_effect=AssertionError("Reply reached the router"))
            monkeypatch.setattr(server, "route_request", router)
            if source == "text":
                gateway.start_text("Friday", 0)
                await gateway.pending
            elif source == "voice":
                gateway.transcribe = AsyncMock(return_value="Friday")
                await (await speak(gateway))
            elif source == "native":
                gateway.desktop_connected = True
                gateway.clients.add(Mock())
                gateway.submit_bar_reply(question_id, "Friday")
            else:
                await gateway.answer_question(question_id, "Friday")
            assert await asyncio.wait_for(question, 2) == "Friday"
            assert gateway.executor is owner and gateway.task is task
            assert gateway.task_text == "Prepare the report"
            assert gateway.memory.request_number == 1
            router.assert_not_awaited()
            events = [call.args[0] for call in gateway.broadcast.await_args_list]
            assert {
                "type": "question_answered",
                "id": question_id,
                "text": "Friday",
            } in events
            assert not any(event["type"] in ("task", "action") for event in events)

    asyncio.run(run())


def test_late_asr_for_answered_question_cannot_answer_its_replacement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An ASR result for A previously could be mistaken for a reply to new B."""

    async def run() -> None:
        async with dialogue(monkeypatch) as gateway:
            entered, release = asyncio.Event(), asyncio.Event()

            async def transcribe(pcm: bytes) -> str:
                entered.set()
                await release.wait()
                return "old answer"

            gateway.transcribe = transcribe
            first = asyncio.create_task(
                gateway.ask_user("Question A?", gateway.executor)
            )
            await asyncio.sleep(0)
            first_id = gateway.question_id
            audio = await speak(gateway)
            await entered.wait()
            await gateway.answer_question(first_id, "typed A")
            assert await first == "typed A"
            # Note (Jinyan): force owner resumption while the old recognizer callback is still pending.
            gateway.executor.may_act.set()
            second = asyncio.create_task(
                gateway.ask_user("Question B?", gateway.executor)
            )
            await asyncio.sleep(0)
            second_id = gateway.question_id
            release.set()
            await audio
            assert second_id > first_id and not second.done()
            await gateway.answer_question(first_id, "duplicate A")
            assert not second.done()
            await gateway.answer_question(second_id, "answer B")
            assert await second == "answer B"

    asyncio.run(run())


def test_partial_reply_waits_for_final_and_rechecks_question_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        async with dialogue(monkeypatch) as gateway:
            first = asyncio.create_task(gateway.ask_user("First?", gateway.executor))
            await asyncio.sleep(0)
            first_id = gateway.question_id
            final = asyncio.Event()
            partial = asyncio.create_task(
                gateway.route_utterance("partial", 0, final, question_id=first_id)
            )
            await asyncio.sleep(0)
            assert not first.done()
            await gateway.answer_question(first_id, "typed")
            await first
            second = asyncio.create_task(gateway.ask_user("Second?", gateway.executor))
            await asyncio.sleep(0)
            final.set()
            await partial
            assert not second.done()
            await gateway.answer_question(gateway.question_id, "final")
            assert await second == "final"

    asyncio.run(run())


@pytest.mark.parametrize("stop_source", ["voice", "explicit", "disconnect"])
def test_stop_or_last_client_disconnect_cancels_the_question(
    monkeypatch: pytest.MonkeyPatch, stop_source: str
) -> None:
    async def run() -> None:
        async with dialogue(monkeypatch) as gateway:
            question = asyncio.create_task(
                gateway.ask_user("Which file?", gateway.executor)
            )
            await asyncio.sleep(0)
            if stop_source == "voice":
                await gateway.route_utterance(
                    "stop", 0, asyncio.Event(), question_id=gateway.question_id
                )
            elif stop_source == "explicit":
                await gateway.answer_question(gateway.question_id, "stop")
            else:
                gateway.clients.clear()
                monkeypatch.setattr(server, "gateway", gateway)
                monkeypatch.setattr(server, "own_page", Mock(return_value=True))
                monkeypatch.setattr(server, "FRONT_WS", False)
                socket = Mock(
                    accept=AsyncMock(),
                    receive=AsyncMock(return_value={"type": "websocket.disconnect"}),
                )
                await server.client_socket(socket)
            with pytest.raises(asyncio.CancelledError):
                await question
            assert gateway.pending_question is None and gateway.task is None
            assert gateway.executor.stopped.is_set()

    asyncio.run(run())


def test_clarification_reply_never_approves_a_safety_confirmation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        async with dialogue(monkeypatch) as gateway:
            question = asyncio.create_task(
                gateway.ask_user("Which account?", gateway.executor)
            )
            await asyncio.sleep(0)
            question_id = gateway.question_id
            with pytest.raises(RuntimeError, match="clarification"):
                await gateway.ask_confirm({"action": "click", "target": "Send"})
            confirmation = asyncio.get_running_loop().create_future()
            gateway.pending_confirm = confirmation
            await gateway.answer_question(question_id, "confirm")
            final = asyncio.Event()
            final.set()
            await gateway.route_utterance("confirm", 0, final, question_id=question_id)
            assert not confirmation.done() and not question.done()
            gateway.pending_confirm = None
            await gateway.answer_question(question_id, "confirm")
            assert await question == "confirm" and not confirmation.done()
            confirmation.cancel()

    asyncio.run(run())


def test_invalid_or_old_reply_is_ignored_without_becoming_a_task(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        async with dialogue(monkeypatch) as gateway:
            question = asyncio.create_task(
                gateway.ask_user("Which account?", gateway.executor)
            )
            await asyncio.sleep(0)
            gateway.broadcast.reset_mock()
            for question_id, text in (
                (True, "yes"),
                (0, "old"),
                (gateway.question_id, " "),
                (gateway.question_id, 42),
            ):
                await gateway.answer_question(question_id, text)
            assert not question.done()
            gateway.broadcast.assert_not_awaited()
            await gateway.answer_question(gateway.question_id, "personal")
            assert await question == "personal"

    asyncio.run(run())


def test_new_task_cancels_old_question_without_clearing_new_owner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        async with dialogue(monkeypatch) as gateway:
            first = asyncio.create_task(gateway.ask_user("Old?", gateway.executor))
            await asyncio.sleep(0)
            old_id = gateway.question_id
            replacement = Mock(stopped=asyncio.Event(), may_act=asyncio.Event())
            second = asyncio.create_task(gateway.ask_user("New?", replacement))
            gateway.pending = asyncio.current_task()
            await gateway.begin_task("New task", 0, vision=True, executor=replacement)
            await asyncio.sleep(0)
            with pytest.raises(asyncio.CancelledError):
                await first
            assert gateway.question_id > old_id and not second.done()
            await gateway.answer_question(gateway.question_id, "new answer")
            assert await second == "new answer"

    asyncio.run(run())


def test_dialogue_memory_is_bounded_without_incrementing_or_interrupting_requests() -> (
    None
):
    memory = SessionMemory(recent_events=4, budget_characters=500)
    memory.record(EventKind.INSTRUCTION, "Prepare a report")
    for number in range(50):
        memory.record(EventKind.DIALOGUE, f"Question: report date {number}?")
        memory.record(EventKind.DIALOGUE, "User reply: Friday")
    assert memory.request_number == 1
    assert len("\n".join(memory.lines())) <= 500
    assert not any("interrupted" in line for line in memory.lines())
    assert any("User reply: Friday" in line for line in memory.recent_lines())


def test_pending_question_disables_listen_ahead_planning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        async with dialogue(monkeypatch) as gateway:
            question = asyncio.create_task(
                gateway.ask_user("Which date?", gateway.executor)
            )
            await asyncio.sleep(0)
            ahead = listen_ahead.ListenAhead(gateway)
            ahead.plan = AsyncMock(
                side_effect=AssertionError("Question reply planned as UI action")
            )
            await ahead.partial("Friday morning")
            assert ahead.job is None and not ahead.drafts
            gateway.cancel_question()
            await asyncio.gather(question, return_exceptions=True)

    asyncio.run(run())


def test_progress_and_questions_wait_for_adoption_and_ignore_stopped_owner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        async with dialogue(monkeypatch) as gateway:
            owner = gateway.make_executor(True, gateway.on_executor_event)
            progress = {
                "type": "assistant_message",
                "kind": "progress",
                "text": "Checking dates",
            }
            emitting = asyncio.create_task(owner.emit(progress))
            asking = asyncio.create_task(owner.ask("Which date?"))
            await asyncio.sleep(0)
            gateway.broadcast.assert_not_awaited()
            assert gateway.pending_question is None
            gateway.executor = owner
            owner.may_act.set()
            await emitting
            await asyncio.sleep(0)
            assert gateway.pending_question is not None
            await gateway.answer_question(gateway.question_id, "Friday")
            assert await asking == "Friday"
            owner.stopped.set()
            owner.may_act.clear()
            gateway.broadcast.reset_mock()
            await asyncio.wait_for(owner.emit(progress), 1)
            with pytest.raises(asyncio.CancelledError):
                await owner.ask("Late question?")
            gateway.broadcast.assert_not_awaited()
            planner = gateway.make_executor(True, AsyncMock(), AsyncMock())
            assert planner.ask is None

    asyncio.run(run())


def test_concurrent_answers_publish_only_one_acknowledgement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        async with dialogue(monkeypatch) as gateway:
            question = asyncio.create_task(
                gateway.ask_user("Which date?", gateway.executor)
            )
            await asyncio.sleep(0)
            entered, release = asyncio.Event(), asyncio.Event()
            events = []

            async def broadcast(event: dict) -> None:
                events.append(event)
                if event["type"] == "user_text":
                    entered.set()
                    await release.wait()

            gateway.broadcast = broadcast
            first = asyncio.create_task(
                gateway.answer_question(gateway.question_id, "Friday")
            )
            await entered.wait()
            await gateway.answer_question(gateway.question_id, "Saturday")
            release.set()
            await first
            assert await question == "Friday"
            assert [
                event["text"]
                for event in events
                if event["type"] == "question_answered"
            ] == ["Friday"]

    asyncio.run(run())


def test_carried_audio_from_old_question_is_not_rebound_to_new_question(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A new sound must not carry an old question's unfinished ASR into its successor."""

    async def run() -> None:
        async with dialogue(monkeypatch) as gateway:
            entered = asyncio.Event()
            calls = 0

            async def transcribe(pcm: bytes) -> str:
                nonlocal calls
                calls += 1
                if calls == 1:
                    entered.set()
                    await asyncio.Event().wait()
                return "answer B"

            gateway.transcribe = transcribe
            gateway.transcribe_carried = AsyncMock(return_value="old answer A")
            first = asyncio.create_task(gateway.ask_user("A?", gateway.executor))
            await asyncio.sleep(0)
            audio = await speak(gateway)
            await entered.wait()
            await gateway.answer_question(gateway.question_id, "typed A")
            await first
            gateway.executor.may_act.set()
            second = asyncio.create_task(gateway.ask_user("B?", gateway.executor))
            await asyncio.sleep(0)
            replacement_audio = await speak(gateway)
            await replacement_audio
            await asyncio.gather(audio, return_exceptions=True)
            assert await second == "answer B"
            gateway.transcribe_carried.assert_not_awaited()

    asyncio.run(run())


@pytest.mark.parametrize("waiting_for_adoption", [False, True])
def test_late_question_after_last_client_disconnect_cannot_create_a_future(
    monkeypatch: pytest.MonkeyPatch, waiting_for_adoption: bool
) -> None:
    """A model finishing after disconnect previously opened an unanswerable question."""

    async def run() -> None:
        async with dialogue(monkeypatch) as gateway:
            owner = gateway.make_executor(True, gateway.on_executor_event)
            gateway.executor = owner
            if waiting_for_adoption:
                question = asyncio.create_task(owner.ask("Late question?"))
                await asyncio.sleep(0)
                assert gateway.pending_question is None
            else:
                owner.may_act.set()
            gateway.clients.clear()
            monkeypatch.setattr(server, "gateway", gateway)
            monkeypatch.setattr(server, "own_page", Mock(return_value=True))
            monkeypatch.setattr(server, "FRONT_WS", False)
            socket = Mock(
                accept=AsyncMock(),
                receive=AsyncMock(return_value={"type": "websocket.disconnect"}),
            )
            await server.client_socket(socket)
            assert not gateway.clients and not owner.stopped.is_set()
            owner.may_act.set()
            if not waiting_for_adoption:
                question = asyncio.create_task(owner.ask("Late question?"))
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(question, 1)
            await owner.emit(
                {"type": "assistant_message", "kind": "progress", "text": "Late update"}
            )
            assert gateway.pending_question is None and gateway.question_id == 0
            gateway.broadcast.assert_not_awaited()

    asyncio.run(run())
