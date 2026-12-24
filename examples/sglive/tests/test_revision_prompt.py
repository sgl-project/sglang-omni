"""The request the executor gets when the user revises an earlier one."""

import asyncio
import time
from unittest.mock import AsyncMock, patch

from gateway.executor.executor import Executor
from gateway.executor.tabs import Tabs
from gateway.session import routing
from gateway.session.gateway import Gateway
from gateway.session.memory import EventKind


def test_revision_keeps_the_unchanged_part_of_the_earlier_request() -> None:
    # "等等，改搜 vLLM" after "search SGLang and read me the first paragraph": Qwen searched vLLM, then stopped on the
    # results page without reading anything.
    tasks: list[str] = []

    async def run(self, task: str) -> None:
        tasks.append(task)

    async def body() -> None:
        gateway = Gateway()
        gateway.tabs = Tabs([AsyncMock()])
        gateway.broadcast = AsyncMock()
        gateway.memory.record(
            EventKind.INSTRUCTION, "在这个百科里搜索 SGLang，把第一段读给我听。"
        )
        route = AsyncMock(return_value={"action": "look"})
        with (
            patch.object(routing, "route_request", route),
            patch.object(Executor, "run", run),
        ):
            gateway.start_text("等等，改搜 vLLM。", time.perf_counter())
            await asyncio.wait_for(gateway.pending, timeout=5)
        await gateway.http.aclose()

    asyncio.run(body())
    assert "keep every part of it the new words do not change" in tasks[0]
    assert (
        'revise an earlier request ("在这个百科里搜索 SGLang，把第一段读给我听。")'
        in tasks[0]
    )


def test_first_request_keeps_the_old_wording() -> None:
    note = Gateway.revision_note("(nothing yet)")
    assert "carry on from the current state" in note and "keep every part" not in note


def test_actions_of_this_request_are_told_apart_from_the_session() -> None:
    # Under a plain "Previous actions", 1017 took its own click for one of an earlier request: from the second request on
    # "Press Green once" clicked 2 to 25 times.
    async def body() -> str:
        gateway = Gateway()
        gateway.memory.record(EventKind.INSTRUCTION, "Press Green once")
        gateway.memory.record(EventKind.ACTION, "click Green")
        executor = Executor("", "local", Tabs([AsyncMock()]), None, None)
        text = await executor.step_text(
            gateway.look_task("Press Green once"), ["click 190 108 Green"]
        )
        await gateway.http.aclose()
        return text

    text = asyncio.run(body())
    session, actions = text.split("Actions already done for what the user now says:\n")
    assert "you: click Green" in session
    assert actions == "click 190 108 Green"


def test_a_skipped_action_is_told_only_until_the_next_one() -> None:
    # A save that was skipped once and then done was pressed again until the text was typed twice.
    skipped = "SKIPPED: the active window changed before key, so it was not done"

    async def told(history: list[str]) -> list[str]:
        executor = Executor("", "local", Tabs([AsyncMock()]), None, None)
        text = await executor.step_text("save it", history)
        return text.split("Actions already done for what the user now says:\n")[
            1
        ].split("\n")

    assert asyncio.run(told(["type milk", skipped])) == ["type milk", skipped]
    assert asyncio.run(told(["type milk", skipped, "key Command+s"])) == [
        "type milk",
        "key Command+s",
    ]
    # The lines it leaves out make room for older actions.
    assert asyncio.run(told(["type milk"] + [skipped] * 12 + ["wait"])) == [
        "type milk",
        "wait",
    ]
