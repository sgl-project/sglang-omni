"""The request the executor gets when the user revises an earlier one."""

import asyncio
import time
from unittest.mock import AsyncMock, patch

from gateway import server
from gateway.executor import Executor, Tabs
from gateway.memory import EventKind


def test_revision_keeps_the_unchanged_part_of_the_earlier_request() -> None:
    # "等等，改搜 vLLM" after "search SGLang and read me the first paragraph": Qwen searched vLLM, then stopped on the
    # results page without reading anything.
    tasks: list[str] = []

    async def run(self, task: str) -> None:
        tasks.append(task)

    async def body() -> None:
        gateway = server.Gateway()
        gateway.tabs = Tabs([AsyncMock()])
        gateway.broadcast = AsyncMock()
        gateway.memory.record(
            EventKind.INSTRUCTION, "在这个百科里搜索 SGLang，把第一段读给我听。"
        )
        route = AsyncMock(return_value={"action": "look"})
        with (
            patch.object(server, "route_request", route),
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
    note = server.Gateway.revision_note("(nothing yet)")
    assert "carry on from the current state" in note and "keep every part" not in note
