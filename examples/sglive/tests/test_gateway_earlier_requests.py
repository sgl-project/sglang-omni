"""The models that judge whether new words are for SGLive get every request of the session."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest
from gateway import router
from gateway.executor.task_speech import TaskSpeech
from gateway.session.memory import (
    INSTRUCTION_CHARACTERS,
    INSTRUCTION_CHARACTERS_KEPT,
    EventKind,
)
from test_gateway_pause import working_gateway

LONG = "把上个月的发票都找出来，" * 40


def test_every_request_is_kept_whole_and_in_order_past_the_rest_of_the_memory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        async with working_gateway(monkeypatch) as gateway:
            gateway.memory.reset()
            said = [f"{number} {LONG}" for number in range(12)]
            for words in said:
                gateway.memory.record(EventKind.INSTRUCTION, words)
                gateway.memory.record(EventKind.RESULT, "finished")
            gateway.memory.add_instruction("改成按金额排")
            assert gateway.memory.instructions == [*said, "改成按金额排"]
            assert gateway.requests_said() == {"requests": [*said, "改成按金额排"]}
            task = gateway.memory.instructions
            speech = TaskSpeech(pause_seconds=0, earlier=list(task))
            speech.preview = "再发给他"
            assert json.dumps(task, ensure_ascii=False) in speech.observe()
            gateway.forget_conversations()
            assert gateway.requests_said() == {}

    asyncio.run(run())


def test_only_far_past_a_usual_session_are_the_oldest_requests_given_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        async with working_gateway(monkeypatch) as gateway:
            gateway.memory.reset()
            count = INSTRUCTION_CHARACTERS // len(LONG)
            for number in range(count):
                gateway.memory.add_instruction(f"{number:02}" + LONG[2:])
            assert len(gateway.memory.instructions) == count
            gateway.memory.add_instruction("最新的一句" + LONG)
            kept = gateway.memory.instructions
            assert sum(map(len, kept)) <= INSTRUCTION_CHARACTERS_KEPT
            assert kept[-1] == "最新的一句" + LONG

    asyncio.run(run())


def test_the_judges_have_the_requests_and_the_router_keeps_its_warmed_start() -> None:
    async def run() -> None:
        prompts: list[str] = []

        def answer(request: httpx.Request) -> httpx.Response:
            prompts.append(json.loads(request.content)["messages"][-1]["content"])
            message = {"content": "ignore"}
            choice = {"message": message, "finish_reason": "stop"}
            return httpx.Response(200, json={"choices": [choice]})

        async with httpx.AsyncClient(transport=httpx.MockTransport(answer)) as http:
            url = "http://model"
            for requests in (["打开邮箱"], ["打开邮箱", "找发票\n按日期排"]):
                prompts.clear()
                await router.route_request(
                    http, url, "test", "发给他", [], "", "", requests=requests
                )
                await router.judge_for_task(
                    http, url, "test", "发给他", ["找"], [], "", "", requests=requests
                )
                await router.answer_when_spoken_to(
                    http, url, "test", "在吗", [], None, requests=requests
                )
                block = router.requests_block(requests)
                assert len(prompts) == 3
                # The router's prompt begins as the one warmed at startup; the other judges are not warmed.
                routed, *judged = prompts
                assert routed.startswith(f"Session so far:\n(nothing yet)\n{block}")
                assert all(prompt.startswith(block) for prompt in judged)
                assert block.startswith(
                    "Every request the user has made to you so far, oldest first. Use them only to understand "
                    "words that are for you, such as 'the second one too'. People also talk to each other about "
                    "the same things, and talk that names one of them is no sign that it is for you.\n- "
                )
            shorter = router.requests_block(["打开邮箱"])
            assert block.startswith(shorter.rstrip("\n") + "\n")

    asyncio.run(run())
