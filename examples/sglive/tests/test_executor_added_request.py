"""What the user adds during a task is looked for on the screen before the task is done."""

import asyncio
from collections.abc import AsyncIterator
from unittest.mock import AsyncMock

import httpx
import pytest
from gateway.executor import executor, task_speech
from gateway.executor.task_speech import CHECK_ADDED, TaskSpeech
from gateway.session.first_words import record_transcript
from test_desktop_stop import Desktop, listening_task, offline  # noqa: F401

ADDED = "最后再帮我加一盒鸡蛋。"


@pytest.fixture(autouse=True)
def looks(monkeypatch: pytest.MonkeyPatch, offline: None) -> None:  # noqa: F811
    monkeypatch.setattr(task_speech, "LOOKS_FOR_ADDED", True)


def heard(words: TaskSpeech, text: str, reply: str) -> str:
    words.pending.append(text)
    prompt = words.observe(1)
    words.remember(reply)
    return prompt


def looks_again(words: TaskSpeech, action: str = "done") -> bool:
    understood = asyncio.Event()
    understood.set()
    return asyncio.run(words.reconsider(action, understood, active=True))


def test_done_waits_for_one_look_at_what_was_added() -> None:
    words = TaskSpeech()
    heard(words, ADDED, f'retain ["{ADDED}"]')
    assert not looks_again(words, "click")
    prompt = words.observe(5)
    assert ADDED in prompt and CHECK_ADDED not in prompt
    assert looks_again(words)
    assert words.observe(5).endswith(CHECK_ADDED)
    # The second look decides, and the first step after it is an ordinary one.
    assert not looks_again(words)
    assert CHECK_ADDED not in words.observe(5)


def test_a_later_addition_is_looked_for_as_well() -> None:
    words = TaskSpeech()
    heard(words, ADDED, f'retain ["{ADDED}"]')
    assert looks_again(words)
    words.observe(5)
    heard(words, "再打开购物车。", 'retain ["再打开购物车。"]')
    assert looks_again(words)
    assert CHECK_ADDED in words.observe(6)


def test_a_task_without_additions_ends_as_soon_as_before() -> None:
    words = TaskSpeech()
    assert not looks_again(words)
    heard(words, "晚上吃什么？", "retain none")
    assert not looks_again(words)


@pytest.mark.parametrize("steps", [50, 2])
def test_an_addition_that_was_left_out_is_done_before_the_end(
    monkeypatch: pytest.MonkeyPatch, steps: int
) -> None:
    """The model kept the addition, and its "done" came without it."""

    monkeypatch.setattr(executor, "MAX_STEPS", steps)

    async def run() -> None:
        desktop = Desktop()
        session = listening_task(monkeypatch, desktop, ADDED, AsyncMock())
        agent = session.executor
        prompts: list[str] = []
        replies = iter(
            (
                "click 100 200 Friday\n",
                f'retain ["{ADDED}"]\ndone Selected\n',
                "click 300 200 Saturday\n",
                "done Both\n",
            )
        )

        async def reply(
            client: httpx.AsyncClient, image: str, text: str
        ) -> AsyncIterator[str]:
            prompts.append(text)
            if len(prompts) == 1:
                record_transcript(agent.may_act.speech, ADDED)
            else:
                pass
            yield next(replies)

        monkeypatch.setattr(agent, "deltas", reply)
        async with session.http:
            answer = await agent.run(session.task_words[0])
        looks = [CHECK_ADDED in text for text in prompts]
        if steps == 2:
            # Without a step left for the look, the task is done and not stuck.
            assert (answer, looks) == ("Selected", [False, False])
        else:
            assert (answer, looks) == ("Both", [False, False, True, False])
            assert len(desktop.injected) == 2

    asyncio.run(asyncio.wait_for(run(), 5))
