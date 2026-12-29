"""The request the executor gets when the user revises an earlier one."""

import asyncio
import time
from collections.abc import Iterator
from unittest.mock import AsyncMock, patch

import pytest
from gateway.executor.executor import Executor
from gateway.executor.screen import with_page_change
from gateway.executor.tabs import Tabs
from gateway.session import routing
from gateway.session.gateway import Gateway
from gateway.session.memory import EventKind


@pytest.mark.parametrize("speculate", [False, True])
def test_revision_keeps_the_unchanged_part_of_the_earlier_request(
    speculate: bool,
) -> None:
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
            patch.object(routing, "SPECULATE", speculate),
            patch.object(routing, "route_request", route),
            patch.object(Executor, "run", run),
        ):
            gateway.start_text("等等，改搜 vLLM。", time.perf_counter())
            await asyncio.wait_for(gateway.pending, timeout=5)
        await gateway.http.aclose()

    asyncio.run(body())
    assert "keep every part of it the new words do not change" in tasks[0]
    assert "(Speech transcript;" not in tasks[0]
    assert (
        'revise an earlier request ("在这个百科里搜索 SGLang，把第一段读给我听。")'
        in tasks[0]
    )


@pytest.fixture
def prompt_gateway() -> Iterator[Gateway]:
    gateway = Gateway()
    yield gateway
    asyncio.run(gateway.http.aclose())


@pytest.mark.parametrize(
    ("reason", "request_text"),
    [("client", "Type Copper Lane"), ("voice", "Resume and save the number.")],
)
def test_stopped_task_keeps_context_without_carrying_over_actions(
    prompt_gateway: Gateway, reason: str, request_text: str
) -> None:
    """After Stop, a request to type a new value also clicked Save from the previous task."""
    gateway = prompt_gateway

    async def run() -> str:
        gateway.tabs = Tabs([AsyncMock()])
        gateway.broadcast = AsyncMock()
        gateway.memory.record(EventKind.INSTRUCTION, "Enter 8261 and save.")
        gateway.memory.record(EventKind.ACTION, "tab 2")
        gateway.task = asyncio.create_task(asyncio.Event().wait())
        await gateway.stop(reason)
        route = AsyncMock(return_value={"action": "look"})
        with (
            patch.object(routing, "route_request", route),
            patch.object(Executor, "run", new_callable=AsyncMock) as execute,
        ):
            gateway.start_text(request_text, time.perf_counter())
            await asyncio.wait_for(gateway.pending, timeout=5)
        return execute.await_args.args[0]

    prompt = asyncio.run(run())
    assert (
        'User: "Enter 8261 and save."\n'
        "  you: tab 2\n"
        f"  (interrupted: {reason})\n"
        f'The user now says: "{request_text}"'
    ) in prompt
    assert (
        "The user stopped the previous task. You can still use its facts and the actions already taken. "
        "Do only what the user now asks. Do not carry out unfinished steps unless explicitly asked to resume."
        in prompt
    )
    assert "(Speech transcript;" not in prompt
    assert "keep every part" not in prompt


@pytest.mark.parametrize("actions", [0, 30], ids=["recent", "folded"])
def test_revision_keeps_all_lines_of_an_instruction(
    prompt_gateway: Gateway, actions: int
) -> None:
    """The correction dropped the second line that said what to translate."""
    request = "Find the first paragraph.\nTranslate it into German."
    prompt_gateway.memory.record(EventKind.INSTRUCTION, request)
    for step in range(actions):
        prompt_gateway.memory.record(EventKind.ACTION, f"scroll {step}")
    prompt = prompt_gateway.look_task("Actually, English instead.")
    assert f'revise an earlier request ("{request}")' in prompt


def test_revision_ignores_quoted_speakers_in_a_result(prompt_gateway: Gateway) -> None:
    """A transcript in the answer supplied the request to revise."""
    prompt_gateway.memory.record(EventKind.INSTRUCTION, "Summarize the meeting.")
    prompt_gateway.memory.record(
        EventKind.RESULT, 'Transcript:\nUser: "Read the notes."'
    )
    prompt = prompt_gateway.look_task("Make it shorter.")
    assert 'revise an earlier request ("Summarize the meeting.")' in prompt


def test_first_request_keeps_the_old_wording(prompt_gateway: Gateway) -> None:
    text = "Find the first paragraph about SGLang."
    note = prompt_gateway.look_task(text, from_text=True)
    assert "carry on from the current state" in note and "keep every part" not in note
    assert (
        note
        == f'{prompt_gateway.look_head()}{text}"\n({prompt_gateway.revision_note([])})'
    )
    voice = prompt_gateway.look_task(text)
    assert voice.startswith(
        f'{prompt_gateway.look_head()}{text}"\n(Speech transcript; fix misheard names, '
    )
    assert "already spelled right: SGLang" in voice
    assert voice.endswith(f". {prompt_gateway.revision_note([])})")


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


def test_only_repeated_native_changes_in_visible_history_are_projected() -> None:
    async def run() -> None:
        executor = Executor("", "local", Tabs([AsyncMock()]), None, None)
        change = "NEW ON THE PAGE: Saved"
        original = [
            with_page_change("old outside window", change),
            with_page_change("click 1 2   NO EFFECT: unchanged", change),
            'type_json "NEW ON THE PAGE: Saved"',
            "wait   NOTHING HAPPENED",
            "progress Checking",
            with_page_change("key Enter   FAILED: blocked", "GONE FROM THE PAGE: Old"),
            "SKIPPED: click",
            with_page_change("click 3 4", change),
        ]
        original += ["wait"] * 6
        snapshot = original.copy()
        text = await executor.step_text("task", original)
        actions = text.split("Actions already done for what the user now says:\n")[1]
        assert actions.splitlines() == [
            "click 1 2   NO EFFECT: unchanged",
            'type_json "NEW ON THE PAGE: Saved"',
            "wait   NOTHING HAPPENED",
            "progress Checking",
            "key Enter   FAILED: blocked   GONE FROM THE PAGE: Old",
            "click 3 4   NEW ON THE PAGE: Saved",
            *(["wait"] * 6),
        ]
        assert original == snapshot
        unique = [with_page_change("click 1 2", change), "wait"]
        text = await executor.step_text("task", unique)
        assert text.endswith("\n".join(unique))
        outside = [
            with_page_change("old", change),
            *["wait"] * 11,
            with_page_change("new", change),
        ]
        text = await executor.step_text("task", outside)
        assert text.endswith("\n".join(outside[-12:]))

    asyncio.run(run())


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


async def prompts_of(
    words: str, route: dict, last: EventKind
) -> tuple[list[str], dict]:
    """The prompts of the steps that were started for the words."""
    started: list[str] = []

    async def run(self, task: str) -> None:
        started.append(task)

    async def answer(*context, **options) -> dict:
        # The step that does not wait for the route has begun.
        await asyncio.sleep(0)
        return route

    gateway = Gateway()
    gateway.tabs = Tabs([AsyncMock()])
    gateway.broadcast = AsyncMock()
    gateway.memory.record(EventKind.INSTRUCTION, "Order two green teas.")
    gateway.memory.record(EventKind.ACTION, "click Green tea")
    gateway.memory.record(last, "They are on the way.")
    with (
        patch.object(routing, "route_request", answer),
        patch.object(routing, "SPECULATE", True),
        patch.object(Executor, "run", run),
    ):
        gateway.start_text(words, time.perf_counter())
        await asyncio.wait_for(gateway.pending, timeout=5)
    await gateway.http.aclose()
    return started


def test_a_request_of_its_own_gets_the_prompt_of_a_first_one() -> None:
    """With 2,000 characters of finished requests in the prompt, Qwen3.8-27B clicked one row off and called unfinished tasks done."""
    started = asyncio.run(
        prompts_of(
            "Turn the volume down.",
            {"action": "look", "alone": True},
            EventKind.RESULT,
        )
    )
    first = asyncio.run(prompt_of_a_first_request("Turn the volume down."))
    assert started == [first]


async def prompt_of_a_first_request(words: str) -> str:
    gateway = Gateway()
    prompt = gateway.look_task(words, from_text=True)
    await gateway.http.aclose()
    return prompt


def test_words_that_point_back_get_the_session() -> None:
    """The step that began without the earlier requests is dropped, and the one that acts has them."""
    started = asyncio.run(
        prompts_of("Two more of those.", {"action": "look"}, EventKind.RESULT)
    )
    assert len(started) == 2
    assert "green teas" not in started[0] and "Order two green teas." in started[1]


def test_words_after_a_stop_get_the_session_whatever_the_router_says() -> None:
    started = asyncio.run(
        prompts_of(
            "Three of them.",
            {"action": "look", "alone": True},
            EventKind.INTERRUPTION,
        )
    )
    assert len(started) == 1 and "Order two green teas." in started[0]
