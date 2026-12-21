"""Session memory checks. These tests contact no model service."""

import asyncio
import random
import re
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest
from bench.memory_replay import ClippedTail
from gateway import server
from gateway.executor import Executor, Tabs
from gateway.memory import FOLD_EVENTS, EventKind, SessionMemory
from gateway.server import Gateway

RAW_LINE = {
    EventKind.INSTRUCTION: 'User: "{}"',
    EventKind.DICTATION: 'User dictated: "{}"',
    EventKind.ACTION: "  you: {}",
    EventKind.RESULT: "  you: done {}",
    EventKind.INTERRUPTION: "  (interrupted: {})",
}
History = list[tuple[EventKind, str]]


def replay(
    history: History, recent_events: int = 16, budget_characters: int = 4000
) -> SessionMemory:
    memory = SessionMemory(
        recent_events=recent_events, budget_characters=budget_characters
    )
    for kind, text in history:
        memory.record(kind, text)
    return memory


def raw_lines(history: History) -> list[str]:
    return [RAW_LINE[kind].format(text) for kind, text in history]


def random_history(seed: int, requests: int) -> History:
    """Requests in the shapes the gateway logs: screen tasks, single keys, dictation runs, interruptions."""
    generator = random.Random(seed)
    history: History = []
    for number in range(requests):
        shape = generator.choice(["task", "task", "task", "key", "dictation"])
        if shape == "dictation":
            for part in range(generator.randint(1, 4)):
                text = f"note {number}.{part}"
                history += [
                    (EventKind.DICTATION, text),
                    (EventKind.ACTION, f"type_text {text}"),
                ]
        elif shape == "key":
            history += [
                (EventKind.INSTRUCTION, f"request {number} press enter"),
                (EventKind.ACTION, "press_key Enter"),
            ]
        else:
            history.append((EventKind.INSTRUCTION, f"request {number} fill the form"))
            history += [
                (EventKind.ACTION, f"click {step} {number} Field")
                for step in range(generator.randint(0, 20))
            ]
            if generator.random() < 0.25:
                history.append((EventKind.INTERRUPTION, "superseded"))
            else:
                history.append((EventKind.RESULT, f"finished request {number}"))
    return history


@pytest.mark.parametrize("seed", range(5))
def test_recent_events_read_exactly_as_the_plain_log_did(seed: int) -> None:
    """The newest 16 events keep the wording the router prompt was written against, at every length of history."""
    history = random_history(seed, requests=12)
    for length in range(len(history) + 1):
        memory = replay(history[:length], budget_characters=100_000)
        lines = memory.lines()
        expected_tail = raw_lines(history[:length])[-16:]
        # The router reads exactly what the 16-line log tail gave it.
        assert memory.recent_lines() == expected_tail
        if length <= 16:
            assert lines == expected_tail
        else:
            assert lines[-16:] == expected_tail


def test_reset_forgets_folded_and_recent_history() -> None:
    memory = replay(random_history(0, requests=12))
    memory.reset()
    assert memory.lines() == []
    memory.record(EventKind.INSTRUCTION, "open the mail page")
    assert memory.lines() == ['User: "open the mail page"']


def test_an_earlier_request_survives_a_long_task() -> None:
    """With the plain 16-line tail, one task of more than 16 actions pushed every earlier request out of the prompt."""
    history: History = [
        (EventKind.INSTRUCTION, "my email is ada@example.com"),
        (EventKind.RESULT, "noted"),
        (EventKind.INSTRUCTION, "fill the signup form"),
        *[(EventKind.ACTION, f"click {step} 300 Field") for step in range(30)],
    ]
    lines = replay(history).lines()
    assert 'User: "my email is ada@example.com"' in lines
    assert 'User: "fill the signup form"' in lines


@pytest.mark.parametrize(
    "request_events,folded_lines",
    [
        (
            [
                (EventKind.INSTRUCTION, "fill the form"),
                (EventKind.ACTION, "click 500 300 Name"),
                (EventKind.ACTION, "type Ada"),
                (EventKind.RESULT, "submitted"),
            ],
            ['User: "fill the form"', "  you: 2 actions, done submitted"],
        ),
        (
            [
                (EventKind.INSTRUCTION, "new line"),
                (EventKind.ACTION, "press_key Enter"),
            ],
            ['User: "new line"', "  you: 1 action"],
        ),
        (
            [
                (EventKind.INSTRUCTION, "what is on the page"),
                (EventKind.RESULT, "a signup form"),
            ],
            ['User: "what is on the page"', "  you: done a signup form"],
        ),
        (
            [
                (EventKind.INSTRUCTION, "book the flight"),
                (EventKind.ACTION, "click 1 1 Search"),
                (EventKind.ACTION, "click 2 2 Result"),
                (EventKind.INTERRUPTION, "superseded"),
            ],
            ['User: "book the flight"', "  (interrupted: superseded after 2 actions)"],
        ),
        (
            [
                (EventKind.DICTATION, "first line"),
                (EventKind.ACTION, "type_text first line"),
                (EventKind.DICTATION, "second line"),
                (EventKind.ACTION, "type_text second line"),
            ],
            ['User dictated 2 times, starting: "first line"'],
        ),
        (
            [
                (EventKind.DICTATION, "only line"),
                (EventKind.ACTION, "type_text only line"),
            ],
            ['User dictated: "only line"'],
        ),
    ],
)
def test_an_older_request_folds_to_its_instruction_and_outcome(
    request_events: History, folded_lines: list[str]
) -> None:
    newer_task: History = [
        (EventKind.INSTRUCTION, "newest request"),
        *[(EventKind.ACTION, f"click {step} 0 Field") for step in range(40)],
    ]
    lines = replay(request_events + newer_task, budget_characters=100_000).lines()
    assert lines[: len(folded_lines) + 1] == [*folded_lines, 'User: "newest request"']


def test_a_folded_instruction_keeps_its_full_text() -> None:
    """A later request can refer to a detail at the end of a long instruction; only dictation, which runs to paragraphs, is cut."""
    long_instruction = (
        "register me for the workshop, "
        + "and mind the dietary notes, " * 10
        + "my email is ada@example.com"
    )
    long_dictation = "meeting notes " * 30
    history: History = [
        (EventKind.INSTRUCTION, long_instruction),
        (EventKind.RESULT, "registered"),
        (EventKind.DICTATION, long_dictation),
        (EventKind.ACTION, f"type_text {long_dictation}"),
        (EventKind.INSTRUCTION, "newest request"),
        *[(EventKind.ACTION, f"click {step} 0 Field") for step in range(40)],
    ]
    lines = replay(history, budget_characters=100_000).lines()
    assert lines[:3] == [
        f'User: "{long_instruction}"',
        "  you: done registered",
        f'User dictated: "{long_dictation[:200]}"',
    ]


def test_an_instruction_longer_than_the_size_limit_is_given_up() -> None:
    """A folded instruction is not cut, so one that cannot fit has to go for the size limit to hold."""
    memory = SessionMemory(recent_events=16, budget_characters=300)
    memory.record(EventKind.INSTRUCTION, "x" * 500)
    for step in range(30):
        memory.record(EventKind.ACTION, f"click {step} 0 Field")
        assert len("\n".join(memory.lines())) <= 300
    assert all(line.startswith("  you: click") for line in memory.lines())


@pytest.mark.parametrize("budget_characters", [300, 1200, 4000])
@pytest.mark.parametrize("seed", range(4))
def test_the_context_stays_bounded_ordered_and_marks_abandoned_requests(
    seed: int, budget_characters: int
) -> None:
    """Checked after every event: the size limit, the order of requests, and that no interrupted request reads as live."""
    memory = SessionMemory(recent_events=16, budget_characters=budget_characters)
    interrupted_requests: set[str] = set()
    current_request = ""
    for kind, text in random_history(seed, requests=60):
        memory.record(kind, text)
        if kind is EventKind.INSTRUCTION:
            current_request = text
        elif kind is EventKind.INTERRUPTION:
            interrupted_requests.add(current_request)
        lines = memory.lines()
        assert len("\n".join(lines)) <= budget_characters
        request_numbers = [
            int(match.group(1))
            for line in lines
            if (match := re.match(r"User.*?(?:request|note) (\d+)", line))
        ]
        assert request_numbers == sorted(request_numbers)
        for index, line in enumerate(lines):
            if line[7:-1] in interrupted_requests:
                following = lines[index + 1 :]
                next_request = next(
                    (
                        position
                        for position, later in enumerate(following)
                        if later.startswith("User")
                    ),
                    len(following),
                )
                assert any(
                    later.startswith("  (interrupted:")
                    for later in following[:next_request]
                )


def test_a_tighter_budget_drops_stale_and_minor_history_before_instructions() -> None:
    """Dropped in this order: interrupted requests, dictation, outcomes of finished requests, then the oldest instructions."""
    history: History = [
        (EventKind.INSTRUCTION, "sort the list by price"),
        (EventKind.ACTION, "click 1 1 Sort"),
        (EventKind.RESULT, "the list is sorted"),
        (EventKind.INSTRUCTION, "open the settings"),
        (EventKind.ACTION, "click 2 2 Settings"),
        (EventKind.INTERRUPTION, "superseded"),
        (EventKind.DICTATION, "meeting notes"),
        (EventKind.ACTION, "type_text meeting notes"),
        (EventKind.INSTRUCTION, "newest request"),
        *[(EventKind.ACTION, f"click {step} 0 Field") for step in range(40)],
    ]
    # Lowest priority first; each entry is text that only that part of the context contains.
    markers = [
        "open the settings",
        "meeting notes",
        "the list is sorted",
        "sort the list by price",
        "newest request",
    ]
    full_size = len("\n".join(replay(history, budget_characters=100_000).lines()))
    survivors: set[tuple[bool, ...]] = set()
    for budget_characters in range(full_size + 30, 0, -1):
        memory = replay(history, budget_characters=100_000)
        memory.budget_characters = budget_characters
        memory.record(EventKind.ACTION, "click 0 0 Field")
        context = "\n".join(memory.lines())
        assert len(context) <= budget_characters
        present = tuple(marker in context for marker in markers)
        assert list(present) == sorted(present)
        survivors.add(present)
    assert len(survivors) == len(markers) + 1


def test_a_finished_request_still_reads_as_done_after_its_outcome_is_dropped() -> None:
    """A bare instruction line would read as a request nobody answered, so the size limit takes the detail and leaves a mark."""
    history: History = [
        (EventKind.INSTRUCTION, "sort the list by price"),
        (EventKind.ACTION, "click 1 1 Sort"),
        (EventKind.RESULT, "the list is sorted"),
        (EventKind.INSTRUCTION, "what is on the page"),
        (EventKind.INSTRUCTION, "newest request"),
        *[(EventKind.ACTION, f"click {step} 0 Field") for step in range(40)],
    ]
    memory = replay(history, budget_characters=100_000)
    assert memory.lines()[:3] == [
        'User: "sort the list by price"',
        "  you: 1 action, done the list is sorted",
        'User: "what is on the page"',
    ]
    memory.budget_characters = len("\n".join(memory.lines()))
    memory.record(EventKind.ACTION, "click 40 0 Field")
    assert memory.lines()[:3] == [
        'User: "sort the list by price"',
        "  you: done",
        'User: "what is on the page"',
    ]


def test_typed_text_of_a_dropped_dictation_is_not_counted_for_the_request_before_it() -> (
    None
):
    history: History = [
        (EventKind.INSTRUCTION, "fill the form"),
        *[(EventKind.ACTION, f"click {step} 0 Field") for step in range(6)],
        (EventKind.RESULT, "submitted"),
        (EventKind.DICTATION, "meeting notes"),
        (EventKind.ACTION, "type_text meeting notes"),
        (EventKind.INSTRUCTION, "newest request"),
        *[(EventKind.ACTION, f"click {step} 1 Field") for step in range(14)],
    ]
    memory = replay(history, budget_characters=100_000)
    assert memory.lines()[2:4] == [
        'User dictated: "meeting notes"',
        "  you: type_text meeting notes",
    ]
    memory.budget_characters = len("\n".join(memory.lines()))
    memory.record(EventKind.ACTION, "click 14 1 Field")
    assert 'User dictated: "meeting notes"' not in memory.lines()
    memory.budget_characters = 100_000
    for step in range(15, 15 + FOLD_EVENTS):
        memory.record(EventKind.ACTION, f"click {step} 1 Field")
    assert memory.lines()[:2] == [
        'User: "fill the form"',
        "  you: 6 actions, done submitted",
    ]


def test_the_context_only_grows_at_its_end_between_batches() -> None:
    """Older lines are rewritten once per batch of events, so the prompt keeps a stable prefix in between."""
    memory = SessionMemory(recent_events=16, budget_characters=100_000)
    events = 20 * FOLD_EVENTS
    rewrites = 0
    previous: list[str] = []
    memory.record(EventKind.INSTRUCTION, "play the game")
    for step in range(events):
        memory.record(EventKind.ACTION, f"key {step}")
        lines = memory.lines()
        rewrites += lines[: len(previous)] != previous
        previous = lines
    assert rewrites <= events // FOLD_EVENTS


def test_a_budget_that_can_hold_nothing_is_rejected() -> None:
    with pytest.raises(ValueError):
        SessionMemory(recent_events=16, budget_characters=0)


def test_the_clipped_tail_baseline_is_the_newest_raw_lines_that_fit() -> None:
    """The replay compares the session memory with the plain log at the same size, so the baseline must fill that size and not pass it."""
    history = random_history(0, requests=6)
    baseline = ClippedTail(budget_characters=200)
    for kind, text in history:
        baseline.record(kind, text)
    lines = baseline.lines()
    everything = raw_lines(history)
    assert lines == everything[-len(lines) :]
    one_more_line = everything[-len(lines) - 1 :]
    assert len("\n".join(lines)) <= 200 < len("\n".join(one_more_line))


def test_the_memory_is_cleared_when_the_last_client_disconnects(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The browser session outlives its clients: what one visitor said must not reach the prompts of the next."""
    monkeypatch.setattr(server, "SESSION_LOG", tmp_path / "session.jsonl")
    monkeypatch.setattr(server, "FRONT_WS", "")

    async def run() -> tuple[list[str], list[str]]:
        gateway = Gateway()
        monkeypatch.setattr(server, "gateway", gateway)
        gateway.memory.record(EventKind.INSTRUCTION, "my email is ada@example.com")
        staying, leaving, last = AsyncMock(), AsyncMock(), AsyncMock()
        leaving.receive.side_effect = [{"type": "websocket.disconnect"}]
        last.receive.side_effect = [{"type": "websocket.disconnect"}]
        gateway.clients.add(staying)
        await server.client_socket(leaving)
        while_one_remains = gateway.memory.lines()
        gateway.clients.discard(staying)
        await server.client_socket(last)
        await gateway.http.aclose()
        return while_one_remains, gateway.memory.lines()

    while_one_remains, after_the_last = asyncio.run(run())
    assert while_one_remains == ['User: "my email is ada@example.com"']
    assert after_the_last == []


def test_the_executor_reads_the_session_memory_and_the_router_its_newest_events(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A request older than the recent events reaches the executor; the routing call, which every request waits for, stays as small as before."""
    route = AsyncMock(return_value={"action": "look"})
    execute = AsyncMock(return_value=None)
    monkeypatch.setattr(server, "route_request", route)
    monkeypatch.setattr(Executor, "run", execute)
    monkeypatch.setattr(server, "SESSION_LOG", tmp_path / "session.jsonl")

    async def run() -> Gateway:
        gateway = Gateway()
        gateway.tabs = Tabs([Mock()])
        gateway.memory.record(EventKind.INSTRUCTION, "my email is ada@example.com")
        for step in range(30):
            gateway.memory.record(EventKind.ACTION, f"click {step} 0 Field")
        gateway.start_text("fill the signup form", 0)
        await gateway.pending
        await gateway.http.aclose()
        return gateway

    gateway = asyncio.run(run())
    earlier_request = 'User: "my email is ada@example.com"'
    assert route.await_args.args[4] == [
        f"  you: click {step} 0 Field" for step in range(14, 30)
    ]
    session_context = execute.await_args.args[0].split("Session so far:\n")[1]
    assert session_context.startswith(earlier_request)
    assert gateway.memory.lines()[-1] == 'User: "fill the signup form"'
    assert gateway.samples["context_characters"] == [
        len("\n".join(gateway.memory.lines()[:-1]))
    ]


@pytest.mark.parametrize("actions", [15, 16, 24, 52])
@pytest.mark.parametrize("enabled", [False, True])
def test_route_a_correction_while_actions_fill_the_window(
    monkeypatch: pytest.MonkeyPatch, actions: int, enabled: bool
) -> None:
    instruction = "Find the article and read the first paragraph"
    route = AsyncMock(side_effect=[{"action": "look"}, {"action": "ignore"}])
    monkeypatch.setattr(server, "route_request", route)
    monkeypatch.setattr(server, "ROUTER_ACTIVE_INSTRUCTION", enabled)

    async def run() -> list[str]:
        gateway = Gateway()
        gateway.tabs = Tabs([Mock()])
        monkeypatch.setattr(gateway, "broadcast", AsyncMock())
        ready = asyncio.Event()

        async def execute(task: str) -> None:
            for step in range(actions):
                gateway.memory.record(EventKind.ACTION, f"click {step} 0 Next")
            ready.set()
            await asyncio.Event().wait()

        monkeypatch.setattr(Executor, "run", AsyncMock(side_effect=execute))
        try:
            gateway.start_text(instruction, 0)
            await asyncio.wait_for(ready.wait(), 2)
            original = gateway.memory.lines()
            gateway.start_text("Instead, the second paragraph", 0)
            await gateway.pending
            assert gateway.memory.lines() == original
            return route.await_args.args[4]
        finally:
            await gateway.stop("test")
            await gateway.http.aclose()

    expected = [f"  you: click {step} 0 Next" for step in range(actions)]
    if enabled or actions < 16:
        expected = [f'User: "{instruction}"', *expected[-15:]]
    assert asyncio.run(run()) == expected[-16:]


def test_active_instruction_never_revives_evicted_or_unrelated_text() -> None:
    instruction = "private " * 100
    clicks = [(EventKind.ACTION, "click Next")] * 20
    memory = replay(
        [(EventKind.INSTRUCTION, instruction), *clicks], budget_characters=300
    )
    assert memory.recent_lines(active_instruction=instruction) == memory.recent_lines()
    memory.reset()
    assert memory.recent_lines(active_instruction=instruction) == []
    for kind in (EventKind.INSTRUCTION, EventKind.DICTATION):
        memory = replay([(kind, instruction), *clicks])
        assert memory.recent_lines(active_instruction="other") == memory.recent_lines()
        if kind is EventKind.DICTATION:
            assert (
                memory.recent_lines(active_instruction=instruction)
                == memory.recent_lines()
            )


def test_router_keeps_the_only_action_and_terminal_events() -> None:
    history = [(EventKind.INSTRUCTION, "open notes"), (EventKind.ACTION, "click Notes")]
    memory = replay(history, recent_events=1)
    assert memory.recent_lines(active_instruction="open notes") == [
        "  you: click Notes"
    ]
    for kind in (EventKind.RESULT, EventKind.INTERRUPTION):
        memory = replay([*history, (kind, "end")], recent_events=2)
        assert (
            memory.recent_lines(active_instruction="open notes")
            == memory.recent_lines()
        )


def test_router_keeps_all_remaining_actions_when_the_budget_folded_the_request() -> (
    None
):
    history = [
        (EventKind.INSTRUCTION, "edit list"),
        *((EventKind.ACTION, f"click {step} Next") for step in range(5)),
    ]
    memory = replay(history, budget_characters=75)
    actions = memory.recent_lines()
    assert actions == raw_lines(history[-2:])
    assert memory.recent_lines(active_instruction="edit list") == [
        'User: "edit list"',
        *actions,
    ]
