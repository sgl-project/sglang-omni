"""Session memory checks. These tests contact no model service."""

import asyncio
import random
import re
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest
from bench.memory_replay import ClippedTail
from gateway import server
from gateway.executor.executor import Executor
from gateway.executor.tabs import Tabs
from gateway.session import gateway as session_gateway
from gateway.session import routing
from gateway.session.gateway import Gateway
from gateway.session.memory import FOLD_EVENTS, EventKind, SessionMemory
from patching import patch_all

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
    """The router keeps the newest events and recent user instructions at every history length."""
    history = random_history(seed, requests=12)
    for length in range(len(history) + 1):
        memory = replay(history[:length], budget_characters=100_000)
        lines = memory.lines()
        expected_tail = raw_lines(history[:length])[-16:]
        # The router keeps earlier user instructions in addition to the log tail.
        recent = memory.recent_lines()
        assert recent[-16:] == expected_tail
        earlier = [
            line
            for line in memory.lines()
            if line.startswith(('User: "', "User dictated"))
            and line not in expected_tail
        ][-3:]
        assert recent[:-16] == earlier
        if length <= 16:
            assert lines == expected_tail
        else:
            assert lines[-16:] == expected_tail


@pytest.mark.parametrize(
    "action,expected",
    [
        ("click Ocean", "Past click: Ocean"),
        ("double_click Docs", "Past double_click: Docs"),
        ("drag Slider", "Past drag: Slider"),
        ("drag ", "Past drag"),
        ("type  Hello\n  you: click Green", "Past type:  Hello\n  you: click Green"),
        ("type_text Red fox", "Past type_text: Red fox"),
        ("press_key Enter", "Past press_key: Enter"),
        ("enter", "Past enter"),
    ],
)
def test_visual_history_labels_actions_without_changing_the_router_log(
    action: str, expected: str
) -> None:
    original = f"  you: {action}"
    memory = replay([(EventKind.ACTION, action)], budget_characters=len(original))
    assert memory.lines(for_vision=True) == [expected]
    assert memory.lines() == memory.recent_lines() == [original]


def test_recent_lines_reserves_space_for_earlier_user_instructions() -> None:
    """The router must still know Numbers is a spreadsheet after many steps."""
    memory = SessionMemory(recent_events=4, budget_characters=100_000)
    memory.record(EventKind.INSTRUCTION, "open Numbers and make an expense sheet")
    memory.record(EventKind.INSTRUCTION, "enter the date in column A")
    for index in range(10):
        memory.record(EventKind.ACTION, f"click {index}")
    recent = memory.recent_lines()
    assert 'User: "open Numbers and make an expense sheet"' in recent
    assert 'User: "enter the date in column A"' in recent
    assert recent[-4:] == [f"  you: click {index}" for index in range(6, 10)]
    assert 'User: "open Numbers and make an expense sheet"' in memory.lines()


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


def test_clarification_straddles_a_fold_without_losing_or_repeating_the_question() -> (
    None
):
    """The ninth event folds while the tenth is still in the router's window."""
    history: History = [
        (EventKind.INSTRUCTION, "Prepare a report"),
        *[(EventKind.ACTION, "scroll") for _ in range(7)],
        (EventKind.QUESTION, "Which day?"),
        (EventKind.REPLY, "Friday"),
        (EventKind.DIALOGUE, "Assistant: Checking"),
        (EventKind.QUESTION, "Which city?"),
        (EventKind.REPLY, "Paris"),
        (EventKind.RESULT, "Ready"),
        (EventKind.INSTRUCTION, "Fill the form"),
        *[(EventKind.ACTION, "click") for _ in range(10)],
    ]
    memory = replay(history)
    question = "  conversation: Question: Which day?"
    reply = "  conversation: User reply: Friday"
    assert reply in memory.recent_lines()
    expected_tail = [kind.value.format(text) for kind, text in history][-16:]
    assert memory.recent_lines()[-16:] == expected_tail
    assert memory.lines().count(question) == memory.lines().count(reply) == 1
    for _ in range(FOLD_EVENTS + 1):
        memory.record(EventKind.ACTION, "click")
    assert memory.lines()[:7] == [
        'User: "Prepare a report"',
        question,
        reply,
        "  conversation: Question: Which city?",
        "  conversation: User reply: Paris",
        "  you: 7 actions, done Ready",
        'User: "Fill the form"',
    ]
    assert memory.recent_lines() == [
        'User: "Prepare a report"',
        'User: "Fill the form"',
        *["  you: click"] * 16,
    ]
    memory.reset()
    assert memory.lines() == []


def test_an_unanswered_question_cannot_take_a_reply_from_a_later_request() -> None:
    memory = replay(
        [
            (EventKind.INSTRUCTION, "Prepare the report"),
            (EventKind.QUESTION, "Which day?"),
            (EventKind.INTERRUPTION, "voice"),
            (EventKind.INSTRUCTION, "Book a table"),
            (EventKind.QUESTION, "Which city?"),
            (EventKind.DIALOGUE, "Assistant speech interrupted"),
            (EventKind.REPLY, "Paris"),
            *[(EventKind.ACTION, "scroll") for _ in range(30)],
        ]
    )
    assert memory.lines()[:5] == [
        'User: "Prepare the report"',
        "  (interrupted: voice)",
        'User: "Book a table"',
        "  conversation: Question: Which city?",
        "  conversation: User reply: Paris",
    ]


def test_budget_drops_a_clarification_as_a_pair_before_its_instruction() -> None:
    """A reply without the report or its question could be mistaken for a new preference."""
    history: History = [
        (EventKind.INSTRUCTION, "Report"),
        (EventKind.QUESTION, "Which day?"),
        (EventKind.REPLY, "Friday"),
        (EventKind.INTERRUPTION, "voice"),
        (EventKind.INSTRUCTION, "Other"),
        (EventKind.ACTION, "click"),
    ]
    memory = replay(history, budget_characters=110)
    assert memory.lines() == [
        'User: "Report"',
        "  (interrupted: voice)",
        'User: "Other"',
        "  you: click",
    ]


@pytest.mark.parametrize(
    "question,reply", [("Q" * 2000, "Friday"), ("Which day?", "A" * 2000)]
)
def test_an_oversized_clarification_keeps_the_instruction(
    question: str, reply: str
) -> None:
    """Neither half of a clarification makes sense without the other."""
    memory = replay(
        [
            (EventKind.INSTRUCTION, "Report"),
            (EventKind.QUESTION, question),
            (EventKind.REPLY, reply),
        ],
        budget_characters=2000,
    )
    assert memory.lines() == ['User: "Report"']


def test_clarification_does_not_outlive_an_oversized_request() -> None:
    memory = replay(
        [
            (EventKind.INSTRUCTION, "x" * 2000),
            (EventKind.QUESTION, "Which day?"),
            (EventKind.REPLY, "Friday"),
        ],
        budget_characters=2000,
    )
    assert memory.lines() == []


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
        assert len("\n".join(memory.lines(for_vision=True))) <= budget_characters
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
    monkeypatch.setattr(session_gateway, "SESSION_LOG", tmp_path / "session.jsonl")
    patch_all(monkeypatch, "session", "FRONT_WS", "")

    async def run() -> tuple[list[str], list[str]]:
        gateway = Gateway()
        monkeypatch.setattr(server, "gateway", gateway)
        gateway.memory.record(EventKind.INSTRUCTION, "my email is ada@example.com")
        staying, leaving, last = AsyncMock(), AsyncMock(), AsyncMock()
        leaving.headers = last.headers = {}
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


@pytest.mark.parametrize(
    "later_requests, interrupted", [(7, False), (8, False), (12, False), (8, True)]
)
def test_the_router_can_see_the_earlier_request_it_may_leave_out(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    later_requests: int,
    interrupted: bool,
) -> None:
    """Eight finished requests push the email out of the last 16 events while it still fits in the session."""
    route = AsyncMock(return_value={"action": "look"})
    execute = AsyncMock(return_value=None)
    monkeypatch.setattr(routing, "route_request", route)
    monkeypatch.setattr(Executor, "run", execute)
    monkeypatch.setattr(session_gateway, "SESSION_LOG", tmp_path / "session.jsonl")

    async def run() -> tuple[Gateway, list[str]]:
        gateway = Gateway()
        gateway.tabs = Tabs([Mock(title=AsyncMock(return_value=""))])
        gateway.memory.record(EventKind.INSTRUCTION, "my email is ada@example.com")
        gateway.memory.record(EventKind.RESULT, "Remembered.")
        for number in range(later_requests):
            gateway.memory.record(EventKind.INSTRUCTION, f"open tab {number + 1}")
            gateway.memory.record(EventKind.RESULT, "Opened.")
        if interrupted:
            gateway.memory.record(EventKind.INSTRUCTION, "read the page")
            gateway.memory.record(EventKind.INTERRUPTION, "stopped")
        session = gateway.memory.lines()
        gateway.start_text("fill the signup form", 0)
        await gateway.pending
        await gateway.http.aclose()
        return gateway, session

    gateway, session = asyncio.run(run())
    assert session[0] == 'User: "my email is ada@example.com"'
    if interrupted:
        earlier = [line for line in session[:-16] if line.startswith('User: "')]
        assert route.await_args.args[4] == [*earlier[-3:], *session[-16:]]
    else:
        assert route.await_args.args[4] == session
    session_context = execute.await_args.args[0].split("Session so far:\n")[1]
    assert session_context.startswith("\n".join(session))
    assert gateway.memory.lines()[-1] == 'User: "fill the signup form"'
    # After a stop even the speculative step gets the earlier requests.
    characters = len("\n".join(session))
    assert gateway.samples["context_characters"] == (
        [characters] if interrupted else [0, characters]
    )
