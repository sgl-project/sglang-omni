"""Replays synthetic sessions through the plain log tail, at 16 lines and at the size of the session memory, and through the session memory, and compares what each keeps.

A session is a seeded stream of the events the gateway logs: screen tasks of 1 to 20 actions that finish or are interrupted, single key presses, and dictation runs. Before every request the context is built as the executor would get it. No model is called. Usage: python -m bench.memory_replay [SESSIONS] [REQUESTS_PER_SESSION]
"""

import random
import statistics
import sys
import time
from dataclasses import dataclass, field

from gateway.session.memory import EventKind, SessionMemory

TAIL_LINES = 16
# Retention is reported for instructions given up to 5, up to 20 and more than 20 requests back.
AGE_LIMITS = (5, 20, sys.maxsize)
FIELDS = ("name", "email", "phone", "city", "company", "title", "address", "note")
Request = list[tuple[EventKind, str]]


class PlainTail:
    """The history the gateway kept before the session memory: every line, of which the last 16 are used."""

    def __init__(self) -> None:
        self.log: list[str] = []

    def record(self, kind: EventKind, text: str) -> None:
        self.log.append(kind.value.format(text))

    def reset(self) -> None:
        self.log.clear()

    def lines(self) -> list[str]:
        return self.log[-TAIL_LINES:]


class ClippedTail(PlainTail):
    """The same raw lines at the size of the session memory: as many of the newest as fit in a character limit."""

    def __init__(self, *, budget_characters: int) -> None:
        super().__init__()
        self.budget_characters = budget_characters

    def lines(self) -> list[str]:
        kept: list[str] = []
        size = -1
        for line in reversed(self.log):
            size += len(line) + 1
            if size > self.budget_characters:
                break
            else:
                kept.append(line)
        return kept[::-1]


@dataclass
class Tally:
    asked: list[int] = field(default_factory=lambda: [0] * len(AGE_LIMITS))
    retained: list[int] = field(default_factory=lambda: [0] * len(AGE_LIMITS))
    context_characters: list[int] = field(default_factory=list)
    build_microseconds: list[float] = field(default_factory=list)
    record_microseconds: list[float] = field(default_factory=list)


def synthetic_request(generator: random.Random, number: int) -> Request:
    shape = generator.choices(["task", "key", "dictation"], weights=[6, 2, 2])[0]
    if shape == "dictation":
        request: Request = []
        for part in range(generator.randint(1, 5)):
            text = f"第 {number} 段口述的第 {part + 1} 句，记录今天讨论的内容。"
            request += [
                (EventKind.DICTATION, text),
                (EventKind.ACTION, f"type_text {text}"),
            ]
        return request
    elif shape == "key":
        return [
            (EventKind.INSTRUCTION, f"请求 {number}：换行"),
            (EventKind.ACTION, "press_key Enter"),
        ]
    else:
        target = generator.choice(FIELDS)
        request = [
            (
                EventKind.INSTRUCTION,
                f"请求 {number}：把 {target} 填成 value-{number}@example.com 然后提交",
            )
        ]
        for step in range(generator.randint(1, 20)):
            x, y = generator.randint(0, 1000), generator.randint(0, 1000)
            request.append((EventKind.ACTION, f"click {x} {y} {target} field {step}"))
        if generator.random() < 0.2:
            request.append(
                (EventKind.INTERRUPTION, generator.choice(["superseded", "voice"]))
            )
        else:
            request.append(
                (EventKind.RESULT, f"The {target} field now reads value-{number}.")
            )
        return request


def replay(
    strategy: PlainTail | SessionMemory, sessions: int, requests: int, tally: Tally
) -> None:
    for session in range(sessions):
        generator = random.Random(session)
        strategy.reset()
        # The instruction line of every earlier request that was not interrupted, by request number.
        live_instructions: dict[int, str] = {}
        for number in range(requests):
            started = time.perf_counter_ns()
            context = "\n".join(strategy.lines())
            tally.build_microseconds.append((time.perf_counter_ns() - started) / 1000)
            tally.context_characters.append(len(context))
            for earlier, instruction in live_instructions.items():
                bucket = next(
                    index
                    for index, limit in enumerate(AGE_LIMITS)
                    if number - earlier <= limit
                )
                tally.asked[bucket] += 1
                tally.retained[bucket] += instruction in context
            request = synthetic_request(generator, number)
            for kind, text in request:
                started = time.perf_counter_ns()
                strategy.record(kind, text)
                tally.record_microseconds.append(
                    (time.perf_counter_ns() - started) / 1000
                )
            kinds = [kind for kind, _ in request]
            if kinds[0] is EventKind.INSTRUCTION and kinds[-1] is not (
                EventKind.INTERRUPTION
            ):
                live_instructions[number] = EventKind.INSTRUCTION.value.format(
                    request[0][1]
                )


def report(name: str, tally: Tally) -> str:
    retention = [
        f"{retained / asked:6.1%}" if asked else "   n/a"
        for retained, asked in zip(tally.retained, tally.asked)
    ]
    overall = sum(tally.retained) / sum(tally.asked)
    sizes = sorted(tally.context_characters)
    builds = sorted(tally.build_microseconds)
    return (
        f"{name:28s} {overall:6.1%}  {'  '.join(retention)}   "
        f"{statistics.mean(sizes):6.0f} {sizes[int(0.95 * len(sizes))]:6d} {sizes[-1]:6d}   "
        f"{statistics.median(builds):6.1f} {builds[int(0.95 * len(builds))]:6.1f}   "
        f"{statistics.mean(tally.record_microseconds):6.2f}"
    )


def main(sessions: str = "200", requests: str = "60") -> None:
    strategies: list[tuple[str, PlainTail | SessionMemory]] = [
        ("plain tail, 16 lines", PlainTail())
    ]
    for budget_characters in (2000, 4000):
        strategies += [
            (
                f"plain tail, {budget_characters} chars",
                ClippedTail(budget_characters=budget_characters),
            ),
            (
                f"session memory, {budget_characters} chars",
                SessionMemory(
                    recent_events=TAIL_LINES, budget_characters=budget_characters
                ),
            ),
        ]
    print(
        f"{sessions} sessions x {requests} requests. Retention: share of earlier uninterrupted instructions still in "
        "the context, overall and by how many requests back (1-5, 6-20, 21+). Size in characters. Times in microseconds."
    )
    print(
        f"{'strategy':28s} {'all':>6s}  {'1-5':>6s}  {'6-20':>6s}  {'21+':>6s}   "
        f"{'mean':>6s} {'p95':>6s} {'max':>6s}   {'build':>6s} {'p95':>6s}   {'record':>6s}"
    )
    for name, strategy in strategies:
        tally = Tally()
        replay(strategy, int(sessions), int(requests), tally)
        print(report(name, tally))


if __name__ == "__main__":
    main(*sys.argv[1:])
