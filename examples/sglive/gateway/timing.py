"""How long each step takes, kept only on this machine: fixed names, numbers and ids, never words or what is on the screen."""

from __future__ import annotations

import asyncio
import functools
import itertools
import json
import logging
import os
import queue
import threading
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Sized
from contextlib import aclosing
from contextvars import ContextVar
from pathlib import Path
from typing import NamedTuple, ParamSpec, TypeVar

from gateway.config import settings

logger = logging.getLogger(__name__)
P = ParamSpec("P")
T = TypeVar("T")

# Two files of this size at most: timing.jsonl and the one before it.
MAX_BYTES = 5_000_000
MAX_WAITING = 10_000
# A reader that takes longer than this to ask for the next text is doing something else, such as a click.
PAUSE_S = 0.001
# Only these can reach the file, so no caller can write a word, an address or a name of an app.
NAMES = frozenset(
    "task_begin vad_early asr route commit_wait step settle foreground page_ready screenshot elements "
    "first_token model first_action guard confirm question dispatch fixed_wait released task_end hold stop_received "
    "stop_blocked stopped".split()
)
KINDS = frozenset(
    "goto click double_click long_press drag draw open_app type append type_text press_key key enter hold scroll wait "
    "switch_tab new_tab close_tab back note done ignore".split()
)
SIZES = frozenset(("bytes", "count", "characters"))


class Place(NamedTuple):
    """Where a mark belongs. Tasks and threads that are started later inherit it."""

    task: int | None = None
    step: int | None = None
    action: int | None = None
    kind: str | None = None


PLACE: ContextVar[Place] = ContextVar("PLACE", default=Place())
# perf_counter does not jump with the clock of the machine, so the wall clock is read once.
WALL = time.time() - time.perf_counter()
task_ids = itertools.count(int(time.time() * 1000))


class Writer:
    """Writes on a thread of its own, so that no step waits for the disk."""

    def __init__(self, folder: Path) -> None:
        self.path = folder / "timing.jsonl"
        self.lines: queue.Queue[dict[str, object]] = queue.Queue(MAX_WAITING)
        threading.Thread(target=self.run, name="timing", daemon=True).start()

    def run(self) -> None:
        warned = False
        while True:
            line = self.lines.get()
            try:
                self.write(line)
            except OSError as error:
                if not warned:
                    # Only the type: the text has the path, which can hold the name of the user.
                    logger.warning("Step times are lost: %s", type(error).__name__)
                    warned = True
                else:
                    pass
            self.lines.task_done()

    def write(self, first: dict[str, object]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists() and self.path.stat().st_size >= MAX_BYTES:
            os.replace(self.path, self.path.with_suffix(".old.jsonl"))
        else:
            pass
        with open(self.path, "a", encoding="ascii") as file:
            file.write(json.dumps(first) + "\n")
            while file.tell() < MAX_BYTES:
                try:
                    line = self.lines.get_nowait()
                except queue.Empty:
                    break
                file.write(json.dumps(line) + "\n")
                self.lines.task_done()


writer = Writer(Path(settings.session_log_dir)) if settings.session_log_dir else None


def begin_task(at: float) -> None:
    """at is when the user stopped speaking, or sent what they typed."""
    PLACE.set(Place(next(task_ids)))
    mark("task_begin", at=at)


def begin_step(step: int) -> None:
    PLACE.set(Place(PLACE.get().task, step))
    mark("step")


def begin_action(number: int, kind: str) -> bool:
    """Whether it is the first action of its step."""
    place = PLACE.get()
    PLACE.set(place._replace(action=number, kind=kind))
    return place.action is None


def mark(
    name: str,
    started: float | None = None,
    *,
    at: float | None = None,
    ok: bool = True,
    **sizes: int,
) -> None:
    """Notes that something ended, and how long it took if it says when it started. Both are perf_counter times."""
    if writer is None or name not in NAMES:
        return
    else:
        ended = time.perf_counter() if at is None else at
    place = PLACE.get()
    line: dict[str, object] = {"t": round(WALL + ended, 4), "name": name}
    if started is not None:
        line["ms"] = round((ended - started) * 1000, 2)
    else:
        pass
    if place.task is not None:
        line["task"] = place.task
    else:
        pass
    if place.step is not None:
        line["step"] = place.step
    else:
        pass
    if place.action is not None:
        line["action"] = place.action
        line["kind"] = place.kind if place.kind in KINDS else "other"
    else:
        pass
    if not ok:
        line["ok"] = False
    else:
        pass
    line.update(
        (key, size)
        for key, size in sizes.items()
        if key in SIZES and isinstance(size, int)
    )
    try:
        writer.lines.put_nowait(line)
    except queue.Full:
        pass


def timed(
    name: str, size: str | None = None
) -> Callable[[Callable[P, Awaitable[T]]], Callable[P, Awaitable[T]]]:
    """Marks each call of a coroutine function, also one that fails or is cancelled, with the length of its result as size."""

    def decorate(function: Callable[P, Awaitable[T]]) -> Callable[P, Awaitable[T]]:
        @functools.wraps(function)
        async def call(*args: P.args, **kwargs: P.kwargs) -> T:
            started, sizes, ok = time.perf_counter(), {}, False
            try:
                result = await function(*args, **kwargs)
                ok = True
                if size is not None and isinstance(result, Sized):
                    sizes[size] = len(result)
                else:
                    pass
                return result
            finally:
                mark(name, started, ok=ok, **sizes)

        return call

    return decorate


def timed_reply(
    function: Callable[P, AsyncIterator[str]],
) -> Callable[P, AsyncIterator[str]]:
    """Marks the first text of a streamed reply and each stretch of waiting for more; a reply that is read only in part has ended well."""

    @functools.wraps(function)
    async def stream(*args: P.args, **kwargs: P.kwargs) -> AsyncIterator[str]:
        started, characters, ok = time.perf_counter(), 0, True
        begun, is_first, arrived = started, True, None
        try:
            async with aclosing(function(*args, **kwargs)) as reply:
                async for text in reply:
                    if text and is_first:
                        mark("first_token", begun)
                        is_first = False
                    else:
                        pass
                    characters += len(text)
                    arrived = time.perf_counter()
                    yield text
                    asked = time.perf_counter()
                    if asked - arrived > PAUSE_S:
                        # Note (Jiaxin Deng): lines run while the reply is read, so the clicks used to count as the model's time.
                        mark("model", started, at=arrived, characters=characters)
                        started, characters = asked, 0
                    else:
                        pass
                    arrived = None
        except GeneratorExit:
            raise
        except BaseException:
            ok = False
            raise
        finally:
            mark("model", started, at=arrived, ok=ok, characters=characters)

    return stream


async def fixed_wait(seconds: float) -> None:
    started = time.perf_counter()
    try:
        await asyncio.sleep(seconds)
    finally:
        mark("fixed_wait", started)
