"""Tasks that follow one another in one session of the gateway, and tasks whose session has already begun."""

from __future__ import annotations

import asyncio
import json
import random
from collections.abc import AsyncIterator, Iterable, Iterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from types import ModuleType
from typing import NamedTuple

from common_tasks.core import Env, Script, Task, Utterance

# Families counted apart from the standard 72 tasks; they run only when named.
RECALL = "recall"
CLARIFY = "clarify"
CORRECTIONS = "corrections"


@dataclass(frozen=True, kw_only=True)
class WhenPage(Utterance):
    """Say these words only if the page reaches the trigger before the request ends."""

    wait_for: Script


@dataclass(frozen=True, kw_only=True)
class CheckpointTask(Task):
    """The benchmark performs the first actions of the initial request in both arms."""

    prepare: Script
    prefix: tuple[str, ...]


class Job(NamedTuple):
    """One run of a task; session names the one it shares with others."""

    run: int
    session: str | None
    task: Task


class Finished(NamedTuple):
    """A request that a session has already dealt with."""

    words: str
    actions: list[str]
    answer: str


def plan(tasks: list[Task], runs: int, size: int, order: int) -> list[list[Job]]:
    """The jobs in the order they start in; the jobs of one list belong to one worker."""
    if not size:
        # Note (Jiaxin Deng): a whole round of tasks before the next one, so a slow spell of the server falls on all tasks alike.
        return [[Job(run, None, task)] for run in range(runs) for task in tasks]
    else:
        sessions = []
    for run in range(runs):
        # Both variants of a comparison get the same neighbours, and every round gets others.
        seed = order + run
        mixed = random.Random(seed).sample(tasks, len(tasks))
        for number, first in enumerate(range(0, len(mixed), size)):
            name = f"{seed}.{number}"
            sessions.append(
                [Job(run, name, task) for task in mixed[first : first + size]]
            )
    return sessions


def take(sessions: Iterable[list[Job]]) -> Iterator[Job]:
    """The jobs of one worker, which finishes a session before it takes the next."""
    for session in sessions:
        yield from session


class Onlooker:
    """A web client that says nothing and stays while others come and go: the gateway forgets the session once the last one has left."""

    # A script sends no Origin.
    headers: dict[str, str] = {}

    def __init__(self) -> None:
        self.inbox: asyncio.Queue[dict[str, str]] = asyncio.Queue()
        hello = {"type": "hello", "frames": False}
        self.inbox.put_nowait({"type": "websocket.receive", "text": json.dumps(hello)})

    async def accept(self) -> None:
        pass

    async def close(self, code: int = 1000) -> None:
        pass

    async def receive(self) -> dict[str, str]:
        return await self.inbox.get()

    async def send_text(self, text: str) -> None:
        pass


class Gateways:
    """Gives each run its gateway and browser: new ones, or those of the run before it in the same session."""

    def __init__(self, server: ModuleType) -> None:
        self.server = server
        self.session: str | None = None
        self.lifespan = None
        self.onlooker: asyncio.Task | None = None
        # How many tasks the gateway that is up has been through.
        self.task_count = 0

    @asynccontextmanager
    async def open(self, task: Task, session: str | None) -> AsyncIterator[None]:
        """Shows the pages of a task for the length of a run."""
        if session is None or session != self.session:
            await self.close()
            await self.start(task)
            self.session = session
            if session is not None:
                client = self.server.client_socket(Onlooker())
                self.onlooker = asyncio.create_task(client)
            else:
                pass
        else:
            await show(self.server, task)
        can_go_on = False
        try:
            yield
            can_go_on = session is not None
        finally:
            if can_go_on:
                self.task_count += 1
            else:
                await self.close()

    async def start(self, task: Task) -> None:
        server = self.server
        await server.gateway.http.aclose()
        server.gateway = server.Gateway()
        server.START_URL = ",".join(task.urls)
        lifespan = server.lifespan(server.app)
        await lifespan.__aenter__()
        self.lifespan = lifespan
        remember(server, getattr(task, "history", ()))

    async def close(self) -> None:
        lifespan, self.lifespan, self.session = self.lifespan, None, None
        self.task_count = 0
        if self.onlooker is not None:
            self.onlooker.cancel()
            await asyncio.gather(self.onlooker, return_exceptions=True)
            self.onlooker = None
        else:
            pass
        if lifespan is not None:
            await lifespan.__aexit__(None, None, None)
        else:
            pass


def remember(server: ModuleType, history: Iterable[Finished]) -> None:
    """Puts finished requests into the session memory: the words, the actions and the answer of each."""
    from gateway.session.memory import EventKind

    memory = server.gateway.memory
    for words, actions, answer in history:
        memory.record(EventKind.INSTRUCTION, words)
        for action in actions:
            memory.record(EventKind.ACTION, action)
        memory.record(EventKind.RESULT, answer)


async def show(server: ModuleType, task: Task) -> None:
    """Puts the pages of the next task in the place of those of the last one, as a user does who goes on to another site."""
    tabs = server.gateway.tabs
    context = tabs.page.context
    old = list(context.pages)
    pages = [await context.new_page() for _ in task.urls]
    for page, url in zip(pages, task.urls):
        await page.goto(url)
    async with asyncio.timeout(15):
        # The gateway takes each of them for a window that a page opened, and would bring it to the front.
        while not all(page in tabs.opened or page in tabs.pages for page in pages):
            await asyncio.sleep(0.02)
    tabs.opened.clear()
    tabs.openers.clear()
    tabs.pages = pages
    tabs.index = 0
    tabs.generation += 1
    for page in old:
        await page.close()
    await pages[0].bring_to_front()
    # A row holds the times of its own task only.
    for values in server.gateway.samples.values():
        values.clear()


def release(env: Env) -> None:
    """Ends the listeners of a run whose browser goes on: two of them would both dismiss a dialog."""
    for name, listener in (
        ("page", env.pages.append),
        ("request", env.note_request),
        ("dialog", env.dismiss),
    ):
        env.context.remove_listener(name, listener)
