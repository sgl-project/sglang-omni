"""Replaces a name in every module of the executor or of the session that uses it."""

from __future__ import annotations

import asyncio
import sys
import time
from collections.abc import Awaitable, Callable, Iterator
from contextlib import ExitStack, contextmanager
from types import ModuleType
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from gateway.executor.screen import ScreenSample

PACKAGES = {
    "executor": ("gateway.executor.",),
    "session": ("gateway.session.", "gateway.server"),
}


def users(package: str, name: str) -> list[ModuleType]:
    """The modules that define or import the name; each has a copy of its own."""
    found = [
        module
        for path, module in sorted(sys.modules.items())
        if path.startswith(PACKAGES[package]) and hasattr(module, name)
    ]
    assert found, f"no module of {package} uses {name}"
    return found


def patch_all(
    monkeypatch: pytest.MonkeyPatch, package: str, name: str, value: object
) -> None:
    for module in users(package, name):
        monkeypatch.setattr(module, name, value)


@contextmanager
def patched(
    package: str, name: str, *args: object, **kwargs: object
) -> Iterator[object]:
    first, *others = users(package, name)
    with ExitStack() as patches:
        value = patches.enter_context(patch.object(first, name, *args, **kwargs))
        for module in others:
            patches.enter_context(patch.object(module, name, value))
        yield value


@contextmanager
def patched_all(package: str, **values: object) -> Iterator[None]:
    with ExitStack() as patches:
        for name, value in values.items():
            patches.enter_context(patched(package, name, value))
        yield


def judge_by(route: Callable[..., Awaitable[dict]]) -> Callable[..., Awaitable[str]]:
    """judge_for_task for a test that scripts route_request: a request to look at the screen changes the running task."""

    async def judge(*request: object, resume_question: bool = False) -> str:
        action = (await route(*request))["action"]
        return "change" if action == "look" else action

    return judge


def unfocused_page() -> AsyncMock:
    """A page without a focused control, as the executor asks for it before it types."""
    page = AsyncMock()
    page.evaluate_handle.return_value = AsyncMock(
        as_element=MagicMock(return_value=None)
    )
    return page


class FakeObservation:
    def __init__(self, page, target, permission):
        self.page, self.target, self.permission = page, target, permission
        self.session_generation = page.screen_stream.generation
        self.controls = None
        self.started_at = 0
        self.published_at = 0
        self.last_outcome = "invalidated"

    async def capture(self, deadline, *, required=False):
        tasks = [
            asyncio.create_task(self.page.screenshot(target=self.target)),
            asyncio.create_task(self.page.elements(self.target)),
        ]
        try:
            image, self.controls = await asyncio.gather(*tasks)
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        self.started_at = time.monotonic()
        return ScreenSample(image)

    def reusable(self, target, permission):
        return False

    def reuse_outcome(self, target, permission):
        return "invalidated"
