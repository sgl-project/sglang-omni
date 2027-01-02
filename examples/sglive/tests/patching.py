"""Replaces a name in every module of the executor or of the session that uses it."""

from __future__ import annotations

import sys
import time
from collections.abc import Awaitable, Callable, Iterator
from contextlib import ExitStack, contextmanager
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from gateway.desktop.observation import NativeCapture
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

    async def judge(
        http: object,
        base_url: str,
        model: str,
        text: str,
        *context: object,
        resume_question: bool = False,
        asked: str | None = None,
        talk_before: str | None = None,
        is_rest: bool = False,
        to_agent: bool = False,
        requests: object = (),
    ) -> str:
        action = (await route(http, base_url, model, text, *context))["action"]
        return "change" if action == "look" else action

    return judge


def unfocused_page() -> AsyncMock:
    """A page without a focused control, as the executor asks for it before it types."""
    page = AsyncMock(url="http://site/")
    # The focus check sees no change while the reply streams.
    page.evaluate_handle.return_value = AsyncMock(
        as_element=MagicMock(return_value=None), evaluate=AsyncMock(return_value=False)
    )
    return page


class FakeObservation:
    def __init__(self, page, target, permission):
        self.page, self.target, self.permission = page, target, permission
        self.session_generation = page.screen_stream.generation
        self.controls = None
        self.focus = None
        self.started_at = 0
        self.published_at = 0
        self.last_outcome = "invalidated"

    async def capture(self, deadline, *, required=False):
        async def sample(target, deadline, *, not_before=0):
            image = ScreenSample(await self.page.screenshot(target=target))
            image.acquired_at = time.monotonic()
            image.timestamp_kind = "screen_frame"
            return image

        async def controls(target, deadline):
            return await self.page.elements(target)

        page = SimpleNamespace(
            screen_stream=self.page.screen_stream,
            action_generation=0,
            dispatching=False,
            rebuilt_page=None,
            check=lambda target: None,
            focus=self.page.focus,
            capture_sample=sample,
            capture_controls=controls,
        )
        capture = NativeCapture(page, self.target, self.permission, lambda: True)
        image = await capture.capture(deadline, required=required)
        self.controls, self.focus = capture.controls, capture.focus
        self.started_at, self.published_at = capture.started_at, capture.published_at
        self.last_outcome = capture.last_outcome
        return image

    def reusable(self, target, permission):
        return False

    def reuse_outcome(self, target, permission):
        return "invalidated"
