"""Adapt one local WebSocket and the shared model client to multiple sessions."""

from __future__ import annotations

import asyncio

from gateway.browser_sender import BrowserSender
from gateway.executor.options import MACOS, VIEWPORT
from gateway.executor.tabs import Tabs
from gateway.parallel.manager import TaskManager
from gateway.session.gateway import Gateway
from playwright.async_api import Error as PlaywrightError


class BackgroundTabs(Tabs):
    def __init__(self) -> None:
        super().__init__([], background=True)

    async def insert_text(self, text: str, executor) -> None:
        page = self.page
        # note (iArazy): Chromium can fire load before autofocus runs. The first keystroke then hits the body.
        field = await page.wait_for_function(
            """() => {
                const e = document.activeElement;
                return (e.isContentEditable || e.matches('input:not([readonly]):enabled,textarea:not([readonly]):enabled')) && e;
            }""",
            timeout=1500,
        )
        try:
            await executor.may_act.wait()
            if (
                executor.stopped.is_set()
                or page is not self.page
                or not await field.evaluate("e => e === document.activeElement")
            ):
                raise PlaywrightError("The focused input changed")
            await page.keyboard.insert_text(text)
        finally:
            await field.dispose()


class ParallelSender(BrowserSender):
    def enqueue(self, kind: str, text: str) -> asyncio.Event | None:
        # note (iArazy): concurrent previews must not overwrite the same pending frame. The preview loop only starts a capture while the writer is idle.
        return super().enqueue("task_frame" if kind == "frame" else kind, text)


class ParallelGateway(Gateway):
    """The default session owns transport, microphone and the shared model client."""

    sender = ParallelSender
    tasks: TaskManager | None = None

    async def disconnect_tasks(self) -> None:
        try:
            await self.stop("disconnect")
        finally:
            self.tasks = None
            self.desktop_connected = False

    def prepare(self, browser, start_url: str) -> None:
        self.browser = browser
        self.start_url = start_url
        self.listen_ahead = self.partials = None

    def connect_tasks(self, limit: int) -> None:
        self.tasks = TaskManager(self, limit, self.open_tabs)

    async def open_tabs(self, task, cleanup):
        if MACOS:
            if task.target:
                pid = task.target["pid"]
                monitor = self.tabs.page.monitor
                monitor.window_generations[pid] = monitor.generation
                cleanup.callback(monitor.window_generations.pop, pid, None)
            page = self.tabs.page.for_task(task.target, task.owner.scheduler)
            return Tabs([page])
        isolated = await self.browser.new_context(viewport=VIEWPORT)
        cleanup.push_async_callback(isolated.close)
        tabs = BackgroundTabs()
        for url in self.start_url.split(","):
            page = await isolated.new_page()
            tabs.pages.append(page)
            await page.goto(url)
        tabs.watch(isolated)
        return tabs

    async def handle_task_event(self, event: dict) -> bool:
        tasks = self.tasks
        if not isinstance(event, dict):
            await tasks.reject("Expected a task command")
            return True
        if event.get("type") == "hello":
            tasks.enabled = tasks.enabled or event.get("multi_task") is True
        elif not tasks.enabled:
            await tasks.reject("Enable multi_task in hello first")
            return True
        elif event.get("type") == "task_targets" and MACOS:
            await self.broadcast(
                {
                    "type": "task_targets",
                    "windows": self.tabs.page.windows(),
                }
            )
            return True
        elif event.get("type") == "composing":
            selected = tasks.active.get(tasks.selected)
            if selected:
                selected.set_composing(event.get("on") is True)
            return True
        elif event.get("type") != "mic_state":
            await tasks.handle(event)
            return True
        return False

    def on_input(self, is_escape: bool, is_bar_input: bool = False) -> None:
        if self.tasks is None:
            super().on_input(is_escape, is_bar_input)
        elif is_escape:
            asyncio.create_task(self.stop("key"))
        elif not is_bar_input:
            self.tasks.user_input()

    def open_screen(self) -> None:
        if self.tasks is None:
            super().open_screen()

    def hold(self, *, keep_transcript: bool = False) -> None:
        if self.tasks is not None:
            self.tasks.begin_speech()
        super().hold(keep_transcript=keep_transcript)

    def release(self) -> None:
        super().release()
        if self.tasks is not None and not self.speech and not self.pending:
            self.tasks.end_speech()

    async def route_utterance(
        self,
        text: str,
        since: float | None,
        final: asyncio.Event,
        *,
        question_id: int | None = None,
        from_text: bool = False,
    ) -> None:
        if self.tasks is None:
            return await super().route_utterance(
                text, since, final, question_id=question_id, from_text=from_text
            )
        await final.wait()
        if self.pending is asyncio.current_task():
            await self.tasks.transcript(text)

    async def stop(self, reason, since=None):
        if self.tasks is not None:
            await self.tasks.cancel_all()
        await super().stop(reason, since)
