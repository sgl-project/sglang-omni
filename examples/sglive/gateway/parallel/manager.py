"""Tasks owned by one negotiated local controller, with independent routing and execution."""

from __future__ import annotations

import asyncio
import itertools
import re
import time
from collections import defaultdict
from contextlib import AsyncExitStack

from gateway.executor.options import MACOS
from gateway.parallel.scheduler import ActionScheduler
from gateway.session.front import valid_request_id
from gateway.session.gateway import Gateway
from gateway.session.phrases import YES_WORDS, is_stop
from playwright.async_api import Error as PlaywrightError

NEW_TASK = re.compile(
    r"^(?:另外开一个任务|新建任务|同时|new task\b)[，,。:：\s]*", re.I
)
NUMBERED = re.compile(
    r"^(停止|取消|stop\s+)?(?:第?([一二三四五六七八九\d]+)个?任务|任务\s*([一二三四五六七八九\d]+)|task\s+(\d+))[，,。:：\s]*",
    re.I,
)


class ManagedTask(Gateway):
    def __init__(self, owner: TaskManager, task_id: str, target: dict) -> None:
        super().__init__(owner.gateway.http)
        self.owner = owner
        self.task_id = task_id
        self.target = target
        self.pair: str | None = None
        self.clients = owner.gateway.clients
        self.without_frames = owner.gateway.without_frames
        self.browser_senders = owner.gateway.browser_senders
        self.client_process_id = owner.gateway.client_process_id
        self.state = "queued"
        self.outcome = "succeeded"
        self.worker: asyncio.Task | None = None
        self.requests: set[str] = set()
        self.finished = asyncio.Event()
        self.cancelled = False
        self.paused = False
        self.holding_speech = False
        self.listen_ahead = self.partials = None

    def release(self) -> None:
        if not self.holding_speech and not self.paused:
            super().release()

    async def begin_task(self, *args, **kwargs):
        await super().begin_task(*args, **kwargs)
        if self.paused or self.holding_speech:
            self.executor.may_act.clear()

    async def ask_confirm(self, action: dict) -> bool:
        if self.pending_confirm is not None:
            raise RuntimeError("A confirmation is already pending")
        self.confirmation_id = next(self.owner.prompt_numbers) - 1
        return await super().ask_confirm(action)

    async def ask_user(self, question, owner):
        if self.pending_question is None:
            self.question_id = next(self.owner.prompt_numbers) - 1
        return await super().ask_user(question, owner)

    def preview_enabled(self) -> bool:
        return not self.cancelled and (
            self.task_id == self.owner.selected or self.task_id in self.owner.previews
        )

    async def publish(self, event: dict) -> None:
        await self.owner.gateway.broadcast(
            {
                "task_id": self.task_id,
                "session_ms": round((time.monotonic() - self.owner.started) * 1000, 2),
                **event,
            }
        )

    async def transition(self, state: str) -> None:
        if state == "running" and self.paused:
            state = "paused"
        if state != self.state:
            self.state = state
            await self.publish({"type": "task_state", "state": state})

    async def broadcast(self, event: dict) -> None:
        kind = event["type"]
        if kind == "ended":
            request = event["request"]
            if request not in self.requests:
                return
            self.requests.remove(request)
            await self.publish(event)
            if not self.requests and (not self.dictating or self.outcome == "failed"):
                self.finished.set()
            return
        if self.cancelled or (kind == "frame" and not self.preview_enabled()):
            return
        if (
            kind == "action_started"
            and self.target
            and event["action"]["action"] not in ("click", "type", "type_text", "wait")
        ):
            # Keep the unsupported action out of the foreground, even if the client resumes.
            await self.transition("waiting_user")
            await self.publish(
                {"type": "needs_foreground", "action": event["action"]["action"]}
            )
            await self.finished.wait()
            raise asyncio.CancelledError
        if kind == "confirm_request" or event.get("kind") == "question":
            await self.transition("waiting_user")
        elif kind in ("task", "action_started", "question_answered"):
            await self.transition("running")
        if kind in ("error", "ignored") or (
            kind == "done" and event.get("status") in ("failed", "stuck")
        ):
            self.outcome = "failed"
        elif kind == "declined" or (
            kind == "stopped" and event.get("reason") != "superseded"
        ):
            self.outcome = "cancelled"
        await self.publish(event)

    def submit(self, text: str, request: str) -> None:
        self.requests.add(request)
        self.outcome = "succeeded"
        self.start_text(text, time.perf_counter(), request)

    async def run(self, text: str, request: str) -> None:
        try:
            async with AsyncExitStack() as cleanup:
                if MACOS:
                    # Reserve the process across observation and action, without taking a slot while queued.
                    pid = self.target.get("pid")
                    await cleanup.enter_async_context(self.owner.process_locks[pid])
                await cleanup.enter_async_context(self.owner.capacity)
                self.tabs = await self.owner.open_tabs(self, cleanup)
                if self.cancelled:
                    return
                frames = asyncio.create_task(self.frame_loop())
                try:
                    self.submit(text, request)
                    await self.transition("running")
                    await self.finished.wait()
                finally:
                    frames.cancel()
                    await asyncio.gather(frames, return_exceptions=True)
                    if (
                        self.cancelled
                        or self.pending
                        or (self.task and not self.task.done())
                    ):
                        await self.stop("cancelled")
        except Exception as exc:
            self.outcome = "failed"
            await self.broadcast(
                {
                    "type": "error",
                    "request": request,
                    "message": str(exc),
                    "terminal": True,
                }
            )
        finally:
            await self.finish()

    async def finish(self) -> None:
        if self.task_id not in self.owner.active:
            return
        self.finished.set()
        self.owner.active.pop(self.task_id)
        self.owner.previews.discard(self.task_id)
        if MACOS:
            pid = self.target.get("pid")
            if not any(t.target.get("pid") == pid for t in self.owner.active.values()):
                self.owner.process_locks.pop(pid, None)
        if self.owner.selected == self.task_id:
            self.owner.selected = None
        for request in list(self.requests):
            await self.broadcast({"type": "ended", "request": request})
        await self.transition("cancelled" if self.cancelled else self.outcome)


class TaskManager:
    def __init__(self, gateway: Gateway, limit: int, open_tabs) -> None:
        self.gateway = gateway
        self.started = time.monotonic()
        self.previews: set[str] = set()
        self.capacity = asyncio.Semaphore(limit)
        self.open_tabs = open_tabs
        self.scheduler = ActionScheduler()
        self.active: dict[str, ManagedTask] = {}
        self.prompt_numbers = itertools.count(1)
        self.numbers = itertools.count(1)
        self.request_numbers = itertools.count(1)
        self.seen: set[str] = set()
        self.selected: str | None = None
        self.speaking_to: str | None = None
        self.voice_target = {}
        self.process_locks = defaultdict(asyncio.Lock)
        self.speech_prompts = {}
        self.creating = False
        self.speech_new = False
        self.speech_target = {}
        self.enabled = False

    def refresh_previews(self) -> None:
        for task in self.active.values():
            task.without_frames = (
                self.gateway.without_frames
                if task.preview_enabled()
                else self.gateway.clients
            )

    async def reject(self, message: str, request=None) -> None:
        await self.gateway.broadcast(
            {"type": "task_error", "message": message, "request": request}
        )

    async def cancel(self, task: ManagedTask) -> None:
        if not task.cancelled:
            task.cancelled = True
            if task.executor:
                task.executor.stopped.set()
            if task.worker:
                task.worker.cancel()
        if task.worker:
            await asyncio.gather(task.worker, return_exceptions=True)
        await task.finish()

    async def cancel_all(self) -> None:
        await asyncio.gather(
            *(self.cancel(task) for task in list(self.active.values()))
        )

    def user_input(self) -> None:
        for task in list(self.active.values()):
            if not task.target and task.tabs:
                asyncio.create_task(self.cancel(task))

    def begin_speech(self) -> None:
        self.speaking_to = self.selected
        self.speech_new = self.creating
        self.speech_target = self.voice_target
        self.speech_prompts = {
            key: (
                task.confirmation_id
                if task.pending_confirm
                else task.current_question_id()
            )
            for key, task in self.active.items()
        }
        for task in self.active.values():
            task.holding_speech = True
            if task.executor:
                task.executor.may_act.clear()

    def end_speech(self) -> None:
        for task in self.active.values():
            task.holding_speech = False
            task.release()

    async def transcript(self, text: str) -> None:
        if is_stop(text) or text.strip(" 。！.!").casefold() in (
            "停止所有任务",
            "stop all tasks",
        ):
            await self.cancel_all()
            return
        task_id = self.speaking_to
        numbered = NUMBERED.match(text)
        new = NEW_TASK.match(text)
        if numbered:
            number = next(value for value in numbered.groups()[1:] if value)
            if number in "一二三四五六七八九" and len(number) == 1:
                number = str("一二三四五六七八九".index(number) + 1)
            task_id = f"t{number}"
            if numbered[1]:
                await self.handle({"type": "stop", "task_id": task_id})
                return
            text = text[numbered.end() :]
        elif new:
            task_id = None
            text = text[new.end() :]
        elif task_id is None and self.active and not self.speech_new:
            await self.reject("Select a task or say new task")
            return
        task = self.active.get(task_id)
        if task:
            prompt = (
                task.confirmation_id
                if task.pending_confirm
                else task.current_question_id()
            )
            if prompt != self.speech_prompts.get(task_id):
                await self.reject("The prompt changed while you were speaking")
                return
        if task and task.pending_confirm:
            if (
                not numbered
                and sum(bool(t.pending_confirm) for t in self.active.values()) > 1
            ):
                await self.reject("Name the task to confirm")
                return
            await self.handle(
                {
                    "type": "confirm",
                    "task_id": task_id,
                    "id": task.confirmation_id,
                    "ok": bool(YES_WORDS.fullmatch(text)),
                }
            )
        elif task and task.pending_question is not None:
            await self.handle(
                {
                    "type": "question_response",
                    "task_id": task_id,
                    "id": task.question_id,
                    "text": text,
                }
            )
        else:
            await self.handle(
                {
                    "type": "text",
                    "text": text,
                    **(
                        {"task_id": task_id}
                        if task_id
                        else {"new_task": True, "target": self.speech_target}
                    ),
                }
            )

    async def create_tasks(self, items: list[tuple[str, str, dict]]) -> None:
        # Validate both destinations before starting either task. A pair never uses global input.
        pair = len(items) == 2
        if len(self.active) + len(items) > 64:
            await self.reject("Task queue full")
            return
        for _, request, target in items:
            implicit = target == {} and not (pair and MACOS)
            window = (
                MACOS
                and isinstance(target, dict)
                and all(
                    type(target.get(k)) is int and target[k] > 0
                    for k in ("pid", "window")
                )
            )
            if not (implicit or window):
                await self.reject("Invalid target", request)
                return
        if pair and MACOS and items[0][2]["pid"] == items[1][2]["pid"]:
            await self.reject("Choose two different applications")
            return
        created = []
        for text, request, target in items:
            identifier = f"t{next(self.numbers)}"
            task = ManagedTask(self, identifier, target)
            self.active[identifier] = task
            self.seen.add(request)
            task.requests.add(request)
            created.append((task, text, request))
        self.creating = False
        self.selected = created[-1][0].task_id
        if pair:
            self.previews = {task.task_id for task, _, _ in created}
        else:
            self.previews.clear()
        self.refresh_previews()
        # Schedule every worker before yielding to a browser write.
        for task, text, request in created:
            task.pair = created[0][0].task_id if pair else None
            task.worker = asyncio.create_task(task.run(text, request))
        for task, text, request in created:
            await task.publish(
                {
                    "type": "task_created",
                    "state": "queued",
                    "request": request,
                    "text": text,
                    "target": task.target,
                    **({"pair": task.pair} if pair else {}),
                }
            )

    async def start_pair(self, event: dict) -> None:
        entries = event.get("tasks")
        if not isinstance(entries, list) or len(entries) != 2:
            await self.reject("Provide two tasks")
            return
        items = []
        for entry in entries:
            if not isinstance(entry, dict) or not set(entry) <= {
                "id",
                "text",
                "target",
            }:
                await self.reject("Invalid task")
                return
            text = entry.get("text")
            request = (
                valid_request_id(entry["id"])
                if "id" in entry
                else f"auto-{next(self.request_numbers)}"
            )
            if (
                not request
                or request in self.seen
                or (items and request == items[0][1])
                or not isinstance(text, str)
                or not 0 < len(text.strip()) <= 10000
            ):
                await self.reject("Invalid or duplicate request", request)
                return
            items.append((text, request, entry.get("target", {})))
        await self.create_tasks(items)

    async def handle(self, event: dict) -> None:
        kind = event.get("type")
        identifier = event.get("task_id")
        task = self.active.get(identifier) if isinstance(identifier, str) else None
        if kind == "task_batch":
            await self.start_pair(event)
            return
        if kind == "stop" and "task_id" not in event:
            await self.gateway.stop("button")
            return
        if kind == "task_select" and "task_id" in event and identifier is None:
            self.selected = None
            self.previews = {
                key
                for key, peer in self.active.items()
                if peer.pair and peer.pair == event.get("pair")
            }
            self.refresh_previews()
            self.creating = True
            return
        if kind == "task_target" and MACOS:
            self.voice_target = event.get("target")
            return
        if kind == "text":
            text = event.get("text")
            request = (
                valid_request_id(event.get("id"))
                if "id" in event
                else f"auto-{next(self.request_numbers)}"
            )
            if (
                not request
                or request in self.seen
                or not isinstance(text, str)
                or not 0 < len(text.strip()) <= 10000
            ):
                await self.reject("Invalid or duplicate request", request)
                return
            if event.get("new_task") is True and "task_id" not in event:
                await self.create_tasks([(text, request, event.get("target", {}))])
                return
            if (
                task is None
                or task.state == "queued"
                or task.cancelled
                or task.finished.is_set()
                or "new_task" in event
                or task.pending_confirm
                or task.pending_question
            ):
                await self.reject("Select a running task or start a new one", request)
                return
            self.seen.add(request)
            try:
                task.submit(text, request)
            except PlaywrightError as exc:
                await task.broadcast(
                    {"type": "error", "request": request, "message": str(exc)}
                )
                await task.broadcast({"type": "ended", "request": request})
            return
        if not task or task.cancelled:
            await self.reject("Unknown task")
        elif kind == "task_select":
            self.creating = False
            self.selected = identifier
            self.previews = {
                key
                for key, peer in self.active.items()
                if task.pair and peer.pair == task.pair
            }
            self.refresh_previews()
            await task.publish({"type": "task_selected"})
        elif kind == "stop":
            await self.cancel(task)
        elif (
            kind == "confirm"
            and type(event.get("id")) is int
            and event["id"] == task.confirmation_id
            and task.pending_confirm
            and not task.pending_confirm.done()
        ):
            task.pending_confirm.set_result(event.get("ok") is True)
            await task.transition("running")
        elif (
            kind == "question_response"
            and type(event.get("id")) is int
            and event["id"] == task.current_question_id()
        ):
            await task.answer_question(event.get("id"), event.get("text"))
        elif kind in ("task_pause", "task_resume") and task.state in (
            "running",
            "paused",
        ):
            task.paused = kind == "task_pause"
            if not task.paused:
                task.release()
            elif task.executor:
                task.executor.may_act.clear()
            await task.transition("paused" if task.paused else "running")
        else:
            await self.reject("Invalid task command or expired reply")
