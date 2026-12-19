# SPDX-License-Identifier: Apache-2.0
"""Relay tasks between the dialog and the user's computer over WebSocket.

One server serves one user: the link and its tasks are shared by every session, so a session takes over what the one before it left. The port is open to this machine only; the computer reaches it over ssh.

On reconnect, query unattended starts, replay other commands missing a got receipt and resend results missing an ack. When a command arrives too late, taken=false routes the user's words back to the dialog.
"""

import asyncio
import json
import logging
import os
import ssl
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Literal

from websockets.asyncio.server import Server, ServerConnection, serve
from websockets.exceptions import ConnectionClosed

from sglang_omni.models.streaming_cascade.base import (
    ComponentConfig,
    StreamComponent,
    stop_running,
)
from sglang_omni.proto.session import TimedChunk
from sglang_omni.proto.streams import TASK_CALL, TASK_NEWS, TEXT
from sglang_omni.scheduling.session import ChunkEmitter

logger = logging.getLogger(__name__)
CONNECT_WAIT_S = 5.0
# Report the pending request after five seconds, even if the Mac is still stopping.
STOP_WAIT_S = 5.0
PROGRESS_EVERY_S = 30.0
MAX_SILENCE_S = 120.0
MAX_MESSAGE_BYTES = 1 << 24
NOT_CONNECTED = "the user's computer is not connected, so nothing was started"
STOP_NOT_SENT = (
    "the computer is offline and the stop request is queued for reconnection"
)


@dataclass
class LinkedTask:
    """Keep the task available between voice sessions until a session receives its result."""

    task_id: str
    title: str
    node: "TaskLink | None"
    stop_requested: bool = False
    stop_owner: "TaskLink | None" = None
    conversation: str = ""
    background: bool = False
    review: dict[str, object] | None = None
    announced: str = ""
    progress: str = ""
    ask: dict[str, object] | None = None
    # Outlives the answer, which the computer may lack when it repeats its question.
    asked_id: object = None
    supplements: list[str] = field(default_factory=list)
    rejected: list[dict[str, object]] = field(default_factory=list)
    end: dict[str, object] | None = None
    started_at: float = field(default_factory=time.monotonic)
    told_at: float = field(default_factory=time.monotonic)

    def reject(self, message: dict[str, object]) -> None:
        # A late receipt still belongs to the original task, even after end
        # removes it from the live list or the user switches voice focus.
        if self.node is None:
            self.rejected.append(message)
        elif self.background or message["type"] == "supplement":
            self.node.news(
                {"type": "missed_update", "id": self.task_id, "task": self.title}
            )
        else:
            self.node.return_words(message)

    def expire_supplements(self) -> None:
        if self.supplements:
            self.reject({"type": "supplement"})
            self.supplements.clear()
        else:
            pass


class Link:
    """Share the computer connection across voice sessions."""

    def __init__(self) -> None:
        self.server: Server | None = None
        self.connection: ServerConnection | None = None
        self.connected = asyncio.Event()
        self.review = False
        # Replay pending commands in insertion order on reconnect.
        self.unconfirmed: dict[str, tuple[LinkedTask, dict[str, object]]] = {}
        self.tasks: dict[str, LinkedTask] = {}

    async def open(self, port: int) -> None:
        if self.server is None:
            identity = os.environ.get("SGLANG_TASK_PEM")
            if not identity:
                raise ValueError("Set SGLANG_TASK_PEM to the private task pairing file")
            else:
                context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            context.load_cert_chain(identity)
            context.load_verify_locations(cafile=identity)
            context.verify_mode = ssl.CERT_REQUIRED
            self.server = await serve(
                self.receive,
                "127.0.0.1",
                port,
                ssl=context,
                origins=[None],
                max_size=MAX_MESSAGE_BYTES,
            )
        else:
            pass

    async def receive(self, connection: ServerConnection) -> None:
        before, self.connection = self.connection, connection
        self.review = False
        self.connected.set()
        if before is not None:
            # A handshake to close would wait for a computer that may be gone.
            before.transport.abort()
        else:
            pass
        # A restarted bridge has lost its receipt cache. Probe unattended starts below.
        for mid, (_, message) in list(self.unconfirmed.items()):
            if mid not in self.unconfirmed or message["type"] == "start":
                self.unconfirmed.pop(mid, None)
            else:
                await self.transmit(message)
        # A computer that was restarted answers with an end for a task it does not know.
        for task in list(self.tasks.values()):
            if task.end is None:
                await self.transmit({"type": "running", "id": task.task_id})
            else:
                pass
        try:
            async for raw in connection:
                await self.take(json.loads(raw))
        except ConnectionClosed:
            pass
        finally:
            if self.connection is connection:
                self.connection = None
                self.connected.clear()
            else:
                pass

    async def send(self, task: LinkedTask, message: dict[str, object]) -> None:
        mid = uuid.uuid4().hex
        message = {**message, "mid": mid}
        self.unconfirmed[mid] = task, message
        await self.transmit(message)

    async def transmit(self, message: dict[str, object]) -> None:
        try:
            if self.connection is not None:
                await self.connection.send(json.dumps(message, ensure_ascii=False))
            else:
                pass
        except ConnectionClosed:
            pass

    async def take(self, message: dict[str, object]) -> None:
        kind = message["type"]
        if kind == "review_mode":
            self.review = True
            return
        elif kind == "got":
            task, sent = self.unconfirmed.pop(str(message["mid"]), (None, {}))
            if task is None or message.get("taken") is not False:
                return
            elif sent["type"] not in ("say", "answer"):
                return
            elif task.stop_requested and task.node is not task.stop_owner:
                return
            else:
                task.reject(sent)
            return
        elif kind == "end":
            # A lost acknowledgement can trigger another end after the task was removed.
            await self.transmit({"type": "ack", "id": message["id"]})
            # Only got tells us whether a late say or answer reached the task.
            self.unconfirmed = {
                mid: (owner, sent)
                for mid, (owner, sent) in self.unconfirmed.items()
                if sent["id"] != message["id"]
                or (
                    message.get("state") != "stopped"
                    and sent["type"] in ("say", "answer")
                )
            }
        else:
            pass
        task = self.tasks.get(str(message.get("id")))
        if task is None or task.end is not None:
            return
        elif kind in ("focus", "detach"):
            if task.node and not task.stop_requested:
                task.node.news(message)
            else:
                pass
            return
        elif task.stop_requested and kind != "end":
            return
        elif kind == "review":
            task.review = message
        elif kind == "accepted":
            if task.review is None:
                return
            else:
                # Local acceptance proves delivery even if both receipts were lost.
                task.review = None
                self.unconfirmed = {
                    mid: (owner, sent)
                    for mid, (owner, sent) in self.unconfirmed.items()
                    if owner is not task
                    or sent["type"] not in ("start_review", "readback", "readback_cut")
                }
        elif kind == "ask" and message["question"] == task.asked_id:
            return
        elif kind == "end":
            task.expire_supplements()
            task.ask = None
            task.review = None
            task.end = message
        elif kind == "progress" and task.ask is not None:
            # Replayed progress must not close a question on reconnect.
            return
        elif kind == "progress":
            # A reconnect replays the latest progress, including updates already spoken.
            task.progress = str(message["text"])
        else:
            # A question supersedes any pending progress announcement.
            task.expire_supplements()
            task.ask, task.asked_id = message, message["question"]
            task.announced = task.progress
            task.told_at = time.monotonic()
        if task.node is not None:
            task.node.report(task, message)
        else:
            pass


LINK = Link()


class TaskLinkConfig(ComponentConfig):
    kind: Literal["task_link"] = "task_link"
    port: int = 30082


class TaskLink(StreamComponent):
    """Forward task events to one voice session.

    On reconnect, running restores the active task. Only the computer can confirm a stop. A timeout leaves the task pending.
    """

    def __init__(self, config: TaskLinkConfig) -> None:
        self.config = config
        self.conversation = uuid.uuid4().hex
        self.require_review = False
        self.emit: ChunkEmitter | None = None

    async def process(
        self, inputs: AsyncIterator[TimedChunk], emit: ChunkEmitter
    ) -> None:
        self.emit = emit
        pacing = asyncio.create_task(self.pace())
        waiting: dict[str, list[dict[str, object]]] = {}

        async def when_connected(task_id: str) -> None:
            try:
                async with asyncio.timeout(CONNECT_WAIT_S):
                    await LINK.connected.wait()
            except TimeoutError:
                if waiting.pop(task_id, None):
                    self.news(
                        {
                            "type": "end",
                            "id": task_id,
                            "state": "failed",
                            "text": NOT_CONNECTED,
                        }
                    )
                else:
                    pass
            else:
                for message in waiting.pop(task_id, []):
                    await self.pass_on(message)

        try:
            async with asyncio.TaskGroup() as starts:
                async for chunk in inputs:
                    if chunk.format != TASK_CALL:
                        continue
                    else:
                        message = chunk.payload
                        task_id = message["id"]
                    # Keep reading stops during the initial connection wait.
                    if task_id in waiting:
                        if message["type"] == "stop":
                            del waiting[task_id]
                            self.news(
                                {
                                    "type": "end",
                                    "id": task_id,
                                    "state": "stopped",
                                    "text": "cancelled before starting",
                                }
                            )
                        else:
                            waiting[task_id].append(message)
                    elif message["type"] == "start" and not LINK.connected.is_set():
                        waiting[task_id] = [message]
                        starts.create_task(when_connected(task_id))
                    else:
                        await self.pass_on(message)
        finally:
            await stop_running([pacing])

    def return_words(self, message: dict[str, object]) -> None:
        """Answers and changes to a pending question cannot authorize a new task."""
        if message["type"] == "answer":
            self.news({"type": "missed_answer", "id": message["id"]})
        elif message["type"] == "supplement":
            self.news({"type": "missed_update", "id": message["id"]})
        else:
            self.news({"type": "untaken", "id": message["id"], "text": message["text"]})

    async def pass_on(self, message: dict[str, object]) -> None:
        if message["type"] == "start":
            await self.start(message)
            return
        else:
            task = LINK.tasks.get(message["id"])
        if task is None or task.end is not None:
            if message["type"] in ("say", "answer", "supplement"):
                self.return_words(message)
            else:
                pass
            return
        elif message["type"] in ("detach", "focus"):
            if task.node is not self or task.stop_requested:
                return
            else:
                pass
            for previous in LINK.tasks.values():
                if previous.node is self:
                    previous.background = True
                else:
                    pass
            if message["type"] == "detach":
                self.conversation = uuid.uuid4().hex
                self.news({"type": "detached", "id": task.task_id})
            else:
                task.background = False
                self.conversation = task.conversation
                self.take_over(task)
        elif task.background:
            if message["type"] in ("say", "answer", "supplement"):
                task.reject(message)
            else:
                pass
            return
        elif message["type"] in ("readback", "readback_cut"):
            if task.review is None or task.stop_requested:
                return
            else:
                # Only replay the latest playback state for this pending review.
                LINK.unconfirmed = {
                    mid: (owner, sent)
                    for mid, (owner, sent) in LINK.unconfirmed.items()
                    if owner is not task
                    or sent["type"] not in ("readback", "readback_cut")
                }
        elif message["type"] == "stop":
            # A queued answer can trigger a write before the next packet delivers stop.
            LINK.unconfirmed = {
                mid: (owner, sent)
                for mid, (owner, sent) in LINK.unconfirmed.items()
                if owner is not task
            }
            task.supplements.clear()
            task.ask = task.review = None
            task.stop_requested = True
            task.stop_owner = self
            wait_s = STOP_WAIT_S if LINK.connection is not None else 0
            asyncio.get_running_loop().call_later(
                wait_s, self.report_pending_stop, task
            )
        elif task.stop_requested or task.review is not None:
            return
        else:
            task.told_at = time.monotonic()
            # An utterance from before the dialog heard the question can
            # arrive after it here. It must not answer or clear that question.
            if message["type"] == "say" and task.ask is not None:
                task.supplements.append(message["text"])
                return
            elif message["type"] in ("answer", "supplement"):
                question = (task.ask or {}).get("question")
                if not question or message.get("question", question) != question:
                    self.return_words(message)
                    return
                elif message["type"] == "supplement":
                    task.supplements.append(message["text"])
                    return
                else:
                    text = message["text"]
                    if task.supplements:
                        text += "\n[用户等候期间补充的要求]\n" + "\n".join(
                            task.supplements
                        )
                    else:
                        pass
                    message = {**message, "question": question, "text": text}
            else:
                pass
            task.supplements.clear()
            task.ask = None
        await LINK.send(task, message)

    async def start(self, message: dict[str, object]) -> None:
        message = {**message, "conversation": self.conversation}
        # A reconnect can replace the Mac with an unattended or older bridge.
        # Never replay a reviewed request as an ordinary start.
        if self.require_review or LINK.review:
            self.require_review = True
            message["type"] = "start_review"
        else:
            pass
        # Only the retry queue needs the full chat until the computer acknowledges it.
        task_id = message["id"]
        LINK.tasks[task_id] = LinkedTask(
            task_id, message["task"], self, conversation=self.conversation
        )
        await LINK.send(LINK.tasks[task_id], message)

    def news(self, message: dict[str, object]) -> bool:
        """Return False if the session has no active listener."""
        if self.emit is None:
            return False
        else:
            pass
        try:
            self.emit(TimedChunk(TEXT, 0, 0, 0, message, format=TASK_NEWS))
        except RuntimeError as error:
            logger.info(f"task news not taken: {error}")
            return False
        else:
            return True

    def is_busy(self) -> bool:
        return any(
            task.node is self and not task.stop_requested and not task.background
            for task in LINK.tasks.values()
        )

    def take_over(self, task: LinkedTask) -> None:
        running = {
            "type": "running",
            "id": task.task_id,
            "task": task.title,
            "text": task.progress,
        }
        # Inactive tasks must not consume the next utterance.
        if not task.stop_requested and not task.background and not self.news(running):
            return
        else:
            pass
        task.node = self
        for sent in task.rejected:
            task.reject(sent)
        task.rejected.clear()
        if (
            (LINK.review or self.require_review)
            and not task.background
            and task.conversation
            and not task.stop_requested
        ):
            self.conversation = task.conversation
        else:
            pass
        for message in filter(None, (task.review, task.ask, task.end)):
            self.report(task, message)

    def report(self, task: LinkedTask, message: dict[str, object]) -> None:
        """Keep undelivered results for the next session."""
        if task.background or (task.stop_requested and task.stop_owner is not self):
            if message["type"] != "end":
                return
            elif self.news({**message, "type": "background_end", "task": task.title}):
                LINK.tasks.pop(task.task_id, None)
            else:
                task.node = None
        elif message["type"] == "progress" and message.get("reply"):
            self.tell(task, is_reply=True)
        elif not self.news(message):
            task.node = None
        elif message["type"] == "end":
            LINK.tasks.pop(str(message["id"]), None)
        else:
            pass

    def tell(self, task: LinkedTask, is_reply: bool = False) -> None:
        if self.news(
            {
                "type": "progress",
                "id": task.task_id,
                "text": task.progress,
                "tell": True,
                "reply": is_reply,
            }
        ):
            task.told_at, task.announced = time.monotonic(), task.progress
        else:
            task.node = None

    def report_pending_stop(self, task: LinkedTask) -> None:
        if task.end is None:
            text = "" if LINK.connection is not None else STOP_NOT_SENT
            self.news({"type": "stop_pending", "id": task.task_id, "text": text})
        else:
            pass

    async def pace(self) -> None:
        announced = False
        while True:
            if not announced and (LINK.review or self.require_review):
                self.require_review = True
                announced = self.news({"type": "review_mode", "enabled": True})
            else:
                pass
            now = time.monotonic()
            for task in list(LINK.tasks.values()):
                # The dialog follows one running task, beside those it has stopped.
                if task.node is None and (
                    task.stop_requested or task.background or not self.is_busy()
                ):
                    self.take_over(task)
                else:
                    pass
                silence = now - task.told_at
                # Bound the wait for new facts, never repeat a stale snapshot.
                gap = max(PROGRESS_EVERY_S, (now - task.started_at) / 3)
                is_due = (
                    task.progress
                    and task.progress != task.announced
                    and silence >= min(gap, MAX_SILENCE_S)
                )
                is_quiet = (
                    task.stop_requested
                    or task.background
                    or task.review is not None
                    or task.ask is not None
                    or LINK.connection is None
                )
                if task.node is self and is_due and not is_quiet:
                    self.tell(task)
                else:
                    pass
            await asyncio.sleep(1)

    async def close(self) -> None:
        self.emit = None
        for task in LINK.tasks.values():
            if task.node is self:
                task.node = None
            else:
                pass

    def can_replace(self) -> bool:
        return not any(task.node is self for task in LINK.tasks.values())


async def open_link(config: TaskLinkConfig) -> None:
    """Listen at startup so the computer can connect before the first task."""
    await LINK.open(config.port)
