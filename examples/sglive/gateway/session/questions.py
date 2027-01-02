"""Asks the user to confirm an action or to answer the model's question."""

from __future__ import annotations

import asyncio
import json
import time

from gateway.executor.executor import Executor
from gateway.executor.options import DESKTOP, MACOS, VOICE_STOPS
from gateway.session.failures import paused_task_instruction
from gateway.session.front import REQUEST_ID, valid_request_id
from gateway.session.memory import EventKind
from gateway.session.phrases import (
    QUESTION_REPLACEMENT,
    in_simplified,
    is_action_ban_stop,
    is_stop,
    resume_answer,
)


def question_replacement(text: str) -> str | None:
    """Recognize only explicit switches; cancellation words can also begin a preference answer."""
    replacement = QUESTION_REPLACEMENT.fullmatch(in_simplified(text))
    if replacement is None:
        return None
    else:
        request = text[replacement.start("request") :].strip()
        if not request or replacement["task_switch"]:
            return request
        else:
            return None


class Questions:
    """The part of the gateway that waits for the user's answers."""

    def input_monitor(self):
        if (DESKTOP or MACOS) and self.tabs and hasattr(self.tabs.page, "monitor"):
            return self.tabs.page.monitor
        return None

    async def ask_confirm(self, action: dict) -> bool:
        if self.pending_question is not None:
            raise RuntimeError("A clarification reply is already pending")
        if not DESKTOP and not self.clients:
            return False
        pending = self.pending_confirm = asyncio.get_running_loop().create_future()
        self.confirmation_id += 1
        self.confirm_is_extra = action.get("extra") is True
        monitor = self.input_monitor()
        spoken_by_front = False
        try:
            await self.hooks.on_confirm_request(action)
            if self.pending_confirm is not pending:
                return False
            elif monitor is not None:
                # The question is answered with a click on the client's own window, which is not a takeover.
                monitor.client_process_id = self.client_process_id
            else:
                pass
            spoken_by_front = await self.front_inject(
                f"Confirmation needed before running action: {json.dumps(action, ensure_ascii=False)}. Ask the user to confirm or cancel."
            )
            if self.pending_confirm is not pending:
                return False
            await self.broadcast(
                {
                    "type": "confirm_request",
                    "action": action,
                    "id": self.confirmation_id,
                    "desktop": DESKTOP,
                }
            )
            result = await pending
            if result:
                await self.resume_paused()
            else:
                self.confirm_declined = True
            return result
        finally:
            if self.pending_confirm is pending:
                self.pending_confirm = None
                if monitor is not None:
                    monitor.client_process_id = None
                else:
                    pass
                if spoken_by_front and self.front:
                    await self.front_send({"type": "response.cancel"})
            else:
                pass

    def current_question_id(self) -> int | None:
        if self.pending_question is not None and not self.pending_question.done():
            return self.question_id
        return None

    def cancel_question(self) -> None:
        pending, self.pending_question = self.pending_question, None
        self.question_owner = None
        self.question_replying = None
        if self.resume_question:
            self.resume_question = False
            monitor = self.input_monitor()
            if monitor is not None:
                monitor.client_process_id = None
            else:
                pass
        else:
            pass
        if pending is not None and not pending.done():
            pending.cancel()

    def owns_question(
        self, question_id: int | None, pending: asyncio.Future[str]
    ) -> bool:
        return bool(
            self.pending_question is pending
            and not pending.done()
            and question_id == self.question_id
            and self.question_owner is not None
            and self.question_owner[0] is self.executor
            and not self.question_owner[0].stopped.is_set()
            and self.question_owner[1] is self.task
            and not self.question_owner[1].done()
        )

    async def ask_resume_previous_task(self, why: str = "") -> None:
        owner = self.locked_task()
        if (
            not self.paused_change
            or owner is None
            or self.executor is None
            or self.executor.stopped.is_set()
            or not self.clients
            or self.pending_confirm is not None
            or self.pending_question is not None
        ):
            return
        else:
            pass
        self.question_id += 1
        self.pending_question = asyncio.get_running_loop().create_future()
        self.question_owner = self.executor, owner
        self.question_request = self.task_request
        self.resume_question = True
        monitor = self.input_monitor()
        if monitor is not None:
            monitor.client_process_id = self.client_process_id
        else:
            pass
        await self.broadcast_resume_question_event(
            {
                "type": "assistant_message",
                "kind": "question",
                "text": why + paused_task_instruction(self.speaks_chinese()),
                "id": self.question_id,
                "resume": True,
            }
        )

    async def broadcast_resume_question_event(self, event: dict[str, object]) -> None:
        # Note (rickymao-apple): the failed request will end, so the recovery question belongs to the still-running task.
        token = REQUEST_ID.set(self.task_request)
        try:
            await self.broadcast(event)
        finally:
            REQUEST_ID.reset(token)

    async def ask_user(self, question: str, owner: Executor) -> str:
        if owner.stopped.is_set() or not self.clients:
            raise asyncio.CancelledError
        await owner.may_act.wait()
        if (
            self.executor is not owner
            or owner.stopped.is_set()
            or not self.clients
            or self.task is None
            or self.task.done()
        ):
            raise asyncio.CancelledError
        if self.pending_confirm is not None or self.pending_question is not None:
            raise RuntimeError("Another user reply is already pending")
        if not isinstance(question, str) or not question.strip():
            raise ValueError("The clarification question must contain text")
        pending = asyncio.get_running_loop().create_future()
        self.question_id += 1
        question_id = self.question_id
        self.pending_question = pending
        self.question_owner = owner, self.task
        self.question_request = REQUEST_ID.get()
        monitor = self.input_monitor()
        if monitor is not None:
            # The answer starts with a click or a key on the client's own window, which is not a takeover.
            monitor.client_process_id = self.client_process_id
        try:
            text = question.strip()
            asked_at = time.monotonic()
            self.memory.record(EventKind.QUESTION, text)
            await self.broadcast(
                {
                    "type": "assistant_message",
                    "kind": "question",
                    "text": text,
                    "id": question_id,
                }
            )
            await self.hooks.on_question(text)
            answer = await pending
            # The task stood still while it waited, so the time that doubted words hold a send starts now.
            for part in [part for part, since in self.doubted if since >= asked_at]:
                self.doubt(part)
            return answer
        finally:
            if self.pending_question is pending:
                self.pending_question = None
                self.question_owner = None
            if monitor is not None:
                monitor.client_process_id = None

    async def answer_question(
        self,
        question_id: int,
        text: str,
        *,
        publish_text: bool = True,
        from_text: bool = True,
        request_id: object = None,
        resume_decision: bool | None = None,
    ) -> bool:
        """Whether the reply was accepted before another answer or task took over."""
        pending = self.pending_question
        if (
            type(question_id) is not int
            or not isinstance(text, str)
            or not 0 < len(text.strip()) <= 10000
            or pending is None
            or not self.owns_question(question_id, pending)
            or self.pending_confirm is not None
        ):
            return False
        text = text.strip()
        # To a paused task a stop is only the answer no.
        if is_stop(text) and (VOICE_STOPS or self.resume_question):
            self.show_request(text)
            await self.stop("voice")
            return True
        elif (
            not VOICE_STOPS
            and not self.resume_question
            and (
                (is_stop(text) and not is_action_ban_stop(text))
                or question_replacement(text) == ""
            )
        ):
            await self.pass_over_stop(text, from_text=True)
            return False
        else:
            pass
        if self.question_replying is pending:
            return False
        if self.resume_question:
            answer = resume_answer(text) if resume_decision is None else resume_decision
            if answer is None or (publish_text and self.pending_change is not None):
                # Note (rickymao-apple): an unnamed reply may answer a named task's question, but cannot start a replacement.
                request = valid_request_id(request_id)
                self.start_text(
                    text,
                    time.perf_counter(),
                    request,
                    answer_only=request is None and self.question_request is not None,
                )
                return True
            else:
                pass
            self.question_replying = pending
            try:
                if publish_text:
                    await self.broadcast(
                        {"type": "user_text", "text": text, "partial": False}
                    )
                else:
                    pass
                if not self.owns_question(question_id, pending):
                    return False
                else:
                    pass
                await self.broadcast_resume_question_event(
                    {
                        "type": "question_answered",
                        "id": question_id,
                        "text": text,
                    }
                )
                if not self.owns_question(question_id, pending):
                    return False
                else:
                    pass
                self.cancel_held_change()
                self.cancel_question()
                if answer:
                    await self.resume_paused()
                else:
                    await self.stop("voice")
            finally:
                if self.question_replying is pending:
                    self.question_replying = None
                else:
                    pass
            return True
        else:
            pass
        if question_replacement(text) and valid_request_id(request_id):
            self.start_text(text, time.perf_counter(), request_id)
            return True
        else:
            pass
        self.question_replying = pending
        try:
            if publish_text:
                await self.broadcast(
                    {"type": "user_text", "text": text, "partial": False}
                )
                if not self.owns_question(question_id, pending):
                    return False
            replacement = question_replacement(text)
            if replacement and self.question_request is not None:
                # Note (Jiaxin Deng): this reply has no request id, so its client could not follow a task that it started.
                replacement = None
            if replacement is not None:
                owner, pending_task = self.executor, self.pending
                if replacement:
                    pass
                else:
                    self.show_request(text)
                await self.stop("superseded" if replacement else "voice")
                if (
                    replacement
                    and self.executor is owner
                    and self.pending is pending_task
                    and self.task is None
                    and self.question_id == question_id
                    and self.pending_confirm is None
                    and self.clients
                    and not self.desktop_ending
                ):
                    self.start_text(replacement, time.perf_counter())
                else:
                    pass
                return True
            else:
                pass
            await self.broadcast(
                {"type": "question_answered", "id": question_id, "text": text}
            )
            if self.owns_question(question_id, pending):
                self.memory.record(EventKind.REPLY, text)
                pending.set_result(text)
                await self.resume_paused()
                if from_text and self.tts is not None:
                    await self.tts.stop_answered_question(pending)
                else:
                    pass
                return True
            return False
        finally:
            if self.question_replying is pending:
                self.question_replying = None
