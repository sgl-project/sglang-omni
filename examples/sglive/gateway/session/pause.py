"""The pause of a task that the user asked for: it stands still with all of its context until the user goes on."""

from __future__ import annotations

import asyncio
import time

from gateway.session.first_words import record_transcript
from gateway.session.phrases import (
    CONTINUES,
    in_simplified,
    is_action_ban_stop,
    is_only_action_ban,
)


class UserPause:
    """The part of the gateway that pauses a task. Nothing is cancelled: the executor only may not act, and a question stays."""

    def begin_unpaused(self) -> None:
        self.user_paused = False
        self.paused_at: float | None = None
        # The requests that were being judged or planned at the pause. It holds the task they turn into as well.
        self.said_before_pause: list[asyncio.Task | None] = []

    def is_running(self) -> bool:
        """Whether there is a task, also one of a single action, which new words are not judged against."""
        return self.task is not None and not self.task.done()

    async def pause_task(self, text: str = "") -> bool:
        """Whether there was a task to pause."""
        if not self.is_running():
            return False
        elif not self.user_paused:
            self.user_paused = True
            self.paused_at = time.monotonic()
            self.said_before_pause = [
                self.pending,
                self.held_change and self.held_change.planning,
            ]
            self.executor.may_act.stand_still()
        else:
            pass
        await self.broadcast({"type": "paused", "text": text})
        return True

    async def resume_task(self, *, look_again: bool = True, text: str = "") -> None:
        """Goes on where the task stood. The screen can have changed since, so a step that was decided before is not done."""
        if not self.user_paused:
            return
        self.user_paused = False
        paused_at, self.paused_at = self.paused_at, None
        if paused_at is not None:
            # The task stood still while paused, so the time that doubted words hold a send starts now.
            for part in [part for part, since in self.doubted if since >= paused_at]:
                self.doubt(part)
        else:
            pass
        self.executor.may_act.go_on(look_again=look_again)
        self.release()
        await self.broadcast({"type": "resumed", "text": text.strip()})

    def asks_to_go_on(self, text: str) -> bool:
        return (
            self.user_paused
            and self.is_running()
            and self.pending_question is None
            and bool(CONTINUES.fullmatch(in_simplified(text)))
        )

    async def takes_request(self, text: str, *, from_text: bool) -> bool | None:
        """Whether the paused task goes on with these words: a new request reaches it with all it has done and seen.
        None if they are left to the rest of the routing."""
        if (
            not self.user_paused
            or self.locked_task() is None
            or self.executor.may_act.speech is None
            or self.held_change is not None
            or self.current_question_id() is not None
        ):
            return None
        elif from_text:
            verdict = "change"
        else:
            verdict = await self.verdict_while_waiting(text)
        if self.pending is not asyncio.current_task() or not self.user_paused:
            return False
        elif verdict == "progress":
            return None
        else:
            is_action_ban = is_action_ban_stop(text)
        if verdict in ("change", "other") or (
            is_action_ban and verdict in ("stop", None)
        ):
            speech = self.executor.may_act.speech
            if from_text:
                self.task_words.append(text)
                self.memory.add_instruction(text)
                speech.pending_typed_requests.add(len(speech.pending))
            else:
                pass
            record_transcript(speech, text)
            if is_only_action_ban(text):
                # Keep a manually paused task paused when the user only forbids an action without a new edit.
                await self.broadcast(
                    {"type": "ignored", "text": text, "reason": "stop_word"}
                )
                self.show_request(text)
            else:
                await self.resume_task()
            return True
        else:
            if is_action_ban and verdict == "unsure" and self.routed is not None:
                self.doubt(self.routed)
            else:
                pass
            await self.broadcast({"type": "ignored", "text": text})
            return False

    def stays_paused(self) -> bool:
        """Whether the task that begins was asked for before the pause. What the user says after it goes on by itself."""
        return self.user_paused and asyncio.current_task() in self.said_before_pause
