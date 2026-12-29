"""Judges the speech so far, so that a stop or a change holds a task before all of it is transcribed and judged."""

from __future__ import annotations

import asyncio
import re

import httpx
from gateway.router import judge_for_task
from gateway.session.listen_ahead import AsrPartials
from gateway.session.options import (
    EXECUTOR_MODEL,
    EXECUTOR_REASONING,
    EXECUTOR_URL,
    VOCABULARY,
)
from gateway.session.phrases import is_stop
from playwright.async_api import Error as PlaywrightError

# About three Chinese or two English words of speech.
FIRST_WORDS_EVERY_S = 0.6
# Transcribing all of a long sentence again takes longer than FIRST_WORDS_EVERY_S, and a stop in it would be heard late.
FIRST_WORDS_LONGEST_S = 3.0


class FirstWords(AsrPartials):
    """The transcripts of the speech so far. They can only hold the task: just the verdict on all of it lets it go on."""

    def __init__(self, gateway) -> None:
        self.sources: list[AsrPartials] = []
        self.judging: asyncio.Task | None = None
        self.version = 0
        self.last_text = None
        super().__init__(gateway, self, FIRST_WORDS_EVERY_S, FIRST_WORDS_LONGEST_S)
        gateway.samples.setdefault("partial_asr_ms", [])

    def reset(self) -> None:
        super().reset()
        self.version = getattr(self, "version", 0) + 1
        self.last_text = None
        self.drop_verdict()

    def drop_verdict(self) -> None:
        """All of the speech has been judged, or it is over, so a verdict on its beginning comes too late."""
        if self.judging:
            self.judging.cancel()
        else:
            pass
        self.judging = None

    async def hear(self, text: str, is_final: bool) -> None:
        gateway = self.gateway
        if gateway.locked_task() is None or not gateway.may_go_on():
            return
        if text != getattr(self, "last_text", None):
            self.version = getattr(self, "version", 0) + 1
            self.last_text = text
        if any(is_stop(part.strip()) for part in re.split(r"[^\w\s']+", text)):
            gateway.executor.may_act.clear()
        elif self.judging is None or self.judging.done():
            self.judging = asyncio.create_task(self.judge(text))
        else:
            pass

    async def judge(self, text: str) -> None:
        gateway = self.gateway
        may_act = gateway.executor.may_act
        generation = may_act.generation
        version = getattr(self, "version", 0)
        try:
            verdict = await judge_for_task(
                gateway.http,
                EXECUTOR_URL,
                EXECUTOR_MODEL,
                text,
                gateway.task_words,
                gateway.task_actions,
                await gateway.tabs.describe(),
                VOCABULARY,
                EXECUTOR_REASONING,
            )
        except (httpx.HTTPError, ValueError, PlaywrightError):
            return
        if generation != may_act.generation or version != getattr(self, "version", 0):
            return
        if verdict in ("stop", "change") and not may_act.understood.is_set():
            may_act.clear()
        elif not may_act.understood.is_set() and gateway.may_go_on():
            # A side remark, an unrelated request, or a progress question is
            # not a stop or a change: only the steps that were waiting go on.
            # The words are still unjudged, so a later stop or change can hold them.
            may_act.release_waiting()
        else:
            pass
