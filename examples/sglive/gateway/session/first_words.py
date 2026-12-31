"""Judges the speech so far, so that a stop holds a task before all of it is transcribed and judged."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import httpx
from gateway.executor.requests import request_options_kwargs
from gateway.router import judge_for_task
from gateway.session.listen_ahead import AsrPartials
from gateway.session.options import (
    DECISION_MODEL,
    DECISION_REASONING,
    DECISION_REQUEST_OPTIONS,
    DECISION_URL,
    VOCABULARY,
)
from gateway.session.phrases import is_stop
from gateway.session.routing import CONFIRM_ASKED
from playwright.async_api import Error as PlaywrightError

if TYPE_CHECKING:
    from gateway.session.speech import Heard

# About three Chinese or two English words of speech.
FIRST_WORDS_EVERY_S = 0.6
# Transcribing all of a long sentence again takes longer than FIRST_WORDS_EVERY_S, and a stop in it would be heard late.
FIRST_WORDS_LONGEST_S = 3.0


class FirstWords(AsrPartials):
    """The transcripts of the speech so far. A stop in them holds the task until more of that part is judged."""

    def __init__(self, gateway) -> None:
        self.sources: list[AsrPartials] = []
        self.judging: asyncio.Task | None = None
        # The parts of the speech whose words hold the task, see Speech.is_held_by_words. Each lets go for itself:
        # with one owner, an ignore on an older part let the task go that the "stop" of a newer one held.
        self.holding: set[Heard] = set()
        # Note (Jiaxin Deng): a request that is cancelled still occupies the recognizer, and the transcript of the
        # whole part waited behind six of them. So one is never cancelled, and none starts while it runs.
        self.running: asyncio.Task | None = None
        super().__init__(gateway, self, FIRST_WORDS_EVERY_S, FIRST_WORDS_LONGEST_S)
        gateway.samples.setdefault("partial_asr_ms", [])

    def reset(self) -> None:
        super().reset()
        self.job = None
        self.drop_verdict()

    def pause(self) -> None:
        self.heard_s = 0.0

    def feed(self, speech: list[bytes], spoken_s: float) -> None:
        if self.running is None or self.running.done():
            super().feed(speech, spoken_s)
            self.running = self.job
        else:
            pass

    def drop_verdict(self) -> None:
        """The speech is over or all of it has been judged, so a verdict on its beginning comes too late."""
        if self.judging and self.judging is not asyncio.current_task():
            self.judging.cancel()
        else:
            pass
        self.judging = None

    def hold(self, part: Heard, words: str) -> None:
        self.gateway.read_early(part, "stop", words)
        self.holding = set(filter(self.gateway.awaits_verdict, self.holding | {part}))
        if self.gateway.is_held_by_words():
            self.gateway.executor.may_act.pause()
        else:
            pass

    def let_go(self, part: Heard) -> None:
        """The task goes on if this part held it and no other part does."""
        if part in self.holding:
            self.holding.discard(part)
            self.gateway.release()
        else:
            pass

    async def hear(self, text: str, is_final: bool) -> None:
        gateway = self.gateway
        if gateway.hearing is None:
            return
        else:
            gateway.hearing.partial = text
        if gateway.locked_task() is None or not gateway.may_go_on():
            return
        elif is_stop(text):
            self.hold(gateway.hearing, text)
        elif self.judging is None or self.judging.done():
            self.judging = asyncio.create_task(self.judge(text))
        else:
            pass

    async def hear_now(self, pcm: bytes) -> None:
        """Judges the speech so far at once, for a step that cannot be undone."""
        gateway = self.gateway
        speech = gateway.hearing
        try:
            text = await gateway.transcribe(pcm, sample="partial_asr_ms")
        except (httpx.HTTPError, ValueError):
            return
        if not text or speech is not gateway.hearing or gateway.locked_task() is None:
            return
        elif is_stop(text):
            self.hold(speech, text)
        else:
            await self.judge(text)

    async def judge(self, text: str) -> None:
        gateway = self.gateway
        speech = gateway.hearing
        # note (Buffett Liu): without the question, the router took the first words of a yes for a stop.
        is_answer = (
            speech is not None
            and gateway.pending_confirm is not None
            and not gateway.pending_confirm.done()
            and speech.confirmation_id == gateway.confirmation_id
        )
        try:
            verdict = await judge_for_task(
                gateway.http,
                DECISION_URL,
                DECISION_MODEL,
                text,
                gateway.task_words,
                gateway.task_actions,
                await gateway.tabs.describe(),
                VOCABULARY,
                DECISION_REASONING,
                **request_options_kwargs(DECISION_REQUEST_OPTIONS),
                **({"asked": CONFIRM_ASKED} if is_answer else {}),
            )
        except (httpx.HTTPError, ValueError, PlaywrightError):
            verdict = None
        if speech is not gateway.hearing or gateway.locked_task() is None:
            return
        else:
            gateway.read_early(speech, verdict, text)
        if verdict == "stop":
            # Note (Jiaxin Deng): not on a change. Fragments of side talk such as "Sarah." got one, and a step that
            # sends, deletes or pays waits for the verdict on all of the part anyway.
            self.hold(speech, text)
        elif verdict == "ignore":
            self.let_go(speech)
        else:
            pass
