"""Judges the speech so far, so that a stop or a change holds a task before all of it is transcribed and judged."""

from __future__ import annotations

import asyncio
import re

import httpx
from gateway.config import settings
from gateway.executor.actions import RISKY
from gateway.executor.task_speech import TaskSpeech, sentences
from gateway.router import judge_for_task
from gateway.session.listen_ahead import REVISION, AsrPartials
from gateway.session.options import (
    EXECUTOR_MODEL,
    EXECUTOR_REASONING,
    EXECUTOR_URL,
    VOCABULARY,
)
from gateway.session.phrases import OWN_NAME, in_simplified, is_stop
from playwright.async_api import Error as PlaywrightError

# About three Chinese or two English words of speech.
FIRST_WORDS_EVERY_S = 0.6
# Transcribing all of a long sentence again takes longer than FIRST_WORDS_EVERY_S, and a stop in it would be heard late.
FIRST_WORDS_LONGEST_S = 3.0
CORRECTION = re.compile(
    REVISION.pattern + r"|改到|换成|换到|\b(?:change|switch)\b", REVISION.flags
)
REFUSAL = re.compile(
    rf"(?:{OWN_NAME}[,， ]*)?(?:请?先?(?:不要|别)再?|(?:please )?(?:do not|don['’]?t) )"
    r"(.+?)(?: it)?(?: yet|了)?",
    re.IGNORECASE,
)


def revisions(text: str) -> list[str]:
    return [
        part.rstrip(" .!?。！？")
        for part in sentences(in_simplified(text))
        if CORRECTION.search(part.rstrip(" ?？"))
    ]


def record_transcript(speech: TaskSpeech, text: str) -> None:
    changes = revisions(text)
    speech.pending.append(text)
    speech.revised |= changes != revisions(speech.observed)
    speech.observed = ""
    # Note (Zihao Wang): a retry after the model declined to submit can ask to pay anyway.
    for change in changes:
        refusal = REFUSAL.fullmatch(change.strip())
        if refusal and (refusal[1] == "发" or RISKY.fullmatch(refusal[1])):
            speech.refused = True
            break
        else:
            pass


class FirstWords(AsrPartials):
    """Uses partial transcripts to hold a task before the complete utterance is available."""

    def __init__(self, gateway) -> None:
        self.sources: list[AsrPartials] = []
        self.judging: asyncio.Task | None = None
        super().__init__(gateway, self, FIRST_WORDS_EVERY_S, FIRST_WORDS_LONGEST_S)
        gateway.samples.setdefault("partial_asr_ms", [])

    def reset(self) -> None:
        super().reset()
        self.drop_verdict()

    def drop_verdict(self) -> None:
        """All of the speech has been judged, or it is over, so a verdict on its beginning comes too late."""
        if self.judging:
            self.judging.cancel()
        else:
            pass
        self.judging = None

    def task_speech(self) -> TaskSpeech | None:
        gateway = self.gateway
        if (
            settings.speech_in_steps
            and gateway.clients
            and gateway.locked_task() is not None
            and gateway.may_go_on()
            and not gateway.executor.stopped.is_set()
            and not gateway.dictating
            and gateway.pending_question is None
            and gateway.pending_confirm is None
        ):
            return gateway.executor.may_act.speech
        else:
            return None

    async def hear(self, text: str, is_final: bool) -> None:
        gateway = self.gateway
        if gateway.locked_task() is None or not gateway.may_go_on():
            return
        elif any(is_stop(part.strip()) for part in re.split(r"[^\w\s']+", text)):
            gateway.executor.may_act.clear()
        elif settings.speech_in_steps and gateway.executor.may_act.speech is not None:
            permission = gateway.executor.may_act
            speech = permission.speech
            changes = revisions(text)
            speech.preview = text if self.settled_text or changes else ""
            speech.waiting_for_words = bool(changes) and not self.settled_text
            if self.settled_text and text.startswith(speech.observed):
                # Note (Zihao Wang): without punctuation, an old correction grows with every partial.
                speech.revised |= any(
                    match.end() > len(speech.observed) and match[0] not in ("?", "？")
                    for match in CORRECTION.finditer(in_simplified(text))
                )
            elif self.settled_text:
                speech.revised |= changes != revisions(speech.observed)
            else:
                pass
            permission.be_careful(permission.is_careful)
        elif self.judging is None or self.judging.done():
            self.judging = asyncio.create_task(self.judge(text))
        else:
            pass

    async def judge(self, text: str) -> None:
        gateway = self.gateway
        may_act = gateway.executor.may_act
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
        if verdict in ("stop", "change") and not may_act.understood.is_set():
            may_act.clear()
        else:
            pass
