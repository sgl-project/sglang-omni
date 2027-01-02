"""Judges the speech so far, so that a stop holds a task before all of it is transcribed and judged."""

from __future__ import annotations

import asyncio
import re
from typing import TYPE_CHECKING

import httpx
from gateway.config import settings
from gateway.executor.actions import RISKY
from gateway.executor.requests import request_options_kwargs
from gateway.executor.task_speech import QUOTE, TaskSpeech, sentences
from gateway.router import judge_for_task
from gateway.session.listen_ahead import REVISION, AsrPartials
from gateway.session.options import (
    DECISION_MODEL,
    DECISION_REASONING,
    DECISION_REQUEST_OPTIONS,
    DECISION_URL,
    VOCABULARY,
)
from gateway.session.phrases import (
    OWN_NAME,
    ends_task,
    in_simplified,
    is_stop,
    names_sglive,
    without_stop,
)
from playwright.async_api import Error as PlaywrightError

if TYPE_CHECKING:
    from gateway.session.speech import Heard

# About three Chinese or two English words of speech.
FIRST_WORDS_EVERY_S = 0.6
# Transcribing all of a long sentence again takes longer than FIRST_WORDS_EVERY_S, and a stop in it would be heard late.
FIRST_WORDS_LONGEST_S = 3.0
CORRECTION = re.compile(
    REVISION.pattern + r"|改到|换成|换到|\b(?:change|switch)\b", REVISION.flags
)
ADDRESSEE = rf"(?:{OWN_NAME}[,， ]*)?"
PAUSE = r"(?:先?(?:等等|等一下|停一下)|wait\b)[,，、 ]*"
OBJECTION = re.compile(
    rf"{ADDRESSEE}(?:它写错了|错了[,，、 ]*错了|"
    rf"{PAUSE}(?:不对|说错了|错了|(?:that(?:['’]s| is) )?(?:wrong|not right)))",
    re.IGNORECASE,
)
LEAD_IN = (
    r"(?:(?:(?<![a-z])(?:ok(?:ay)?|please|hey|so|now|no)(?![a-z])|"
    r"好[了的]?|行了?|可以了?|够了|不?对|不是|不(?=[,，、 ])|嗯|啊|哎|喂|诶|那)[,，、 ]*){0,3}"
)
REFUSAL = re.compile(
    rf"{LEAD_IN}(?:{OWN_NAME}[,， ]*{LEAD_IN})?(?:{PAUSE})?"
    r"(?:请?先?(?:不要|别)再?|(?:please )?(?:do not|don['’]?t) )"
    r"(.+?)(?: it)?(?: yet|了)?(?:[,，、 ]*(?:先?(?:等等|等一下|停一下)|wait\b))?",
    re.IGNORECASE,
)
REPLACEMENT = re.compile(
    r"改(?:成(?!功)|为|到)\s*\S+|换[成到]\s*\S+|而是\s*\S+|(?<=\S)\s+instead\b|\bi mean(?:t)?\s+\S+",
    re.IGNORECASE,
)
CHANGE_VERB = re.compile(r"\b(?:change|switch)\b", re.IGNORECASE)
CHANGE_TARGET = re.compile(r"\b(?:to|into|for|with)\s+\S+", re.IGNORECASE)
REPLACEMENT_VETO = re.compile(
    r"取消|算了|不用了|不要|(?<!特)别|不对|错了|停|等等|等一下"
    r"|\b(?:cancel|never ?mind|forget it|don['’]?t|do not|never|stop|wrong|wait)\b",
    re.IGNORECASE,
)
REPLACEMENT_LEAD = re.compile(
    rf"^(?:{OWN_NAME}|please|请|ok(?:ay)?|well|oh|嗯|好[了的]?|不好意思|抱歉)$",
    re.IGNORECASE,
)


def revisions(text: str) -> list[str]:
    return [
        part.rstrip(" .!?。！？")
        for part in sentences(in_simplified(text))
        if CORRECTION.search(part.rstrip(" ?？"))
        or OBJECTION.fullmatch(part.strip(" .!?。！？"))
    ]


def is_replacement(sentence: str) -> bool:
    """Whether a sentence states a positive replacement rather than an objection, stop, or side talk."""
    text = sentence.strip()
    if not text or text.endswith(("?", "？")) or is_stop(text):
        return False
    elif REPLACEMENT_VETO.search(text):
        return False
    else:
        body = text.rstrip(" .!?。！？")
    clauses = map(str.strip, re.split(r"[,，;；]", body))
    for clause in filter(None, clauses):
        change = CHANGE_VERB.search(clause) and CHANGE_TARGET.search(clause)
        if REPLACEMENT.search(clause) or change:
            return True
        elif REPLACEMENT_LEAD.fullmatch(clause) or CORRECTION.search(clause):
            continue
        else:
            return False
    return False


def record_transcript(speech: TaskSpeech, text: str) -> None:
    changes = revisions(text)
    speech.pending.append(text)
    speech.changed.set()
    speech.revised |= changes != revisions(speech.observed)
    speech.observed = ""
    quote = QUOTE.search(text)
    parts = sentences(in_simplified(text[: quote.start()] if quote else text))
    objections = [
        i
        for i, part in enumerate(parts)
        if OBJECTION.fullmatch(part.strip(" .!?。！？"))
    ]
    # A standalone objection has no replacement value to retain. It still vetoes a later send.
    for i in objections[-1:]:
        tail = parts[i + 1 :]
        veto = not tail or is_stop(tail[-1]) or REPLACEMENT_VETO.search(tail[-1])
        if quote or veto or not any(map(is_replacement, tail)):
            speech.refused = True
            return
        else:
            pass
    # Note (Zihao Wang): a retry after the model declined to submit can ask to pay anyway.
    for change in changes:
        # Note (Zihao Wang): a correction may end in a refusal, but a name before a comma can address somebody else.
        candidates = [change.strip()]
        parts = re.split(r"[,，;；]", change, maxsplit=1)
        if len(parts) == 2 and CORRECTION.search(parts[0]) and not QUOTE.search(change):
            candidates.append(parts[1].strip())
        else:
            pass
        if any(
            (refusal := REFUSAL.fullmatch(part))
            and (
                refusal[1] == "发"
                or (
                    (risk := RISKY.match(refusal[1]))
                    and not re.match(r"[a-zA-Z]", refusal[1][risk.end() :])
                )
            )
            for part in candidates
        ):
            speech.refused = True
            break
        else:
            pass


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

    def feed(
        self, speech: list[bytes], spoken_s: float, *, starting: bool = False
    ) -> None:
        if starting and self.task_speech() is not None:
            self.gateway.executor.may_act.user_speaks()
        else:
            pass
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

    async def hear(
        self, text: str, is_final: bool, *, voice_checked: bool = False
    ) -> None:
        gateway = self.gateway
        if gateway.hearing is None:
            return
        else:
            gateway.hearing.partial = text
            gateway.hearing.readings.add(text)
        if gateway.bar is not None and not is_final:
            shown = self.shown_text if text == self.heard_text else text
            await gateway.broadcast({"type": "speech_preview", "text": shown})
        else:
            pass
        if gateway.locked_task() is None or not gateway.may_go_on():
            return
        elif ends_task(text):
            self.hold(gateway.hearing, text)
        elif is_stop(text):
            return
        elif (speech := self.task_speech()) is not None:
            permission = gateway.executor.may_act
            changes = revisions(text)
            speech.waiting_for_words = bool(changes) and not self.settled_text
            permission.be_careful(permission.is_careful)
            # Note (Zihao Wang): a bystander's partial correction could change a click before the voice check.
            if (
                not voice_checked
                and gateway.speakers.task_voices
                and not names_sglive(text)
            ):
                return
            else:
                speech.preview = text if self.settled_text or changes else ""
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
            if speech.revised:
                speech.changed.set()
            else:
                pass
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
        elif self.task_speech() is not None:
            await self.hear(text, is_final=False)
        elif ends_task(text):
            self.hold(speech, text)
        elif is_stop(text):
            return
        else:
            await self.judge(text)

    async def judge(self, text: str) -> None:
        gateway = self.gateway
        speech = gateway.hearing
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
                **gateway.requests_said(),
            )
        except (httpx.HTTPError, ValueError, PlaywrightError):
            verdict = None
        verdict = without_stop(verdict)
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
