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
OBJECTION_SIMPLIFIED = str.maketrans(
    "沒錯說這還萬會該應擊刪買購機佈單載許準傳裝張貼亂隨結週轉賬帳過並暫時實郵訊覆復評論條類級識區離處別點發對換為",
    "没错说这还万会该应击删买购机布单载许准传装张贴乱随结周转账账过并暂时实邮讯复复评论条类级识区离处别点发对换为",
)
TRAILING_OBJECTION = re.compile(
    rf"{ADDRESSEE}(?:{PAUSE})?(?:它写错了|错了(?:[,，、 ]*错了)?|不对|说错了|不是(?:这个|那个)?|不|"
    r"(?:that(?:['’]s| is) )?(?:wrong|not right)|not that(?: one)?|no)",
    re.IGNORECASE,
)
TRAILING_IMPERATIVE_REFUSAL = re.compile(
    rf"^(?:{OWN_NAME}[,， ]*)?(?:{PAUSE})?"
    r"(?:(?:请?先?(?:不要|别)再?|不)[改换]了?"
    r"|请?先?(?:不要|别)"
    r"|(?:please\s+)?(?:do not|don['’]?t|never)(?:\s+(?:change|switch)(?:\s+(?:it|that))?)?)$",
    re.IGNORECASE,
)
TRAILING_NEGATION_ONLY = re.compile(
    rf"^(?:{OWN_NAME}[,， ]*)?(?:{PAUSE})?"
    r"(?:(?:no[,， ]+)?not\s+\S+(?:\s+\S+)*|(?:不[,， ]+)?不是\S*)$",
    re.IGNORECASE,
)
TRAILING_VETO_MARKER = re.compile(
    r"不对|说错了|错了|不是这个|不是那个|停|等等|等一下"
    r"|\b(?:wrong|not right|not that(?: one)?|stop|halt|wait)\b",
    re.IGNORECASE,
)
REPLACEMENT = re.compile(
    r"而是\s*\S+|改(?:成(?!功)|为|到)\s*\S+|换[成到]\s*\S+"
    r"|^[^\w$€£¥,.;:!?]*[\w$€£¥][^,;!?\n]*?\binstead\b"
    r"|\bi mean(?:t)?\s+(?!(?:it|that|this|really|seriously|honestly)\b[\s.!?]*$)\S+",
    re.IGNORECASE,
)
CHANGE_SWITCH_VERB = re.compile(r"\b(?:change|switch)\b", re.IGNORECASE)
CHANGE_TARGET_PREPOSITION = re.compile(r"\b(?:to|into|for|with)\s+\S+", re.IGNORECASE)
CONTRAST_REPLACEMENT = re.compile(r"^不是[^,，;；.!?。！？]+?而是(\s*\S+.*)$")
REPLACEMENT_LEAD = re.compile(
    rf"^(?:{OWN_NAME}|(?:please|请|ok(?:ay)?|well|oh|嗯|好[了的]?|不好意思|抱歉))$",
    re.IGNORECASE,
)
TRAILING_LEAD_PREFIX = re.compile(
    rf"^(?:(?:{OWN_NAME}|please|请|ok(?:ay)?|well|oh|嗯|好[了的]?|不好意思|抱歉)[\s,，、]+)+",
    re.IGNORECASE,
)
REPLACEMENT_BLOCKER = re.compile(
    r"(?<![特类级性分识区差告离辨甄])别(?![的人家处])"
    r"|不(?:要|用|必|能|可|想|应|该|改|换|是|行|对|会|准|许)|没(?:有)?"
    r"|说错了|错了|不是这个|不是那个|停|等等|等一下"
    r"|\b(?:[a-z]+n['’]t|do not|did not|will not|can not|cannot"
    r"|should not|could not|would not|does not|is not|are not"
    r"|was not|were not|has not|have not|never|not|no|nothing"
    r"|stop|halt|wait|wrong|not right)\b",
    re.IGNORECASE,
)
REPLACEMENT_CANCEL = re.compile(
    r"取消|算了|不用了|不做了|不发了|不要了|\b(?:cancel|never ?mind|forget it)\b",
    re.IGNORECASE,
)
UNBOUNDED_SINGLE_QUOTE = re.compile(r"(?<![a-zA-Z])'|'(?![a-zA-Z])")
REFUSAL_LEAD = re.compile(
    r"^(?:(?:but|and|just|still|also|or|so|please|then|you|actually)\b[\s,，、]*"
    r"|(?:no\b|不)[\s,，、]+"
    r"|(?:但(?:是)?|不过|而且|并(?:且)?|可是|只是|还是|千万|暂时|其实|先|就|也|你)[\s,，、]*)+",
    re.IGNORECASE,
)
REFUSAL_PREFIX = re.compile(
    rf"^(?:{OWN_NAME}[,， ]*)?(?:{PAUSE})?"
    r"(?:请?先?(?:不要|别)再?|(?:please\s+)?(?:do not|don['’]?t|never)\s+)(.+)$",
    re.IGNORECASE,
)
ACTION_REFUSAL_VERB = re.compile(
    r"^(?:(?:直接|马上|立刻|急着|随便|乱|先|再)*"
    r"(?:(?:点|点击|按)?(?:发送|传送|送出|提交|支付|付款|购买|下单|转账|删除|卸载|解除安装|关机|发布|发帖|发表|张贴|退出应用|结束应用)"
    r"|发(?:出去|送|过去|给|了|邮件|消息|信息|讯息|回复|评论|短信|这条|这个|那个|$)"
    r"|(?:点|按)(?:了|$)"
    r"|点(?:击|选)?(?:那个|这个)?(?:发送|提交|支付|付款|确认|删除))"
    r"|(?:(?:actually|just|really|ever)\s+)*"
    r"(?:(?:click|press|tap|hit)\s+(?:the\s+|that\s+)?(?:send|submit|pay|purchase|buy|checkout|delete|remove|confirm|post|publish|it|that|button)\b"
    r"|(?:send|submit|pay|purchase|buy|checkout|delete|remove|uninstall|shut ?down|post|publish|do (?:it|that))\b))",
    re.IGNORECASE,
)


def normalize_objection_text(text: str) -> str:
    return in_simplified(text).translate(OBJECTION_SIMPLIFIED)


def strip_trailing_leads(text: str) -> str:
    trimmed = text.strip()
    while True:
        updated = REFUSAL_LEAD.sub("", TRAILING_LEAD_PREFIX.sub("", trimmed)).strip()
        if updated == trimmed:
            return trimmed
        else:
            trimmed = updated


def has_replacement_pattern(clause: str) -> bool:
    if REPLACEMENT.search(clause):
        return True
    else:
        verb = CHANGE_SWITCH_VERB.search(clause)
    return bool(verb and CHANGE_TARGET_PREPOSITION.search(clause, verb.end()))


def is_positive_replacement_clause(clause: str) -> bool:
    contrast = CONTRAST_REPLACEMENT.fullmatch(clause)
    if contrast:
        return not REPLACEMENT_BLOCKER.search(contrast[1])
    else:
        return bool(
            has_replacement_pattern(clause) and not REPLACEMENT_BLOCKER.search(clause)
        )


def has_action_refusal(sentence: str) -> bool:
    body = normalize_objection_text(sentence).strip(" .!?。！？")
    for clause in re.split(r"[,，;；]", body):
        trimmed = strip_trailing_leads(clause)
        refusal = REFUSAL_PREFIX.fullmatch(trimmed)
        if refusal:
            action = refusal[1].strip()
            risk = RISKY.match(action)
            if (
                risk and not re.match(r"[a-zA-Z]", action[risk.end() :])
            ) or ACTION_REFUSAL_VERB.match(action):
                return True
            else:
                pass
        else:
            pass
    return False


def is_trailing_objection(clause: str) -> bool:
    trimmed = strip_trailing_leads(clause)
    return bool(TRAILING_OBJECTION.fullmatch(trimmed))


def is_trailing_imperative_refusal(clause: str) -> bool:
    trimmed = strip_trailing_leads(clause)
    return bool(TRAILING_IMPERATIVE_REFUSAL.fullmatch(trimmed))


def is_trailing_negation(clause: str) -> bool:
    trimmed = strip_trailing_leads(clause)
    return bool(TRAILING_NEGATION_ONLY.fullmatch(trimmed))


def is_trailing_veto_clause(clause: str) -> bool:
    return (
        is_trailing_objection(clause)
        or is_trailing_imperative_refusal(clause)
        or is_trailing_negation(clause)
    )


def is_trailing_lead_clause(clause: str) -> bool:
    stripped = clause.strip()
    return bool(
        REPLACEMENT_LEAD.fullmatch(stripped) or REFUSAL_LEAD.fullmatch(stripped)
    )


def is_trailing_veto(sentence: str) -> bool:
    normalized = normalize_objection_text(sentence).strip()
    body = normalized.strip(" .!?。！？")
    if not body:
        return True
    elif is_replacement(normalized):
        return False
    else:
        clauses = [
            clause.strip() for clause in re.split(r"[,，;；]", body) if clause.strip()
        ]
    return (
        is_stop(normalized)
        or bool(REPLACEMENT_CANCEL.search(body))
        or has_action_refusal(body)
        or bool(TRAILING_VETO_MARKER.search(body))
        or is_trailing_veto_clause(body)
        or (
            bool(clauses)
            and any(map(is_trailing_veto_clause, clauses))
            and all(
                is_trailing_veto_clause(clause) or is_trailing_lead_clause(clause)
                for clause in clauses
            )
        )
        or (has_replacement_pattern(body) and bool(REPLACEMENT_BLOCKER.search(body)))
    )


def is_replacement(sentence: str) -> bool:
    """Whether a sentence states a positive replacement rather than an objection, refusal, question or side talk."""
    text = normalize_objection_text(sentence).strip()
    if (
        not text
        or text.endswith(("?", "？"))
        or QUOTE.search(text)
        or UNBOUNDED_SINGLE_QUOTE.search(text)
    ):
        return False
    else:
        body = text.rstrip(" .!?。！？")
    if REPLACEMENT_CANCEL.search(body) or has_action_refusal(body):
        return False
    else:
        clauses = [
            clause.strip() for clause in re.split(r"[,，;；]", body) if clause.strip()
        ]
    positive_indices = [
        index
        for index, clause in enumerate(clauses)
        if is_positive_replacement_clause(clause)
    ]
    if not positive_indices:
        return False
    else:
        first_positive = positive_indices[0]
    if any(
        not (REPLACEMENT_LEAD.fullmatch(lead) or CORRECTION.search(lead))
        for lead in clauses[:first_positive]
    ):
        return False
    elif any(
        is_stop(after)
        or is_trailing_objection(after)
        or is_trailing_imperative_refusal(after)
        or TRAILING_VETO_MARKER.search(after)
        or (has_replacement_pattern(after) and bool(REPLACEMENT_BLOCKER.search(after)))
        for after in clauses[first_positive + 1 :]
    ):
        return False
    else:
        return True


def extract_revisions(utterance_sentences: list[str]) -> list[str]:
    return [
        part.rstrip(" .!?。！？")
        for part in utterance_sentences
        if CORRECTION.search(part.rstrip(" ?？"))
        or OBJECTION.fullmatch(part.strip(" .!?。！？"))
    ]


def revisions(text: str) -> list[str]:
    return extract_revisions(sentences(in_simplified(text)))


def record_transcript(speech: TaskSpeech, text: str) -> None:
    utterance_sentences = sentences(in_simplified(text))
    changes = extract_revisions(utterance_sentences)
    speech.pending.append(text)
    speech.changed.set()
    speech.revised |= changes != revisions(speech.observed)
    speech.observed = ""
    objections = [
        index
        for index, part in enumerate(utterance_sentences)
        if OBJECTION.fullmatch(part.strip(" .!?。！？"))
    ]
    # A standalone objection has no replacement value to retain. It still vetoes a later send.
    if objections:
        if UNBOUNDED_SINGLE_QUOTE.search(text) or any(
            REPLACEMENT_CANCEL.search(normalize_objection_text(part))
            or has_action_refusal(part)
            for part in utterance_sentences
        ):
            speech.refused = True
            return
        else:
            tail = utterance_sentences[objections[-1] + 1 :]
        vetoes = [index for index, part in enumerate(tail) if is_trailing_veto(part)]
        replacement_window = tail[vetoes[-1] + 1 :] if vetoes else tail
        if not any(map(is_replacement, replacement_window)):
            speech.refused = True
            return
        else:
            pass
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
