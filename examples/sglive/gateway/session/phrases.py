"""Spoken phrases that need no model: stop, yes, and dictation on and off."""

from __future__ import annotations

import re

from gateway.executor.options import VOICE_STOPS
from gateway.session.options import VOCABULARY

# A recognizer, or a user who reads Traditional Chinese, writes these phrases in the other script. One character stands for
# one, so that offsets in the copy still index the original.
TO_SIMPLIFIED = str.maketrans(
    "來別動點聽開進結關閉記筆寫錄謝請幫現煩畢確認發換個務對夠趕緊馬兩們倆誒唄銷輸車選餵録繼續剛顯為麼內給著裡裏",
    "来别动点听开进结关闭记笔写录谢请帮现烦毕确认发换个务对够赶紧马两们俩诶呗销输车选喂录继续刚显为么内给着里里",
)


def norm(text: str) -> str:
    return re.sub(r"[\W_]+", "", text).lower()


def in_simplified(text: str) -> str:
    """A copy to match the phrases of this module on. What is typed or sent to a model stays as it was said."""
    return text.translate(TO_SIMPLIFIED)


OWN_NAME = r"(?:s\.?[ \t]*g\.?[ \t]*live(?![a-z0-9_])|小助手)"
OWN_NAMES = "SGLive or 小助手"
CALLED_FIRST = re.compile(rf"^\s*{OWN_NAME}[\s,，:：!！、.。]*", re.IGNORECASE)
# 急停, 停下来 and "stop it|now" stop like the other words, only as the whole last sentence: "不要停下来，继续玩", "让音乐停下来"
# and "Don't stop now" are no stop here.
STOP_WORDS = re.compile(
    r"^\W*(?:(?:急?停|停下来?|停住|停止|别动|等等|等一下|stop(?: it| now)?|halt)\W*)+$",
    re.IGNORECASE,
)
# Note (Jiaxin Deng): "Okay, stop playing for me" reached the router, which let the game run on. These stop only as the whole
# last sentence, after an optional filler, so "Stop playing music" and "输入停一下" are still requests.
STOP_FILLER = r"(?:ok(?:ay)?|please|请|hey|so|now|no|wait|好[了的]?|不?对|不是|行了|可以了|够了|嗯|啊|哎|喂|诶|那|你)"
STOP_SENTENCE = re.compile(
    rf"(?:{STOP_FILLER}\W*)*"
    r"(?:stop(?: (?:playing|doing (?:that|it)|that|it(?: now)?|now|everything|the game)(?: for me)?)?"
    r"(?:[\s,，]+please)?|halt|停|停下|停止"
    r"|先?(?:别玩了|不要玩了|不玩了|别弄了|不要弄了|停一下)"
    r"|(?:你们|大家|两个人?|俩人?)*(?:全部?|都|快|紧?急|赶紧|赶快|马上|立刻|立即|先)*(?:停|停下来?|停住|停止|停手|停一下)[吧啊呀]?"
    r"|住手|(?:别|不要)[点按发]了)",
    re.IGNORECASE,
)
# Said alone, these pause a task inside Voxt like the words above. Elsewhere they can be a request: "打开视频。暂停。".
PAUSED = re.compile(
    rf"(?:{STOP_FILLER}\W*)*(?:(?:先|快)?暂停(?:一下)?[吧啊呀]?\W*|pause(?: it| now)?\W*"
    r"|(?:停止|停下|取消|暂停)(?:这个|当前)?任务[吧啊呀]?\W*|(?:stop|cancel|pause) (?:the|this) task\W*)+",
    re.IGNORECASE,
)
# These do so too, but to a question of SGLive they can be the answer.
CALLED_OFF = re.compile(
    rf"(?:{STOP_FILLER}\W*)*(?:(?:算了|不用了)[吧啊呀]?\W*)+", re.IGNORECASE
)
# These begin a correction ("等等，改搜 vLLM") or forbid one step ("别发了"), so alone they do not pause a task inside Voxt.
NOT_ALONE = re.compile(r"\W*(?:(?:等等|等一下|(?:别|不要)[点按发]了)\W*)+")
# Note (Jiaxin Deng): ASR can return "停" and "停一下" as "听" and "听一下". Only the whole utterance counts, because
# "打开第一首歌。听一下。" ends in a real request.
MISHEARD_STOP = re.compile(r"\W*(?:听(?:一下)?\W*)+")
MIC_CHECK = re.compile(
    r"\s*(?:(?P<name>s\.?[ \t]*g\.?[ \t]*live|小助手)[\s,，、。.!！:：]*)?"
    r"(?:(?P<chinese>你?(?:还?在|(?:能|可以)?听得?[到见]"
    r"(?:我(?:说话|讲话|的声音)?了?|(?P<followup>了))?)吗)"
    r"|can you hear (?:me|my voice)|is my mic(?:rophone)? working|are you (?:still )?there)[\s?？。.!！]*",
    re.IGNORECASE,
)
YES_WORD = (
    r"(?:确认(?:发送)?|确定|是的|好的|ok(?:ay)?|yes(?:,? send it)?|confirm|go ahead)"
)
# note (Wilson Zheng): people say yes twice, as in "Yes. Go ahead."; any other word, or a comma at the end, still declines.
YES_WORDS = re.compile(
    rf"\s*{YES_WORD}(?:[\s，,。.!！]*{YES_WORD})*[\s。.!！]*", re.IGNORECASE
)
# Note (Jiaxin Deng): ASR writes the question "都确认？" as "都确认。", so short words like these approve nothing.
APPROVES_ALL = re.compile(
    r"[\s，,。.!！]*(?:(?:好的?|嗯|行|可以|请|ok(?:ay)?|yes)[\s，,。.!！]*)?(?:(?:后面|接下来|之后|以后|剩下)的?[\s，,。.!！]*)?"
    r"(?:我(?:都|全部|全都)(?:确认|批准|允许|同意)|我(?:确认|批准|允许|同意)(?:一切|全部|所有)(?:操作)?"
    r"|(?:都)?(?:不用|不要|别)(?:再?问我|再(?:找|让|跟)我确认)"
    r"|I (?:approve|confirm) (?:all|everything)(?: of (?:it|them))?|(?:do not|don['’]t) ask(?: me)?(?: again)?)"
    r"(?:了|吧|啦)*[\s，,。.!！]*",
    re.IGNORECASE,
)
QUESTION_FILLER = re.compile(
    r"[\s，,。.!！？?；;:：]*(?:(?:嗯+|呃+|啊+|那个|uh+|um+|hmm+)[\s，,。.!！？?；;:：]*)+",
    re.IGNORECASE,
)
QUESTION_REPLACEMENT = re.compile(
    r"^\s*(?:(?P<task_switch>换(?:个|一个)任务|new\s+task)(?=\s*(?:[，,。.!！:：;；]|$))"
    r"|算了(?:吧)?|never\s*mind\b)[\s，,。.!！:：;；]*(?P<request>.*)$",
    re.IGNORECASE | re.DOTALL,
)
DICTATION_NAMES = r"(?:记笔记|做笔记|听写|口述|记录)(?:模式)?"
# A sentence with one of these that is not one of the exact phrases below goes to the router model, so a new wording does
# not need a new pattern. 记录 is left out: it is too common in ordinary text.
DICTATION_MENTION = re.compile(
    r"\bdictat(?:ion|ing)\b|记笔记|做笔记|听写|口述", re.IGNORECASE | re.ASCII
)
DICTATION_SPACE = r"[^\S\r\n]+"
DICTATION_PAUSE = r"[ \t,，]+"
# Spoken particles and thanks around a Chinese command are not dictated text: 开始听写吧, 结束听写，谢谢。
DICTATION_PARTICLES = r"(?:吧|啊|呀|哇|啦|嘛|哦|呗)"
DICTATION_THANKS = r"(?:谢谢|多谢|感谢|谢了|谢啦)"
DICTATION_LEAD_WORDS = r"(?:hey|ok(?:ay)?|please|now|can you|could you|let['’]s)"
DICTATION_TAIL_WORDS = r"(?:now|please|thanks|thank[ \t]+you)"
# note (CruxZhou): After a separator, a dot can start a word or number such as .NET or .5.
DICTATION_START_PUNCTUATION = r"(?!(?<=[^\w.])\.[A-Za-z0-9_])[，,。.!！:：;；]"
DICTATION_SEPARATOR: str = r"""[^\w"'“”‘’「」『』]"""
# An English phrase counts only as a sentence of its own, so "Start dictation is the first button" and "press the button
# to stop dictation" stay ordinary text. Comma-separated courtesies are only stripped at a sentence end so opening
# dictated words like "please, don't forget." stay intact.
DICTATION_ON = re.compile(
    rf"^{DICTATION_SEPARATOR}*(?:(?:请|帮我|我要|现在)*(?:开始|进入){DICTATION_NAMES}"
    rf"(?:{DICTATION_PARTICLES}(?={DICTATION_SEPARATOR}|$))?"
    rf"(?:(?:\s|{DICTATION_START_PUNCTUATION})*{DICTATION_THANKS}(?:{DICTATION_PARTICLES})?(?={DICTATION_SEPARATOR}*$))?"
    rf"(?:\s|{DICTATION_START_PUNCTUATION})*"
    rf"|(?:{DICTATION_LEAD_WORDS}{DICTATION_SEPARATOR}+)*"
    rf"(?:(?:start|begin|enter|turn on|enable){DICTATION_SPACE}(?:the{DICTATION_SPACE})?dictation(?:{DICTATION_SPACE}mode)?|(?:start|begin){DICTATION_SPACE}dictating"
    rf"|dictation(?:{DICTATION_SPACE}mode)?{DICTATION_SPACE}on)"
    rf"(?!(?:{DICTATION_PAUSE}{DICTATION_TAIL_WORDS}){{1,3}}[ \t.。!！]*[?？])"
    rf"(?:[ \t]+{DICTATION_TAIL_WORDS}(?!\.[A-Za-z0-9_])){{0,2}}"
    rf"(?:(?:{DICTATION_PAUSE}{DICTATION_TAIL_WORDS}){{1,3}}(?=[ \t]*(?:\.(?![A-Za-z0-9_])|[。!！:：;；\r\n]|$))"
    rf"|(?=[ \t]*(?:\.(?![A-Za-z0-9_])|[，,。!！:：;；\r\n]|$)))"
    rf"(?:(?:[ \t]|{DICTATION_START_PUNCTUATION})+{DICTATION_TAIL_WORDS}"
    rf"(?:{DICTATION_PAUSE}{DICTATION_TAIL_WORDS}){{0,2}}[ \t.。!！]*$"
    rf"|(?:\s|{DICTATION_START_PUNCTUATION})*))(.*)$",
    re.DOTALL | re.IGNORECASE,
)
DICTATION_OFF = re.compile(
    r"""(?:(?:^|(?<=[，,。.!！?？:：;；、…”’」』"'\n]))\s*|[ \t\u3000]+)"""
    r"(?:(?:请你?|麻烦你?|帮我|我要|现在|那就|好[的了]?|嗯)[ \t,，]*){0,4}"
    rf"(?:(?:结束|退出|停止|关闭){DICTATION_NAMES}|(?:听写|笔记)(?:结束|完毕))"
    rf"(?:{DICTATION_PARTICLES})?"
    rf"(?:{DICTATION_SEPARATOR}*{DICTATION_THANKS}(?:{DICTATION_PARTICLES})?)?"
    r"""[^\w?？"'“”‘’「」『』]*$"""
    r"""|(?:^|(?<=[，,。.!！?？:：;；…\n])|(?<=[。.!！?？…]["'”’」』]))\s*"""
    rf"(?:(?<!\.){DICTATION_LEAD_WORDS}{DICTATION_PAUSE}){{0,3}}"
    rf"(?:(?:stop|end|finish|exit|leave|turn off|disable){DICTATION_SPACE}(?:the{DICTATION_SPACE})?dictation(?:{DICTATION_SPACE}mode)?|(?:stop|end|finish){DICTATION_SPACE}dictating"
    rf"|dictation(?:{DICTATION_SPACE}mode)?{DICTATION_SPACE}off"
    rf"|(?:i['’]m{DICTATION_SPACE}|i{DICTATION_SPACE}am{DICTATION_SPACE})?done{DICTATION_SPACE}(?:dictating|with{DICTATION_SPACE}(?:the{DICTATION_SPACE})?dictation))"
    rf"""(?:[ \t,，.。!！]+{DICTATION_TAIL_WORDS}){{0,3}}[^\w?？"'“”‘’「」『』]*$""",
    re.IGNORECASE,
)


def match_dictation_start(text: str) -> re.Match[str] | None:
    """Match on a copy whose character offsets still index the original text."""
    return DICTATION_ON.match(in_simplified(text).replace("\u00a0", " "))


def only_vocabulary(text: str) -> bool:
    """True for a transcript that is only names from the vocabulary prompt, which the ASR model reads back for short noise."""
    text = re.sub(r"^\s*Keywords\s*[:：]\s*", "", text, flags=re.IGNORECASE)
    terms = {term.strip().casefold() for term in VOCABULARY.split(",") if term.strip()}
    parts = [
        part.strip().casefold()
        for part in re.split(r"[,，、。.]+", text)
        if part.strip()
    ]
    return len(parts) >= 2 and all(part in terms for part in parts)


def split_last_sentence(text: str) -> tuple[str, str]:
    """What was said before the last sentence, empty for a single one, and the last sentence."""
    starts = [
        match.end() for match in re.finditer(r"[.!?。！？](?!\d)\s*(?=.*\w)", text)
    ]
    cut = starts[-1] if starts else 0
    return text[:cut].strip(), text[cut:].strip()


def names_sglive(text: str) -> bool:
    return bool(re.search(OWN_NAME, in_simplified(text), re.IGNORECASE))


def is_called_first(text: str) -> bool:
    """Whether the words begin with the name as a call, "SGLive，到哪了？", and not as in "SGLive 挺好用的"."""
    called = CALLED_FIRST.match(in_simplified(text))
    return bool(called) and called[0].strip()[-1] in ",，:：!！、.。"


def is_stop(text: str) -> bool:
    """A stop command, as the whole text or its last sentence: "停。改搜 vLLM。" is a new request."""
    text = in_simplified(text)
    parts = re.split(r"(?<=[.!?。！？])\s*", text)
    sentences = [text, *[part.strip() for part in parts if part.strip()][-1:]]
    # Note (Jiaxin Deng): the model took "Lunch is in the fridge. SGLive, stop." for side talk as a whole.
    for name in [*re.finditer(OWN_NAME, text, re.IGNORECASE)][-1:]:
        lead = re.split(r"[^\w\s']", text[: name.start()])[-1]
        sentences.append(f"{lead} {text[name.end() :]}".strip(" ,，.。!！、:："))
    return bool(MISHEARD_STOP.fullmatch(text)) or any(map(says_stop, sentences))


def ends_task(text: str) -> bool:
    return VOICE_STOPS and is_stop(text)


def is_only_pause(text: str, *, is_asked: bool = False) -> bool:
    """Whether all that was said asks to pause the task, which is all that words can do to it inside Voxt: "停下", "暂停",
    "取消任务", but not "让音乐停下来" or "停。改搜 vLLM。". To a question, "不用了" is an answer.
    """
    text = re.sub(OWN_NAME, "", in_simplified(text), flags=re.IGNORECASE)
    parts = [
        part.strip() for part in re.split(r"[,，、.!?。！？;；]", text) if part.strip()
    ]
    pauses = [
        part
        for part in parts
        if says_stop(part)
        or PAUSED.fullmatch(part)
        or (CALLED_OFF.fullmatch(part) and not is_asked)
    ]
    # Qwen3-ASR often writes a short "停" as "听" (#5612), which can also answer a question of SGLive.
    if MISHEARD_STOP.fullmatch(text):
        return not is_asked
    return any(not NOT_ALONE.fullmatch(part) for part in pauses) and all(
        part in pauses or re.fullmatch(rf"(?:{STOP_FILLER}\s*)+", part, re.IGNORECASE)
        for part in parts
    )


def without_stop(verdict: str | None) -> str | None:
    """Where words do not stop a task, a stop such as "别发了" still keeps back a step that sends, deletes or pays."""
    return "unsure" if verdict == "stop" and not VOICE_STOPS else verdict


def says_stop(sentence: str) -> bool:
    """Whether a sentence, or every part of it between commas, is a stop: "先停一下，别点了"."""
    sentence = sentence.rstrip(".!?。！？ ")
    return any(
        all(STOP_WORDS.search(part) or STOP_SENTENCE.fullmatch(part) for part in parts)
        for parts in ([sentence], re.split(r"[,，、]\s*", sentence))
    )


RESUME_PREVIOUS_TASK = re.compile(
    r"(?:resume (?:the )?(?:previous|original) task|continue (?:the )?(?:previous|original) task|"
    r"继续(?:原来|之前|刚才)的任务|继续原任务)[.!?。！？ ]*",
    re.IGNORECASE,
)

# What goes on with a task that the user paused. Only then is it read so.
CONTINUES = re.compile(
    rf"(?!.*[?？]\s*$)\W*(?:{OWN_NAME}\W*)?(?:(?:好[了的]?|嗯|可以了?|行了?|那|ok(?:ay)?|please|请|你)\W*)*"
    r"(?:(?:继续|恢复|接着)(?:吧|做|弄|执行|来|干|任务|(?:做|执行)?(?:原来|之前|刚才|这个)的?任务)*(?:吧|了|啊|呀)?"
    r"|(?:continue|resume|go on|carry on|keep going)(?: (?:the|this|that|previous|original|it|with|task|please)\b)*)\W*",
    re.IGNORECASE,
)

# Note (rickymao-apple): a bare no cancels only in response to the recovery question.
RESUME_NO_WORDS = re.compile(
    r"\s*(?:no(?: thanks)?|don't resume|do not resume|不|不要|不用|不必|不继续|否|不用了)[\s。.!！]*",
    re.IGNORECASE,
)
RESUME_YES_WORDS = re.compile(
    r"\s*(?:yes,? (?:continue|resume)|是|好|继续)[\s。.!！]*", re.IGNORECASE
)


def resume_answer(text: str) -> bool | None:
    text = in_simplified(text.strip())
    if (
        RESUME_PREVIOUS_TASK.fullmatch(text)
        or YES_WORDS.fullmatch(text)
        or RESUME_YES_WORDS.fullmatch(text)
    ):
        return True
    elif RESUME_NO_WORDS.fullmatch(text):
        return False
    else:
        return None
