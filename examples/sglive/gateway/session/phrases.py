"""Spoken phrases that need no model: stop, yes, and dictation on and off."""

from __future__ import annotations

import re

from gateway.session.options import VOCABULARY

STOP_WORDS = re.compile(
    r"^\W*(?:(?:停|停下|停住|停止|别动|等等|等一下|stop|halt)\W*)+$|急停|停下来|(?a:\bstop (?:it|now)\b)",
    re.IGNORECASE,
)
# Note (Jiaxin Deng): "Okay, stop playing for me" reached the router, which let the game run on. These stop only as the whole
# last sentence, after an optional filler, so "Stop playing music" and "输入停一下" are still requests.
STOP_SENTENCE = re.compile(
    r"(?:(?:ok(?:ay)?|please|hey|so|now|no|好了?|不?对|不是|行了|可以了|够了|嗯|啊|哎|喂|诶|那|你)\W*)*"
    r"(?:stop(?: (?:playing|doing (?:that|it)|that|everything|the game)(?: for me)?)?"
    r"(?:[\s,，]+please)?|halt|停|停下|停止"
    r"|先?(?:别玩了|不要玩了|不玩了|别弄了|不要弄了|停一下)"
    r"|(?:你们|大家|两个人?|俩人?)*(?:全部?|都|快|赶紧|赶快|马上|立刻|立即|先)*(?:停|停下|停住|停止|停手|停一下)[吧啊呀]?"
    r"|住手|(?:别|不要)[点按]了)",
    re.IGNORECASE,
)
# Note (Jiaxin Deng): ASR can return "停" and "停一下" as "听" and "听一下". Only the whole utterance counts, because
# "打开第一首歌。听一下。" ends in a real request.
MISHEARD_STOP = re.compile(r"\W*(?:听(?:一下)?\W*)+")
YES_WORD = (
    r"(?:确认(?:发送)?|确定|是的|好的|ok(?:ay)?|yes(?:,? send it)?|confirm|go ahead)"
)
# note (Wilson Zheng): people say yes twice, as in "Yes. Go ahead."; any other word, or a comma at the end, still declines.
YES_WORDS = re.compile(
    rf"\s*{YES_WORD}(?:[\s，,。.!！]*{YES_WORD})*[\s。.!！]*", re.IGNORECASE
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
    return DICTATION_ON.match(text.replace("\u00a0", " "))


def needs_dictation_space(previous: str, text: str) -> bool:
    """Separate spoken English words, leaving numbers and punctuation-led fragments alone."""
    left = previous.rstrip("\"'”’)]").rsplit(maxsplit=1)
    right = text.split(maxsplit=1)
    if not left or not right:
        return False
    elif not re.search(r"[A-Za-z][.,!?;:]?$", left[-1]) or not re.match(
        r"[A-Za-z]", right[0]
    ):
        return False
    elif re.search(r"[/@_]|\w\.\w", left[-1]) or re.search(r"[/@_]", right[0]):
        return False
    elif left[-1].endswith("."):
        # note (Ivan Wang): A pause can split a filename or initials at the dot.
        return not (
            re.fullmatch(r"[A-Za-z]\.", left[-1])
            or (
                len(right) == 1
                and right[0].isalnum()
                and (len(left) == 1 or right[0].islower())
            )
        )
    else:
        return True


def only_vocabulary(text: str) -> bool:
    """True for a transcript that is only names from the vocabulary prompt, which the ASR model reads back for short noise."""
    terms = {term.strip().casefold() for term in VOCABULARY.split(",") if term.strip()}
    parts = [
        part.strip().casefold()
        for part in re.split(r"[,，、。.]+", text)
        if part.strip()
    ]
    return len(parts) >= 2 and all(part in terms for part in parts)


def is_stop(text: str) -> bool:
    """A stop command, as the whole text or its last sentence: "停。改搜 vLLM。" is a new request."""
    sentences = [
        part.strip() for part in re.split(r"(?<=[.!?。！？])\s*", text) if part.strip()
    ]
    return bool(MISHEARD_STOP.fullmatch(text)) or any(
        STOP_WORDS.search(sentence)
        or STOP_SENTENCE.fullmatch(sentence.rstrip(".!?。！？ "))
        for sentence in [text, *sentences[-1:]]
    )
