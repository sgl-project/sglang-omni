"""What a clean-up may change in a spoken request: it can leave words out, and nothing else."""

from __future__ import annotations

import re

# Wide on purpose: a request that only looks like one of these is planned as it was heard.
ENTERS_TEXT = re.compile(
    r"输入|键入|打字|[写填记搜查找发回说讲问叫贴改换加添]|告诉|通知|留言|评论|命名|标题|翻译|备注|内容|正文|主题|文[本字]|[栏框]"
    r"|\b(?:typ(?:e|ing)|writ(?:e|ing)|enter|input|fill|put|paste|dictate|jot|note|search|google|look|find|send|reply"
    r"|respond|answer|say|tell|ask|message|text|e-?mail|post|tweet|comment|name|rename|call|title|translate|draft"
    r"|schedule|create|add|set|change|replace|edit|memos?|notes?|remarks?|subject|body|field|box)\b",
    re.IGNORECASE,
)
HAN = r"\u3400-\u9fff"
# A Chinese character, or what stands between spaces and Chinese punctuation: "-5", "3.5%", "$20", '"Notes"' or "C:\a".
WORD = re.compile(
    rf"[{HAN}]|(?!\.+(?:[\s{HAN}]|$))[^\s{HAN}，。！？、；：…,!?;:][^\s{HAN}，。！？、；：…]*"
)
# Only plain words may go: a cut sign or digit would change a value or a name.
CAN_GO = re.compile(rf"[{HAN}]|[^\W\d_]+(?:'[^\W\d_]+)*")
# Without one of these a request can mean the opposite, so it goes only as a correction, such as "no wait" or "不对".
NEGATION = re.compile(
    r"[不别別没沒勿未无無负負]|\b(?:no|not|never|without|cannot|minus|negative|\w+n['\u2019]t)\b",
    re.IGNORECASE,
)
CORRECTION = re.compile(
    r"不(对)|不是?\s*[，,。]|\bno(?:\s+(wait|sorry|actually)\b|\s*[,.])", re.IGNORECASE
)


def spoken_words(text: str) -> list[tuple[int, str]]:
    """Where each word starts, and the word without the punctuation after it."""
    return [
        (word.start(), word[0].rstrip(",.!?;:").casefold().replace("\u2019", "'"))
        for word in WORD.finditer(text)
    ]


def without_cut_words(said: str, cleaned: str) -> str:
    """said without the words that cleaned leaves out, or said itself if cleaned differs in any other way."""
    words = spoken_words(said)
    wanted = [word for _, word in spoken_words(cleaned)]
    # Matched from the end, "the red, no, the blue one" keeps the later "the". The last words are never cut, because a
    # clean-up that drops a final "no, don't" would turn the request around.
    if not wanted or not words or words[-1][1] != wanted[-1]:
        return said
    kept: list[str] = []
    cut: set[int] = set()
    end = len(said)
    for start, word in reversed(words):
        if wanted and word == wanted[-1]:
            kept.append(said[start:end])
            wanted.pop()
        elif not CAN_GO.fullmatch(word):
            return said
        else:
            cut.add(start)
        end = start
    for negation in NEGATION.finditer(said):
        if negation.start() in cut:
            correction = CORRECTION.match(said, negation.start())
            if correction is None or (
                correction.lastindex
                and correction.start(correction.lastindex) not in cut
            ):
                return said
            else:
                pass
        else:
            pass
    if wanted or not cut:
        return said
    else:
        return "".join(reversed(kept)).strip()
