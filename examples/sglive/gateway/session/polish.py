"""What a clean-up may change in a spoken request: it can leave words out, and nothing else."""

from __future__ import annotations

import re

# Wide on purpose: a request that only looks like one of these is planned as it was heard.
ENTERS_TEXT = re.compile(
    r"输入|键入|打字|[写填记搜查找发回说讲问叫贴]|告诉|通知|留言|评论|命名|标题|翻译"
    r"|\b(?:typ(?:e|ing)|writ(?:e|ing)|enter|input|fill|put|paste|dictate|jot|note|search|google|look|find|send|reply"
    r"|respond|answer|say|tell|ask|message|text|e-?mail|post|tweet|comment|name|rename|call|title|translate|draft"
    r"|schedule|create|add|set)\b",
    re.IGNORECASE,
)
# A Chinese character, or a word of another script.
WORD = re.compile(
    r"[\u3400-\u9fff]|[^\W\u3400-\u9fff_]+(?:['\u2019][^\W\u3400-\u9fff_]+)*"
)


def without_cut_words(said: str, cleaned: str) -> str:
    """said without the words that cleaned leaves out, or said itself if cleaned differs in any other way."""
    words = list(WORD.finditer(said))
    wanted = [word[0].casefold() for word in WORD.finditer(cleaned)]
    # Matched from the end, "the red, no, the blue one" keeps the later "the". The last words are never cut, because a
    # clean-up that drops a final "no, don't" would turn the request around.
    if not wanted or not words or words[-1][0].casefold() != wanted[-1]:
        return said
    kept: list[str] = []
    end = len(said)
    for word in reversed(words):
        if wanted and word[0].casefold() == wanted[-1]:
            kept.append(said[word.start() : end])
            wanted.pop()
        else:
            pass
        end = word.start()
    return said if wanted else "".join(reversed(kept)).strip()
