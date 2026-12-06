# SPDX-License-Identifier: Apache-2.0
"""What of the thinker's text is spoken, and how.

* Tool calls are never spoken: only the text before the first <tool_call>.
* Markdown symbols and bracketed asides are dropped; the sound tags the talkers
  were trained on are kept whole ([laughter] [breath] [sigh] [cough]
  [quick_breath], <laughter>..</laughter>, <strong>..</strong>).
* While the thinker is still writing, anything that may still change is held
  back, so the spoken text only ever grows.
"""

from __future__ import annotations

import re

TOOL_CALL_OPEN = "<tool_call>"
POINT_TAGS = frozenset(
    {"[laughter]", "[breath]", "[sigh]", "[cough]", "[quick_breath]"}
)
SPAN_TAGS = frozenset({"laughter", "strong"})
MARKDOWN_MARKS = ("*", "#", "`")
SOUND_TAG_RE = re.compile(
    r"\[(?:laughter|breath|sigh|cough|quick_breath)\]|</?(?:laughter|strong)>"
)
CLOSING_BRACKETS = {"[": "]", "<": ">", "(": ")", "（": "）", "【": "】"}
MAX_TAG_CHARACTERS = 40
STRONG_END_PATTERN = re.compile(r"[，。！？、,.!?;；:：]")
SPOKEN_SYMBOLS = {"→": ", so ", "⇒": ", so ", "≥": " at least ", "≤": " at most "}


def speakable_text(text: str, final: bool) -> str:
    """The text before the first tool call; while streaming, a trailing prefix of the tool-call tag is held back."""
    tool_call_start = text.find(TOOL_CALL_OPEN)
    if tool_call_start >= 0:
        return text[:tool_call_start]
    elif final:
        return text
    else:
        for prefix_length in range(len(TOOL_CALL_OPEN) - 1, 0, -1):
            if text.endswith(TOOL_CALL_OPEN[:prefix_length]):
                return text[:-prefix_length]
            else:
                pass
        return text


def clean_for_speech(text: str, final: bool) -> str:
    """Drop markdown symbols and bracketed asides, keep the sound tags; the result only grows as text arrives.

    A bracket that does not close within MAX_TAG_CHARACTERS is not a tag or an aside, so its text is spoken, and one that may still close is held back. A strong span closes at the next punctuation mark, and open spans close when final.
    """
    pieces: list[str] = []
    open_spans: list[str] = []
    remaining = text

    def emit_tag(tag: str) -> None:
        span_match = re.fullmatch(r"<(/?)([a-z_\-]+)>", tag)
        if tag in POINT_TAGS:
            pieces.append(tag)
        elif span_match is None or span_match.group(2) not in SPAN_TAGS:
            pass
        elif not span_match.group(1) and span_match.group(2) not in open_spans:
            open_spans.append(span_match.group(2))
            pieces.append(tag)
        elif span_match.group(1) and span_match.group(2) in open_spans:
            open_spans.remove(span_match.group(2))
            pieces.append(tag)
        else:
            pass

    def emit_text(value: str) -> None:
        for symbol, spoken in SPOKEN_SYMBOLS.items():
            value = value.replace(symbol, spoken)
        strong_end = (
            STRONG_END_PATTERN.search(value) if "strong" in open_spans else None
        )
        if strong_end is not None:
            pieces.append(value[: strong_end.start()])
            pieces.append("</strong>")
            open_spans.remove("strong")
            value = value[strong_end.start() :]
        else:
            pass
        pieces.append(value)

    while remaining:
        positions = [
            position
            for position in (
                remaining.find(mark) for mark in [*CLOSING_BRACKETS, *MARKDOWN_MARKS]
            )
            if position >= 0
        ]
        if not positions:
            emit_text(remaining)
            remaining = ""
            break
        else:
            pass
        next_mark = min(positions)
        emit_text(remaining[:next_mark])
        remaining = remaining[next_mark:]
        bracket = remaining[0]
        if bracket in MARKDOWN_MARKS:
            remaining = remaining[1:]
            continue
        else:
            pass
        close_index = remaining.find(CLOSING_BRACKETS[bracket], 1)
        if 0 <= close_index <= MAX_TAG_CHARACTERS:
            tag, remaining = remaining[: close_index + 1], remaining[close_index + 1 :]
            if bracket in "[<":
                emit_tag(tag)
            else:
                pass
        elif close_index > MAX_TAG_CHARACTERS or len(remaining) > MAX_TAG_CHARACTERS:
            # Not a tag: speak what follows the bracket.
            remaining = remaining[1:]
        else:
            # The bracket may still close: hold it back.
            break
    if final:
        emit_text(re.sub(r"[\[<(（【].*$", "", remaining))
        pieces.extend(f"</{name}>" for name in reversed(open_spans))
    else:
        pass
    return "".join(pieces)


def spoken_text(text: str, final: bool) -> str:
    """The thinker text as the talker should say it."""
    return clean_for_speech(speakable_text(text, final), final).lstrip()


def strip_sound_tags(text: str) -> str:
    """Display text: the reply without sound tags."""
    return SOUND_TAG_RE.sub("", text)


def trim_said(text: str) -> str:
    """Move a cut back to a word boundary, so an English word is never cut in the middle."""
    if text and text[-1].isascii() and text[-1].isalnum():
        end = len(text)
        while end > 0 and text[end - 1].isascii() and text[end - 1].isalnum():
            end -= 1
        return text[:end].rstrip()
    else:
        return text


def clean_cut(text: str) -> str:
    """A cut reply with no tag left open at the cut: a partial opening tag is dropped and an open span is closed."""
    last_open = text.rfind("<")
    if last_open > text.rfind(">"):
        text = text[:last_open]
    else:
        pass
    for tag in ("strong", "laughter"):
        if text.count(f"<{tag}>") > text.count(f"</{tag}>"):
            text += f"</{tag}>"
        else:
            pass
    return text.rstrip()
