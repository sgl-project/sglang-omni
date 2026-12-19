# SPDX-License-Identifier: Apache-2.0
"""Text normalization, annotation tags and tokenization for Irodori-TTS v5."""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path

from transformers import AutoTokenizer

SIMPLE_REPLACEMENTS = {
    "\t": " ",
    "[n]": "",
    "\u3000": " ",
    "？": "?",
    "！": "!",
    "♥": "♡",
    "●": "○",
    "◯": "○",
    "〇": "○",
}
PATTERN_REPLACEMENTS = (
    (re.compile(r"[▼♀♂《》≪≫①②③④⑤⑥]"), ""),
    (re.compile(r"[\u02d7\u2010-\u2012\u2043\u2212]"), "-"),
    (re.compile(r"[\u2015\u2e3a\u2e3b]"), "—"),
    (re.compile(r"[\u23af\u23e4\u2500\u2501]"), ""),
    (re.compile(r"[\uff5e\u301C]"), "ー"),
    (re.compile(r"…{3,}"), "……"),
)
# A complete [description] or <tag>, as written in the text.
ANNOTATION_TAG_PATTERN = re.compile(r"\[[^\[\]]*\]|<[^<>]*>")
ENCLOSING_PAIRS = {"「": "」", "『": "』", "（": "）", "【": "】", "(": ")"}
TAG_PLACEHOLDER = "\ue000"
VOICE_CAPTION_PREFIX = "Voice: "
STYLE_CAPTION_PREFIX = "Style: "
# note (XXXXRT666): after normalize_text, which maps full-width ! and ? to ASCII; "." is left out because it also sits inside numbers
SENTENCE_ENDS = frozenset("。!?…\n")
CLAUSE_ENDS = frozenset("、,;:")
OPENING_BRACKETS = frozenset("「『（(【")
# note (XXXXRT666): closing brackets and quotes stay with the sentence or clause they close
CLOSING_MARKS = frozenset("」』）)】\"'")
# note (XXXXRT666): where long text is cut, in order of preference: sentence ends outside brackets (so 「...!」と言った stays whole), any sentence end, clause marks; what still runs over is cut at the limit
CUT_LEVELS = ((SENTENCE_ENDS, True), (SENTENCE_ENDS, False), (CLAUSE_ENDS, False))


def strip_enclosing_brackets(text: str) -> str:
    """Remove bracket pairs that enclose the whole text, repeatedly."""
    while len(text) >= 2 and ENCLOSING_PAIRS.get(text[0]) == text[-1]:
        opening, closing = text[0], text[-1]
        depth = 0
        for index, character in enumerate(text):
            if character == opening:
                depth += 1
            elif character == closing:
                depth -= 1
            else:
                pass
            if depth == 0 and index < len(text) - 1:
                return text
            else:
                pass
        if depth != 0:
            return text
        else:
            text = text[1:-1]
    return text


def normalize_text(text: str) -> str:
    """Normalize reading text; annotation tags reach the tokenizer exactly as written."""
    marker = TAG_PLACEHOLDER
    while marker in text:
        marker = chr(ord(marker) + 1)
    tags: list[str] = []

    def protect(match: re.Match[str]) -> str:
        tags.append(match.group())
        return f"{marker}{len(tags) - 1}{marker}"

    text = ANNOTATION_TAG_PATTERN.sub(protect, text)
    for old, new in SIMPLE_REPLACEMENTS.items():
        text = text.replace(old, new)
    for pattern, replacement in PATTERN_REPLACEMENTS:
        text = pattern.sub(replacement, text)
    text = unicodedata.normalize("NFKC", strip_enclosing_brackets(text))
    text = text.replace("...", "…").replace("..", "…")
    for index, tag in enumerate(tags):
        text = text.replace(f"{marker}{index}{marker}", tag)
    return text


def untagged_text(text: str) -> str | None:
    """The text with its annotation tags removed, when it has tags and spoken text remains."""
    stripped = ANNOTATION_TAG_PATTERN.sub("", text)
    return stripped if stripped != text and stripped.strip() else None


def text_units(text: str) -> list[str]:
    """The text as characters, with each annotation tag kept whole."""
    units: list[str] = []
    position = 0
    for match in ANNOTATION_TAG_PATTERN.finditer(text):
        units.extend(text[position : match.start()])
        units.append(match.group())
        position = match.end()
    units.extend(text[position:])
    return units


def is_tag(unit: str) -> bool:
    return len(unit) > 1


def scope_change(unit: str) -> int:
    """+1 where a scoped tag opens, -1 where it closes, 0 for anything else."""
    if unit.startswith("</"):
        return -1
    elif unit.startswith("<") and is_tag(unit):
        return 1
    else:
        return 0


def spoken_length(units: list[str]) -> int:
    """Characters read aloud: tags, white space and punctuation count for nothing."""
    return sum(
        1
        for unit in units
        if not is_tag(unit)
        and not unit.isspace()
        and not unicodedata.category(unit).startswith("P")
    )


def cut_after(
    units: list[str], marks: frozenset[str], outside_brackets: bool
) -> list[list[str]]:
    """Pieces ending after a run of the given marks and the closing brackets that follow it; never inside a scoped tag's span, and with outside_brackets never inside 「」-style brackets."""
    pieces: list[list[str]] = [[]]
    scope_depth = 0
    bracket_depth = 0
    at_mark = False
    for index, unit in enumerate(units):
        scope_depth = max(0, scope_depth + scope_change(unit))
        if unit in OPENING_BRACKETS:
            bracket_depth += 1
        elif unit in CLOSING_MARKS:
            bracket_depth = max(0, bracket_depth - 1)
        else:
            pass
        if unit in marks:
            at_mark = scope_depth == 0 and (bracket_depth == 0 or not outside_brackets)
        elif unit in CLOSING_MARKS:
            at_mark = at_mark and (bracket_depth == 0 or not outside_brackets)
        else:
            at_mark = False
        pieces[-1].append(unit)
        following = units[index + 1] if index + 1 < len(units) else ""
        if at_mark and following not in marks and following not in CLOSING_MARKS:
            pieces.append([])
            at_mark = False
        else:
            pass
    return [piece for piece in pieces if piece]


def cut_every(units: list[str], max_characters: int) -> list[list[str]]:
    """Pieces of max_characters spoken characters, cut only outside scoped tags."""
    pieces: list[list[str]] = [[]]
    depth = 0
    for unit in units:
        depth = max(0, depth + scope_change(unit))
        pieces[-1].append(unit)
        if depth == 0 and spoken_length(pieces[-1]) >= max_characters:
            pieces.append([])
        else:
            pass
    return [piece for piece in pieces if piece]


def split_pieces(units: list[str], max_characters: int, level: int) -> list[list[str]]:
    if spoken_length(units) <= max_characters:
        return [units]
    elif level == len(CUT_LEVELS):
        return cut_every(units, max_characters)
    else:
        marks, outside_brackets = CUT_LEVELS[level]
    return [
        part
        for piece in cut_after(units, marks, outside_brackets)
        for part in split_pieces(piece, max_characters, level + 1)
    ]


def split_text(text: str, max_characters: int) -> list[str]:
    """Split text into chunks of at most max_characters spoken characters, packing short sentences together.

    A cut falls where CUT_LEVELS first allows one, never inside a tag or a scoped tag's span, so a chunk runs over only when such a span is longer than the limit. A tag stays with the text it is written beside.
    """
    if max_characters <= 0 or len(text) <= max_characters:
        return [text]
    else:
        units = text_units(text)
    if spoken_length(units) <= max_characters:
        return [text]
    else:
        chunks: list[list[str]] = [[]]
    for piece in split_pieces(units, max_characters, 0):
        if (
            spoken_length(chunks[-1]) > 0
            and spoken_length(chunks[-1]) + spoken_length(piece) > max_characters
        ):
            chunks.append([])
        else:
            pass
        chunks[-1].extend(piece)
    return [chunk for chunk in ("".join(units).strip() for units in chunks) if chunk]


class IrodoriTokenizer:
    """The checkpoint's bundled tokenizer with its control tokens; a BOS token starts every sequence."""

    def __init__(self, directory: Path, add_bos: bool, vocab_size: int) -> None:
        self.tokenizer = AutoTokenizer.from_pretrained(str(directory), use_fast=True)
        if len(self.tokenizer) != vocab_size:
            raise ValueError(
                f"Irodori-TTS tokenizer has {len(self.tokenizer)} tokens; the checkpoint expects {vocab_size}"
            )
        else:
            pass
        assert self.tokenizer.bos_token_id is not None
        self.prefix_ids = [int(self.tokenizer.bos_token_id)] if add_bos else []

    def encode(self, text: str) -> list[int]:
        return (
            self.prefix_ids
            + self.tokenizer.backend_tokenizer.encode(
                text, add_special_tokens=False
            ).ids
        )
