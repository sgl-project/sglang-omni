# SPDX-License-Identifier: Apache-2.0
"""Splits long speech text into pieces that Fun-CosyVoice3 can speak to the end."""

from __future__ import annotations

import re
from itertools import pairwise

from sglang_omni.serve.speech_service import SpeechRequestValidator

# note (xinlij): in one generation the model often stops or skips words once a text takes more than about 30 s to say. 80 units are about 25 s of English and 20 s of Chinese.
MAX_PIECE_UNITS = 80
LETTERS_PER_UNIT = 5
CONTROL_TOKEN_START = "<|"

# A character of these scripts, or a digit, takes about as long to say as five letters.
SPOKEN_CHARACTER = re.compile(
    r"[0-9\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff]"
)
SENTENCE_END = re.compile(
    r"(?:[。！？；!?;…]|\n[^\S\n]*\n"
    r"|(?<!\b[A-Za-z])(?<!\bMr)(?<!\bMs)(?<!\bDr)(?<!\bSt)(?<!\bvs)(?<!\bMrs)\.(?=[\s\"'”’)\]]|$))+"
    r"[\"'”’」』）)\]]*\s*"
)
CLAUSE_END = re.compile(r"(?:[，、：—]|[,:](?!\d))+\s*")
# note (xinlij): copied text often breaks lines inside a sentence, so only a blank line counts as a sentence end.
LINE_END = re.compile(r"\n\s*")
WORD_END = re.compile(r"\s+")
CUT_LEVELS = (SENTENCE_END, CLAUSE_END, LINE_END, WORD_END)


def spoken_units(text: str) -> float:
    character_count = len(SPOKEN_CHARACTER.findall(text))
    return character_count + (len(text) - character_count) / LETTERS_PER_UNIT


def split_at_level(text: str, level: int) -> list[str]:
    """Pack the parts between this level's cuts into pieces, and cut a piece that is still too long at the next level."""
    if spoken_units(text) <= MAX_PIECE_UNITS:
        return [text]
    elif level == len(CUT_LEVELS):
        return [
            text[start : start + MAX_PIECE_UNITS]
            for start in range(0, len(text), MAX_PIECE_UNITS)
        ]
    else:
        cuts = [match.end() for match in CUT_LEVELS[level].finditer(text)]
    pieces = [""]
    for start, end in pairwise([0, *cuts, len(text)]):
        if spoken_units(pieces[-1] + text[start:end]) <= MAX_PIECE_UNITS:
            pieces[-1] += text[start:end]
        else:
            pieces.append(text[start:end])
    return [part for piece in pieces for part in split_at_level(piece, level + 1)]


def split_speech_text(text: str) -> list[str]:
    """Split text at sentence ends where possible; text with control tokens stays whole."""
    if CONTROL_TOKEN_START in text or spoken_units(text) <= MAX_PIECE_UNITS:
        return [text]
    else:
        pieces = [piece.strip() for piece in split_at_level(text, 0)]
    return [piece for piece in pieces if re.search(r"\w", piece)] or [text]


class FunCosyVoice3SpeechRequestValidator(SpeechRequestValidator):
    """The speech API validator, except that a long text is spoken in pieces."""

    def split_input_text(self, input_text: str) -> list[str]:
        return split_speech_text(input_text)
