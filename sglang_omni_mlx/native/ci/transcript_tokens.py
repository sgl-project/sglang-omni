# SPDX-License-Identifier: Apache-2.0
"""Transcript tokens that word and character error rates count."""

from __future__ import annotations

import unicodedata
from typing import Literal

# Unicode name prefixes of the scripts scored per character.
CHARACTER_SCRIPT_PREFIXES: tuple[str, ...] = (
    "CJK",
    "IDEOGRAPHIC",
    "HIRAGANA",
    "KATAKANA",
    "HANGUL",
    "THAI",
    "LAO",
    "KHMER",
    "MYANMAR",
)


def tokens(text: str) -> list[str]:
    """Words, except one token per character of CHARACTER_SCRIPT_PREFIXES scripts."""
    normalized_text = unicodedata.normalize("NFKC", text).replace("\u2019", "'").lower()
    transcript_tokens: list[str] = []
    open_token: Literal["word", "character"] | None = None
    for character in normalized_text:
        category = unicodedata.category(character)
        if category == "Cf":
            # Zero-width joiners sit inside Hindi and Persian words.
            pass
        elif category.startswith("M"):
            if open_token is not None:
                transcript_tokens[-1] += character
            else:
                pass
        elif (category.startswith("L") or category == "Nl") and unicodedata.name(
            character, ""
        ).startswith(CHARACTER_SCRIPT_PREFIXES):
            transcript_tokens.append(character)
            open_token = "character"
        elif open_token == "word" and (category[0] in "LN" or character == "'"):
            transcript_tokens[-1] += character
        elif category[0] in "LN":
            transcript_tokens.append(character)
            open_token = "word"
        else:
            open_token = None
    return [token.rstrip("'") for token in transcript_tokens]
