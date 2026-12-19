# SPDX-License-Identifier: Apache-2.0
"""Transcript tokens that word and character error rates count."""

from __future__ import annotations

import unicodedata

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


def tokens(text: str, language: str) -> list[str]:
    """Tokenize by script. The language argument is kept for existing callers."""
    normalized_text = unicodedata.normalize("NFKC", text).replace("\u2019", "'").lower()
    extracted_tokens: list[str] = []
    word_characters: list[str] = []
    can_attach_mark = False

    def flush_word() -> None:
        if word_characters:
            extracted_tokens.append("".join(word_characters).strip("'"))
            word_characters.clear()
        else:
            pass

    for character in normalized_text:
        category = unicodedata.category(character)
        major_category = category[0]
        if major_category == "M":
            if word_characters:
                word_characters.append(character)
            elif can_attach_mark:
                extracted_tokens[-1] += character
            else:
                pass
        elif (major_category == "L" or category == "Nl") and unicodedata.name(
            character, ""
        ).startswith(CHARACTER_SCRIPT_PREFIXES):
            flush_word()
            extracted_tokens.append(character)
            can_attach_mark = True
        elif major_category in ("L", "N") or (character == "'" and word_characters):
            word_characters.append(character)
            can_attach_mark = False
        else:
            flush_word()
            can_attach_mark = False

    flush_word()
    return extracted_tokens
