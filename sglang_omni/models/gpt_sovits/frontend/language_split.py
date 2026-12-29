# SPDX-License-Identifier: Apache-2.0
"""Splits mixed text by script into the Chinese and English spans the frontend reads."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

SpanLanguage = Literal["zh", "en"]
RunLabel = Literal["zh", "en", "digit"]

HAN_PATTERN = re.compile(
    r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U000323af]"
)
LATIN_LETTER_PATTERN = re.compile(r"[A-Za-z\u00c0-\u00d6\u00d8-\u00f6\u00f8-\u024f]")
# note (XXXXRT666): text made solely of Han characters and standard non-digit punctuation stays a single Chinese span.
PURE_CHINESE_RUN_PATTERN = re.compile(
    r"^[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U000323af"
    r"\s，。！？、；：“”‘’（）《》【】—…,.!?;:()\-'\"]+$"
)
# note (XXXXRT666): the C or F of °C and °F stays with the number in front of it.
DEGREE_UNIT_LETTERS = frozenset("CF")
SENTENCE_PUNCTUATION = frozenset(",.!?，。！？")
FULL_STOPS = frozenset("。.")


@dataclass(kw_only=True)
class ScriptRun:
    label: RunLabel
    text: str


@dataclass(kw_only=True)
class LanguageSpan:
    language: SpanLanguage
    text: str


def split_script_runs(text: str) -> list[ScriptRun]:
    """Runs of Han characters, Latin letters or digits; any other character joins the run before it, or the first run when it leads."""
    text = text.strip()
    if not text:
        return []
    elif PURE_CHINESE_RUN_PATTERN.match(text) is not None:
        return [ScriptRun(label="zh", text=text)]
    else:
        pass
    runs: list[ScriptRun] = []
    leading_text = ""
    for index, character in enumerate(text):
        if HAN_PATTERN.match(character) is not None:
            label: RunLabel | None = "zh"
        elif character.isdigit():
            label = "digit"
        elif LATIN_LETTER_PATTERN.match(character) is not None and not (
            character in DEGREE_UNIT_LETTERS and text[index - 1 : index] == "°"
        ):
            label = "en"
        else:
            label = None
        if label is None and runs:
            runs[-1].text += character
        elif label is None:
            leading_text += character
        elif runs and runs[-1].label == label:
            runs[-1].text += character
        else:
            runs.append(ScriptRun(label=label, text=leading_text + character))
            leading_text = ""
    if leading_text:
        runs.append(ScriptRun(label="zh", text=leading_text))
    else:
        pass
    return runs


def split_languages(text: str) -> list[LanguageSpan]:
    """Chinese and English spans of mixed text; a digit run joins the neighbouring span it reads with."""
    runs = split_script_runs(text)
    spans: list[LanguageSpan] = []
    for index, run in enumerate(runs):
        if run.label != "digit":
            language = run.label
        elif len(runs) == 1:
            language = "zh"
        elif index == 0:
            language = runs[1].label
        elif index == len(runs) - 1:
            language = spans[-1].language
        else:
            left, right = spans[-1], runs[index + 1]
            if left.language == right.label or left.text[-1] in SENTENCE_PUNCTUATION:
                language = right.label
            elif run.text[-1] in FULL_STOPS or len(left.text) >= len(right.text):
                language = left.language
            else:
                language = right.label
        if spans and spans[-1].language == language:
            spans[-1].text += run.text
        else:
            spans.append(LanguageSpan(language=language, text=run.text))
    return spans
