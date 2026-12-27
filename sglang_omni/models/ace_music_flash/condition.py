# SPDX-License-Identifier: Apache-2.0
"""Text condition schema shared by ACE's autoregressive and acoustic stages."""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass
from functools import cache

try:
    from py3langid.langid import MODEL_FILE, LanguageIdentifier
except ImportError:
    MODEL_FILE = None
    LanguageIdentifier = None
else:
    pass


@cache
def language_identifier() -> LanguageIdentifier | None:
    if MODEL_FILE is None or LanguageIdentifier is None:
        return None
    else:
        identifier = LanguageIdentifier.from_pickled_model(MODEL_FILE, norm_probs=True)
    identifier.set_languages(
        [
            "en",
            "es",
            "pt",
            "ja",
            "fr",
            "ru",
            "ko",
            "de",
            "it",
            "tr",
            "id",
            "pl",
            "th",
            "hi",
            "sv",
            "vi",
            "ar",
            "he",
            "nl",
            "zh",
            "nb",
            "uk",
            "el",
            "tl",
            "fi",
            "hu",
            "cs",
            "hr",
            "da",
            "ca",
            "ro",
            "ms",
            "fa",
            "sr",
            "pa",
            "bn",
            "af",
            "ta",
            "az",
            "sk",
            "sw",
            "zu",
            "lv",
            "te",
            "bg",
            "lt",
            "kk",
            "is",
            "ur",
            "la",
        ]
    )
    return identifier


MUSIC_TOKEN_TASK_INSTRUCTION = (
    "Generate audio semantic tokens based on the given conditions:"
)
CAPTION_PROMPT = "# Instruction\n{}\n\n# Caption\n{}\n\n# Metas\n{}<|endoftext|>\n"
LYRIC_PROMPT = "# Languages\n{}\n\n# Lyric\n{}<|endoftext|>\n"


@dataclass(frozen=True, kw_only=True)
class Condition:
    caption: str
    lyrics: str
    duration_seconds: float
    bpm: str | int | float | None = None
    timesignature: str | int | float | None = None
    keyscale: str | None = None
    vocal_language: str | None = None
    caption_source: str = "cot"

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @classmethod
    def from_json(cls, payload: str) -> "Condition":
        parsed = json.loads(payload)
        if not isinstance(parsed, dict):
            raise TypeError("ACE condition payload must be a JSON object")
        else:
            pass
        caption = parsed.get("caption")
        lyrics = parsed.get("lyrics")
        duration_seconds = parsed.get("duration_seconds")
        if not isinstance(caption, str) or not isinstance(lyrics, str):
            raise TypeError("ACE condition caption and lyrics must be strings")
        elif not isinstance(duration_seconds, (int, float)):
            raise TypeError("ACE condition duration_seconds must be numeric")
        else:
            pass
        return cls(
            caption=caption,
            lyrics=lyrics,
            duration_seconds=float(duration_seconds),
            bpm=valid_metadata_value(parsed.get("bpm")),
            timesignature=valid_metadata_value(parsed.get("timesignature")),
            keyscale=valid_string(parsed.get("keyscale")),
            vocal_language=valid_string(parsed.get("vocal_language")),
            caption_source=valid_string(parsed.get("caption_source")) or "cot",
        )


def valid_metadata_value(value: object) -> str | int | float | None:
    if isinstance(value, bool):
        return None
    elif isinstance(value, (str, int, float)):
        return value
    else:
        return None


def valid_string(value: object) -> str | None:
    return value if isinstance(value, str) else None


def metadata_text(value: str | int | float | None) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "N/A"
    else:
        text = str(value).strip()
        return "N/A" if text in {"", "-1", "None", "none", "null", "N/A"} else text


def dit_language(planned_language: str | None, lyrics: str) -> str:
    words = re.sub(r"\[[^\]]*\]", " ", lyrics).strip()
    if not words:
        return "zxx"
    else:
        pass
    language = (planned_language or "").split(",")[0].strip()
    if language and language not in {"unknown", "und", "zxx", "none", "null", "N/A"}:
        return language
    else:
        pass
    identifier = language_identifier()
    if identifier is None:
        if re.search(r"[\u4e00-\u9fff]", words):
            return "zh"
        elif re.search(r"[\u3040-\u30ff]", words):
            return "ja"
        elif re.search(r"[\uac00-\ud7af]", words):
            return "ko"
        else:
            return "en"
    else:
        return identifier.classify(words)[0]


def format_condition(condition: Condition) -> tuple[str, str]:
    timesignature = metadata_text(condition.timesignature)
    if timesignature != "N/A":
        timesignature = timesignature.replace("time signature", "").strip() or "N/A"
    else:
        pass
    metadata = (
        f"- bpm: {metadata_text(condition.bpm)}\n"
        f"- timesignature: {timesignature}\n"
        f"- keyscale: {metadata_text(condition.keyscale)}\n"
        f"- duration: {math.ceil(condition.duration_seconds)} seconds\n"
    )
    return (
        CAPTION_PROMPT.format(
            MUSIC_TOKEN_TASK_INSTRUCTION,
            condition.caption,
            metadata,
        ),
        LYRIC_PROMPT.format(
            dit_language(condition.vocal_language, condition.lyrics),
            condition.lyrics,
        ),
    )
