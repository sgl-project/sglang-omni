# SPDX-License-Identifier: Apache-2.0
"""English text normalization and grapheme-to-phoneme conversion for the GPT-SoVITS frontend."""

from __future__ import annotations

import json
import logging
import re
import threading
from dataclasses import dataclass
from pathlib import Path

import inflect
from safetensors.torch import load_file

from sglang_omni.models.gpt_sovits.frontend.english_models import (
    OutOfVocabularyPredictor,
    PerceptronPartOfSpeechTagger,
    WordSegmenter,
)
from sglang_omni.models.gpt_sovits.frontend.english_normalization import (
    NORMALIZED_ENGLISH_CHARACTERS,
    normalize_english_text,
)
from sglang_omni.models.gpt_sovits.frontend.symbols import SYMBOL_TO_ID, UNKNOWN_SYMBOL

logger = logging.getLogger(__name__)

CMU_DICTIONARY_FILE = "english_cmudict.json"
NAME_DICTIONARY_FILE = "english_names.json"
HOMOGRAPH_FILE = "english_homographs.json"
PART_OF_SPEECH_TAGGER_FILE = "english_part_of_speech_tagger.json"
WORD_UNIGRAM_FILE = "english_word_unigrams.txt"
WORD_BIGRAM_FILE = "english_word_bigrams.txt"
PHONEME_PREDICTOR_FILE = "english_phoneme_predictor.safetensors"

NORMALIZED_TEXT_PATTERN = re.compile(f"[{NORMALIZED_ENGLISH_CHARACTERS}]*")
# note (XXXXRT666): the casual-text tokenizer rules that can match normalized text; the others need digits, symbols or emoji.
WORD_PATTERN = re.compile(
    r"""
    [a-z0-9]+(?:[.\-][a-z0-9]+){0,126}[.][a-z]{2,13}\b   # dotted names such as file.txt
    | [^\W\d_](?:[^\W\d_]|['\-_])+[^\W\d_]               # words with apostrophes or dashes
    | \w+
    | \.(?:[^\S\r\n]*\.)+                                # ellipsis dots
    | \S
    """,
    re.VERBOSE | re.IGNORECASE,
)
REPEATED_SYMBOL_PATTERN = re.compile(r"([^A-Za-z])\1{3,}")
LETTER_PATTERN = re.compile(r"[a-z]")
POSSESSIVE_PATTERN = re.compile(r"[a-z]+'s")
VOICELESS_FINAL_PHONES = frozenset({"P", "T", "K", "F", "TH", "HH"})
SIBILANT_FINAL_PHONES = frozenset({"S", "Z", "SH", "ZH", "CH", "JH"})
MAX_SPELLED_WORD_CHARACTERS = 3


@dataclass(frozen=True, kw_only=True)
class Homograph:
    """Two readings of a word; the tagged one applies when the word's tag starts with part_of_speech or is a prefix of it."""

    tagged_pronunciation: list[str]
    other_pronunciation: list[str]
    part_of_speech: str


class EnglishGraphemeToPhoneme:
    """English text normalization and conversion to ARPAbet phones plus punctuation; normalize is serialized because the inflect engine keeps per-call state."""

    def __init__(self, *, asset_dir: Path) -> None:
        """Loads the files export_english_assets wrote into asset_dir (a checkpoint's frontend directory)."""
        self.number_speller = inflect.engine()
        self.number_speller_lock = threading.Lock()
        self.pronunciations: dict[str, list[str]] = json.loads(
            (asset_dir / CMU_DICTIONARY_FILE).read_text(encoding="utf-8")
        )
        self.name_pronunciations: dict[str, list[str]] = json.loads(
            (asset_dir / NAME_DICTIONARY_FILE).read_text(encoding="utf-8")
        )
        self.homographs: dict[str, Homograph] = {
            word: Homograph(**fields)
            for word, fields in json.loads(
                (asset_dir / HOMOGRAPH_FILE).read_text(encoding="utf-8")
            ).items()
        }
        self.part_of_speech_tagger = PerceptronPartOfSpeechTagger(
            asset_dir / PART_OF_SPEECH_TAGGER_FILE
        )
        self.word_segmenter = WordSegmenter(
            unigram_path=asset_dir / WORD_UNIGRAM_FILE,
            bigram_path=asset_dir / WORD_BIGRAM_FILE,
        )
        self.phoneme_predictor = OutOfVocabularyPredictor()
        self.phoneme_predictor.load_state_dict(
            load_file(asset_dir / PHONEME_PREDICTOR_FILE)
        )
        self.phoneme_predictor.eval()
        self.predicted_pronunciations: dict[str, list[str]] = {}

    def normalize(self, text: str) -> str:
        with self.number_speller_lock:
            return normalize_english_text(text, self.number_speller)

    def to_phones(self, normalized_text: str) -> list[str]:
        """Phones of normalized text, each one in the symbol table.

        Callers prefix "," when fewer than four phones come back (TextFrontend.process does this).
        """
        assert (
            NORMALIZED_TEXT_PATTERN.fullmatch(normalized_text) is not None
        ), f"text is not normalized: {normalized_text!r}"
        words = WORD_PATTERN.findall(
            REPEATED_SYMBOL_PATTERN.sub(r"\1\1\1", normalized_text)
        )
        # note (XXXXRT666): POS tags are consulted only for homographs, so skip tagging when none appear.
        if any(word.lower() in self.homographs for word in words):
            tags = self.part_of_speech_tagger.tag(words)
        else:
            tags = [""] * len(words)
        unfiltered_phones: list[str] = []
        for word, tag in zip(words, tags, strict=True):
            lowercase_word = word.lower()
            if LETTER_PATTERN.search(lowercase_word) is None:
                unfiltered_phones.append(lowercase_word)
            elif word == "A":
                unfiltered_phones.append("EY1")
            elif len(lowercase_word) == 1:
                unfiltered_phones.extend(self.pronunciations[lowercase_word])
            elif lowercase_word in self.homographs:
                homograph = self.homographs[lowercase_word]
                if tag.startswith(homograph.part_of_speech) or (
                    homograph.part_of_speech.startswith(tag)
                ):
                    unfiltered_phones.extend(homograph.tagged_pronunciation)
                else:
                    unfiltered_phones.extend(homograph.other_pronunciation)
            else:
                unfiltered_phones.extend(self.look_up(word))
        phones: list[str] = []
        for phone in unfiltered_phones:
            if phone == "<unk>":
                phones.append(UNKNOWN_SYMBOL)
            elif phone in SYMBOL_TO_ID:
                phones.append(phone)
            elif phone == "'":
                phones.append("-")
            else:
                logger.debug(
                    f"Dropping English phone outside the symbol table: {phone!r}"
                )
        return phones

    def look_up(self, word: str) -> list[str]:
        """Pronunciation of one token from the dictionaries, by spelling, by parts, or predicted."""
        lowercase_word = word.lower()
        if len(lowercase_word) > 1 and lowercase_word in self.pronunciations:
            return self.pronunciations[lowercase_word]
        elif word.istitle() and lowercase_word in self.name_pronunciations:
            return self.name_pronunciations[lowercase_word]
        elif len(lowercase_word) <= MAX_SPELLED_WORD_CHARACTERS:
            spelled: list[str] = []
            for character in lowercase_word:
                if character == "a":
                    spelled.append("EY1")
                elif not character.isalpha():
                    spelled.append(character)
                else:
                    spelled.extend(self.pronunciations[character])
            return spelled
        elif POSSESSIVE_PATTERN.fullmatch(lowercase_word) is not None:
            stem = self.look_up(lowercase_word[:-2])
            if stem[-1] in VOICELESS_FINAL_PHONES:
                return [*stem, "S"]
            elif stem[-1] in SIBILANT_FINAL_PHONES:
                return [*stem, "AH0", "Z"]
            else:
                return [*stem, "Z"]
        else:
            parts = self.word_segmenter.segment(lowercase_word)
            if len(parts) == 1:
                cached = self.predicted_pronunciations.get(lowercase_word)
                if cached is None:
                    cached = self.phoneme_predictor.predict(lowercase_word)
                    if len(self.predicted_pronunciations) < 4096:
                        self.predicted_pronunciations[lowercase_word] = cached
                    else:
                        pass
                else:
                    pass
                return cached
            else:
                return [phone for part in parts for phone in self.look_up(part)]
