# SPDX-License-Identifier: Apache-2.0
"""Numbers read out as words, the same way in the text the speech service reads and in the text the forced aligner aligns."""

import re

from sglang_omni.preprocessing.numerals import (
    EnglishNumerals,
    chinese_digits,
    chinese_group,
    english_digits,
)

NUMERAL_PATTERN = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
QUANTITY_UNIT_PATTERN = (
    r"seconds?|minutes?|hours?|days?|weeks?|months?|years?|"
    r"millimeters?|millimetres?|centimeters?|centimetres?|meters?|metres?|"
    r"kilometers?|kilometres?|miles?|inch(?:es)?|feet|grams?|kilograms?|pounds?|"
    r"dollars?|euros?|percent|degrees?"
)
NUMBER = re.compile(rf"{NUMERAL_PATTERN}(?:(?P<ordinal_suffix>st|nd|rd|th)\b)?")
ENGLISH_NUMBER = re.compile(
    rf"(?<![\w.+\-\u2013])(?P<range_start>(?!0\d){NUMERAL_PATTERN})"
    rf"\s*(?P<range_separator>[-\u2013])\s*"
    rf"(?P<range_end>(?!0\d){NUMERAL_PATTERN})(?=\s+(?i:{QUANTITY_UNIT_PATTERN})\b)"
    rf"|{NUMBER.pattern}"
)
ADJACENT_WORD = re.compile(r"\S*\w")
GROUP_BEFORE = re.compile(r"\d \Z")
GROUP_AFTER = re.compile(r"\A \d")
ENGLISH = EnglishNumerals(tens_separator=" ", largest_scale=10**6)
MAX_CARDINAL_DIGITS = 9
FIRST_SPOKEN_YEAR = 1500
LAST_SPOKEN_YEAR = 2099


def english_numeral(digits: str, is_grouped: bool) -> str:
    """The digits read out in English.

    Digit by digit in a group of a longer number such as a phone number, with
    a leading zero or beyond nine digits; a year from 1500 to 2099 as two
    pairs, except 2000 to 2009; anything else as a cardinal.
    """
    number = int(digits)
    if (
        is_grouped
        or len(digits) > MAX_CARDINAL_DIGITS
        or (len(digits) > 1 and digits.startswith("0"))
    ):
        return english_digits(digits)
    elif len(digits) == 4 and FIRST_SPOKEN_YEAR <= number <= LAST_SPOKEN_YEAR:
        return ENGLISH.year(number)
    else:
        return ENGLISH.cardinal(number)


def number_words(
    numeral: str, language: str, is_grouped: bool, ordinal_suffix: str | None
) -> str:
    """The numeral, a digit run with optional thousands separators or a decimal, read out in the language; another language keeps its digits."""
    whole, point, fraction = numeral.replace(",", "").partition(".")
    if language == "Chinese":
        words = chinese_digits(whole) if len(whole) > 4 else chinese_group(whole)
        return words if not point else f"{words}点{chinese_digits(fraction)}"
    elif language == "English" and ordinal_suffix is not None and not point:
        return ENGLISH.ordinal(int(whole))
    elif language == "English":
        words = english_numeral(whole, is_grouped)
        return words if not point else f"{words} point {english_digits(fraction)}"
    else:
        return numeral


def spoken_text(text: str, language: str) -> tuple[str, list[int]]:
    """The text with each number read out as words, and for each spoken character the original character it stands for.

    English quantity ranges use to; digit runs one space apart are groups of a longer number, such as a phone number.
    """
    spoken: list[str] = []
    origin: list[int] = []
    cursor = 0
    number_pattern = ENGLISH_NUMBER if language == "English" else NUMBER
    for match in number_pattern.finditer(text):
        before, after = text[: match.start()], text[match.end() :]
        is_grouped = bool(GROUP_BEFORE.search(before) or GROUP_AFTER.match(after))
        if language == "English" and match.group("range_start") is not None:
            start_words = number_words(
                match.group("range_start"), language, False, None
            )
            end_words = number_words(match.group("range_end"), language, False, None)
            words = f"{start_words} to {end_words}"
            word_origin = (
                [match.end("range_start") - 1] * len(start_words)
                + [match.start("range_separator")] * len(" to ")
                + [match.end("range_end") - 1] * len(end_words)
            )
        else:
            ordinal_suffix = match.group("ordinal_suffix")
            numeral = match.group()[: -len(ordinal_suffix) if ordinal_suffix else None]
            words = number_words(numeral, language, is_grouped, ordinal_suffix)
            word_origin = [match.end() - 1] * len(words)
        # Note (Junnan Li): Number words joined to their neighbours without a space would read as one token to the aligner.
        if before and not before[-1].isspace():
            words = f" {words}"
            word_origin.insert(0, word_origin[0])
        else:
            pass
        if ADJACENT_WORD.match(after):
            words = f"{words} "
            word_origin.append(word_origin[-1])
        else:
            pass
        spoken.append(text[cursor : match.start()])
        origin.extend(range(cursor, match.start()))
        spoken.append(words)
        origin.extend(word_origin)
        cursor = match.end()
    spoken.append(text[cursor:])
    origin.extend(range(cursor, len(text)))
    return "".join(spoken), origin
