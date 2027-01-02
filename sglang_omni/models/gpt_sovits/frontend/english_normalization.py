# SPDX-License-Identifier: Apache-2.0
"""English text normalization: numbers, money, times, units and arithmetic spelled out as words."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

import inflect

from sglang_omni.models.gpt_sovits.frontend.chinese_normalization_numbers import (
    ARITHMETIC_OPERAND_TEXT,
)
from sglang_omni.models.gpt_sovits.frontend.symbols import PUNCTUATION_CLASS

PUNCTUATION_REPLACEMENTS = {
    ";": ",",
    "；": ",",
    ":": ",",
    "：": ",",
    "，": ",",
    "’": "'",
    "。": ".",
    "！": "!",
    "？": "?",
}
# note (XXXXRT666): a colon or comma between two digits is left for the time and number rules, and a curly apostrophe only counts inside a word.
PUNCTUATION_REPLACEMENT_PATTERN = re.compile(
    r"[;；。！？]|(?<!\d)[:：，]|[:：，](?!\d)|(?<=[A-Za-z])’(?=[A-Za-z])"
)
REPEATED_PUNCTUATION_PATTERN = re.compile(
    rf"([{PUNCTUATION_CLASS}\s])([{PUNCTUATION_CLASS}])+"
)

ARITHMETIC_PATTERN = re.compile(
    rf"(?P<left>{ARITHMETIC_OPERAND_TEXT})\s+(?P<operator>[+\-×÷=])\s+(?P<right>{ARITHMETIC_OPERAND_TEXT})"
)
ARITHMETIC_WORDS = {
    "+": " plus ",
    "-": " minus ",
    "×": " times ",
    "÷": " divided by ",
    "=": " Equals ",
}
NEGATIVE_INTEGER_PATTERN = re.compile(r"(?<!\S)-(\d+)")
COMMA_NUMBER_PATTERN = re.compile(r"(?<![0-9])[0-9][0-9,]+[0-9]")
TIME_PATTERN = re.compile(r"\b([01]?[0-9]|2[0-3]):([0-5][0-9])\b")
# note (XXXXRT666): s after a number ending in 0 is a decade (1990s, 20s), not seconds.
MEASUREMENT_PATTERN = re.compile(
    r"\b([0-9]+(\.[0-9]+)?(m|km|km/h|ft|L|tbsp|tsp|h|min|(?<!0)s|°C|°F))\b"
)
MEASUREMENT_NAMES = {
    "m": ("meter", "meters"),
    "km": ("kilometer", "kilometers"),
    "km/h": ("kilometer per hour", "kilometers per hour"),
    "ft": ("feet", "feet"),
    "L": ("liter", "liters"),
    "tbsp": ("tablespoon", "tablespoons"),
    "tsp": ("teaspoon", "teaspoons"),
    "h": ("hour", "hours"),
    "min": ("minute", "minutes"),
    "s": ("second", "seconds"),
    "°C": ("degree celsius", "degrees celsius"),
    "°F": ("degree fahrenheit", "degrees fahrenheit"),
}
POUNDS_PREFIX_PATTERN = re.compile(r"£([0-9.,]*[0-9])")
POUNDS_SUFFIX_PATTERN = re.compile(r"(?<![0-9.,])([0-9.,]*[0-9])£")
DOLLARS_PREFIX_PATTERN = re.compile(r"\$([0-9.,]*[0-9])")
DOLLARS_SUFFIX_PATTERN = re.compile(r"(?<![0-9.,])([0-9.,]*[0-9])\$")
DECIMAL_PATTERN = re.compile(r"(?<![0-9])[0-9]+\.[0-9]+")
FRACTION_PATTERN = re.compile(r"(?<![0-9])[0-9]+/[0-9]+")
ORDINAL_PATTERN = re.compile(r"(?<![0-9])[0-9]+(?:st|nd|rd|th)")
NUMBER_PATTERN = re.compile(r"[0-9]+")
NORMALIZED_ENGLISH_CHARACTERS = r" A-Za-z'.,?!\-"
NON_ENGLISH_CHARACTER_PATTERN = re.compile(f"[^{NORMALIZED_ENGLISH_CHARACTERS}]")
THAT_IS_PATTERN = re.compile(r"(?i)i\.e\.")
FOR_EXAMPLE_PATTERN = re.compile(r"(?i)e\.g\.")
INNER_CAPITAL_PATTERN = re.compile(r"(?<!^)(?<![\s])([A-Z])")
ASCII_DIGIT_PATTERN = re.compile(r"[0-9]")
ARITHMETIC_OPERATOR_PATTERN = re.compile(r"[+\-×÷=]")


@dataclass(frozen=True, kw_only=True)
class CurrencyNames:
    unit: str
    units: str
    subunit: str
    subunits: str


POUND_NAMES = CurrencyNames(
    unit="pound", units="pounds", subunit="penny", subunits="pence"
)
DOLLAR_NAMES = CurrencyNames(
    unit="dollar", units="dollars", subunit="cent", subunits="cents"
)


def spell_currency(amount: str, names: CurrencyNames) -> str:
    """Reads an amount such as 6.24 as units and subunits, leaving the digits for the number rules."""
    parts = amount.replace(",", "").split(".")
    if len(parts) > 2:
        return f"{amount} {names.units}"
    else:
        pass
    units = int(parts[0]) if parts[0] else 0
    subunits = int(parts[1].ljust(2, "0")) if len(parts) > 1 and parts[1] else 0
    unit_name = names.unit if units == 1 else names.units
    subunit_name = names.subunit if subunits == 1 else names.subunits
    if units and subunits:
        return f"{units} {unit_name} and {subunits} {subunit_name}"
    elif units:
        return f"{units} {unit_name}"
    elif subunits:
        return f"{subunits} {subunit_name}"
    else:
        return f"zero {names.units}"


def spell_time(match: re.Match[str], number_speller: inflect.engine) -> str:
    """Reads H:MM as written, leaving any am or pm after it to the text."""
    hours, minutes = int(match.group(1)), int(match.group(2))
    hour_words = number_speller.number_to_words(hours)
    if minutes == 0 and hours <= 12:
        return f"{hour_words} o'clock"
    elif minutes == 0:
        return f"{hour_words} hundred"
    elif minutes < 10:
        return f"{hour_words} oh {number_speller.number_to_words(minutes)}"
    else:
        return f"{hour_words} {number_speller.number_to_words(minutes)}"


def spell_measurement(match: re.Match[str]) -> str:
    quantity, unit = match.group(1), match.group(3)
    is_singular = (
        match.group(2) is None and int(quantity.replace(unit, "").replace(".", "")) == 1
    )
    unit_name = MEASUREMENT_NAMES[unit][0 if is_singular else 1]
    return quantity.replace(unit, f" {unit_name}")


def spell_decimal(match: re.Match[str]) -> str:
    whole_part, fractional_part = match.group().split(".")
    return f"{whole_part} point {' '.join(fractional_part)}"


def spell_fraction(match: re.Match[str], number_speller: inflect.engine) -> str:
    numerator, denominator = map(int, match.group().split("/"))
    numerator_words = number_speller.number_to_words(numerator)
    if denominator == 2:
        return f"{numerator_words} {'half' if numerator == 1 else 'halves'}"
    elif denominator == 1:
        return numerator_words
    else:
        denominator_words = number_speller.ordinal(
            number_speller.number_to_words(denominator)
        )
        plural_suffix = "s" if numerator > 1 else ""
        return f"{numerator_words} {denominator_words}{plural_suffix}"


def spell_number(match: re.Match[str], number_speller: inflect.engine) -> str:
    """Reads 1001-2999 as years ("nineteen eighty-four") and other numbers as cardinals."""
    number = int(match.group())
    if number == 2000:
        return "two thousand"
    elif 2000 < number < 2010:
        return f"two thousand {number_speller.number_to_words(number % 100)}"
    elif 1000 < number < 3000 and number % 100 == 0:
        return f"{number_speller.number_to_words(number // 100)} hundred"
    elif 1000 < number < 3000:
        return number_speller.number_to_words(
            number, andword="", zero="oh", group=2
        ).replace(", ", " ")
    else:
        return number_speller.number_to_words(number, andword="")


def normalize_english_text(text: str, number_speller: inflect.engine) -> str:
    """Normalized English text: only letters, spaces and ' . , ? ! - remain."""
    text = PUNCTUATION_REPLACEMENT_PATTERN.sub(
        lambda match: PUNCTUATION_REPLACEMENTS[match.group()], text
    )
    if ARITHMETIC_OPERATOR_PATTERN.search(text) is not None:
        while ARITHMETIC_PATTERN.search(text) is not None:
            text = ARITHMETIC_PATTERN.sub(
                lambda match: match.group("left")
                + ARITHMETIC_WORDS[match.group("operator")]
                + match.group("right"),
                text,
            )
    else:
        pass
    if ASCII_DIGIT_PATTERN.search(text) is not None:
        text = NEGATIVE_INTEGER_PATTERN.sub(r"negative \1", text)
        text = COMMA_NUMBER_PATTERN.sub(
            lambda match: match.group().replace(",", ""), text
        )
        text = TIME_PATTERN.sub(lambda match: spell_time(match, number_speller), text)
        text = MEASUREMENT_PATTERN.sub(spell_measurement, text)
        text = POUNDS_PREFIX_PATTERN.sub(
            lambda match: spell_currency(match.group(1), POUND_NAMES), text
        )
        text = POUNDS_SUFFIX_PATTERN.sub(
            lambda match: spell_currency(match.group(1), POUND_NAMES), text
        )
        text = DOLLARS_PREFIX_PATTERN.sub(
            lambda match: spell_currency(match.group(1), DOLLAR_NAMES), text
        )
        text = DOLLARS_SUFFIX_PATTERN.sub(
            lambda match: spell_currency(match.group(1), DOLLAR_NAMES), text
        )
        text = DECIMAL_PATTERN.sub(spell_decimal, text)
        text = FRACTION_PATTERN.sub(
            lambda match: spell_fraction(match, number_speller), text
        )
        text = ORDINAL_PATTERN.sub(
            lambda match: number_speller.number_to_words(match.group()), text
        )
        text = NUMBER_PATTERN.sub(
            lambda match: spell_number(match, number_speller), text
        )
    else:
        pass
    if not text.isascii():
        text = "".join(
            character
            for character in unicodedata.normalize("NFD", text)
            if unicodedata.category(character) != "Mn"
        )
    else:
        pass
    text = text.replace("%", " percent")
    text = NON_ENGLISH_CHARACTER_PATTERN.sub("", text)
    text = THAT_IS_PATTERN.sub("that is", text)
    text = FOR_EXAMPLE_PATTERN.sub("for example", text)
    text = INNER_CAPITAL_PATTERN.sub(r" \1", text)
    return REPEATED_PUNCTUATION_PATTERN.sub(r"\1", text)
