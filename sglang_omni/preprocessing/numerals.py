# SPDX-License-Identifier: Apache-2.0
"""English and Chinese numeral rendering for speech and alignment."""

from dataclasses import dataclass
from typing import Literal

CHINESE_DIGITS = "零一二三四五六七八九"
CHINESE_UNITS = ("", "十", "百", "千")
ENGLISH_ONES = (
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
)
ENGLISH_TENS = (
    "",
    "",
    "twenty",
    "thirty",
    "forty",
    "fifty",
    "sixty",
    "seventy",
    "eighty",
    "ninety",
)
ENGLISH_SCALES = (
    (10**12, "trillion"),
    (10**9, "billion"),
    (10**6, "million"),
    (1000, "thousand"),
    (100, "hundred"),
)
ENGLISH_ORDINALS = {
    "one": "first",
    "two": "second",
    "three": "third",
    "five": "fifth",
    "eight": "eighth",
    "nine": "ninth",
    "twelve": "twelfth",
}


def chinese_digits(digits: str) -> str:
    return "".join(CHINESE_DIGITS[int(digit)] for digit in digits)


def chinese_group(digits: str, *, is_leading: bool = True) -> str:
    """Read up to four digits, omitting the one in ten only at the start of a number."""
    if int(digits) == 0:
        return CHINESE_DIGITS[0]
    else:
        spoken = ""
        for position, digit in enumerate(reversed(digits)):
            if digit == "0":
                spoken = (
                    "零" if spoken and not spoken.startswith("零") else ""
                ) + spoken
            elif is_leading and position == 1 and digit == "1" and len(digits) == 2:
                spoken = "十" + spoken
            else:
                spoken = CHINESE_DIGITS[int(digit)] + CHINESE_UNITS[position] + spoken
        return spoken.rstrip("零")


def english_digits(digits: str) -> str:
    return " ".join(ENGLISH_ONES[int(digit)] for digit in digits)


@dataclass(frozen=True, kw_only=True)
class EnglishNumerals:
    """Render English numbers with the compound spelling and scale vocabulary of the reader."""

    tens_separator: Literal["-", " "]
    largest_scale: int

    def cardinal(self, number: int) -> str:
        if number < 20:
            return ENGLISH_ONES[number]
        elif number < 100:
            tens, ones = divmod(number, 10)
            return (
                ENGLISH_TENS[tens]
                if ones == 0
                else f"{ENGLISH_TENS[tens]}{self.tens_separator}{ENGLISH_ONES[ones]}"
            )
        else:
            scale, scale_name = next(
                (scale, scale_name)
                for scale, scale_name in ENGLISH_SCALES
                if scale <= self.largest_scale and number >= scale
            )
            scale_count, remainder = divmod(number, scale)
            words = f"{self.cardinal(scale_count)} {scale_name}"
            return words if remainder == 0 else f"{words} {self.cardinal(remainder)}"

    def ordinal(self, number: int) -> str:
        words = self.cardinal(number)
        last_word = words.rsplit(" ", 1)[-1].rsplit("-", 1)[-1]
        if last_word in ENGLISH_ORDINALS:
            ordinal_word = ENGLISH_ORDINALS[last_word]
        elif last_word.endswith("y"):
            ordinal_word = f"{last_word[:-1]}ieth"
        else:
            ordinal_word = f"{last_word}th"
        return words.removesuffix(last_word) + ordinal_word

    def year(self, number: int) -> str:
        if 2000 <= number < 2010:
            return self.cardinal(number)
        else:
            century, year_in_century = divmod(number, 100)
            century_words = self.cardinal(century)
            if year_in_century == 0:
                return f"{century_words} hundred"
            elif year_in_century < 10:
                return f"{century_words} oh {self.cardinal(year_in_century)}"
            else:
                return f"{century_words} {self.cardinal(year_in_century)}"
