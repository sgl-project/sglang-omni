# SPDX-License-Identifier: Apache-2.0
"""Render stable English and Chinese numeral prefixes for speech."""

from __future__ import annotations

import re

from sglang_omni.preprocessing.numerals import (
    EnglishNumerals,
    chinese_digits,
    chinese_group,
    english_digits,
)

CJK_PATTERN = re.compile(r"[\u3400-\u9fff]")
NUMBER_PATTERN = re.compile(
    r"(?P<cur>[$\u20ac\u00a3\u00a5])?(?P<num>\d+(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"(?P<scale> (?:thousand|million|billion|trillion)\b)?"
    r"(?:(?P<time>:\d{2})|(?P<ord>st|nd|rd|th)\b|(?P<pct>\s?%)|(?P<deg>\s?\u00b0\s?[CF])\b)?"
)
RANGE_PATTERN = re.compile(r"\s?[-\u2013~]\s?(?=[$\u20ac\u00a3\u00a5]?\d)")
CURRENCY_SYMBOLS = "$\u20ac\u00a3\u00a5"
RANGE_SEPARATORS = "-\u2013~"
SCALE_WORDS = ("thousand", "million", "billion", "trillion")
MAX_SCALE_PREFIX_LENGTH = 9

MAX_ENGLISH_CARDINAL_DIGITS = 15
MIN_SPOKEN_YEAR = 1100
MAX_SPOKEN_YEAR = 2099
MAX_CHINESE_CARDINAL_DIGITS = 12
CHINESE_MOBILE_NUMBER_DIGITS = 11

ENGLISH = EnglishNumerals(tens_separator="-", largest_scale=10**12)
EN_CURRENCIES = {
    "$": ("dollar", "dollars", "cent", "cents"),
    "\u20ac": ("euro", "euros", "cent", "cents"),
    "\u00a3": ("pound", "pounds", "penny", "pence"),
    "\u00a5": ("yuan", "yuan", "fen", "fen"),
}
ZH_CURRENCIES = {
    "$": "\u7f8e\u5143",
    "\u20ac": "\u6b27\u5143",
    "\u00a3": "\u82f1\u9551",
    "\u00a5": "\u5143",
}
ZH_TWO_CLASSIFIERS = "\u4e2a\u53ea\u4ef6\u4f4d\u6761\u6b21\u5929\u5e74\u6708\u5c81\u672c\u53f0\u5f20\u8f86"


def english_number_to_words(raw_number: str, *, allow_year: bool) -> str:
    whole, _, fraction = raw_number.replace(",", "").partition(".")
    if len(whole) > MAX_ENGLISH_CARDINAL_DIGITS:
        words = english_digits(whole)
    elif (
        allow_year
        and not fraction
        and "," not in raw_number
        and len(whole) == 4
        and MIN_SPOKEN_YEAR <= int(whole) <= MAX_SPOKEN_YEAR
    ):
        words = ENGLISH.year(int(whole))
    else:
        words = ENGLISH.cardinal(int(whole))
    if fraction:
        return f"{words} point {english_digits(fraction)}"
    else:
        return words


def chinese_integer_to_words(number: int) -> str:
    if number < 10000:
        return chinese_group(str(number))
    else:
        pass
    parts: list[str] = []
    big_units = ("", "\u4e07", "\u4ebf", "\u4e07\u4ebf")
    unit_index = 0
    remaining = number
    lower_chunk_needs_zero = False
    while remaining > 0:
        remaining, chunk = divmod(remaining, 10000)
        if chunk != 0:
            chunk_text = chinese_group(str(chunk), is_leading=remaining == 0)
            if parts and lower_chunk_needs_zero:
                parts.append("\u96f6")
            else:
                pass
            parts.append(chunk_text + big_units[unit_index])
        else:
            pass
        lower_chunk_needs_zero = chunk < 1000
        unit_index += 1
    return "".join(reversed(parts))


def chinese_number_to_words(raw_number: str, following_text: str) -> str:
    whole, _, fraction = raw_number.replace(",", "").partition(".")
    if following_text.startswith("\u5e74") and len(whole) == 4 and not fraction:
        return chinese_digits(whole)
    else:
        pass
    if len(whole) > MAX_CHINESE_CARDINAL_DIGITS or (
        len(whole) == CHINESE_MOBILE_NUMBER_DIGITS
        and whole.startswith("1")
        and whole[1] in "3456789"
        and not fraction
        and "," not in raw_number
    ):
        words = chinese_digits(whole)
    else:
        words = chinese_integer_to_words(int(whole))
    if (
        whole == "2"
        and not fraction
        and bool(following_text[:1])
        and following_text[:1] in ZH_TWO_CLASSIFIERS
    ):
        words = "\u4e24"
    else:
        pass
    if fraction:
        return f"{words}\u70b9{chinese_digits(fraction)}"
    else:
        return words


def format_matched_number(
    match: re.Match[str], full_text: str, is_chinese: bool
) -> str:
    currency = match.group("cur")
    raw_number = match.group("num")
    following_text = full_text[match.end() : match.end() + 2]
    if is_chinese:
        words = chinese_number_to_words(raw_number, following_text)
        if match.group("pct"):
            return f"\u767e\u5206\u4e4b{words}"
        elif match.group("time"):
            minutes = int(match.group("time")[1:])
            if minutes == 0:
                return f"{words}\u70b9"
            elif minutes < 10:
                return f"{words}\u70b9\u96f6{chinese_integer_to_words(minutes)}\u5206"
            else:
                return f"{words}\u70b9{chinese_integer_to_words(minutes)}\u5206"
        elif match.group("deg"):
            unit = (
                "\u6444\u6c0f\u5ea6"
                if match.group("deg").strip().endswith("C")
                else "\u534e\u6c0f\u5ea6"
            )
            return f"{words}{unit}"
        else:
            suffix = ZH_CURRENCIES[currency] if currency else ""
            return f"{words}{suffix}"
    else:
        if match.group("time"):
            hours = int(raw_number.replace(",", "").split(".")[0])
            minutes = int(match.group("time")[1:])
            hour_words = ENGLISH.cardinal(hours)
            if minutes == 0:
                return hour_words
            elif minutes < 10:
                return f"{hour_words} oh {ENGLISH.cardinal(minutes)}"
            else:
                return f"{hour_words} {ENGLISH.cardinal(minutes)}"
        elif match.group("ord") and "." not in raw_number:
            return ENGLISH.ordinal(int(raw_number.replace(",", "")))
        else:
            pass
        scale = match.group("scale") or ""
        if currency and scale:
            num_words = english_number_to_words(raw_number, allow_year=False)
            return f"{num_words}{scale} {EN_CURRENCIES[currency][1]}"
        elif currency:
            one_unit, many_unit, sub_one, sub_many = EN_CURRENCIES[currency]
            whole, _, fraction = raw_number.replace(",", "").partition(".")
            if len(fraction) > 2:
                return f"{english_number_to_words(raw_number, allow_year=False)} {many_unit}"
            else:
                fraction = fraction.ljust(2, "0")
            unit = one_unit if whole == "1" else many_unit
            words = f"{english_number_to_words(whole, allow_year=False)} {unit}"
            if int(fraction) != 0:
                sub_unit = sub_one if fraction == "01" else sub_many
                words = f"{words} and {ENGLISH.cardinal(int(fraction))} {sub_unit}"
            else:
                pass
            return words
        else:
            allow_year = not match.group("pct") and not match.group("deg") and not scale
            words = english_number_to_words(raw_number, allow_year=allow_year) + scale
            if match.group("pct"):
                return f"{words} percent"
            elif match.group("deg"):
                unit = (
                    "Celsius"
                    if match.group("deg").strip().endswith("C")
                    else "Fahrenheit"
                )
                return f"{words} degrees {unit}"
            else:
                return words


def spoken_number_words(text: str, *, source_start: int = 0) -> tuple[str, list[int]]:
    """Convert numbers to spoken words and map each output character to its source end offset."""
    is_chinese = bool(CJK_PATTERN.search(text))
    output_characters: list[str] = []
    source_ends: list[int] = []
    cursor = source_start
    matches = list(NUMBER_PATTERN.finditer(text, source_start))
    for match_index, match in enumerate(matches):
        if match.start() < cursor:
            continue
        else:
            pass
        glued_left = (
            match.start() > 0 and text[match.start() - 1].isalpha() and not is_chinese
        )
        glued_right = (
            match.end() < len(text)
            and text[match.end()].isalpha()
            and not is_chinese
            and not match.group("ord")
        )
        if glued_left or glued_right:
            continue
        else:
            pass
        for character_index in range(cursor, match.start()):
            output_characters.append(text[character_index])
            source_ends.append(character_index + 1)
        words = format_matched_number(match, text, is_chinese)
        span_end = match.end()
        next_match = (
            matches[match_index + 1] if match_index + 1 < len(matches) else None
        )
        range_gap = RANGE_PATTERN.match(text, span_end)
        if (
            next_match is not None
            and range_gap is not None
            and range_gap.end() == next_match.start()
        ):
            connector = "\u5230" if is_chinese else " to "
            words = f"{words}{connector}{format_matched_number(next_match, text, is_chinese)}"
            span_end = next_match.end()
        else:
            pass
        if not is_chinese and output_characters and output_characters[-1].isdigit():
            words = f" {words}"
        else:
            pass
        output_characters.extend(words)
        source_ends.extend([span_end] * len(words))
        cursor = span_end
    for character_index in range(cursor, len(text)):
        output_characters.append(text[character_index])
        source_ends.append(character_index + 1)
    return "".join(output_characters), source_ends


def growing_tail_start(text: str, end: int) -> int | None:
    """Earliest start offset of a trailing growing number, range, degree, or currency span."""
    if end == 0:
        return None
    else:
        pass
    cursor = end
    has_trailing_letters = False
    if cursor > 0 and text[cursor - 1].isascii() and text[cursor - 1].isalpha():
        letter_end = cursor
        while cursor > 0 and text[cursor - 1].isascii() and text[cursor - 1].isalpha():
            cursor -= 1
        if letter_end - cursor == 1 and text[cursor] in "CF":
            degree_cursor = cursor
            if degree_cursor > 0 and text[degree_cursor - 1].isspace():
                degree_cursor -= 1
            else:
                pass
            if degree_cursor > 0 and text[degree_cursor - 1] == "\u00b0":
                degree_cursor -= 1
                if degree_cursor > 0 and text[degree_cursor - 1].isspace():
                    degree_cursor -= 1
                else:
                    pass
                cursor = degree_cursor
            else:
                has_trailing_letters = True
        else:
            has_trailing_letters = True
    elif cursor > 0 and text[cursor - 1] == "\u00b0":
        cursor -= 1
        if cursor > 0 and text[cursor - 1].isspace():
            cursor -= 1
        else:
            pass
    elif cursor >= 2 and text[cursor - 1].isspace() and text[cursor - 2] == "\u00b0":
        cursor -= 2
        if cursor > 0 and text[cursor - 1].isspace():
            cursor -= 1
        else:
            pass
    else:
        pass

    if has_trailing_letters and not (cursor > 0 and text[cursor - 1].isdecimal()):
        return None
    else:
        pass

    right_run_end = cursor
    while cursor > 0 and (text[cursor - 1].isdecimal() or text[cursor - 1] in ",.:"):
        cursor -= 1
    best_start: int | None = None
    first_right_digit = cursor
    while first_right_digit < right_run_end and not text[first_right_digit].isdecimal():
        first_right_digit += 1
    if first_right_digit < right_run_end:
        best_start = (
            first_right_digit - 1
            if first_right_digit > 0 and text[first_right_digit - 1] in CURRENCY_SYMBOLS
            else first_right_digit
        )
    else:
        pass

    range_cursor = cursor
    if range_cursor > 0 and text[range_cursor - 1] in CURRENCY_SYMBOLS:
        range_cursor -= 1
    else:
        pass
    if range_cursor > 0 and text[range_cursor - 1].isspace():
        range_cursor -= 1
    else:
        pass
    if range_cursor > 0 and text[range_cursor - 1] in RANGE_SEPARATORS:
        range_cursor -= 1
        if range_cursor > 0 and text[range_cursor - 1].isspace():
            range_cursor -= 1
        else:
            pass
        left_run_end = range_cursor
        while range_cursor > 0 and (
            text[range_cursor - 1].isdecimal() or text[range_cursor - 1] in ",.:"
        ):
            range_cursor -= 1
        first_left_digit = range_cursor
        while (
            first_left_digit < left_run_end and not text[first_left_digit].isdecimal()
        ):
            first_left_digit += 1
        if first_left_digit < left_run_end:
            left_start = (
                first_left_digit - 1
                if first_left_digit > 0
                and text[first_left_digit - 1] in CURRENCY_SYMBOLS
                else first_left_digit
            )
            best_start = (
                left_start if best_start is None else min(best_start, left_start)
            )
        else:
            pass
    else:
        pass

    if best_start is not None:
        return best_start
    elif text[end - 1] in CURRENCY_SYMBOLS:
        return end - 1
    else:
        return None


def scale_tail_match(text: str, end: int) -> tuple[int, str] | None:
    """Start offset and partial scale word when text ends with a number plus partial scale suffix."""
    word_start = end
    while (
        word_start > 0
        and "a" <= text[word_start - 1] <= "z"
        and end - word_start < MAX_SCALE_PREFIX_LENGTH
    ):
        word_start -= 1
    if word_start == 0 or text[word_start - 1] != " ":
        return None
    else:
        pass
    scale_prefix = text[word_start:end]
    number_cursor = word_start - 1
    right_run_end = number_cursor
    while number_cursor > 0 and (
        text[number_cursor - 1].isdecimal() or text[number_cursor - 1] in ",."
    ):
        number_cursor -= 1
    first_right_digit = number_cursor
    while first_right_digit < right_run_end and not text[first_right_digit].isdecimal():
        first_right_digit += 1
    if first_right_digit >= right_run_end:
        return None
    else:
        pass
    best_start = (
        first_right_digit - 1
        if first_right_digit > 0 and text[first_right_digit - 1] in CURRENCY_SYMBOLS
        else first_right_digit
    )
    candidate_boundaries = (
        (first_right_digit - 1, first_right_digit)
        if first_right_digit > 0 and text[first_right_digit - 1] in CURRENCY_SYMBOLS
        else (first_right_digit,)
    )
    for boundary in candidate_boundaries:
        range_cursor = boundary
        if range_cursor > 0 and text[range_cursor - 1].isspace():
            range_cursor -= 1
        else:
            pass
        if range_cursor > 0 and text[range_cursor - 1] in RANGE_SEPARATORS:
            range_cursor -= 1
            if range_cursor > 0 and text[range_cursor - 1].isspace():
                range_cursor -= 1
            else:
                pass
            left_run_end = range_cursor
            while range_cursor > 0 and (
                text[range_cursor - 1].isdecimal() or text[range_cursor - 1] in ",."
            ):
                range_cursor -= 1
            first_left_digit = range_cursor
            while (
                first_left_digit < left_run_end
                and not text[first_left_digit].isdecimal()
            ):
                first_left_digit += 1
            if first_left_digit < left_run_end:
                left_start = (
                    first_left_digit - 1
                    if first_left_digit > 0
                    and text[first_left_digit - 1] in CURRENCY_SYMBOLS
                    else first_left_digit
                )
                best_start = min(best_start, left_start)
            else:
                pass
        else:
            pass
    return best_start, scale_prefix


def stable_text_length(text: str, finished: bool = False) -> int:
    """Return the prefix length of streaming text safe to normalize without trailing-number ambiguity."""
    end = len(text)
    while end and text[end - 1] == "\ufffd":
        end -= 1
    if finished:
        return end
    else:
        pass
    # note (0xtoward): Check before a trailing newline too so unfinished chunks hold numerals across newline boundaries.
    candidate_ends = (end, end - 1) if end > 0 and text[end - 1] == "\n" else (end,)
    earliest_grow_start: int | None = None
    for candidate_end in candidate_ends:
        grow_start = growing_tail_start(text, candidate_end)
        if grow_start is not None:
            earliest_grow_start = (
                grow_start
                if earliest_grow_start is None
                else min(earliest_grow_start, grow_start)
            )
        else:
            pass
    if earliest_grow_start is not None:
        return earliest_grow_start
    else:
        pass
    earliest_scale_start: int | None = None
    for candidate_end in candidate_ends:
        scale_match = scale_tail_match(text, candidate_end)
        if scale_match is not None and any(
            word.startswith(scale_match[1]) for word in SCALE_WORDS
        ):
            earliest_scale_start = (
                scale_match[0]
                if earliest_scale_start is None
                else min(earliest_scale_start, scale_match[0])
            )
        else:
            pass
    if earliest_scale_start is not None:
        return earliest_scale_start
    else:
        return end
