# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2021 PaddlePaddle Authors.
"""Chinese text normalization: sentence splitting and Chinese readings of numbers, dates, units and symbols."""

from __future__ import annotations

import re
import string

from opencc import OpenCC

from sglang_omni.models.gpt_sovits.frontend.chinese_normalization_numbers import (
    ARITHMETIC_PATTERN,
    COUNTED_NUMBER_PATTERN,
    DECIMAL_NUMBER_PATTERN,
    FRACTION_PATTERN,
    NEGATIVE_INTEGER_PATTERN,
    NUMBER_PATTERN,
    NUMBER_RANGE_PATTERN,
    NUMBER_TEXT,
    PERCENTAGE_PATTERN,
    SERIAL_NUMBER_PATTERN,
    SUPERSCRIPT_POWER_PATTERN,
    VERSION_NUMBER_PATTERN,
    read_arithmetic,
    read_counted_number,
    read_fraction,
    read_number,
    read_number_range,
    read_percentage,
    read_serial_number,
    read_superscript_power,
    read_version_number,
    verbalize_cardinal,
    verbalize_digits,
    verbalize_number,
)

FULL_WIDTH_OFFSET = 0xFEE0
FULL_WIDTH_LETTERS_TO_ASCII = str.maketrans(
    {
        chr(ord(character) + FULL_WIDTH_OFFSET): character
        for character in string.ascii_letters
    }
)
# note (XXXXRT666): Unicode decimal digits other than 0-9, such as full-width and Arabic-Indic digits; each reads as its ASCII digit.
NON_ASCII_DIGIT_PATTERN = re.compile(r"[^\D0-9]")
# note (XXXXRT666): every number, date, unit, arithmetic and superscript rule requires at least one of these characters.
NORMALIZATION_TRIGGER_PATTERN = re.compile(r"[0-9A-Za-z⁰¹²³⁴⁵⁶⁷⁸⁹ˣʸⁿ]")
SPLIT_REMOVED_CHARACTERS = str.maketrans("", "", " —《》【】<>{}()（）#&@“”^_|\\")
SENTENCE_END_PATTERN = re.compile(r"[：、，；。？！,;?!][”’]?")
NEWLINE_RUN_PATTERN = re.compile(r"\n+")
SYMBOL_WORDS = str.maketrans(
    {
        **dict(zip("①②③④⑤⑥⑦⑧⑨⑩", "一二三四五六七八九十")),
        "/": "每",
        "+": "加",
        "-": "减",
        "×": "乘",
        "÷": "除",
        "=": "等",
        "α": "阿尔法",
        "β": "贝塔",
        "γ": "伽玛",
        "Γ": "伽玛",
        "δ": "德尔塔",
        "Δ": "德尔塔",
        "ε": "艾普西龙",
        "ζ": "捷塔",
        "η": "依塔",
        "θ": "西塔",
        "Θ": "西塔",
        "ι": "艾欧塔",
        "κ": "喀帕",
        "λ": "拉姆达",
        "Λ": "拉姆达",
        "μ": "缪",
        "ν": "拗",
        "ξ": "克西",
        "Ξ": "克西",
        "ο": "欧米克伦",
        "π": "派",
        "Π": "派",
        "ρ": "肉",
        "ς": "西格玛",
        "Σ": "西格玛",
        "σ": "西格玛",
        "τ": "套",
        "υ": "宇普西龙",
        "φ": "服艾",
        "Φ": "服艾",
        "χ": "器",
        "ψ": "普赛",
        "Ψ": "普赛",
        "ω": "欧米伽",
        "Ω": "欧米伽",
    }
)
# note (XXXXRT666): replaced in this order, so each symbol comes before the shorter symbols it contains.
MEASURE_UNIT_WORDS = {
    "cm2": "平方厘米",
    "cm²": "平方厘米",
    "cm3": "立方厘米",
    "cm³": "立方厘米",
    "cm": "厘米",
    "db": "分贝",
    "ds": "毫秒",
    "kg": "千克",
    "km": "千米",
    "m2": "平方米",
    "m²": "平方米",
    "m³": "立方米",
    "m3": "立方米",
    "mm": "毫米",
    "ml": "毫升",
    "m": "米",
    "s": "秒",
}

DATE_PATTERN = re.compile(
    r"(?P<year>\d{4}|\d{2})年(?:(?P<month>0?[1-9]|1[0-2])月)?"
    r"(?:(?P<day>0?[1-9]|[12][0-9]|30|31)(?P<day_suffix>[日号]))?"
)
NUMERIC_DATE_PATTERN = re.compile(
    r"(?P<year>\d{4})(?P<separator>[- /.])(?P<month>0[1-9]|1[012])(?P=separator)(?P<day>0[1-9]|[12][0-9]|3[01])"
)
CLOCK_TIME_PATTERN = re.compile(
    r"(?P<hour>[01]?[0-9]|2[0-3]):(?P<minute>[0-5][0-9])(?::(?P<second>[0-5][0-9]))?"
)
CLOCK_TIME_RANGE_PATTERN = re.compile(
    r"(?P<hour>[01]?[0-9]|2[0-3]):(?P<minute>[0-5][0-9])(?::(?P<second>[0-5][0-9]))?[~-]"
    r"(?P<end_hour>[01]?[0-9]|2[0-3]):(?P<end_minute>[0-5][0-9])(?::(?P<end_second>[0-5][0-9]))?"
)
TEMPERATURE_UNIT_TEXT = "°C|℃|度|摄氏度"
TEMPERATURE_PATTERN = re.compile(
    rf"(?P<sign>-?)(?<!\d)(?P<number>\d+(?:\.\d+)?)(?P<unit>{TEMPERATURE_UNIT_TEXT})"
)
RANGE_UNIT_TEXT = "|".join(("%", TEMPERATURE_UNIT_TEXT, *MEASURE_UNIT_WORDS))
UNIT_RANGE_PATTERN = re.compile(
    rf"(?:{NUMBER_TEXT})(?:{RANGE_UNIT_TEXT})~(?:{NUMBER_TEXT})(?:{RANGE_UNIT_TEXT})"
)
MOBILE_NUMBER_PATTERN = re.compile(
    r"(?<!\d)(?:\+?86 ?)?1(?:[38]\d|5[0-35-9]|7[678]|9[89])\d{8}(?!\d)"
)
LANDLINE_NUMBER_PATTERN = re.compile(
    r"(?<!\d)(?:0(?:10|2[1-3]|[3-9]\d{2})-?)?[1-9]\d{6,7}(?!\d)"
)
SERVICE_NUMBER_PATTERN = re.compile(r"400-?\d{3}-?\d{4}")
CURRENCY_WORDS = {"¥": "元", "￥": "元", "$": "美元", "€": "欧元", "£": "英镑"}
CURRENCY_AMOUNT_PATTERN = re.compile(
    r"(?P<symbol>[¥￥$€£])(?P<number>\d+(?:\.\d+)?)(?P<unit>元|块|美元|欧元|英镑)?"
)


def fold_to_ascii_digit(match: re.Match[str]) -> str:
    return str(int(match[0]))


def read_date(match: re.Match[str]) -> str:
    month_words = f"{verbalize_cardinal(match['month'])}月" if match["month"] else ""
    day_words = (
        f"{verbalize_cardinal(match['day'])}{match['day_suffix']}"
        if match["day"]
        else ""
    )
    return f"{verbalize_digits(match['year'])}年{month_words}{day_words}"


def read_numeric_date(match: re.Match[str]) -> str:
    month_words = verbalize_cardinal(match["month"])
    day_words = verbalize_cardinal(match["day"])
    return f"{verbalize_digits(match['year'])}年{month_words}月{day_words}日"


def verbalize_clock_field(two_digits: str) -> str:
    """Read a nonzero minute or second field, keeping a leading zero as 零."""
    leading_zero_words = "零" if two_digits.startswith("0") else ""
    return leading_zero_words + verbalize_cardinal(two_digits.lstrip("0"))


def verbalize_clock_time(
    hour_digits: str, minute_digits: str, second_digits: str | None
) -> str:
    """Read a clock time such as 8:05:30; minute 30 reads as 半."""
    words = f"{verbalize_cardinal(hour_digits)}点"
    if not minute_digits.lstrip("0"):
        pass
    elif int(minute_digits) == 30:
        words += "半"
    else:
        words += f"{verbalize_clock_field(minute_digits)}分"
    if second_digits and second_digits.lstrip("0"):
        words += f"{verbalize_clock_field(second_digits)}秒"
    else:
        pass
    return words


def read_clock_time(match: re.Match[str]) -> str:
    return verbalize_clock_time(match["hour"], match["minute"], match["second"])


def read_clock_time_range(match: re.Match[str]) -> str:
    start_words = verbalize_clock_time(match["hour"], match["minute"], match["second"])
    end_words = verbalize_clock_time(
        match["end_hour"], match["end_minute"], match["end_second"]
    )
    return f"{start_words}至{end_words}"


def read_unit_range(match: re.Match[str]) -> str:
    return match[0].replace("~", "至")


def read_temperature(match: re.Match[str]) -> str:
    sign = "零下" if match["sign"] else ""
    unit_words = "摄氏度" if match["unit"] == "摄氏度" else "度"
    return f"{sign}{verbalize_number(match['number'])}{unit_words}"


def read_mobile_number(match: re.Match[str]) -> str:
    return "，".join(
        verbalize_digits(part, read_one_as_yao=True)
        for part in match[0].strip("+").split()
    )


def read_landline_number(match: re.Match[str]) -> str:
    return "，".join(
        verbalize_digits(part, read_one_as_yao=True) for part in match[0].split("-")
    )


def read_currency_amount(match: re.Match[str]) -> str:
    """Read ¥6999 as 六千九百九十九元; a unit already written after the amount replaces the symbol's."""
    unit_words = match["unit"] or CURRENCY_WORDS[match["symbol"]]
    return f"{verbalize_number(match['number'])}{unit_words}"


def normalize_chinese_sentences(
    text: str, traditional_to_simplified: OpenCC
) -> list[str]:
    """Splits text into sentences and writes every number, date, unit and symbol in them in simplified Chinese characters."""
    text = text.translate(SPLIT_REMOVED_CHARACTERS)
    text = SENTENCE_END_PATTERN.sub(r"\g<0>\n", text).strip()
    sentences: list[str] = []
    for raw_sentence in NEWLINE_RUN_PATTERN.split(text):
        sentence = traditional_to_simplified.convert(raw_sentence.strip())
        sentence = sentence.translate(FULL_WIDTH_LETTERS_TO_ASCII)
        sentence = NON_ASCII_DIGIT_PATTERN.sub(fold_to_ascii_digit, sentence)
        if NORMALIZATION_TRIGGER_PATTERN.search(sentence) is not None:
            sentence = DATE_PATTERN.sub(read_date, sentence)
            sentence = NUMERIC_DATE_PATTERN.sub(read_numeric_date, sentence)
            sentence = CLOCK_TIME_RANGE_PATTERN.sub(read_clock_time_range, sentence)
            sentence = CLOCK_TIME_PATTERN.sub(read_clock_time, sentence)
            sentence = UNIT_RANGE_PATTERN.sub(read_unit_range, sentence)
            sentence = TEMPERATURE_PATTERN.sub(read_temperature, sentence)
            for unit_symbol, unit_words in MEASURE_UNIT_WORDS.items():
                sentence = sentence.replace(unit_symbol, unit_words)
            sentence = LANDLINE_NUMBER_PATTERN.sub(read_landline_number, sentence)
            sentence = SERVICE_NUMBER_PATTERN.sub(read_landline_number, sentence)
            # note (XXXXRT666): chained operators share operands, so one pass reads every other operator.
            while ARITHMETIC_PATTERN.search(sentence):
                sentence = ARITHMETIC_PATTERN.sub(read_arithmetic, sentence)
            sentence = SUPERSCRIPT_POWER_PATTERN.sub(read_superscript_power, sentence)
            sentence = FRACTION_PATTERN.sub(read_fraction, sentence)
            sentence = PERCENTAGE_PATTERN.sub(read_percentage, sentence)
            sentence = MOBILE_NUMBER_PATTERN.sub(read_mobile_number, sentence)
            sentence = NUMBER_RANGE_PATTERN.sub(read_number_range, sentence)
            sentence = CURRENCY_AMOUNT_PATTERN.sub(read_currency_amount, sentence)
            sentence = NEGATIVE_INTEGER_PATTERN.sub(read_number, sentence)
            sentence = VERSION_NUMBER_PATTERN.sub(read_version_number, sentence)
            sentence = DECIMAL_NUMBER_PATTERN.sub(read_number, sentence)
            sentence = COUNTED_NUMBER_PATTERN.sub(read_counted_number, sentence)
            sentence = SERIAL_NUMBER_PATTERN.sub(read_serial_number, sentence)
            sentence = NUMBER_PATTERN.sub(read_number, sentence)
        else:
            pass
        sentences.append(sentence.translate(SYMBOL_WORDS))
    return sentences
