# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2021 PaddlePaddle Authors.
"""Chinese readings of numbers: cardinals, digit strings, fractions, ranges and arithmetic."""

from __future__ import annotations

import re

DIGIT_WORDS = "零一二三四五六七八九"
# note (XXXXRT666): place-value unit by the number of digits below it.
PLACE_UNIT_WORDS = {1: "十", 2: "百", 3: "千", 4: "万", 8: "亿"}
SUPERSCRIPT_CHARACTERS = {
    "⁰": "0",
    "¹": "1",
    "²": "2",
    "³": "3",
    "⁴": "4",
    "⁵": "5",
    "⁶": "6",
    "⁷": "7",
    "⁸": "8",
    "⁹": "9",
    "ˣ": "x",
    "ʸ": "y",
    "ⁿ": "n",
}
SUPERSCRIPT_TO_ASCII = str.maketrans(SUPERSCRIPT_CHARACTERS)
SUPERSCRIPT_CLASS = f"[{''.join(SUPERSCRIPT_CHARACTERS)}]"
OPERATOR_WORDS = {"+": "加", "-": "减", "×": "乘", "÷": "除", "=": "等于"}
# note (XXXXRT666): measure words that follow a count; a longer unit starting with one of these characters is covered by it.
MEASURE_WORD_TEXT = (
    "[处台架枚趟幅平方堵间床株批项例列篇栋注亩封艘把目套段人所朵匹张座回场尾条个首阙阵网炮顶丘棵只支袭辆挑担"
    "颗壳窠曲墙群腔砣客贯扎捆刀令打手罗坡山岭江溪钟队单双对出口头脚板跳枝件贴针线管名位身堂课本页家户层丝毫厘"
    "分钱两斤铢石钧锱忽寸尺丈里寻常铺程米撮勺合升斗盘碗碟叠桶笼盆盒杯斛锅簋篮罐瓶壶卮盏箩箱煲啖袋钵年月日季刻"
    "时周天秒旬纪岁世更夜春夏秋冬代伏辈丸泡粒幢堆根道面片块元亿万千百吨角毛]|微克|公分|微米|小时|美元|十吨"
)
NUMBER_TEXT = r"-?(?<!\d)\d+(?:\.\d+)?|\.\d+"
ARITHMETIC_OPERAND_TEXT = (
    rf"(?:-?(?<!\d)\d+(?:\.\d+)?|\.\d+|[A-Za-z]){SUPERSCRIPT_CLASS}*"
)
DIGIT_OR_OPERATOR_CLASS = r"[\d+\-×÷=]"

FRACTION_PATTERN = re.compile(
    r"(?P<sign>-?)(?<!\d)(?P<numerator>\d+)/(?P<denominator>\d+)"
)
PERCENTAGE_PATTERN = re.compile(r"(?P<sign>-?)(?<!\d)(?P<number>\d+(?:\.\d+)?)%")
NEGATIVE_INTEGER_PATTERN = re.compile(r"-\d+")
SERIAL_NUMBER_PATTERN = re.compile(r"\d{3,}")
ARITHMETIC_PATTERN = re.compile(
    rf"(?P<left>{ARITHMETIC_OPERAND_TEXT})(?P<operator>[+\-×÷=])(?P<right>{ARITHMETIC_OPERAND_TEXT})"
)
SUPERSCRIPT_POWER_PATTERN = re.compile(f"{SUPERSCRIPT_CLASS}+")
DECIMAL_NUMBER_PATTERN = re.compile(r"-?(?<!\d)\d+\.\d+|\.\d+")
COUNTED_NUMBER_PATTERN = re.compile(
    rf"(?<!\d)(?P<digits>\d+)(?P<approximation>[多余几+])?(?={MEASURE_WORD_TEXT})"
)
NUMBER_PATTERN = re.compile(NUMBER_TEXT)
NUMBER_RANGE_PATTERN = re.compile(
    rf"(?<!{DIGIT_OR_OPERATOR_CLASS})(?P<start>-?\d+(?:\.\d+)?)[-~](?P<end>-?\d+(?:\.\d+)?)(?!{DIGIT_OR_OPERATOR_CLASS})"
)
VERSION_NUMBER_PATTERN = re.compile(r"(?<!\d)\d+(?:\.\d+){2,}")


def verbalize_digits(digits: str, *, read_one_as_yao: bool = False) -> str:
    """Read a digit string one digit at a time, as in years, serial and phone numbers."""
    words = "".join(DIGIT_WORDS[int(digit)] for digit in digits)
    return words.replace("一", "幺") if read_one_as_yao else words


def verbalize_place_values(digits: str) -> str:
    """Read a digit string with place units; zeros above the leading digit read as one 零."""
    significant_digits = digits.lstrip("0")
    if not significant_digits:
        return ""
    elif len(significant_digits) == 1:
        has_skipped_zeros = len(significant_digits) < len(digits)
        return ("零" if has_skipped_zeros else "") + verbalize_digits(
            significant_digits
        )
    else:
        unit_power = max(
            power for power in PLACE_UNIT_WORDS if power < len(significant_digits)
        )
        higher_words = verbalize_place_values(digits[:-unit_power])
        lower_words = verbalize_place_values(digits[-unit_power:])
        return higher_words + PLACE_UNIT_WORDS[unit_power] + lower_words


def verbalize_cardinal(digits: str) -> str:
    """Read an unsigned integer digit string as a cardinal number, e.g. 105 as 一百零五."""
    if not digits:
        return ""
    elif not digits.lstrip("0"):
        return DIGIT_WORDS[0]
    else:
        words = verbalize_place_values(digits.lstrip("0"))
        return words[1:] if words.startswith("一十") else words


def verbalize_number(number_text: str) -> str:
    """Read an unsigned decimal such as 12.50 as 十二点五零; trailing zeros collapse to one."""
    integer_digits, _, fraction_digits = number_text.partition(".")
    if fraction_digits.endswith("0"):
        fraction_digits = fraction_digits.rstrip("0") + "0"
    else:
        pass
    integer_words = verbalize_cardinal(integer_digits)
    if fraction_digits:
        return f"{integer_words or DIGIT_WORDS[0]}点{verbalize_digits(fraction_digits)}"
    else:
        return integer_words


def verbalize_signed_number(number_text: str) -> str:
    """Read a decimal with an optional minus sign, e.g. -1.5 as 负一点五."""
    if number_text.startswith("-"):
        return f"负{verbalize_number(number_text[1:])}"
    else:
        return verbalize_number(number_text)


def read_number(match: re.Match[str]) -> str:
    return verbalize_signed_number(match[0])


def read_fraction(match: re.Match[str]) -> str:
    sign = "负" if match["sign"] else ""
    numerator = verbalize_cardinal(match["numerator"])
    return f"{sign}{verbalize_cardinal(match['denominator'])}分之{numerator}"


def read_percentage(match: re.Match[str]) -> str:
    sign = "负" if match["sign"] else ""
    return f"{sign}百分之{verbalize_number(match['number'])}"


def read_serial_number(match: re.Match[str]) -> str:
    return verbalize_digits(match[0], read_one_as_yao=True)


def read_arithmetic(match: re.Match[str]) -> str:
    return f"{match['left']}{OPERATOR_WORDS[match['operator']]}{match['right']}"


def read_superscript_power(match: re.Match[str]) -> str:
    return f"的{match[0].translate(SUPERSCRIPT_TO_ASCII)}次方"


def read_counted_number(match: re.Match[str]) -> str:
    number_words = verbalize_cardinal(match["digits"])
    approximation = match["approximation"] or ""
    count_words = "两" if number_words == "二" else number_words
    return count_words + ("多" if approximation == "+" else approximation)


def read_number_range(match: re.Match[str]) -> str:
    start_words = verbalize_signed_number(match["start"])
    return f"{start_words}到{verbalize_signed_number(match['end'])}"


def read_version_number(match: re.Match[str]) -> str:
    return "点".join(verbalize_digits(part) for part in match[0].split("."))
