# SPDX-License-Identifier: Apache-2.0
"""Normalize fractions and long numbers for speech while preserving display text."""

import re

DIGITS = "零一二三四五六七八九"
EMOJI = re.compile(
    r"(?:[0-9#*]\ufe0f?\u20e3|[\U0001f000-\U0001faff\u2600-\u27bf"
    r"\ufe00-\ufe0f\U000e0020-\U000e007f\U000e0100-\U000e01ef"
    r"\u200d\u20e3©®‼⁉™ℹ〰〽㊗㊙])+"
)
KEYCAP_PREFIX = re.compile(r"[0-9#*]\ufe0f?\Z")
FRACTION = re.compile(
    r"(?<![A-Za-z0-9_./])([+-]?[0-9]+)[ \t\r\n]*/[ \t\r\n]*([0-9]+)(?![A-Za-z0-9_./])"
)
TAIL = re.compile(r"[0-9,/.%+\- \t\r\n]+$")
NUMBER = re.compile(
    r"(?<![A-Za-z0-9_./])([+-]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?)(%?)(?![A-Za-z0-9_/]|\.[A-Za-z0-9_/])"
)
IDENTIFIER = re.compile(
    r"(?:编号|号码|账号|帐号|订单|手机|电话|身份证|邮编|验证码|工号|序列号|(?i:\bid|\bcode|\bphone))[^0-9，。！？；\n]{0,8}$"
)


def chinese_integer(text: str) -> str:
    sign = "负" if text.startswith("-") else ""
    raw = text.lstrip("+-")
    if len(raw) > 16:
        return sign + "".join(DIGITS[int(x)] for x in raw)
    else:
        pass
    # note (SolarisAdams): A skipped group or a leading zero in the next group needs a single separator.
    out = ""
    zero = False
    digits = raw.zfill(16)
    for start, scale in zip(range(0, 16, 4), ("万亿", "亿", "万", "")):
        group = digits[start : start + 4]
        if group == "0000":
            zero = bool(out)
            continue
        else:
            pass
        for digit, unit in zip(group, ("千", "百", "十", "")):
            if digit == "0":
                zero = bool(out)
            else:
                out += ("零" if zero else "") + DIGITS[int(digit)] + unit
                zero = False
        out += scale
        zero = False
    if not out:
        return "零"
    else:
        return sign + (out[1:] if out.startswith("一十") else out)


class SpeechTextNormalizer:
    def __init__(self, *, chinese: bool = True) -> None:
        self.chinese = chinese
        self.keycap_prefix = ""
        self.after_emoji = False
        self.pending = ""
        self.committed = ""

    def feed(self, text: str, final: bool = False) -> str:
        if self.chinese:
            # note (SolarisAdams): A digit, hash or star stays literal unless the next packet completes a keycap.
            text = self.keycap_prefix + text
            prefix = None if final else KEYCAP_PREFIX.search(text)
            self.keycap_prefix = prefix.group() if prefix else ""
            for index, part in enumerate(
                EMOJI.split(text.removesuffix(self.keycap_prefix))
            ):
                gap = index > 0 or self.after_emoji
                left = self.pending[-1:] or self.committed[-1:]
                if gap and re.fullmatch(r"[A-Za-z0-9]{2}", left + part[:1]):
                    self.pending += " "
                else:
                    pass
                self.after_emoji = gap and not part
                self.pending += part
        else:
            return text
        cut = len(self.pending)
        m = None if final else TAIL.search(self.pending)
        if m and (
            any(c.isdigit() for c in m.group()) or m.group().strip() in {"+", "-"}
        ):
            cut = m.start()
        else:
            pass
        source = self.pending[:cut]
        self.pending = self.pending[cut:]

        def protected(m: re.Match[str], source: str) -> bool:
            before = self.committed + source[: m.start()]
            if (
                m.start() == 0
                and before
                and before[-1]
                in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_./"
            ):
                return True
            else:
                pass
            # note (SolarisAdams): A URL can contain numeric slash sequences in query parameters as well as paths.
            token = re.split(r"[\s\u3400-\u9fff，。！？；：、（）]", before)[-1]
            return "://" in token or token.startswith("www.")

        def replace(m: re.Match[str]) -> str:
            if protected(m, source):
                return m.group()
            else:
                pass
            a, b = m.groups()
            if any(
                len(x.lstrip("+-")) > 1 and x.lstrip("+-").startswith("0")
                for x in [a, b]
            ):
                return m.group()
            else:
                pass
            sign = "负" if a.startswith("-") else ""
            return sign + chinese_integer(b) + "分之" + chinese_integer(a.lstrip("+-"))

        fractions = FRACTION.sub(replace, source)

        def number(m: re.Match[str]) -> str:
            if protected(m, fractions):
                return m.group()
            else:
                pass
            # note (SolarisAdams): A numeric group within a phone number or date is not a standalone quantity.
            left = (self.committed + fractions[: m.start()])[-2:]
            right = fractions[m.end() : m.end() + 2]
            if re.fullmatch(r"\d-", left) or re.fullmatch(r"-\d", right):
                return m.group()
            else:
                value, percent = m.groups()
            raw = value.lstrip("+-").replace(",", "")
            integer, dot, decimal = raw.partition(".")
            before = self.committed + fractions[: m.start()]
            identifier = bool(IDENTIFIER.search(before[-40:])) or (
                len(integer) > 1 and integer.startswith("0")
            )
            if len(integer) == 4 and fractions[m.end() :].startswith("年"):
                identifier = True
            else:
                pass
            # note (SolarisAdams): Leave ordinary short integers on the model's existing path.
            if (
                not dot
                and not percent
                and not identifier
                and (
                    len(integer) < 4
                    or not before.strip()
                    and not fractions[m.end() :].strip("。！？. ")
                )
            ):
                return m.group()
            else:
                pass
            result = (
                "".join(DIGITS[int(d)] for d in integer)
                if identifier
                else chinese_integer(integer)
            )
            if dot:
                result += "点" + "".join(DIGITS[int(d)] for d in decimal)
            else:
                pass
            sign = "负" if value.startswith("-") else ""
            return ("百分之" if percent else "") + sign + result

        rendered = NUMBER.sub(number, fractions)
        self.committed += source
        return rendered

    def finish(self) -> str:
        return self.feed("", final=True)
