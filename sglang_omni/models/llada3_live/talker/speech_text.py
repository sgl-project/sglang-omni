# SPDX-License-Identifier: Apache-2.0
"""Normalize fractions and long numbers for speech while preserving display text."""

import re

DIGITS = "零一二三四五六七八九"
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
    n = int(raw)
    if n == 0:
        return "零"
    else:
        pass

    def group(n: int) -> str:
        out = ""
        zero = False
        for power, unit in [(1000, "千"), (100, "百"), (10, "十"), (1, "")]:
            d, n = divmod(n, power)
            if d:
                if zero:
                    out += "零"
                else:
                    pass
                out += DIGITS[d] + unit
                zero = False
            elif out and n:
                zero = True
            else:
                pass
        return out

    chunks = []
    while n:
        n, r = divmod(n, 10000)
        chunks.append(r)
    out = ""
    zero = False
    for i in range(len(chunks) - 1, -1, -1):
        v = chunks[i]
        if not v:
            if out:
                zero = True
            else:
                pass
            continue
        else:
            pass
        if out and (zero or v < 1000):
            out += "零"
        else:
            pass
        out += group(v) + ["", "万", "亿", "万亿"][i]
        zero = False
    if out.startswith("一十"):
        out = out[1:]
    else:
        pass
    return sign + out


class SpeechTextNormalizer:
    def __init__(self) -> None:
        self.pending = ""
        self.committed = ""

    def feed(self, text: str, final: bool = False) -> str:
        self.pending += text
        cut = len(self.pending)
        if not final:
            m = TAIL.search(self.pending)
            if m and (
                any(c.isdigit() for c in m.group()) or m.group().strip() in {"+", "-"}
            ):
                cut = m.start()
            else:
                pass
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
            if "://" in token or token.startswith("www."):
                return True
            else:
                pass
            return False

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
            if not dot and not percent and len(integer) < 4 and not identifier:
                return m.group()
            else:
                pass
            english = bool(re.search(r"[A-Za-z]", before[-80:])) and not re.search(
                r"[\u3400-\u9fff]", before[-80:]
            )
            if english:
                if len(integer) < 7 and len(decimal) < 6 and not identifier:
                    return m.group()
                else:
                    pass
                names = [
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
                ]
                result = " ".join(names[int(d)] for d in integer)
                if dot:
                    result += " point " + " ".join(names[int(d)] for d in decimal)
                else:
                    pass
                if value.startswith("-"):
                    result = "minus " + result
                else:
                    pass
                return result + (" percent" if percent else "")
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
            if value.startswith("-"):
                result = "负" + result
            else:
                pass
            return ("百分之" if percent else "") + result

        rendered = NUMBER.sub(number, fractions)
        self.committed += source
        return rendered

    def finish(self) -> str:
        return self.feed("", final=True)
