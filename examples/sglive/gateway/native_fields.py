"""Fills native date, time and range fields, whose parts take keystrokes one by one."""

from __future__ import annotations

import itertools
import re
from datetime import date, datetime, time

from playwright.async_api import ElementHandle
from playwright.async_api import Error as PlaywrightError

ACCEPTED_FORMS = {
    "date": "YYYY-MM-DD",
    "time": "HH:MM in 24-hour time",
    "datetime-local": "YYYY-MM-DD HH:MM in 24-hour time",
    "month": "YYYY-MM",
    "week": "YYYY-Www or the date of a day in that week",
}
NATIVE_TYPES = (*ACCEPTED_FORMS, "range")
# Note (Jiaxin Deng): a text without a year gets one in front, as strptime alone would read 1900.
DATE_FORMATS = (
    "%Y-%m-%d",
    "%Y/%m/%d",
    "%m/%d/%Y",
    "%B %d %Y",
    "%b %d %Y",
    "%Y年%m月%d日",
    "%Y %m/%d",
    "%Y %B %d",
    "%Y %b %d",
    "%Y %m月%d日",
)
MONTH_FORMATS = ("%Y-%m", "%B %Y", "%b %Y", "%Y年%m月", "%Y %B", "%Y %b", "%Y %m月")
# Note (Jiaxin Deng): 晚上12点 and 晚上1点 are on the next day, and 上午12点 is noon to some and midnight to others, so
# these are refused.
CLOCK = re.compile(
    r"(?P<day>.*?)(?:T|\s+AT)?\s*"
    r"(?:(?P<morning>凌晨|(?:早上|上午)(?!\s*12))|(?P<afternoon>下午|晚上(?!\s*(?:12|[0-5])\D)))?\s*"
    r"(?P<hour>\d{1,2})(?=(?P<colon>:)\d|点|\s*[AP]M)"
    r"(?:[:点](?P<minute>\d\d|半)?分?)?(?::(?P<second>\d\d))?\s*(?:(?P<am>AM)|(?P<pm>PM))?"
)
# Note (Jiaxin Deng): fill() empties a field that cannot hold the value and moves a range to its nearest step, both
# without an error, so a copy of the field tries the value first.
REFUSAL_JS = """(field, value) => {
if (field.readOnly) return 'it is read-only';
const copy = field.cloneNode();
copy.value = value;
return copy.value === value || +copy.value === +value ? copy.validationMessage
  : `it takes a number from ${field.min || 0} to ${field.max || 100}, step ${field.step || 1}`;
}"""


def read_date(text: str, date_formats: tuple[str, ...], default_year: str) -> date:
    for dated_text, date_format in itertools.product(
        (text, f"{default_year} {text}"), date_formats
    ):
        try:
            return datetime.strptime(dated_text, date_format).date()
        except ValueError:
            continue
    raise ValueError(f"no date: {text!r}")


def read_value(kind: str, text: str, default_year: str) -> str:
    """What text means, written as the value of a date or time field; a ValueError if that is unclear."""
    text = re.sub(r"[.。]|(?<=\d)(?:ST|ND|RD|TH)\b", "", text.upper())
    text = text.replace(",", " ").replace("号", "日").strip()
    if kind == "date":
        return read_date(text, DATE_FORMATS, default_year).isoformat()
    elif kind == "month":
        return read_date(text, MONTH_FORMATS, default_year).isoformat()[:7]
    elif kind == "week" and re.fullmatch(r"\d{4}-W\d\d", text):
        return date.fromisoformat(text).strftime("%G-W%V")
    elif kind == "week":
        return read_date(text, DATE_FORMATS, default_year).strftime("%G-W%V")
    else:
        clock = CLOCK.fullmatch(text)
        if clock is None or bool(clock["day"]) != (kind == "datetime-local"):
            raise ValueError(f"no time: {text!r}")
        else:
            hour = int(clock["hour"])
            is_morning = bool(clock["morning"] or clock["am"])
            is_afternoon = bool(clock["afternoon"] or clock["pm"])
            is_24_hour = not 1 <= hour <= 12 or (
                len(clock["hour"]) == 2 and clock["colon"] is not None
            )
        if (is_morning or is_afternoon) and 1 <= hour <= 12:
            hour = hour % 12 + (12 if is_afternoon else 0)
        elif is_morning or not is_24_hour:
            raise ValueError(f"no morning or afternoon: {text!r}")
        else:
            pass
        minute = 30 if clock["minute"] == "半" else int(clock["minute"] or 0)
        second = int(clock["second"] or 0)
        value = time(hour, minute, second).isoformat("seconds" if second else "minutes")
        if kind == "time":
            return value
        else:
            return f"{read_date(clock['day'], DATE_FORMATS, default_year)}T{value}"


async def fill_native(element: ElementHandle, kind: str, text: str) -> None:
    """Sets a field of one of the NATIVE_TYPES to what text means; a PlaywrightError says why it cannot."""
    if kind == "range":
        value = text.strip().rstrip(".。")
    else:
        field_year = (await element.input_value()).split("-")[0]
        try:
            value = read_value(kind, text, field_year or str(date.today().year))
        except ValueError:
            raise PlaywrightError(
                f"this {kind} field takes {ACCEPTED_FORMS[kind]}"
            ) from None
    refusal = await element.evaluate(REFUSAL_JS, value)
    if refusal:
        raise PlaywrightError(f"this {kind} field refuses {value}: {refusal}")
    else:
        await element.fill(value, force=True)
