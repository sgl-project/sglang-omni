"""Stamp a call's system prompt with the Beijing date the call opens on."""

import re
from datetime import datetime
from zoneinfo import ZoneInfo

DATE_LINE = re.compile(
    r"\n\n当前日期（北京时间）：\d{4}年\d{1,2}月\d{1,2}日，星期[一二三四五六日]。$"
)


def session_prompt(instructions: str | None, default: str, now: datetime | None) -> str:
    """The client's instructions, or the default prompt, ending in one date line; now is None for the present."""
    template = DATE_LINE.sub("", (instructions or "").strip() or default.strip())
    zone = ZoneInfo("Asia/Shanghai")
    day = (now.astimezone(zone) if now is not None else datetime.now(zone)).date()
    weekday = "一二三四五六日"[day.weekday()]
    return f"{template}\n\n当前日期（北京时间）：{day.year}年{day.month}月{day.day}日，星期{weekday}。"
