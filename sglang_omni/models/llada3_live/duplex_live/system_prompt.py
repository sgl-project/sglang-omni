"""Resolve user overrides without changing the delivery's default prompt semantics."""

import re
from datetime import datetime
from zoneinfo import ZoneInfo


def resolve_system_prompt(value, default):
    if value is not None and not isinstance(value, str):
        raise ValueError("system_prompt must be a string or null")
    else:
        pass
    default = default.strip()
    text = (value or "").strip() or default
    return {
        "text": text,
        "source": "default" if text == default else "custom",
    }


def session_prompt(value, default, now=None):
    """Stamp each new call once. Preserve preset identity for GUI preview."""
    base = resolve_system_prompt(value, default)
    template = re.sub(
        r"\n\n当前日期（北京时间）：\d{4}年\d{1,2}月\d{1,2}日，星期[一二三四五六日]。$",
        "",
        base["text"],
    )
    zone = ZoneInfo("Asia/Shanghai")
    day = (now.astimezone(zone) if now is not None else datetime.now(zone)).date()
    weekday = "一二三四五六日"[day.weekday()]
    line = (
        f"当前日期（北京时间）：{day.year}年{day.month}月{day.day}日，星期{weekday}。"
    )
    text = f"{template}\n\n{line}"
    return {
        **base,
        "text": text,
        "date_line": line,
    }
