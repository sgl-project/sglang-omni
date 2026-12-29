"""Deterministic narrow tools and acceptance checks for spoken results."""

import re
from datetime import datetime
from zoneinfo import ZoneInfo

from .delegation import missing_city, query_key

_LIVE = re.compile(
    r"天气|气温|降雨|降水|降雪|天气预报|下雨|下雪|新闻|实时|最新|现价|行情|当前价格|今日金价|股价|汇率|突发|联网查|联网搜"
)
_EXPLANATION = re.compile(r"原理|为什么|如何计算|定义|科普|例句|翻译|造句")
_PLACEHOLDER = re.compile(
    r"^(?:好[的啊]?[,，]?)?(?:请稍[候等][,，]?)?(?:我|这边|我这边)?(?:需要|会|将|正在|先|来|马上|要|准备|帮你|帮您)*(?:查询|查|核实|核对|检索|搜索|确认|处理|整理|计算|稍等|稍候)[^。！？!?]{0,24}[。！!…]*$"
)
_DIGITS = "零一二三四五六七八九"
_OPS = {
    "乘以": "×",
    "乘": "×",
    "*": "×",
    "x": "×",
    "X": "×",
    "加": "+",
    "减": "-",
    "减去": "-",
    "加上": "+",
}


def spoken_number(n):
    if n < 0:
        return "负" + spoken_number(-n)
    if not n:
        return "零"
    pieces = []
    for unit in ("", "万", "亿", "万亿"):
        v = n % 10000
        n //= 10000
        piece = ""
        for u in ("", "十", "百", "千"):
            digit = v % 10
            v //= 10
            if digit:
                piece = _DIGITS[digit] + u + piece
            elif v and piece and not piece.startswith("零"):
                piece = "零" + piece
        if piece:
            pieces.insert(0, piece + unit)
        if (
            n
            and pieces
            and not pieces[0].startswith("零")
            and (not piece or len(piece) == 1 or "千" not in piece)
        ):
            pieces.insert(0, "零")
        if not n:
            break
    return re.sub("^一十", "十", "".join(pieces))


def local_answer(goal):
    """No eval, arbitrary expressions, external I/O or implicit location."""
    text = query_key(goal)

    def answer(detail, summary=None, status="completed"):
        return dict(status=status, result=detail, foreground_summary=summary or detail)

    if missing_city(text):
        return answer("您要查哪个城市或地区的天气？", status="waiting_user")
    if re.fullmatch(
        r"(?:查|搜索|检索)(?:用户|我)(?:的)?(?:最近|近期)?关于.{1,60}的(?:讨论|聊天记录|对话)",
        text,
    ):
        return answer(
            "我无法读取您的历史讨论，请提供相关对话内容。", status="waiting_user"
        )
    if re.fullmatch(
        r"(?:查|查看|列出)(?:一下)?(?:用户|我)(?:已保存的|的|已保存)?(?:待办事项|待办)(?:列表|清单)?",
        text,
    ):
        return answer(
            "我无法直接读取您的待办事项，请把清单发给我。", status="waiting_user"
        )
    if re.fullmatch(
        r"(?:查|请问)?(?:今天|当前)(?:的)?(?:日期|几月几号|是几月几日)[?？]?", text
    ):
        d = datetime.now(ZoneInfo("Asia/Shanghai"))
        return answer(
            f"北京时间为{d.year}年{d.month}月{d.day}日。",
            "今天是"
            + "".join(_DIGITS[int(c)] for c in str(d.year))
            + f"年{spoken_number(d.month)}月{spoken_number(d.day)}日。",
        )
    m = re.fullmatch(
        r"(?:请|帮我)?(?:按原题)?(?:计算|算一下|算|求|用)?(\d{1,8})(乘以|乘|×|[xX*+\-]|加上|加|减去|减)(\d{1,8})(?:的积|的结果|求积|等于多少|求精确结果|是多少|=\d{0,16})?[?？]?",
        re.sub(r"\s", "", text),
    )
    if m:
        x, op, y = m.groups()
        a, b = int(x), int(y)
        op = _OPS.get(op, op)
        result = {"×": a * b, "+": a + b, "-": a - b}[op]
        return answer(
            f"{a} {op} {b} = {result}。", "结果是" + spoken_number(result) + "。"
        )
    return None


def needs_search(goal):
    return bool(_LIVE.search(goal) and not _EXPLANATION.search(goal))


def invalid_answer(goal, reply, evidence):
    if reply["status"] != "completed":
        return None
    if needs_search(goal) and not any(evidence.values()):
        return (
            "unverified_live_weather_rejected"
            if "天气" in goal
            else "missing_search_evidence"
        )
    detail = reply["result"].strip()
    if any(
        _PLACEHOLDER.fullmatch(t.strip())
        and not re.search(r"到|结果是|显示|如下|为|是|[0-9]", t)
        for t in (detail, reply["foreground_summary"])
    ):
        return "progress_only"
    if (
        re.search(r"天气|气温", goal)
        and needs_search(goal)
        and not re.search(
            r"度|℃|°|晴|阴|云|雨|雪|雾|风|霜|未能|无法|未查到|没有查到", detail
        )
    ):
        return "missing_weather_detail"
    if needs_search(goal) and re.search(r"天气|气温|新闻", goal):
        # Only check unambiguous single-location queries. Explicit gaps are
        # acceptable, but a forecast alone cannot answer an observation request.
        location = re.match(
            r"^查([一-龥]{2,6}?)(?:市|县|区)(?:今天|今日|明天|实时|当前|现在|的?天气|突发新闻)",
            query_key(goal),
        )
        if (
            location
            and location[1] not in {"所在城", "当地城", "用户所在城", "所在地"}
            and location[1] not in detail
            and not re.search(r"未能|无法|未查到", detail)
        ):
            return "missing_location"
        if re.search(r"天气|气温", goal):
            if re.search(r"实时|实况|当前|现在", goal) and not re.search(
                r"实况|实际|实时|观测|测得|目前|当前|现在|未能|无法|未查到", detail
            ):
                return "missing_observation"
            if re.search(r"(?:24|二十四)小时", goal) and not re.search(
                r"(?:24|二十四)小时|明天|明日|次日|未能|无法|未查到", detail
            ):
                return "missing_forecast"
    return None
