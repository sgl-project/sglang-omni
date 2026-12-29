"""Session-local coalescing for read-only speech delegations."""

import re
import unicodedata

# Normalize transport boilerplate only. Keep locations, dates, negations, and
# punctuation inside the request (in particular decimal points and operators).
_SUFFIX = re.compile(r"[;；，,。]?(?:仅查询|只查询|仅查|只查)[,，]不修改[。.]?$")
_REFRESH = re.compile(r"^(?:请)?(?:刷新|重新查|再查一次|再查一下|重试)")
_READ = re.compile(
    r"^(?:请|帮我|麻烦)?(?:查|搜|检索|计算|算|用|为.+?规划|核实|核对|推荐|了解|获取|查看|列出|解释|分析|对比|比较|总结|整理|制定|天气|今天|明天|现在|最新|[0-9])"
)
_WRITE = re.compile(
    r"发送|下单|下订|付款|转账|提交|预约|删除|修改|更新|取消|写入|执行|打开|预订|购买|发布到|保存到|上传|下载"
)
_WEATHER = re.compile(r"天气|气温|降水|降雨|下雨|降雪|下雪")
_WHEN = re.compile(r"今天|今日|明天|明日|后天|未来\d+天|\d+小时|\d+月\d+日")


def query_key(goal):
    value = unicodedata.normalize("NFC", goal).strip().rstrip("。")
    value = _SUFFIX.sub("", value).rstrip("。")
    value = re.sub(r"^(?:请)?(?:帮我)?(?:查询一下|查询|查一下|查)", "查", value)
    return " ".join(value.split())


def match_task(tasks, goal, model, user_seq, now):
    """Return (action, task) without ever sharing work across calls/models."""
    key = query_key(goal)
    if not (_READ.match(key) or _REFRESH.match(key)) or _WRITE.search(key):
        return None, None
    candidates = sorted(
        (t for t in tasks if t.get("delegated") and t.get("backend_model") == model),
        key=lambda t: t["updated_at"],
        reverse=True,
    )
    for t in candidates:
        if query_key(t["goal"]) != key and not (
            t["status"] == "waiting_user"
            and missing_city(t["goal"])
            and missing_city(goal)
            and _WHEN.findall(t["goal"]) == _WHEN.findall(goal)
        ):
            continue
        fresh = user_seq > t.get("input_seq", -1)
        if t["desired"] == "cancel" or t["status"] in {"cancelled", "interrupted"}:
            break
        if _REFRESH.match(key) and fresh:
            break
        if (
            t["status"] == "waiting_user"
            or t.get("lease")
            or t["status"] in {"waiting_backend", "paused"}
        ):
            return "reuse", t
        if (
            t["status"] in {"completed", "failed"}
            and not fresh
            and now - t["updated_at"] < 30
        ):
            return "reuse", t
        break

    # Only bind an unambiguous follow-up to a missing-location question.
    # The new goal is self-contained, so a second city or changed time span
    # cannot silently inherit unrelated parameters from another task.
    if _WEATHER.search(key):
        waiting = [
            t
            for t in candidates
            if t["status"] == "waiting_user"
            and t["desired"] == "run"
            and _WEATHER.search(t["goal"])
            and re.search("城市|地区|地点|哪里|区县", t.get("foreground_summary", ""))
            and user_seq > t.get("input_seq", -1)
            and now - t["updated_at"] < 180
            and set(_WHEN.findall(t["goal"])) <= set(_WHEN.findall(key))
        ]
        if len(waiting) == 1 and not missing_city(goal):
            return "revise", waiting[0]
    return None, None


def missing_city(goal):
    """Only short, clearly unlocated requests. Never infer a city from IP."""
    return bool(
        re.fullmatch(
            r"(?:查)?(?:一下)?(?:用户)?(?:所在城市|所在地|当前位置|当地|这里|本地)?(?:的)?"
            r"(?:今日|今天|明天|明日|后天|当前|实时|现在)?(?:当地|本地|所在城市)?的?(?:天气|气温)(?:预报|情况)?"
            r"(?:并给(?:出)?(?:出行|穿衣)建议|及穿衣建议)?[？?]?",
            query_key(goal),
        )
    )
