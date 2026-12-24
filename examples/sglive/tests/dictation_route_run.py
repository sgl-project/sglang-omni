"""Check Windows dictation, requests and remarks against the router without executing actions.

Set EXECUTOR_BASE_URL and EXECUTOR_MODEL as for route_run.py to use another router.
"""

import asyncio
import os
import sys
from unittest.mock import patch

import httpx

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import route_run
from gateway import router

OPENED = ['User: "打开记事本。"', "  you: open_app notepad"]
TYPING = OPENED + ['User: "今天去买菜。"', "  you: type_text 今天去买菜。"]
BOOKED = [
    'User: "Find me a hotel in Kyoto for two nights."',
    "  you: done Here are the hotels in Kyoto.",
]
WINDOW = "Active window: *今天去买菜。 - Notepad"
# (session, words, expected action)
CASES = [
    (OPENED, "第一条。", "type_text"),
    (OPENED, "今天去买菜。", "type_text"),
    (OPENED, "嗯好的", "ignore"),
    (TYPING, "第二条。", "type_text"),
    (TYPING, "下午。", "type_text"),
    (TYPING, "去。", "type_text"),
    (TYPING, "D.M.V换机油。", "type_text"),
    (TYPING, "写作业。", "type_text"),
    (TYPING, "为什么都失败了？", "type_text"),
    (TYPING, "晚上打开电脑看电影。", "type_text"),
    (TYPING, "记得保存文件。", "type_text"),
    (TYPING, "拿出牛奶。", "type_text"),
    (TYPING, "帮我换一行", "press_key"),
    (TYPING, "把刚才那句删掉", "look"),
    (TYPING, "点一下加粗按钮", "look"),
    (TYPING, "启动浏览器", "open_app"),
    (TYPING, "保存一下", "press_key"),
    (TYPING, "帮我玩 2048", "look"),
    (TYPING, "把第一行改成明天去买菜", "look"),
    (TYPING, "切换到 Chrome", "open_app"),
    (BOOKED, "快递到哪儿了？", "look"),
    (BOOKED, "Has Mia replied yet?", "look"),
    (BOOKED, "这部电影多长？", "look"),
    (BOOKED, "Does it come in black?", "look"),
    (BOOKED, "老婆，你把遥控器放哪儿了？", "ignore"),
    (BOOKED, "Did you feed the cat, Sam?", "ignore"),
    (BOOKED, "哎呀，真好看。", "ignore"),
]


@patch.multiple(router, **route_run.build_router_config("windows"))
async def main() -> int:
    """Report each Notepad case and return 1 if any route is wrong or falls back."""
    base_url = (
        os.environ.get("EXECUTOR_BASE_URL") or route_run.DEFAULT_EXECUTOR_URL
    ).rstrip("/")
    model = os.environ.get("EXECUTOR_MODEL") or route_run.DEFAULT_EXECUTOR_MODEL
    reasoning = os.environ.get("EXECUTOR_REASONING") or None
    vocabulary = os.environ.get("VOCABULARY", route_run.DEFAULT_VOCABULARY)
    wrong = 0
    async with httpx.AsyncClient(timeout=60) as http:
        recording_client = route_run._RecordingClient(http)
        for log, text, expected in CASES:
            if router.instant(text) is not None:
                raise AssertionError(f"Dictation case hits router.instant(): {text!r}")
            else:
                recording_client.last_reply = None
            try:
                route = await router.route_request(
                    recording_client,
                    base_url,
                    model,
                    text,
                    log,
                    WINDOW,
                    vocabulary,
                    reasoning,
                )
            except ValueError as error:
                wrong += 1
                print("BAD ", text, "->", str(error))
                continue
            fallback = route["action"] == "look" and route_run.is_fallback_look(
                recording_client.last_reply
            )
            ok = route["action"] == expected and not fallback
            wrong += not ok
            detail = "(fallback look)" if fallback else ""
            if not ok:
                detail += f" (expected {expected})"
            print(
                "ok  " if ok else "BAD ",
                text,
                "->",
                route,
                detail,
            )
    print(f"{len(CASES) - wrong}/{len(CASES)}")
    return int(wrong > 0)


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
