"""Dry run: does the router tell dictation, requests and remarks apart? Executes nothing."""

import asyncio
import os
import sys

import httpx

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gateway.router import route_request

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
    (TYPING, "换行", "press_key"),
    (TYPING, "把刚才那句删掉", "look"),
    (TYPING, "点一下加粗按钮", "look"),
    (TYPING, "打开浏览器", "open_app"),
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


async def main() -> None:
    wrong = 0
    async with httpx.AsyncClient(timeout=60) as http:
        for log, text, expected in CASES:
            route = await route_request(
                http,
                "http://127.0.0.1:28900/v1",
                "Qwen/Qwen3.8-27B",
                text,
                log,
                WINDOW,
                "SGLang, vLLM",
            )
            ok = route["action"] == expected
            wrong += not ok
            print(
                "ok  " if ok else "BAD ",
                text,
                "->",
                route,
                "" if ok else f"(expected {expected})",
            )
    print(f"{len(CASES) - wrong}/{len(CASES)}")


asyncio.run(main())
