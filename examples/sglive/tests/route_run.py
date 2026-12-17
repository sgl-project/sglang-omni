"""Dry run of the router: asks the model, executes nothing. Usage: DESKTOP=1 python tests/route_run.py"""

import asyncio
import os
import sys
import time

import httpx

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gateway.router import route_request

CASES = [
    ([], "Active window: Claude", "打开记事本"),
    (
        ['User: "打开记事本"', "  you: open_app notepad"],
        "Active window: 无标题 - 记事本",
        "帮我打字，今天天气真好，我们一起去公园玩吧。",
    ),
    (
        [
            'User: "打开记事本"',
            "  you: open_app notepad",
            'User: "帮我打字今天天气真好"',
            "  you: type_text 今天天气真好",
        ],
        "Active window: 无标题 - 记事本",
        "再写一句明天见",
    ),
    (
        ['User: "打开记事本"', "  you: open_app notepad"],
        "Active window: 无标题 - 记事本",
        "换行",
    ),
    (
        ['User: "打开记事本"', "  you: open_app notepad"],
        "Active window: 无标题 - 记事本",
        "嗯好的",
    ),
    (
        ['User: "打开记事本"', "  you: open_app notepad"],
        "Active window: 无标题 - 记事本",
        "谢谢",
    ),
    (
        ['User: "打开记事本"', "  you: open_app notepad"],
        "Active window: 无标题 - 记事本",
        "那个",
    ),
    (
        ['User: "打开记事本"', "  you: open_app notepad"],
        "Active window: 无标题 - 记事本",
        "把这个文件保存一下",
    ),
    (
        ['User: "打开记事本"', "  you: open_app notepad"],
        "Active window: 无标题 - 记事本",
        "点一下右上角的关闭按钮",
    ),
    ([], "Active window: Claude", "打开计算器"),
    ([], "Active window: Claude", "打开浏览器"),
    (
        ['User: "帮我打字你好"', "  you: type_text 你好"],
        "Active window: Claude",
        "把刚才那句删掉",
    ),
    ([], "Tabs: [1] Mail (active)  [2] 2048", "切换到 2048"),
    ([], "Tabs: [1] Mail  [2] 2048 (active)", "玩一会儿 2048"),
    (
        [],
        "Tabs: [1] Mail (active)  [2] 2048",
        "给 alice@example.com 写封邮件，主题是周报",
    ),
]


async def main() -> None:
    async with httpx.AsyncClient(timeout=60) as http:
        for log, screen, text in CASES:
            started = time.perf_counter()
            route = await route_request(
                http,
                "http://127.0.0.1:28903/v1",
                "Hcompany/Holo4-27B",
                text,
                log,
                screen,
                "SGLang, vLLM",
            )
            print(
                f"{(time.perf_counter() - started) * 1000:5.0f} ms  {text}  ->  {route}"
            )


asyncio.run(main())
