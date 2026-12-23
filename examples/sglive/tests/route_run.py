"""Dry run of the router across macOS, Windows and browser. Executes nothing."""

import asyncio
import importlib
import os
import sys
import time
from statistics import median
from types import ModuleType
from unittest.mock import patch

import httpx

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import gateway.router

CASES = {
    "macOS": [
        {
            "screen": "Active window: Finder",
            "zh": "麻烦帮我启动文本编辑这个应用",
            "en": "Could you launch TextEdit for me?",
            "expected": {"action": "open_app", "name": "TextEdit"},
        },
        {
            "screen": "Active window: TextEdit",
            "zh": "帮我保存一下这份文档",
            "en": "Please save this document.",
            "expected": {"action": "press_key", "key": "Command+s"},
        },
        {
            "screen": "Active window: Notes",
            "zh": "帮我点一下左上角的关闭按钮",
            "en": "Click the close button in the upper left.",
            "expected": {"action": "look"},
        },
        {
            "screen": "Active window: Safari",
            "zh": "打开计算器，算一下25乘17。",
            "en": "Open Calculator and calculate 25 times 17.",
            "expected": {"action": "look"},
        },
    ],
    "Windows": [
        {
            "screen": "Active window: 无标题 - 记事本",
            "zh": "嗯好的",
            "en": "Okay, sounds good.",
            "expected": {"action": "ignore"},
            "log": ['User: "打开记事本"', "  you: open_app notepad"],
        },
        {
            "screen": "Active window: 无标题 - 记事本",
            "zh": "谢谢",
            "en": "Thank you.",
            "expected": {"action": "ignore"},
            "log": ['User: "打开记事本"', "  you: open_app notepad"],
        },
        {
            "screen": "Active window: 无标题 - 记事本",
            "zh": "那个",
            "en": "Um...",
            "expected": {"action": "ignore"},
            "log": ['User: "打开记事本"', "  you: open_app notepad"],
        },
        {
            "screen": "Active window: 无标题 - 记事本",
            "zh": "把这个文件保存一下",
            "en": "Please save this file.",
            "expected": {"action": "press_key", "key": "Control+s"},
            "log": ['User: "打开记事本"', "  you: open_app notepad"],
        },
        {
            "screen": "Active window: 无标题 - 记事本",
            "zh": "点一下右上角的关闭按钮",
            "en": "Click the close button in the upper right.",
            "expected": {"action": "look"},
            "log": ['User: "打开记事本"', "  you: open_app notepad"],
        },
        {
            "screen": "Active window: Claude",
            "zh": "把刚才那句删掉",
            "en": "Delete the sentence I just typed.",
            "expected": {"action": "look"},
            "log": ['User: "帮我打字你好"', "  you: type_text 你好"],
        },
        {
            "screen": "Active window: Explorer",
            "zh": "麻烦帮我启动记事本这个应用",
            "en": "Could you launch Notepad for me?",
            "expected": {"action": "open_app", "name": "notepad"},
        },
        {
            "screen": "Active window: Notepad",
            "zh": "帮我保存一下这份文档",
            "en": "Please save this document.",
            "expected": {"action": "press_key", "key": "Control+s"},
        },
        {
            "screen": "Active window: Notepad",
            "zh": "点击右上角的关闭按钮。",
            "en": "Click the close button in the upper right.",
            "expected": {"action": "look"},
        },
    ],
    "Browser": [
        {
            "screen": "Tabs: [1] Mail (active)  [2] Calendar",
            "zh": "把日历那个标签页切到前台",
            "en": "Bring the Calendar tab to the front.",
            "expected": {"action": "switch_tab", "index": 2},
        },
        {
            "screen": "Tabs: [1] Mail  [2] Calendar (active)",
            "zh": "回到邮件标签页",
            "en": "Go back to the Mail tab.",
            "expected": {"action": "switch_tab", "index": 1},
        },
        {
            "screen": "Tabs: [1] Mail (active)",
            "zh": "找到 Alice 最新发来的邮件",
            "en": "Find the latest email from Alice.",
            "expected": {"action": "look"},
        },
        {
            "screen": "Tabs: [1] Calendar (active)",
            "zh": "让我看看明天的日程",
            "en": "Show me tomorrow's appointments.",
            "expected": {"action": "look"},
        },
        {
            "screen": "Tabs: [1] Mail (active)  [2] 2048",
            "zh": "切换到 2048",
            "en": "Switch to the 2048 tab.",
            "expected": {"action": "switch_tab", "index": 2},
        },
        {
            "screen": "Tabs: [1] Mail  [2] 2048 (active)",
            "zh": "玩一会儿 2048",
            "en": "Play 2048 for a while.",
            "expected": {"action": "look"},
        },
        {
            "screen": "Tabs: [1] Mail (active)  [2] 2048",
            "zh": "给 alice@example.com 写封邮件，主题是周报",
            "en": "Write an email to alice@example.com with the subject Weekly Report.",
            "expected": {"action": "look"},
        },
    ],
}


def load_router(platform: str) -> ModuleType:
    host = {"macOS": "darwin", "Windows": "win32", "Browser": sys.platform}[platform]
    with (
        patch.dict(os.environ, DESKTOP="0" if platform == "Browser" else "1"),
        patch.object(sys, "platform", host),
        patch.dict(sys.modules),
        patch.dict(vars(gateway)),
    ):
        del sys.modules["gateway.router"]
        del sys.modules["gateway.executor"]
        return importlib.import_module("gateway.router")


def matches(route: dict, expected: dict) -> bool:
    for key, value in expected.items():
        actual = route.get(key)
        if key in {"name", "key"} and isinstance(actual, str):
            actual = actual.strip().casefold()
            value = value.casefold()
        else:
            pass
        if actual != value:
            return False
        else:
            pass
    return True


async def main() -> int:
    base_url = os.environ.get("EXECUTOR_BASE_URL", "http://127.0.0.1:28903/v1")
    model = os.environ.get("EXECUTOR_MODEL", "Qwen/Qwen3.8-27B")
    print(f"Model: {model}")
    failed = False
    async with httpx.AsyncClient(timeout=60) as http:
        for platform, cases in CASES.items():
            router = load_router(platform)
            latencies = []
            errors = 0
            for language in ("zh", "en"):
                print(f"\n{platform} / {language}")
                for case in cases:
                    text = case[language]
                    if router.instant(text) is not None:
                        raise ValueError(f"Case bypasses the router model: {text}")
                    else:
                        pass
                    started = time.perf_counter()
                    route = await router.route_request(
                        http,
                        base_url,
                        model,
                        text,
                        case.get("log", []),
                        case["screen"],
                        "SGLang, vLLM",
                    )
                    elapsed = (time.perf_counter() - started) * 1000
                    latencies.append(elapsed)
                    print(f"{elapsed:5.0f} ms  {text}  ->  {route}")
                    if not matches(route, case["expected"]):
                        print(f"  FAIL expected {case['expected']}")
                        errors += 1
                        failed = True
                    else:
                        pass
            print(
                f"{platform} total={len(latencies)} failed={errors} p50={median(latencies):.1f} ms"
            )
    return int(failed)


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
