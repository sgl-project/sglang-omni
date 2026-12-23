"""Run python tests/route_run.py against the gateway's text model. No actions are executed."""

import asyncio
import os
import statistics
import sys
import time
from importlib import import_module
from types import ModuleType
from unittest.mock import patch

import httpx

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import gateway.executor

TYPING = ['User: "今天去买菜。"', "  you: type_text 今天去买菜。"]
MAC = "Active window: Untitled - TextEdit"
WINDOWS = "Active window: Untitled - Notepad"
TABS = "Tabs: [1] Mail (active)  [2] 2048  [3] Calendar"

# Session, screen, transcript and expected route.
CASES = {
    "macOS": [
        ([], MAC, "Launch Safari.", {"action": "open_app", "name": "Safari"}),
        ([], MAC, "帮我启动访达", {"action": "open_app", "name": "Finder"}),
        ([], MAC, "Save this document.", {"action": "press_key", "key": "Command+s"}),
        ([], MAC, "Press Enter.", {"action": "press_key", "key": "Enter"}),
        (TYPING, MAC, "第二条。", {"action": "type_text", "text": "第二条。"}),
        (TYPING, MAC, "把刚才那句删掉", {"action": "look"}),
        ([], MAC, "Open Safari and search for train tickets.", {"action": "look"}),
        ([], MAC, "Thanks for your help.", {"action": "ignore"}),
    ],
    "Windows": [
        ([], WINDOWS, "Launch Paint.", {"action": "open_app", "name": "mspaint"}),
        ([], WINDOWS, "帮我启动计算器", {"action": "open_app", "name": "calc"}),
        (
            [],
            WINDOWS,
            "Save this document.",
            {"action": "press_key", "key": "Control+s"},
        ),
        (
            [],
            WINDOWS,
            "把这个文件保存一下",
            {"action": "press_key", "key": "Control+s"},
        ),
        (TYPING, WINDOWS, "明天见。", {"action": "type_text", "text": "明天见。"}),
        (TYPING, WINDOWS, "点一下右上角的关闭按钮", {"action": "look"}),
        ([], WINDOWS, "Open Notepad and type hello.", {"action": "look"}),
        ([], WINDOWS, "谢谢", {"action": "ignore"}),
    ],
    "browser": [
        ([], TABS, "切换到 2048", {"action": "switch_tab", "index": 2}),
        ([], TABS, "Go to the Calendar tab.", {"action": "switch_tab", "index": 3}),
        ([], TABS, "玩一会儿 2048", {"action": "look"}),
        ([], TABS, "给 alice@example.com 写封邮件，主题是周报", {"action": "look"}),
        ([], TABS, "Click the Compose button.", {"action": "look"}),
        ([], TABS, "Scroll down to the last message.", {"action": "look"}),
        ([], TABS, "那个", {"action": "ignore"}),
        ([], TABS, "Thanks, that's all.", {"action": "ignore"}),
    ],
}


def comparable_route(target: str, route: dict[str, str | int]) -> dict[str, str | int]:
    """Compare desktop shortcuts as the keyboard backends interpret them."""
    shortcut = route.get("key")
    if route.get("action") != "press_key" or not isinstance(shortcut, str):
        return route
    aliases = {"ctrl": "control", "return": "enter", "esc": "escape"}
    if target == "macOS":
        aliases.update(cmd="command", meta="command", alt="option")
    elif target == "Windows":
        aliases.update(cmd="win", meta="win", super="win", windows="win")
    else:
        return route
    parts = (part.strip().lower() for part in shortcut.split("+"))
    return {**route, "key": "+".join(aliases.get(part, part) for part in parts)}


def router_for(target: str) -> ModuleType:
    # Note (Sh-Gao): the prompt, tools and shortcuts are built at import time. Keep the host gateway intact.
    with (
        patch.dict(vars(gateway)),
        patch.dict(sys.modules),
        patch.dict(os.environ, DESKTOP="0" if target == "browser" else "1"),
        patch.object(
            sys,
            "platform",
            {"macOS": "darwin", "Windows": "win32"}.get(target, sys.platform),
        ),
    ):
        sys.modules.pop("gateway.executor")
        sys.modules.pop("gateway.router", None)
        return import_module("gateway.router")


def look_fallback(response: httpx.Response) -> str | None:
    """Identify why the gateway returned look without an explicit model decision."""
    choice = response.json()["choices"][0]
    if choice.get("finish_reason") == "length":
        return "truncated"
    message = choice["message"]
    calls = message.get("tool_calls")
    if calls:
        if len(calls) != 1:
            return "multiple tool calls"
        name = calls[0]["function"]["name"]
    else:
        content = message.get("content") or ""
        if not content.strip():
            return "empty response"
        try:
            name = gateway.executor.parse_tool_call(content)["action"]
        except AttributeError:
            return "no tool call"
    return None if name == "look" else f"unexpected tool {name}"


async def main() -> int:
    base_url = os.environ.get("EXECUTOR_BASE_URL", "http://127.0.0.1:28903/v1")
    model = os.environ.get("EXECUTOR_MODEL", "Qwen/Qwen3.8-27B")
    reasoning = os.environ.get("EXECUTOR_REASONING") or None
    print(f"Model: {model}")
    failed = False
    last_response: httpx.Response | None = None

    async def capture(response: httpx.Response) -> None:
        nonlocal last_response
        last_response = response

    async with httpx.AsyncClient(timeout=60) as http:
        http.event_hooks["response"].append(capture)
        for target, cases in CASES.items():
            router = router_for(target)
            print(f"\n{target}")
            latencies_ms = []
            passed = 0
            fallbacks = 0
            for log, screen, text, expected in cases:
                if router.instant(text) is not None:
                    raise ValueError(f"{target}: {text!r} bypasses the model")
                last_response = None
                started = time.perf_counter()
                actual = await router.route_request(
                    http, base_url, model, text, log, screen, "SGLang, vLLM", reasoning
                )
                elapsed_ms = (time.perf_counter() - started) * 1000
                latencies_ms.append(elapsed_ms)
                assert last_response is not None
                reason = (
                    look_fallback(last_response)
                    if actual == {"action": "look"}
                    else None
                )
                if reason:
                    fallbacks += 1
                    failed = True
                    result = f"FAIL fallback ({reason}), expected {expected}"
                elif comparable_route(target, actual) == comparable_route(
                    target, expected
                ):
                    passed += 1
                    result = "PASS"
                else:
                    failed = True
                    result = f"FAIL expected {expected}"
                print(f"{elapsed_ms:5.0f} ms  {text} -> {actual}  {result}")
            print(
                f"{target}: {passed}/{len(cases)} passed, fallbacks={fallbacks}, "
                f"total {sum(latencies_ms):.0f} ms, "
                f"p50 {statistics.median(latencies_ms):.0f} ms"
            )
    return int(failed)


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
