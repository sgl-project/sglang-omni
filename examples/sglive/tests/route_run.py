"""Check the router against a real model endpoint, without executing actions.

Usage:
    EXECUTOR_BASE_URL=http://127.0.0.1:28903/v1 EXECUTOR_MODEL=Qwen/Qwen3.8-27B python tests/route_run.py
    EXECUTOR_BASE_URL=... EXECUTOR_MODEL=... python tests/route_run.py macos browser
"""

from __future__ import annotations

import asyncio
import os
import statistics
import sys
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from unittest.mock import patch

import httpx

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gateway import router
from gateway.executor import normalize_shortcut
from gateway.tool_calls import tool_parameters

DEFAULT_EXECUTOR_URL = "http://127.0.0.1:28903/v1"
DEFAULT_EXECUTOR_MODEL = "Qwen/Qwen3.8-27B"
DEFAULT_VOCABULARY = "SGLang, SGLive, vLLM"


class UnknownPlatformError(ValueError):
    """A requested platform has no routing case set."""


@dataclass(frozen=True)
class RouteCase:
    log: tuple[str, ...]
    screen: str
    text: str
    action: str
    expected_args: dict[str, object]

    @property
    def description(self) -> str:
        """Distinguish identical utterances following different actions."""
        return f"{self.text} [after {self.log[-1].strip()}]" if self.log else self.text


def normalize_key(shortcut: str, mode: str) -> str | None:
    """Compare shortcut spellings using the target backend's key aliases."""
    parts = [part.strip().lower() for part in shortcut.split("+")]
    if not all(parts):
        return None
    elif mode == "browser":
        return normalize_shortcut(shortcut, desktop=False)
    else:
        key_aliases = {
            "return": "enter",
            "esc": "escape",
            "arrowleft": "left",
            "arrowright": "right",
            "arrowup": "up",
            "arrowdown": "down",
        }
        if mode == "windows":
            key_aliases.update(
                ctrl="control", cmd="win", meta="win", super="win", windows="win"
            )
            windows_modifiers = {"control", "shift", "alt", "win"}
            normalized = [key_aliases.get(part, part) for part in parts]
            prefix_end = 0
            while (
                prefix_end < len(normalized) - 1
                and normalized[prefix_end] in windows_modifiers
            ):
                prefix_end += 1
            return "+".join(
                [*sorted(set(normalized[:prefix_end])), *normalized[prefix_end:]]
            )
        else:
            *modifiers, key = parts
            modifier_aliases = {
                "cmd": "command",
                "meta": "command",
                "ctrl": "control",
                "alt": "option",
            }
            normalized_modifiers = sorted(
                {modifier_aliases.get(modifier, modifier) for modifier in modifiers}
            )
            return "+".join([*normalized_modifiers, key_aliases.get(key, key)])


def matches_expected(
    route: dict[str, str | int | tuple[int, int]], case: RouteCase, mode: str
) -> bool:
    if route.get("action") != case.action:
        return False
    for field, expected in case.expected_args.items():
        actual = route.get(field)
        if field == "key":
            candidates = expected if isinstance(expected, tuple) else (expected,)
            actual_key = (
                normalize_key(actual, mode) if isinstance(actual, str) else None
            )
            if actual_key is None or actual_key not in {
                normalize_key(candidate, mode)
                for candidate in candidates
                if isinstance(candidate, str)
            }:
                return False
            else:
                continue
        elif field == "name":
            if not isinstance(actual, str):
                return False
            candidates = expected if isinstance(expected, tuple) else (expected,)
            if actual.strip().lower() not in {
                candidate.strip().lower() for candidate in candidates
            }:
                return False
        elif field == "text":
            if not isinstance(actual, str):
                return False
            candidates = expected if isinstance(expected, tuple) else (expected,)
            if actual.strip() not in {candidate.strip() for candidate in candidates}:
                return False
        else:
            if actual != expected:
                return False
    return True


def build_router_config(mode: str) -> dict[str, object]:
    desktop = mode in ("macos", "windows")
    macos = mode == "macos"
    computer = "Mac" if macos else "Windows computer"
    tools = router.router_tools(desktop, macos)
    return {
        "DESKTOP": desktop,
        "MACOS": macos,
        "COMPUTER": computer,
        "ROUTER_PROMPT": router.router_prompt(desktop),
        "ROUTER_TOOLS": tools,
        "ROUTER_PARAMETERS": tool_parameters(tools),
    }


MACOS_TYPING = (
    'User: "打开文本编辑"',
    "  you: open_app TextEdit",
    'User: "今天天气真好"',
    "  you: type_text 今天天气真好",
)
MACOS_EN_TYPING = (
    'User: "Open TextEdit"',
    "  you: open_app TextEdit",
    'User: "Meeting notes for Monday."',
    "  you: type_text Meeting notes for Monday.",
)
WINDOWS_OPENED = ('User: "打开记事本"', "  you: open_app notepad")
WINDOWS_TYPING = (
    'User: "打开记事本"',
    "  you: open_app notepad",
    'User: "帮我打字今天天气真好"',
    "  you: type_text 今天天气真好",
)
WINDOWS_EN_TYPING = (
    'User: "Open Notepad"',
    "  you: open_app notepad",
    'User: "Project status update."',
    "  you: type_text Project status update.",
)

NOTEPAD = "Active window: Untitled - Notepad"
TYPED_LIST = (
    ('User: "The first item is bread."', "  you: type_text The first item is bread."),
    ('User: "第一条，买面包。"', "  you: type_text 第一条，买面包。"),
)
READ_LIST = (
    ('User: "Read the list."', "  you: done The first item is bread."),
    ('User: "读一下清单。"', "  you: done 第一条，买面包。"),
)
BILINGUAL_CASES = (
    [
        RouteCase(history, NOTEPAD, text, "type_text", {"text": text})
        for history in TYPED_LIST
        for text in (
            "The receipt is in my bag.",
            "小票在我包里。",
            "Remember to save the receipt.",
            "记得保存小票。",
            "When does the store close?",
            "商店几点关门？",
        )
    ]
    + [
        RouteCase(history, NOTEPAD, text, "press_key", {"key": "Control+s"})
        for history in TYPED_LIST
        for text in ("Save the document now.", "现在保存文档。")
    ]
    + [
        RouteCase(history, NOTEPAD, text, "ignore", {})
        for history in READ_LIST
        for text in (
            "Thanks for checking.",
            "谢谢你帮我看了一下。",
            "Did you feed the cat, Sam?",
            "小王，你喂猫了吗？",
        )
    ]
)

BROWSER_MAIL = "Tabs: [1] Mail (active)  [2] Calendar"
BROWSER_DRAFT = ('User: "Type Dear Alex,"', "  you: type_text Dear Alex,")

# Every case below must bypass router.instant() so it exercises the model itself.
CASE_SETS: dict[str, list[RouteCase]] = {
    "macos": [
        RouteCase(
            (),
            "Active window: Claude",
            "在 Steam 打开杀戮尖塔2",
            "open_app",
            {"name": ("Slay the Spire 2",)},
        ),
        RouteCase(
            (),
            "Active window: Claude",
            "Could you launch Slack for me?",
            "open_app",
            {"name": ("Slack",)},
        ),
        RouteCase(
            MACOS_TYPING,
            "Active window: Untitled — TextEdit",
            "明天见",
            "type_text",
            {"text": ("明天见",)},
        ),
        RouteCase(
            MACOS_EN_TYPING,
            "Active window: Untitled — TextEdit",
            "Remember to send the budget slide before noon.",
            "type_text",
            {"text": ("Remember to send the budget slide before noon.",)},
        ),
        RouteCase(
            ('User: "打开文本编辑"', "  you: open_app TextEdit"),
            "Active window: Untitled — TextEdit",
            "把这个文件保存一下",
            "press_key",
            {"key": ("Command+s",)},
        ),
        RouteCase(
            MACOS_EN_TYPING,
            "Active window: Untitled — TextEdit",
            "Save this document please.",
            "press_key",
            {"key": ("Command+s",)},
        ),
        RouteCase(
            MACOS_TYPING,
            "Active window: Untitled — TextEdit",
            "把刚才那句删掉",
            "look",
            {},
        ),
        RouteCase(
            (),
            "Active window: Claude",
            "Open Safari and search for SGLang docs.",
            "look",
            {},
        ),
        RouteCase(
            ('User: "打开文本编辑"', "  you: open_app TextEdit"),
            "Active window: Untitled — TextEdit",
            "嗯好的",
            "ignore",
            {},
        ),
        RouteCase(
            ('User: "Open TextEdit"', "  you: open_app TextEdit"),
            "Active window: Untitled — TextEdit",
            "Thanks, that looks great.",
            "ignore",
            {},
        ),
        RouteCase(
            ('User: "Type Dear Alex,"', "  you: type_text Dear Alex,"),
            "Active window: Untitled — TextEdit",
            "Thanks, that looks great.",
            "type_text",
            {"text": "Thanks, that looks great."},
        ),
        RouteCase(
            (),
            "Active window: Safari",
            "Open Calculator and calculate 25 times 17.",
            "look",
            {},
        ),
        RouteCase(
            (),
            "Active window: Untitled - TextEdit",
            "Press Enter.",
            "press_key",
            {"key": "Enter"},
        ),
    ],
    "windows": [
        RouteCase(
            (),
            "Active window: Claude",
            "在 Steam 打开杀戮尖塔2",
            "open_app",
            {"name": ("Slay the Spire 2",)},
        ),
        RouteCase(
            (),
            "Active window: Claude",
            "Can you launch Microsoft Edge?",
            "open_app",
            {"name": ("msedge", "Microsoft Edge", "edge")},
        ),
        RouteCase(
            WINDOWS_TYPING,
            "Active window: 无标题 - 记事本",
            "明天见",
            "type_text",
            {"text": ("明天见",)},
        ),
        RouteCase(
            WINDOWS_EN_TYPING,
            "Active window: Untitled - Notepad",
            "Follow up with design team on Thursday.",
            "type_text",
            {"text": ("Follow up with design team on Thursday.",)},
        ),
        RouteCase(
            WINDOWS_OPENED,
            "Active window: 无标题 - 记事本",
            "把这个文件保存一下",
            "press_key",
            {"key": ("Control+s",)},
        ),
        RouteCase(
            WINDOWS_EN_TYPING,
            "Active window: Untitled - Notepad",
            "Save this file now.",
            "press_key",
            {"key": ("Control+s",)},
        ),
        RouteCase(
            WINDOWS_OPENED,
            "Active window: 无标题 - 记事本",
            "点一下右上角的关闭按钮",
            "look",
            {},
        ),
        RouteCase(
            (),
            "Active window: Claude",
            "Open Notepad and write hello world.",
            "look",
            {},
        ),
        RouteCase(
            WINDOWS_OPENED,
            "Active window: 无标题 - 记事本",
            "谢谢",
            "ignore",
            {},
        ),
        RouteCase(
            ('User: "输入王老师您好，"', "  you: type_text 王老师您好，"),
            "Active window: 无标题 - 记事本",
            "谢谢",
            "type_text",
            {"text": "谢谢"},
        ),
        RouteCase(
            ('User: "Open Notepad"', "  you: open_app notepad"),
            "Active window: Untitled - Notepad",
            "Um, okay, never mind.",
            "ignore",
            {},
        ),
        RouteCase(
            (),
            "Active window: Untitled - Notepad",
            "Launch Paint.",
            "open_app",
            {"name": "mspaint"},
        ),
        RouteCase(
            ('User: "type hello"', "  you: type_text hello"),
            "Active window: Untitled - Notepad",
            "Delete the sentence I just typed.",
            "look",
            {},
        ),
        *BILINGUAL_CASES,
    ],
    "browser": [
        RouteCase(
            (),
            "Tabs: [1] Mail (active)  [2] 2048",
            "切换到 2048",
            "switch_tab",
            {"index": 2},
        ),
        RouteCase(
            (),
            "Tabs: [1] Docs  [2] GitHub (active)  [3] Calendar",
            "Switch to the Calendar tab.",
            "switch_tab",
            {"index": 3},
        ),
        RouteCase(
            (),
            "Tabs: [1] Mail  [2] 2048 (active)",
            "玩一会儿 2048",
            "look",
            {},
        ),
        RouteCase(
            (),
            "Tabs: [1] Mail (active)  [2] 2048",
            "给 alice@example.com 写封邮件，主题是周报",
            "look",
            {},
        ),
        RouteCase(
            (),
            "Tabs: [1] Mail (active)  [2] Docs",
            "Click the compose button and start a draft to Bob.",
            "look",
            {},
        ),
        RouteCase(
            (),
            "Tabs: [1] Docs (active)  [2] Mail",
            "Scroll down to the pricing table.",
            "look",
            {},
        ),
        RouteCase(
            (),
            "Tabs: [1] Docs (active)  [2] Mail",
            "那个",
            "ignore",
            {},
        ),
        RouteCase(
            (),
            "Tabs: [1] Docs (active)  [2] Mail",
            "Sounds good, thank you.",
            "ignore",
            {},
        ),
        RouteCase(
            (),
            "Tabs: [1] Mail (active)  [2] 2048  [3] Calendar",
            "玩一会儿 2048",
            "look",
            {},
        ),
        RouteCase(
            (),
            "Tabs: [1] Mail  [2] 2048 (active)",
            "Play 2048 for a while.",
            "look",
            {},
        ),
        RouteCase(
            (),
            "Tabs: [1] Mail (active)  [2] Calendar",
            "把日历那个标签页切到前台",
            "switch_tab",
            {"index": 2},
        ),
        RouteCase(
            (
                'User: "Find the museum address in my email."',
                "  you: done The museum is on King Street.",
            ),
            BROWSER_MAIL,
            "What time does the museum close?",
            "look",
            {},
        ),
        RouteCase(
            BROWSER_DRAFT,
            BROWSER_MAIL,
            "What time does the museum close?",
            "type_text",
            {"text": "What time does the museum close?"},
        ),
        RouteCase(
            ('User: "看一下最新的邮件"', "  you: done 最新的邮件来自小王。"),
            BROWSER_MAIL,
            "谢谢，辛苦了。",
            "ignore",
            {},
        ),
        RouteCase(
            ('User: "输入小王你好，"', "  you: type_text 小王你好，"),
            BROWSER_MAIL,
            "谢谢，辛苦了。",
            "type_text",
            {"text": "谢谢，辛苦了。"},
        ),
        RouteCase(
            BROWSER_DRAFT,
            BROWSER_MAIL,
            "Please type: Room 204.",
            "type_text",
            {"text": "Room 204."},
        ),
        RouteCase(
            BROWSER_DRAFT,
            BROWSER_MAIL,
            "Please type Room 204 in the subject field.",
            "look",
            {},
        ),
    ],
}


def validate_no_instant_cases(case_sets: dict[str, list[RouteCase]]) -> None:
    """Fail fast if any case would be short-circuited by router.instant() instead of testing the model."""
    for mode, cases in case_sets.items():
        config = build_router_config(mode)
        with patch.multiple(router, **config):
            for case in cases:
                shortcut = router.instant(case.text)
                if shortcut is not None:
                    raise AssertionError(
                        f"Case in {mode!r} hits router.instant(): {case.text!r} -> {shortcut!r}"
                    )


def p50_ms(latencies_ms: list[float]) -> float:
    return float(statistics.median(latencies_ms)) if latencies_ms else 0.0


class _RecordingClient:
    """Thin AsyncClient wrapper that records the latest Chat Completions JSON reply."""

    def __init__(self, client: httpx.AsyncClient) -> None:
        self._client = client
        self.last_reply: dict | None = None

    async def post(self, *args, **kwargs) -> httpx.Response:
        response = await self._client.post(*args, **kwargs)
        try:
            self.last_reply = response.json()
        except ValueError:
            self.last_reply = None
        return response

    def __getattr__(self, name: str):
        return getattr(self._client, name)


def is_fallback_look(reply: dict | None) -> bool:
    """Return True when route_request() fell back to look instead of an explicit model look call."""
    if not isinstance(reply, dict):
        return False
    choices = reply.get("choices")
    if not isinstance(choices, list) or not choices:
        return False
    choice = choices[0]
    if not isinstance(choice, dict):
        return False
    if choice.get("finish_reason") == "length":
        return True
    message = choice.get("message")
    if not isinstance(message, dict):
        return False
    calls = message.get("tool_calls")
    if calls is None or calls == []:
        try:
            parsed = router.parse_tool_call(message.get("content") or "")
        except AttributeError:
            return True
        return parsed.get("action") != "look"
    if isinstance(calls, list):
        if len(calls) != 1:
            return True
        first = calls[0]
        fn = first.get("function") if isinstance(first, dict) else None
        name = fn.get("name") if isinstance(fn, dict) else None
        return name != "look"
    return False


async def run_set(
    mode: str,
    cases: list[RouteCase],
    *,
    route_fn: Callable[..., object] | None = None,
    base_url: str = DEFAULT_EXECUTOR_URL,
    model: str = DEFAULT_EXECUTOR_MODEL,
    reasoning: str | None = None,
    vocabulary: str = DEFAULT_VOCABULARY,
    http: httpx.AsyncClient | None = None,
) -> tuple[int, int, float, float, list[str]]:
    config = build_router_config(mode)
    latencies_ms: list[float] = []
    passed = 0
    fallbacks = 0
    lines: list[str] = [f"=== {mode} ({len(cases)} cases) ==="]
    owns_client = http is None
    client = http or httpx.AsyncClient(timeout=60)
    recording_client = _RecordingClient(client)
    route_callable = router.route_request if route_fn is None else route_fn
    try:
        with patch.multiple(router, **config):
            for case in cases:
                if router.instant(case.text) is not None:
                    raise AssertionError(
                        f"Case in {mode!r} hits router.instant(): {case.text!r}"
                    )
                recording_client.last_reply = None
                started = time.perf_counter()
                try:
                    route = await route_callable(
                        recording_client,
                        base_url,
                        model,
                        case.text,
                        list(case.log),
                        case.screen,
                        vocabulary,
                        reasoning,
                    )
                except httpx.HTTPError as error:
                    reason = (
                        f"HTTP {error.response.status_code}"
                        if isinstance(error, httpx.HTTPStatusError)
                        else type(error).__name__
                    )
                    lines.append(f"  [ERROR] {case.description}  ->  {reason}")
                    break
                except ValueError as error:
                    if recording_client.last_reply is None or route_fn is not None:
                        raise
                    else:
                        route = {"error": str(error)}
                elapsed_ms = (time.perf_counter() - started) * 1000
                latencies_ms.append(elapsed_ms)
                fallback_look = route.get("action") == "look" and is_fallback_look(
                    recording_client.last_reply
                )
                fallbacks += int(fallback_look)
                ok = matches_expected(route, case, mode) and not fallback_look
                passed += int(ok)
                status = "PASS" if ok else "FAIL"
                expected_summary = (
                    f"{case.action} {case.expected_args}"
                    if case.expected_args
                    else case.action
                )
                if ok:
                    suffix = ""
                elif fallback_look and case.action == "look":
                    suffix = "  (fallback look; expected explicit look)"
                elif fallback_look:
                    suffix = f"  (fallback look; expected {expected_summary})"
                else:
                    suffix = f"  (expected {expected_summary})"
                lines.append(
                    f"  [{status}] {elapsed_ms:6.0f} ms  {case.description}  ->  {route}{suffix}"
                )
    finally:
        if owns_client:
            await client.aclose()
    completed = len(latencies_ms)
    total_ms = sum(latencies_ms)
    median_ms = p50_ms(latencies_ms)
    if completed < len(cases):
        lines.append(f"Stopped [{mode}] after {completed}/{len(cases)} cases.")
    else:
        lines.append(
            f"Summary [{mode}]: {passed}/{completed} passed, total {total_ms:.0f} ms, p50 {median_ms:.0f} ms, fallbacks {fallbacks}"
        )
    return passed, completed, total_ms, median_ms, lines


async def run_all(
    selected: Iterable[str] | None = None,
    *,
    route_fn: Callable[..., object] | None = None,
    base_url: str | None = None,
    model: str | None = None,
    reasoning: str | None = None,
    vocabulary: str | None = None,
    http: httpx.AsyncClient | None = None,
) -> tuple[bool, list[str]]:
    resolved_url = (
        base_url
        if base_url is not None
        else os.environ.get("EXECUTOR_BASE_URL", DEFAULT_EXECUTOR_URL)
    )
    resolved_model = (
        model
        if model is not None
        else os.environ.get("EXECUTOR_MODEL", DEFAULT_EXECUTOR_MODEL)
    )
    resolved_reasoning = (
        reasoning
        if reasoning is not None
        else (os.environ.get("EXECUTOR_REASONING") or None)
    )
    resolved_vocabulary = (
        vocabulary
        if vocabulary is not None
        else os.environ.get("VOCABULARY", DEFAULT_VOCABULARY)
    )
    modes = list(selected) if selected else list(CASE_SETS)
    for mode in modes:
        if mode not in CASE_SETS:
            raise UnknownPlatformError(
                f"Unknown platform {mode!r}; choose from {', '.join(CASE_SETS)}"
            )
    output = [
        f"Model: {resolved_model}",
        f"Endpoint: {resolved_url}",
    ]
    total_passed = 0
    total_cases = 0
    total_latency_ms = 0.0
    owns_client = http is None
    client = http or httpx.AsyncClient(timeout=60)
    try:
        for mode in modes:
            passed, count, set_total_ms, _, set_lines = await run_set(
                mode,
                CASE_SETS[mode],
                route_fn=route_fn,
                base_url=resolved_url,
                model=resolved_model,
                reasoning=resolved_reasoning,
                vocabulary=resolved_vocabulary,
                http=client,
            )
            output.extend(set_lines)
            if count < len(CASE_SETS[mode]):
                return False, output
            else:
                total_passed += passed
                total_cases += count
                total_latency_ms += set_total_ms
    finally:
        if owns_client:
            await client.aclose()
    output.append(
        f"Total: {total_passed}/{total_cases} passed, total {total_latency_ms:.0f} ms"
    )
    return total_passed == total_cases, output


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    try:
        ok, lines = asyncio.run(run_all(args or None))
    except UnknownPlatformError as error:
        print(error, file=sys.stderr)
        return 2
    for line in lines:
        print(line)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
