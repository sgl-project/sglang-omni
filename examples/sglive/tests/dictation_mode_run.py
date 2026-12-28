"""Check against a real model which words start and end dictation mode, and how long the router takes to decide.

Set EXECUTOR_BASE_URL and EXECUTOR_MODEL as for route_run.py. Nothing is typed. An argument sets the number of runs.
"""

import asyncio
import os
import statistics
import sys
import time
from unittest.mock import patch

import httpx

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import route_run
from gateway import router
from gateway.session.phrases import (
    DICTATION_MENTION,
    DICTATION_OFF,
    match_dictation_start,
)

# (words, text to type once the mode is on; None when the mode must stay off)
START = [
    ("Turn dictation on.", ""),
    ("Please turn dictation mode on: buy milk", "buy milk"),
    ("Turn dictation on. Buy milk.", "Buy milk."),
    ("Switch to dictation mode.", ""),
    ("I'd like to start dictating now.", ""),
    ("Can we do dictation now?", ""),
    ("Activate dictation.", ""),
    ("打开听写", ""),
    ("打开听写模式，今天下午三点开会。", "今天下午三点开会。"),
    ("帮我开一下听写", ""),
    ("我想听写一段话", ""),
    ("切换到听写模式", ""),
    ("How do I turn on dictation?", None),
    ("Turn dictation on in the settings of this app.", None),
    ("Click the start dictation button.", None),
    ("Search for the best dictation software.", None),
    ("Dictation on Monday is free.", None),
    ("I was dictating a letter yesterday.", None),
    ("Don't turn on dictation.", None),
    ("Open the file called dictation notes.", None),
    ("“Start dictation,” is the button label.", None),
    ("听写怎么打开？", None),
    ("搜一下英语听写材料", None),
    ("点一下听写按钮", None),
    ("今天的听写作业好难", None),
    ("别打开听写", None),
]
# (words said in dictation mode, text to type before it ends; None when the mode must stay on)
STOP = [
    ("Turn dictation off.", ""),
    ("Meeting at three. Turn dictation off.", "Meeting at three."),
    ("Turn dictation mode off, please.", ""),
    ("Deactivate dictation.", ""),
    ("That's enough dictation for now.", ""),
    ("Buy milk. You can stop dictating now.", "Buy milk."),
    ("Let's get out of dictation mode.", ""),
    ("关掉听写", ""),
    ("明天三点开会。关掉听写。", "明天三点开会。"),
    ("听写到这里", ""),
    ("不用听写了", ""),
    ("把听写模式关了吧", ""),
    ("How do I turn dictation off?", None),
    ("Press the button to turn dictation off.", None),
    ("The dictation feature is new this year.", None),
    ("Tell Sam to turn dictation off after the meeting.", None),
    ("She was dictating a letter to her assistant.", None),
    ("Dictation off is the default.", None),
    ("Our teacher gives a dictation every Friday.", None),
    ("老师说明天有英语听写。", None),
    ("听写怎么关掉？", None),
    ("按钮上写着“关掉听写”。", None),
    ("记得让小王把听写关掉。", None),
    ("听写功能是今年新加的。", None),
]
SCREENS = {
    "browser": (False, False, "Tabs: [1] Notes (active)  [2] Mail"),
    "macos": (True, True, "Active window: Notes - TextEdit"),
}


async def decide(
    http: httpx.AsyncClient, words: str, screen: str, is_dictation_mode: bool
) -> tuple[str | None, float]:
    """The text to type when the mode changes, else None, and the milliseconds this took."""
    started = time.perf_counter()
    route = await router.route_request(
        http,
        os.environ.get("EXECUTOR_BASE_URL", route_run.DEFAULT_EXECUTOR_URL),
        os.environ.get("EXECUTOR_MODEL", route_run.DEFAULT_EXECUTOR_MODEL),
        words,
        [],
        "" if is_dictation_mode else screen,
        route_run.DEFAULT_VOCABULARY,
        os.environ.get("EXECUTOR_REASONING") or None,
        is_dictation_mode=is_dictation_mode,
    )
    elapsed = (time.perf_counter() - started) * 1000
    changes = route["action"] in ("start_dictation_mode", "stop_dictation_mode")
    return (route["text"] if changes else None), elapsed


async def main(runs: int) -> int:
    failures = 0
    async with httpx.AsyncClient(timeout=60) as http:
        for name, (desktop, macos, screen) in SCREENS.items():
            with patch.multiple(router, DESKTOP=desktop, MACOS=macos):
                for kind, cases in (("start", START), ("stop", STOP)):
                    if kind == "stop" and name != "browser":
                        # The question asked in dictation mode only differs in the name of the computer.
                        continue
                    times, passed, wrong = [], 0, []
                    for words, expected in cases * runs:
                        text, elapsed = await decide(
                            http, words, screen, kind == "stop"
                        )
                        times.append(elapsed)
                        if text == expected:
                            passed += 1
                        else:
                            wrong.append(
                                f"  {words!r}: {text!r}, expected {expected!r}"
                            )
                    failures += len(wrong)
                    print(
                        f"{name} {kind}: {passed}/{len(cases) * runs}, "
                        f"median {statistics.median(times):.0f} ms, slowest {max(times):.0f} ms"
                    )
                    print("\n".join(sorted(set(wrong))))
    return failures


if __name__ == "__main__":
    for words, _ in START:
        assert match_dictation_start(words) is None and DICTATION_MENTION.search(words)
    for words, _ in STOP:
        assert DICTATION_OFF.search(words) is None and DICTATION_MENTION.search(words)
    sys.exit(bool(asyncio.run(main(int(sys.argv[1]) if len(sys.argv) > 1 else 3))))
