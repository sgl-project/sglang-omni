"""Runs the demo script on the REAL desktop with text requests, optionally on a fresh virtual desktop.

Every step names the window that must be in front before it is sent; the run aborts otherwise.
Usage: python tests/desktop_demo.py ws://127.0.0.1:8910/ws [--new-desktop]
"""

import asyncio
import ctypes
import json
import sys
import time

import websockets
from pynput import keyboard

SHOWN = (
    "action",
    "done",
    "error",
    "ignored",
    "stopped",
    "confirm_request",
    "dictation",
)
# (words, seconds to watch, what the foreground title must contain before the words are sent)
STEPS = [
    ("打开记事本", 5, None),
    ("开始听写。今天用 SGLang Omni 做了一个语音控制电脑的演示。", 2, "Notepad"),
    ("换行", 2, "Notepad"),
    ("全程不用碰键盘和鼠标。结束听写。", 2, "Notepad"),
    ("点一下加粗按钮", 4, "Notepad"),
    ("打开浏览器", 6, "Notepad"),
    ("打开 2048 游戏，网址是 play2048.co", 10, "Chrome"),
    ("帮我玩 2048", 8, "2048"),
    ("换成只用左和下", 5, "2048"),
    ("停", 3, "2048"),
]


def front_title() -> str:
    buffer = ctypes.create_unicode_buffer(256)
    ctypes.windll.user32.GetWindowTextW(
        ctypes.windll.user32.GetForegroundWindow(), buffer, 256
    )
    return buffer.value


async def main(url: str, *flags: str) -> None:
    if "--new-desktop" in flags:
        controller = keyboard.Controller()
        with (
            controller.pressed(keyboard.Key.cmd),
            controller.pressed(keyboard.Key.ctrl),
        ):
            controller.tap("d")
        await asyncio.sleep(1.5)
        print("new virtual desktop, front =", repr(front_title()), flush=True)
    async with websockets.connect(url, max_size=None) as ws:
        first = int(flags[flags.index("--from") + 1]) if "--from" in flags else 0
        for text, watch, expect in STEPS[first:]:
            if expect and expect not in front_title():
                print(
                    f"ABORT before {text!r}: front = {front_title()!r}, expected {expect!r}"
                )
                await ws.send(json.dumps({"type": "stop"}))
                return
            started = time.perf_counter()
            await ws.send(json.dumps({"type": "text", "text": text}))
            print(f">>> {text}", flush=True)
            actions = 0
            while time.perf_counter() - started < watch:
                try:
                    event = json.loads(await asyncio.wait_for(ws.recv(), 0.3))
                except asyncio.TimeoutError:
                    continue
                if event["type"] in SHOWN:
                    actions += event["type"] == "action"
                    detail = (
                        event.get("action")
                        or event.get("answer")
                        or event.get("message")
                        or event.get("reason")
                        or event.get("on", "")
                    )
                    if actions <= 6 or event["type"] != "action":
                        print(
                            f"  {time.perf_counter() - started:5.2f}s {event['type']} {json.dumps(detail, ensure_ascii=False)[:110]}  front={front_title()[:40]!r}",
                            flush=True,
                        )
            print(f"  ({actions} actions in {watch}s)", flush=True)
        await ws.send(json.dumps({"type": "stop"}))
        if "--shot" in flags:
            from PIL import ImageGrab

            ImageGrab.grab().convert("RGB").resize((1280, 720)).save(
                flags[flags.index("--shot") + 1]
            )


# The lines echo Chinese requests and events; written to a file or a pipe on Windows, stdout would otherwise use the
# locale encoding and the first such line would end the log with an error.
sys.stdout.reconfigure(encoding="utf-8")
asyncio.run(main(*sys.argv[1:]))
