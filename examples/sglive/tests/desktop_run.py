"""Drives the desktop gateway with text requests on the REAL desktop and stops if the expected window is not in front.

Usage: python tests/desktop_run.py ws://127.0.0.1:8910/ws out.jpg
"""

import asyncio
import base64
import ctypes
import json
import pathlib
import sys
import time

import websockets


def front_title() -> str:
    buffer = ctypes.create_unicode_buffer(256)
    ctypes.windll.user32.GetWindowTextW(
        ctypes.windll.user32.GetForegroundWindow(), buffer, 256
    )
    return buffer.value


async def say(ws, text: str, limit: float) -> list[dict]:
    started = time.perf_counter()
    await ws.send(json.dumps({"type": "text", "text": text}))
    print(f">>> {text}", flush=True)
    events = []
    while time.perf_counter() - started < limit:
        try:
            event = json.loads(await asyncio.wait_for(ws.recv(), 0.5))
        except asyncio.TimeoutError:
            if events:
                break
            continue
        if event["type"] in (
            "action",
            "done",
            "error",
            "ignored",
            "stopped",
            "confirm_request",
        ):
            events.append(event)
            detail = (
                event.get("action")
                or event.get("answer")
                or event.get("message")
                or event.get("reason")
                or ""
            )
            print(
                f"  {time.perf_counter() - started:5.2f}s {event['type']} {json.dumps(detail, ensure_ascii=False)[:160]}  front={front_title()!r}",
                flush=True,
            )
            if event["type"] in (
                "done",
                "error",
                "ignored",
                "stopped",
                "confirm_request",
            ):
                break
    return events


DEFAULT = (
    "帮我打字，今天天气真好，我们一起去公园玩吧。",
    "换行",
    "再写一句明天见",
    "嗯好的",
    "换行",
    "写上 SGLang Omni 语音控制电脑演示",
    "把记事本窗口最大化",
)


async def main(url: str, out: str, *requests: str) -> None:
    async with websockets.connect(url, max_size=None) as ws:
        await say(ws, "打开记事本", 15)
        await asyncio.sleep(1)
        if not any(word in front_title() for word in ("记事本", "Notepad")):
            print(
                "ABORT: notepad is not in front, typing nothing. front =",
                repr(front_title()),
            )
            return
        for text in requests or DEFAULT:
            if not any(word in front_title() for word in ("记事本", "Notepad")):
                print("ABORT: focus left notepad. front =", repr(front_title()))
                return
            await say(ws, text, 10)
        await asyncio.sleep(1)
        frame = None
        while frame is None:
            event = json.loads(await ws.recv())
            if event["type"] == "frame":
                frame = event
        pathlib.Path(out).write_bytes(base64.b64decode(frame["jpeg"]))
        print(json.dumps(event.get("summary"), ensure_ascii=False))


# The lines echo Chinese requests and events; written to a file or a pipe on Windows, stdout would otherwise use the
# locale encoding and the first such line would end the log with an error.
sys.stdout.reconfigure(encoding="utf-8")
asyncio.run(main(*sys.argv[1:]))
