"""Typed requests instead of speech: send FIRST, after N1 actions send SECOND, after N2 more press stop. Saves the last frame.

Usage: text_run.py WS_URL OUT_JPEG N1 N2 FIRST [SECOND]
"""

import asyncio
import base64
import json
import pathlib
import sys
import time

import websockets


async def main(url, out, n1, n2, first, second=None):
    async with websockets.connect(url, max_size=None) as ws:
        await asyncio.sleep(1)
        sent = time.perf_counter()
        await ws.send(json.dumps({"type": "text", "text": first}))
        times, frame, phase, mark = [], None, "first", 0
        deadline = time.perf_counter() + 240
        while time.perf_counter() < deadline:
            try:
                event = json.loads(await asyncio.wait_for(ws.recv(), 1))
            except asyncio.TimeoutError:
                continue
            if event["type"] == "frame":
                frame = event["jpeg"]
                continue
            now = time.perf_counter()
            if event["type"] == "action":
                times.append(now)
                print(
                    f"{now - sent:7.2f}s  {event['action']}  model {event['model_ms']:.0f}ms tokens {event['prompt_tokens']}",
                    flush=True,
                )
                if phase == "first" and len(times) == int(n1) and second:
                    phase, mark = "second", len(times)
                    print(f"{now - sent:7.2f}s  >>> SAY {second}", flush=True)
                    await ws.send(json.dumps({"type": "text", "text": second}))
                elif len(times) - mark == int(n2) and (phase == "second" or not second):
                    phase = "stop"
                    stop_at = time.perf_counter()
                    await ws.send(json.dumps({"type": "stop"}))
            elif event["type"] in (
                "task",
                "stopped",
                "done",
                "error",
                "confirm_request",
                "ignored",
            ):
                print(
                    f"{now - sent:7.2f}s  {json.dumps({k: v for k, v in event.items() if k != 'summary'}, ensure_ascii=False)[:200]}",
                    flush=True,
                )
                if event["type"] == "stopped" and phase == "stop":
                    deadline = now + 3
                elif event["type"] in ("done", "error") and phase != "second":
                    deadline = now + 1
        gaps = sorted(b - a for a, b in zip(times, times[1:]))
        if gaps:
            print(
                f"ACTIONS {len(times)}  interval p50 {gaps[len(gaps)//2]*1000:.0f}ms p90 {gaps[int(len(gaps)*0.9)]*1000:.0f}ms  rate {len(times)/(times[-1]-times[0]+1e-9):.2f}/s"
            )
        if frame:
            pathlib.Path(out).write_bytes(base64.b64decode(frame))


# The lines quote the gateway's events, Chinese transcripts among them; written to a file or a pipe on Windows, stdout
# would otherwise use the locale encoding and the first such line would end the log with an error.
sys.stdout.reconfigure(encoding="utf-8")
asyncio.run(main(*sys.argv[1:]))
