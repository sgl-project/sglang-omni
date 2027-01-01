"""Sends text requests to the gateway and prints what happens. Usage: python tests/say.py URL SECONDS TEXT [SECONDS TEXT ...]"""

import asyncio
import json
import sys
import time

import websockets


async def main(url: str, *plan: str) -> None:
    async with websockets.connect(url, max_size=None) as ws:
        for seconds, text in zip(plan[::2], plan[1::2]):
            started = time.perf_counter()
            await ws.send(json.dumps({"type": "text", "text": text}))
            print(f">>> {text}", flush=True)
            while time.perf_counter() - started < float(seconds):
                try:
                    event = json.loads(await asyncio.wait_for(ws.recv(), 0.5))
                except asyncio.TimeoutError:
                    continue
                if event["type"] == "task":
                    print(
                        f"  {time.perf_counter() - started:6.1f}s route {event.get('route')}",
                        flush=True,
                    )
                if event["type"] in (
                    "action",
                    "done",
                    "error",
                    "ignored",
                    "stopped",
                    "confirm_request",
                ):
                    detail = (
                        event.get("action")
                        or event.get("answer")
                        or event.get("message")
                        or event.get("reason")
                    )
                    model = (
                        f" model {event['model_ms']:.0f}ms"
                        if "model_ms" in event
                        else ""
                    )
                    print(
                        f"  {time.perf_counter() - started:6.1f}s {event['type']} {json.dumps(detail, ensure_ascii=False)[:120]}{model}",
                        flush=True,
                    )
                    if event["type"] in ("done", "error") or (
                        event["type"] == "stopped"
                        and event.get("reason") != "superseded"
                    ):
                        break


# The lines echo the request and the gateway's events, Chinese among them; written to a file or a pipe on Windows,
# stdout would otherwise use the locale encoding and the first such line would end the log with an error.
sys.stdout.reconfigure(encoding="utf-8")
asyncio.run(main(*sys.argv[1:]))
