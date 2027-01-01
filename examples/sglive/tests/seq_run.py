"""Sends text requests one after another to a running gateway and prints what the executor does; for scripted demos."""

import asyncio
import base64
import json
import pathlib
import sys
import time

import websockets

SHOWN = ("action", "done", "confirm_request", "stopped", "error", "ignored", "declined")


async def main(url: str, final_jpeg: str, steps: list[tuple[str, str, float]]) -> None:
    async with websockets.connect(url, max_size=None) as ws:
        started = time.perf_counter()
        frame = None
        for text, until, limit in steps:
            await ws.send(json.dumps({"type": "text", "text": text}))
            print(f"{time.perf_counter() - started:6.2f} >>> {text}", flush=True)
            deadline = time.perf_counter() + limit
            actions = 0
            while time.perf_counter() < deadline:
                try:
                    event = json.loads(await asyncio.wait_for(ws.recv(), 1))
                except asyncio.TimeoutError:
                    continue
                if event["type"] == "frame":
                    frame = event
                    continue
                if event["type"] not in SHOWN:
                    continue
                detail = (
                    event.get("action")
                    or event.get("answer")
                    or event.get("reason")
                    or event.get("message")
                    or ""
                )
                model = (
                    f" model {event['model_ms']:.0f}ms" if "model_ms" in event else ""
                )
                print(
                    f"{time.perf_counter() - started:6.2f} {event['type']} {json.dumps(detail, ensure_ascii=False)[:180]}{model}",
                    flush=True,
                )
                actions += event["type"] == "action"
                if event["type"] == until or (
                    until.isdigit() and actions >= int(until)
                ):
                    break
        await ws.send(json.dumps({"type": "stop"}))
        await asyncio.sleep(1)
        if frame:
            pathlib.Path(final_jpeg).write_bytes(base64.b64decode(frame["jpeg"]))
            print("tabs", frame.get("tabs"), "active", frame.get("active"))


if __name__ == "__main__":
    # The lines echo the request and the gateway's events, Chinese among them; written to a file or a pipe on
    # Windows, stdout would otherwise use the locale encoding and the first such line would end the log with an error.
    sys.stdout.reconfigure(encoding="utf-8")
    url, final_jpeg, *rest = sys.argv[1:]
    asyncio.run(
        main(
            url,
            final_jpeg,
            [
                (rest[i], rest[i + 1], float(rest[i + 2]))
                for i in range(0, len(rest), 3)
            ],
        )
    )
