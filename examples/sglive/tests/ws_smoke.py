"""Drives the gateway over its client WebSocket: start a task, interrupt it with a new one, then emergency-stop."""

import asyncio
import json
import sys
import time

import websockets


async def main(url: str) -> None:
    async with websockets.connect(url, max_size=None) as ws:
        actions, stop_sent, late = 0, None, 0
        await ws.send(
            json.dumps(
                {
                    "type": "text",
                    "text": "Fill in the form with name Ada Lovelace and email ada@example.com",
                }
            )
        )
        phase = "first"
        async for raw in ws:
            event = json.loads(raw)
            if event["type"] == "frame":
                continue
            now = time.perf_counter()
            print(
                round(now, 3),
                json.dumps(
                    {k: v for k, v in event.items() if k != "summary"},
                    ensure_ascii=False,
                )[:220],
            )
            if event["type"] == "action":
                actions += 1
                if stop_sent and now - stop_sent > 0.3:
                    late += 1
                if phase == "first" and actions == 2:
                    phase = "second"
                    await ws.send(
                        json.dumps(
                            {
                                "type": "text",
                                "text": "wait, change the name to Grace Hopper instead and pick the Training track",
                            }
                        )
                    )
                elif phase == "second" and event["action"].get("action") == "select":
                    phase = "stopping"
                    stop_sent = time.perf_counter()
                    await ws.send(json.dumps({"type": "stop"}))
            elif event["type"] == "stopped" and phase == "stopping":
                print("STOP_ROUNDTRIP_MS", round((now - stop_sent) * 1000, 1))
                await asyncio.sleep(3)
                break
        try:
            while True:
                event = json.loads(await asyncio.wait_for(ws.recv(), 0.5))
                if event["type"] == "action":
                    late += 1
        except asyncio.TimeoutError:
            pass
        print(
            "ACTIONS_AFTER_STOP",
            late,
            "SUMMARY",
            json.dumps(event.get("summary")) if False else "",
        )


# The lines quote the gateway's events, Chinese transcripts among them; written to a file or a pipe on Windows, stdout
# would otherwise use the locale encoding and the first such line would end the log with an error.
sys.stdout.reconfigure(encoding="utf-8")
asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else "ws://127.0.0.1:8900/ws"))
