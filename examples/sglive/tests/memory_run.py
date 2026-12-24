"""Plays a typed session whose last request needs a detail from more than 16 session lines back.

The address is given in the first request, the form that held it is reloaded, and nine requests on three tabs follow, so
at the end the session context is the only place the address can come from. Start the gateway with the three test pages:

    --start-url <form.html>,<wiki/index.html>,<mail.html> as file URLs, in that order

Usage: memory_run.py WS_URL
"""

import asyncio
import json
import pathlib
import sys
import time

import websockets

EMAIL = "mira.okafor@example.org"
FORM = (pathlib.Path(__file__).parent.parent / "testpage" / "form.html").as_uri()
PROBE = "Type the email address I gave for the signup form into the To field"
REQUESTS = (
    f"Fill in the full name Mira Okafor and the email {EMAIL}",
    "Choose the Agents track",
    "Tick the vegetarian lunch box",
    "Switch to tab 2",
    "Search Miniwiki for vLLM",
    "Open the vLLM article",
    "Scroll down a little",
    "Go back and search Miniwiki for SGLang",
    "Open the SGLang article",
    "Switch to tab 3",
    PROBE,
)
ENDS = ("done", "error", "ignored", "declined", "stopped")
STEP_LIMIT_SECONDS = 150


async def play(url: str) -> bool:
    typed_address = False
    async with websockets.connect(url, max_size=None) as socket:
        await asyncio.sleep(1.5)
        for text in REQUESTS:
            if text == "Switch to tab 2":
                # The form is gone before the session moves on, as after a submit.
                await socket.send(json.dumps({"type": "goto", "url": FORM}))
                await asyncio.sleep(1.5)
            sent = time.perf_counter()
            await socket.send(json.dumps({"type": "text", "text": text}))
            route, actions, end = None, [], "timeout"
            while time.perf_counter() - sent < STEP_LIMIT_SECONDS:
                try:
                    event = json.loads(await asyncio.wait_for(socket.recv(), 1))
                except asyncio.TimeoutError:
                    continue
                if event["type"] == "task":
                    route = event["route"]
                elif event["type"] == "confirm_request":
                    await socket.send(
                        json.dumps({"type": "confirm", "id": event["id"], "ok": True})
                    )
                elif event["type"] == "action":
                    actions.append(event["action"])
                    if route not in (None, "look"):
                        end = "fast"
                        break
                elif event["type"] in ENDS:
                    end = event["type"]
                    break
            if end == "timeout":
                await socket.send(json.dumps({"type": "stop"}))
            print(
                f"{time.perf_counter() - sent:6.1f}s  route={route}  actions={len(actions)}  end={end}  | {text}",
                flush=True,
            )
            typed_address = text == PROBE and any(
                EMAIL in json.dumps(action) for action in actions
            )
            await asyncio.sleep(1)
    return typed_address


if __name__ == "__main__":
    typed = asyncio.run(play(sys.argv[1]))
    print(f"last request typed the address given at the start: {typed}")
    sys.exit(0 if typed else 1)
