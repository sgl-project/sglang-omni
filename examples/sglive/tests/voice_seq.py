"""Plays WAVs into the gateway as a live microphone (real-time pacing, silence between) on a fixed schedule and logs
what happens, with each action's delay from the end of the utterance that caused it.

Usage: voice_seq.py WS_URL START_SECONDS WAV [SECONDS WAV ...]   (SECONDS = wait after the previous WAV ends)
"""

import asyncio
import json
import sys
import time
import wave

import websockets

CHUNK = 2048


def pcm(path):
    with wave.open(path) as wav:
        return wav.readframes(wav.getnframes())


async def main(url, start, *plan):
    clips = [(float(start), plan[0])] + [
        (float(plan[i]), plan[i + 1]) for i in range(1, len(plan) - 1, 2)
    ]
    tail = float(plan[-1]) if len(plan) % 2 == 0 else 60
    queue, origin = asyncio.Queue(), time.perf_counter()
    state = {"spoken_end": None, "first": False}

    async def mic(ws):
        pending = b""
        while True:
            if not pending and not queue.empty():
                name, pending = queue.get_nowait()
                print(f"{time.perf_counter() - origin:6.1f}s SAY {name}", flush=True)
            chunk, pending = (
                (pending[: CHUNK * 2].ljust(CHUNK * 2, b"\0"), pending[CHUNK * 2 :])
                if pending
                else (bytes(CHUNK * 2), b"")
            )
            await ws.send(chunk)
            if not pending and state["spoken_end"] is None and state.get("speaking"):
                state["spoken_end"], state["speaking"], state["first"] = (
                    time.perf_counter(),
                    False,
                    True,
                )
            await asyncio.sleep(CHUNK / 16000)

    async def schedule():
        for wait, name in clips:
            await asyncio.sleep(wait)
            while state.get("speaking") or not queue.empty():
                await asyncio.sleep(0.05)
            state.update(speaking=True, spoken_end=None)
            data = pcm(name)
            queue.put_nowait((name.rsplit("/", 1)[-1], data))
            await asyncio.sleep(len(data) / 32000)
        await asyncio.sleep(tail)

    async with websockets.connect(url, max_size=None) as ws:
        sender, plan_task = asyncio.create_task(mic(ws)), asyncio.create_task(
            schedule()
        )
        while not plan_task.done():
            try:
                event = json.loads(await asyncio.wait_for(ws.recv(), 0.5))
            except asyncio.TimeoutError:
                continue
            kind = event["type"]
            if kind in ("frame", "front_audio", "front_text"):
                continue
            since = ""
            if state["spoken_end"] and kind in (
                "task",
                "action",
                "stopped",
                "done",
                "ignored",
            ):
                since = (
                    f" (+{time.perf_counter() - state['spoken_end']:.1f}s after speech)"
                    if state["first"]
                    else ""
                )
                if kind == "action":
                    state["first"] = False
            detail = (
                event.get("text")
                or event.get("action")
                or event.get("answer")
                or event.get("reason")
                or ""
            )
            print(
                f"{time.perf_counter() - origin:6.1f}s {kind} {json.dumps(detail, ensure_ascii=False)[:110]}{since}",
                flush=True,
            )
        sender.cancel()


# The lines quote the gateway's events, Chinese transcripts among them; written to a file or a pipe on Windows, stdout
# would otherwise use the locale encoding and the first such line would end the log with an error.
sys.stdout.reconfigure(encoding="utf-8")
asyncio.run(main(*sys.argv[1:]))
