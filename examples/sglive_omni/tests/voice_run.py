"""Plays recorded utterances into the gateway as a live microphone would (real-time pacing, silence in between) and logs every event.

Usage: voice_run.py WS_URL WAV_DIR SCENARIO   with SCENARIO one of form_confirm, form_interrupt_stop, wiki_interrupt
"""

import asyncio
import json
import sys
import time
import wave

import websockets

CHUNK = 2048  # samples, the size the web client sends


def pcm(path: str) -> bytes:
    with wave.open(path) as wav:
        return wav.readframes(wav.getnframes())


async def main(url: str, wavs: str, scenario: str) -> None:
    queue: asyncio.Queue[bytes] = asyncio.Queue()
    marks: dict[str, float] = {}

    async def mic(ws) -> None:
        silence, pending = bytes(CHUNK * 2), b""
        while True:
            if not pending and not queue.empty():
                pending = queue.get_nowait()
            chunk, pending = (
                (pending[: CHUNK * 2].ljust(CHUNK * 2, b"\0"), pending[CHUNK * 2 :])
                if pending
                else (silence, b"")
            )
            await ws.send(chunk)
            await asyncio.sleep(CHUNK / 16000)

    def say(name: str) -> None:
        marks[name] = time.perf_counter()
        print(f"{time.perf_counter():.3f} >>> PLAY {name}", flush=True)
        queue.put_nowait(pcm(f"{wavs}/{name}.wav"))

    async with websockets.connect(url, max_size=None) as ws:
        sender = asyncio.create_task(mic(ws))
        await asyncio.sleep(2)
        say(
            "wiki"
            if scenario.startswith("wiki")
            else "wiki_real" if scenario.startswith("realwiki") else "form"
        )
        actions, phase, front_audio, front_text, deadline = (
            0,
            "first",
            0,
            "",
            time.perf_counter() + 150,
        )
        stopped_at, late, speaking, during_speech = None, 0, False, 0
        while time.perf_counter() < deadline:
            try:
                event = json.loads(await asyncio.wait_for(ws.recv(), 1))
            except asyncio.TimeoutError:
                continue
            kind = event["type"]
            if kind == "frame":
                continue
            elif kind == "front_audio":
                front_audio += 1
                continue
            elif kind == "front_text":
                front_text += event["text"]
                continue
            if kind == "speech_started":
                speaking = True
            elif kind in ("task", "ignored", "stopped"):
                speaking = False
            elif kind == "action" and speaking:
                during_speech += 1
            print(
                f"{time.perf_counter():.3f} {json.dumps({k: v for k, v in event.items() if k != 'summary'}, ensure_ascii=False)[:300]}",
                flush=True,
            )
            if kind == "action":
                actions += 1
                if stopped_at:
                    late += 1
                if (
                    phase == "first"
                    and actions == 2
                    and scenario
                    in ("form_interrupt_stop", "wiki_interrupt", "realwiki_interrupt")
                ):
                    phase = "changed"
                    say("change_wiki" if "wiki" in scenario else "change_form")
                elif (
                    phase == "changed"
                    and scenario == "form_interrupt_stop"
                    and event["action"].get("action") == "select"
                ):
                    phase = "stopping"
                    say("stop")
            elif kind == "confirm_request" and scenario == "form_confirm":
                await asyncio.sleep(2.5)  # let the spoken confirmation prompt play
                say("confirm")
            elif kind == "stopped" and event["reason"] == "voice":
                stopped_at = time.perf_counter()
                deadline = stopped_at + 4
            elif (
                kind == "done" and scenario == "realwiki_followup" and phase == "first"
            ):
                phase = "changed"
                await asyncio.sleep(1.5)
                say("change_wiki")
            elif kind == "done" or kind == "declined":
                deadline = time.perf_counter() + 2
            if "summary" in event:
                summary = event["summary"]
        sender.cancel()
        print(
            "ACTIONS_AFTER_VOICE_STOP",
            late,
            "ACTIONS_WHILE_USER_SPEAKING",
            during_speech,
        )
        print("FRONT_AUDIO_CHUNKS", front_audio, "FRONT_TEXT", front_text[:300])


asyncio.run(main(*sys.argv[1:4]))
