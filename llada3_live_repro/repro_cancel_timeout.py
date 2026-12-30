"""Repro: a response.cancel sent shortly after an input_audio_buffer.append wedges the session.

Start the server per docs/cookbook/llada3_live.md, then:
    python llada3_live_repro/repro_cancel_timeout.py --url ws://127.0.0.1:8080/v1/realtime --wav question.wav
The WAV is any 16 kHz mono PCM16 question the model answers (e.g. "讲一个小猫的故事").
The client streams 400 ms units in real time, waits for the reply's first audio, and then sends
response.cancel DELAY ms after the next append. Expected: the session keeps running and the next
units get decisions. Observed on 7bba1f86a2 (H100): no more sglang.unit.decision, then after 30 s
error "session append timed out" and WebSocket close 1011.
"""
import argparse, asyncio, base64, json, time, wave

import numpy as np
from websockets.asyncio.client import connect

RATE, UNIT = 16000, 6400


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--wav", required=True)
    parser.add_argument("--delay-ms", type=float, default=20)
    parser.add_argument("--silence-s", type=float, default=45)
    args = parser.parse_args()
    with wave.open(args.wav) as f:
        assert f.getframerate() == RATE and f.getnchannels() == 1 and f.getsampwidth() == 2
        pcm = np.frombuffer(f.readframes(f.getnframes()), "<i2")
    units = [pcm[i:i + UNIT] for i in range(0, len(pcm), UNIT)]
    units[-1] = np.pad(units[-1], (0, UNIT - len(units[-1])))
    units += [np.zeros(UNIT, "<i2")] * int(args.silence_s / 0.4)
    state = dict(audio=False, cancel_at=None, decisions_after=0, end=None)
    async with connect(args.url, max_size=None) as ws:
        while json.loads(await ws.recv())["type"] != "session.created":
            pass
        await ws.send(json.dumps({"type": "session.update", "event_id": "setup",
                                  "session": {"output_modalities": ["text", "audio"]}}))
        while json.loads(await ws.recv())["type"] != "session.updated":
            pass
        t0 = time.perf_counter()

        async def receive():
            try:
                async for message in ws:
                    event, at = json.loads(message), time.perf_counter() - t0
                    kind = event["type"]
                    if kind == "response.output_audio.delta":
                        state["audio"] = True
                    elif kind == "sglang.unit.decision" and state["cancel_at"] is not None:
                        state["decisions_after"] += 1
                    elif kind in ("error", "session.closed", "response.done"):
                        print(f"{at:7.2f}s {kind} {json.dumps(event.get('error') or event.get('response', {}).get('status') or event, ensure_ascii=False)[:200]}")
            except Exception as exc:
                state["end"] = repr(exc)

        receiver = asyncio.create_task(receive())
        for seq, unit in enumerate(units):
            await asyncio.sleep(max(0, t0 + (seq + 1) * 0.4 - time.perf_counter()))
            if receiver.done():
                break
            await ws.send(json.dumps({"type": "input_audio_buffer.append", "event_id": f"a{seq}",
                                      "sglang": {"seq": seq}, "audio": base64.b64encode(unit.tobytes()).decode()}))
            if state["audio"] and state["cancel_at"] is None:
                await asyncio.sleep(args.delay_ms / 1000)
                await ws.send(json.dumps({"type": "response.cancel", "event_id": "stop"}))
                state["cancel_at"] = time.perf_counter() - t0
                print(f"{state['cancel_at']:7.2f}s sent response.cancel {args.delay_ms:.0f} ms after append a{seq}")
        await asyncio.sleep(2)
        receiver.cancel()
    print("unit decisions after the cancel:", state["decisions_after"], "| connection end:", state["end"] or "normal")
    print("RESULT:", "OK" if state["decisions_after"] > 5 and not state["end"] else "WEDGED")


asyncio.run(main())
