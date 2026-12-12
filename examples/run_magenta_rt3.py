# SPDX-License-Identifier: Apache-2.0
"""Live accompaniment from Magenta RealTime 3 over /v1/realtime.

Streams a WAV recording to a running session server one 40 ms frame at a time,
paced like live input, and writes the stereo accompaniment. Start the server first:

    python -m sglang_omni.cli serve --model-path google/magenta-realtime-3 \\
        --variant session --enable-realtime --port 8000

    python examples/run_magenta_rt3.py song.wav out.wav --prompt flute --role bass

The output lags the input by one frame; delay it by six more frames to line its
musical content up with the input.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import time

import numpy as np
import soundfile
from websockets.asyncio.client import connect

SAMPLE_RATE_HZ = 48_000
FRAME_SAMPLES = 1920
CHANNELS = 2


async def accompany(args: argparse.Namespace, pcm: bytes) -> bytes:
    audio_format = {"type": "audio/pcm", "rate": SAMPLE_RATE_HZ, "channels": CHANNELS}
    frame_bytes = FRAME_SAMPLES * CHANNELS * 2
    output: list[bytes] = []
    async with connect(args.url, max_size=None) as websocket:
        assert json.loads(await websocket.recv())["type"] == "session.created"
        await websocket.send(
            json.dumps(
                {
                    "type": "session.update",
                    "event_id": "open",
                    "session": {
                        "type": "realtime",
                        "output_modalities": ["audio"],
                        "instructions": args.prompt,
                        "audio": {
                            "input": {"format": audio_format},
                            "output": {"format": audio_format},
                        },
                        "sglang": {
                            "sampling": {
                                "temperature": args.temperature,
                                "top_k": args.top_k,
                                "seed": args.seed,
                                "magenta_rt3": {
                                    "role": args.role,
                                    "style_guidance_scale": args.cfg_musiccoca,
                                    "audio_guidance_scale": args.cfg_audio,
                                    "role_guidance_scale": args.cfg_role,
                                },
                            }
                        },
                    },
                }
            )
        )

        async def receive() -> None:
            while True:
                event = json.loads(await websocket.recv())
                if event["type"] == "response.output_audio.delta":
                    output.append(base64.b64decode(event["delta"]))
                elif event["type"] == "sglang.input_audio.drained":
                    return
                elif event["type"] == "error":
                    raise RuntimeError(event["error"])
                else:
                    pass

        receiver = asyncio.create_task(receive())
        start_s = time.perf_counter()
        for frame, offset in enumerate(range(0, len(pcm), frame_bytes)):
            if receiver.done():
                receiver.result()
            else:
                pass
            await asyncio.sleep(
                max(
                    0.0,
                    start_s
                    + frame * FRAME_SAMPLES / SAMPLE_RATE_HZ
                    - time.perf_counter(),
                )
            )
            await websocket.send(
                json.dumps(
                    {
                        "type": "input_audio_buffer.append",
                        "event_id": f"audio-{frame}",
                        "sglang": {"seq": frame},
                        "audio": base64.b64encode(
                            pcm[offset : offset + frame_bytes]
                        ).decode(),
                    }
                )
            )
        await websocket.send(
            json.dumps({"type": "sglang.input_audio.end", "event_id": "end"})
        )
        await receiver
        await websocket.send(json.dumps({"type": "session.close", "event_id": "close"}))
    return b"".join(output)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("input", help="48 kHz mono or stereo WAV")
    parser.add_argument("output")
    parser.add_argument("--url", default="ws://127.0.0.1:8000/v1/realtime")
    parser.add_argument("--prompt", default="flute", help="text style prompt")
    parser.add_argument(
        "--role", default=None, help="bass, drums, other or a + combination"
    )
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=30)
    parser.add_argument(
        "--cfg-musiccoca", type=float, default=1.4, help="style guidance"
    )
    parser.add_argument(
        "--cfg-audio", type=float, default=0.6, help="input-audio guidance"
    )
    parser.add_argument("--cfg-role", type=float, default=3.6, help="role guidance")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    samples, sample_rate_hz = soundfile.read(
        args.input, dtype="float32", always_2d=True
    )
    if sample_rate_hz != SAMPLE_RATE_HZ or samples.shape[1] > CHANNELS:
        raise SystemExit(f"{args.input} must be a 48 kHz mono or stereo WAV")
    else:
        pass
    stereo = np.broadcast_to(samples, (len(samples), CHANNELS))
    padded = np.pad(stereo, ((0, -len(stereo) % FRAME_SAMPLES), (0, 0)))
    pcm = (np.clip(padded, -1.0, 1.0) * 32767).round().astype("<i2").tobytes()
    accompaniment = asyncio.run(accompany(args, pcm))
    soundfile.write(
        args.output,
        np.frombuffer(accompaniment, "<i2").reshape(-1, CHANNELS),
        SAMPLE_RATE_HZ,
        subtype="PCM_16",
    )
    seconds = len(accompaniment) // (2 * CHANNELS) / SAMPLE_RATE_HZ
    print(f"wrote {args.output}: {seconds:.2f} s")


if __name__ == "__main__":
    main()
