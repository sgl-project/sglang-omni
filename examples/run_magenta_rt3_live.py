# SPDX-License-Identifier: Apache-2.0
"""Jam live with Magenta RealTime 3: sound-card input in, accompaniment out.

Captures the default (or chosen) input device in 40 ms blocks, streams it to a
running session server over /v1/realtime and plays the accompaniment on the
default output device. Install the client dependencies with
pip install websockets sounddevice, start the server, then:

    python examples/run_magenta_rt3_live.py --prompt bass --role bass

Typical line-level instrument tracks sit around -32 dBFS RMS; the default
--input-gain-db 15 suits them. List devices with python -m sounddevice.
Stop with Ctrl-C.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import itertools
import json
import queue
import time

import numpy as np
import sounddevice
from websockets.asyncio.client import connect

SAMPLE_RATE_HZ = 48_000
FRAME_SAMPLES = 1920
CHANNELS = 2


def level_dbfs(samples: np.ndarray) -> float:
    return 20 * np.log10(max(float(np.sqrt(np.mean(samples**2))), 1e-9))


async def jam(args: argparse.Namespace) -> None:
    input_device = (
        int(args.input_device)
        if args.input_device and args.input_device.isdigit()
        else args.input_device
    )
    input_channels = min(
        CHANNELS,
        sounddevice.query_devices(input_device, kind="input")["max_input_channels"],
    )
    output_channels = min(
        CHANNELS, sounddevice.query_devices(kind="output")["max_output_channels"]
    )
    gain = 10 ** (args.input_gain_db / 20)
    loop = asyncio.get_running_loop()
    captured: asyncio.Queue[np.ndarray] = asyncio.Queue()
    playback: queue.Queue[np.ndarray] = queue.Queue()

    def callback(
        indata: np.ndarray,
        outdata: np.ndarray,
        frames: int,
        timestamps: object,
        status: sounddevice.CallbackFlags,
    ) -> None:
        loop.call_soon_threadsafe(captured.put_nowait, indata.copy())
        try:
            outdata[:] = playback.get_nowait()
        except queue.Empty:
            # Note (Junnan Li): The accompaniment is not back yet; play silence for this block.
            outdata.fill(0)

    audio_format = {"type": "audio/pcm", "rate": SAMPLE_RATE_HZ, "channels": CHANNELS}
    recent_input: list[np.ndarray] = []
    recent_output: list[np.ndarray] = []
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
                        "sglang": {"sampling": {"magenta_rt3": {"role": args.role}}},
                    },
                }
            )
        )

        async def receive() -> None:
            while True:
                event = json.loads(await websocket.recv())
                if event["type"] == "response.output_audio.delta":
                    stereo = (
                        np.frombuffer(base64.b64decode(event["delta"]), "<i2").reshape(
                            -1, CHANNELS
                        )
                        / 32768.0
                    )
                    recent_output.append(stereo)
                    playback.put(
                        (
                            stereo
                            if output_channels == CHANNELS
                            else stereo.mean(axis=1, keepdims=True)
                        ).astype(np.float32)
                    )
                elif event["type"] == "error":
                    raise RuntimeError(event["error"])
                else:
                    pass

        receiver = asyncio.create_task(receive())
        print(
            f"Jamming with prompt={args.prompt!r}, role={args.role!r}, input gain {args.input_gain_db:+.1f} dB. Ctrl-C to stop."
        )
        last_print_s = time.time()
        try:
            with sounddevice.Stream(
                samplerate=SAMPLE_RATE_HZ,
                blocksize=FRAME_SAMPLES,
                device=(input_device, None),
                channels=(input_channels, output_channels),
                dtype="float32",
                callback=callback,
            ):
                for sequence in itertools.count():
                    block = np.clip(await captured.get() * gain, -1.0, 1.0)
                    recent_input.append(block)
                    stereo = np.broadcast_to(block, (FRAME_SAMPLES, CHANNELS))
                    pcm = (stereo * 32767).round().astype("<i2").tobytes()
                    await websocket.send(
                        json.dumps(
                            {
                                "type": "input_audio_buffer.append",
                                "event_id": f"audio-{sequence}",
                                "sglang": {"seq": sequence},
                                "audio": base64.b64encode(pcm).decode(),
                            }
                        )
                    )
                    if time.time() - last_print_s >= 1.0:
                        last_print_s = time.time()
                        output_level = (
                            level_dbfs(np.concatenate(recent_output))
                            if recent_output
                            else float("-inf")
                        )
                        print(
                            f"input {level_dbfs(np.concatenate(recent_input)):6.1f} dBFS | output {output_level:6.1f} dBFS"
                        )
                        recent_input.clear()
                        recent_output.clear()
                    else:
                        pass
        finally:
            receiver.cancel()
            await asyncio.gather(receiver, return_exceptions=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--url", default="ws://127.0.0.1:8000/v1/realtime")
    parser.add_argument("--prompt", default="bass", help="text style prompt")
    parser.add_argument(
        "--role", default="bass", help="bass, drums, other or a + combination"
    )
    parser.add_argument(
        "--input-device", default=None, help="input device index or name substring"
    )
    parser.add_argument(
        "--input-gain-db",
        type=float,
        default=15.0,
        help="gain applied to the input, in dB",
    )
    args = parser.parse_args()
    try:
        asyncio.run(jam(args))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
