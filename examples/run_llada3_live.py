# SPDX-License-Identifier: Apache-2.0
"""Replay a microphone WAV, save assistant audio and optionally return a local task result."""

import argparse
import asyncio
import base64
import json
import wave
from pathlib import Path

import websockets

INPUT_RATE = 16000
OUTPUT_RATE = 24000
PACKET_SAMPLES = 1280


async def run(
    url: str, audio: bytes, output_path: Path, task_result: str | None
) -> None:
    async with websockets.connect(url) as socket:
        created = json.loads(await socket.recv())
        if created["type"] != "session.created":
            raise RuntimeError(created)
        else:
            await socket.send(
                json.dumps(
                    {
                        "type": "session.update",
                        "event_id": "open",
                        "session": {"output_modalities": ["text", "audio"]},
                    }
                )
            )
        updated = json.loads(await socket.recv())
        if updated["type"] != "session.updated":
            raise RuntimeError(updated)
        else:
            print("Connected")

        async def microphone() -> None:
            loop = asyncio.get_running_loop()
            start = loop.time()
            for sequence, offset in enumerate(range(0, len(audio), 2 * PACKET_SAMPLES)):
                packet = audio[offset : offset + 2 * PACKET_SAMPLES]
                await asyncio.sleep(
                    max(0, start + offset / (2 * INPUT_RATE) - loop.time())
                )
                await socket.send(
                    json.dumps(
                        dict(
                            type="input_audio_buffer.append",
                            event_id=f"mic-{sequence}",
                            sglang={"seq": sequence},
                            audio=base64.b64encode(packet).decode(),
                        )
                    )
                )
            await socket.send(
                json.dumps(dict(type="sglang.input_audio.end", event_id="end"))
            )

        answered: set[str] = set()
        sender = asyncio.create_task(microphone())
        try:
            with wave.open(str(output_path), "wb") as recording:
                recording.setparams((1, 2, OUTPUT_RATE, 0, "NONE", "NONE"))
                async for raw in socket:
                    event = json.loads(raw)
                    kind = event["type"]
                    if kind == "response.output_audio.delta":
                        recording.writeframesraw(base64.b64decode(event["delta"]))
                    elif kind == "response.function_call_arguments.done":
                        call_id = event["call_id"]
                        if event["name"] != "start_task" or call_id in answered:
                            continue
                        else:
                            print("Task", json.loads(event["arguments"])["content"])
                        if task_result:
                            # note (SolarisAdams): Only a caller-provided fixture is returned. No generated command is executed.
                            answered.add(call_id)
                            await socket.send(
                                json.dumps(
                                    dict(
                                        type="conversation.item.create",
                                        event_id=f"result-{len(answered)}",
                                        item=dict(
                                            type="function_call_output",
                                            call_id=call_id,
                                            output=task_result,
                                        ),
                                    )
                                )
                            )
                        else:
                            pass
                    elif kind == "response.done":
                        for item in event["response"]["output"]:
                            for part in item["content"]:
                                if part["type"] == "output_text":
                                    print(event["response"]["status"], part["text"])
                                else:
                                    pass
                    elif kind == "sglang.input_audio.drained":
                        await socket.send(
                            json.dumps(dict(type="session.close", event_id="close"))
                        )
                    elif kind == "session.closed":
                        break
                    elif kind == "error":
                        raise RuntimeError(event)
                    else:
                        pass
        finally:
            sender.cancel()
            await asyncio.gather(sender, return_exceptions=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--url", default="ws://127.0.0.1:8080/v1/realtime")
    parser.add_argument("--output", type=Path, default=Path("reply.wav"))
    parser.add_argument("--tail-seconds", type=int, default=15)
    parser.add_argument(
        "--task-result", help="A simulated result returned once per task"
    )
    options = parser.parse_args()
    if options.input.resolve() == options.output.resolve() or options.tail_seconds < 0:
        parser.error("Use separate input and output files and a nonnegative tail.")
    else:
        pass
    with wave.open(str(options.input), "rb") as source:
        if source.getparams()[:3] != (1, 2, INPUT_RATE):
            parser.error("Expected a mono 16 kHz PCM16 WAV file.")
        else:
            pcm = source.readframes(source.getnframes())
    pcm += bytes(options.tail_seconds * 2 * INPUT_RATE)
    asyncio.run(run(options.url, pcm, options.output, options.task_result))
