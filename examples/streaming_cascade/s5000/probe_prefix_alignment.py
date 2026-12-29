# SPDX-License-Identifier: Apache-2.0
"""Compare opening-text alignment on growing PCM prefixes with full audio."""

import argparse
import base64
import json
import time
import wave
from pathlib import Path
from urllib.request import Request, urlopen


def align(url: str, pcm: bytes, rate: int, text: str) -> dict[int, int]:
    data = {
        "text": text,
        "audio": base64.b64encode(pcm).decode(),
        "sample_rate_hz": rate,
        "audio_format": "pcm16",
        "language": "Chinese",
    }
    request = Request(
        url,
        data=json.dumps(data).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=15) as response:
        return {
            item["text_end_chars"]: round(item["audio_end_samples"] * 1000 / rate)
            for item in json.load(response)["boundaries"]
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    parser.add_argument("text")
    parser.add_argument("--url", default="http://127.0.0.1:8010/align")
    args = parser.parse_args()
    with wave.open(str(args.wav)) as audio:
        if audio.getsampwidth() != 2 or audio.getnchannels() != 1:
            parser.error("expected mono PCM16 WAV")
        rate = audio.getframerate()
        pcm = audio.readframes(audio.getnframes())

    full = align(args.url, pcm, rate, args.text)
    duration_ms = len(pcm) * 500 // rate
    for length in sorted({3, 5, 7, len(args.text)}):
        previous: dict[int, int] = {}
        committed: set[int] = set()
        for window_ms in range(400, duration_ms, 200):
            started = time.monotonic()
            current = align(
                args.url,
                pcm[: 2 * (rate * window_ms // 1000)],
                rate,
                args.text[:length],
            )
            elapsed_ms = round((time.monotonic() - started) * 1000)
            for offset, end_ms in sorted(current.items()):
                if offset in committed:
                    continue
                earlier_ms = previous.get(offset)
                if (
                    earlier_ms is None
                    or max(end_ms, earlier_ms) > window_ms - 320
                    or abs(end_ms - earlier_ms) > 80
                ):
                    break
                committed.add(offset)
                print(
                    json.dumps(
                        {
                            "prefix_chars": length,
                            "window_ms": window_ms,
                            "inference_ms": elapsed_ms,
                            "text_end": offset,
                            "audio_end_ms": end_ms,
                            "full_error_ms": (
                                end_ms - full[offset] if offset in full else None
                            ),
                        }
                    )
                )
            previous = current


if __name__ == "__main__":
    main()
