# SPDX-License-Identifier: Apache-2.0
"""Collect one validated streaming PCM sample for paired listening tests."""

import argparse
import base64
import json
import time
import wave
from pathlib import Path

import httpx

from benchmarks.tts_serving.audio_validation import validate_audio_response

RATE = 24000


def sample(client, url, model, text, reference, transcript, output):
    body = {
        "model": model,
        "input": text,
        "references": [
            {
                "data": base64.b64encode(reference.read_bytes()).decode("ascii"),
                "media_type": "audio/wav",
                "text": transcript,
            }
        ],
        "stream": True,
        "response_format": "pcm",
        "sample_rate": RATE,
    }
    pcm = bytearray()
    start = time.monotonic()
    with client.stream("POST", url, json=body) as response:
        response.raise_for_status()
        if response.headers.get("X-Sample-Rate") != str(RATE):
            raise ValueError("expected 24 kHz PCM from the speech endpoint")
        for chunk in response.iter_bytes():
            if not chunk:
                continue
            if not pcm:
                first = time.monotonic() - start
            pcm.extend(chunk)
            if len(pcm) > 16 * 1024**2:
                raise ValueError("speech sample exceeds 16 MiB")
        elapsed = time.monotonic() - start
    validation = validate_audio_response(
        bytes(pcm),
        response_format="pcm",
        sample_rate=RATE,
        content_type=response.headers.get("Content-Type"),
    )
    if not validation.ok:
        raise ValueError(validation.error)
    with output.open("xb") as stream, wave.open(stream, "wb") as wav:
        wav.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        wav.writeframes(pcm)
    return {
        "model": model,
        "first_pcm_ms": first * 1000,
        "duration_s": validation.duration_s,
        "rtf": elapsed / validation.duration_s,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--text", required=True)
    parser.add_argument("--reference-wav", required=True, type=Path)
    parser.add_argument("--reference-text", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    with httpx.Client(timeout=60) as client:
        result = sample(
            client,
            args.url,
            args.model,
            args.text,
            args.reference_wav,
            args.reference_text,
            args.output,
        )
    print(json.dumps(result))


if __name__ == "__main__":
    main()
