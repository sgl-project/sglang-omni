"""Speaks texts.json with a Qwen3-TTS server and writes one WAV per line, as the gateway's microphone would send it: 16 kHz, 16 bits, one channel."""

import io
import json
import sys
import wave
from pathlib import Path

import httpx
import numpy as np
from scipy.signal import resample_poly

HERE = Path(__file__).resolve().parent
RATE = 16000
# The gateway takes sound below this level for silence, and 0.6 s of it for the end of an utterance.
QUIET, LONGEST_PAUSE_S = 500, 0.36
# The loudness of the speech in 16-bit steps: a person at the microphone, and one a few metres behind.
LOUDNESS = {"user_zh": 2900, "user_en": 2900, "bystander": 1200}


def shorten_pauses(samples: np.ndarray) -> np.ndarray:
    """Cuts every pause to LONGEST_PAUSE_S, since a longer one would end the utterance in the gateway."""
    window = RATE // 50
    count = len(samples) // window
    power = np.sqrt(np.mean(samples[: count * window].reshape(count, -1) ** 2.0, 1))
    kept, quiet = [], 0
    for i in range(count):
        quiet = quiet + 1 if power[i] < QUIET else 0
        if quiet * window <= LONGEST_PAUSE_S * RATE:
            kept.append(samples[i * window : (i + 1) * window])
    return np.concatenate([*kept, samples[count * window :]])


def shape(samples: np.ndarray, loudness: float) -> np.ndarray:
    """Cuts the silence around the speech, which the tasks time themselves, and sets its loudness."""
    power = np.sqrt(np.convolve(samples**2, np.ones(320) / 320, "same"))
    loud = np.flatnonzero(power > 0.03 * power.max())
    samples = samples[max(0, loud[0] - 800) : loud[-1] + 800]
    power = np.sqrt(np.convolve(samples**2, np.ones(320) / 320, "same"))
    level = np.sqrt(np.mean(samples[power > 0.1 * power.max()] ** 2))
    samples = shorten_pauses(samples * loudness / level)
    return samples.clip(-32768, 32767).astype("<i2")


def main() -> None:
    url, voices, *names = sys.argv[1:]
    texts = json.loads((HERE / "texts.json").read_text(encoding="utf-8"))
    for name in names or texts:
        voice, text = texts[name]["voice"], texts[name]["text"]
        reference = Path(voices) / f"{voice}.txt"
        body = {
            "model": "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
            "voice": "default",
            "input": text,
            "response_format": "wav",
            "references": [
                {
                    "audio_path": f"{voices}/{voice}.wav",
                    "text": reference.read_text(encoding="utf-8"),
                }
            ],
        }
        reply = httpx.post(f"{url}/audio/speech", json=body, timeout=300)
        with wave.open(io.BytesIO(reply.raise_for_status().content)) as wav:
            rate = wav.getframerate()
            samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
        samples = resample_poly(samples.astype(np.float64), RATE, rate)
        samples = shape(samples, LOUDNESS[voice])
        with wave.open(str(HERE / f"{name}.wav"), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(RATE)
            wav.writeframes(samples.tobytes())
        print(name, round(len(samples) / RATE, 2), "s")


if __name__ == "__main__":
    main()
