"""Synthesizes the test utterances with a Qwen3-TTS server and writes 16 kHz mono PCM16 WAVs."""

import io
import sys
import wave

import httpx
import numpy as np
from scipy.signal import resample_poly

UTTERANCES = {
    "form": "Please fill in the form. The name is Ada Lovelace, the email is ada at example dot com. Choose the Agents track, tick the vegetarian lunch box, then submit it.",
    "change_form": "等等，名字改成 Grace Hopper，赛道选 Training。",
    "stop": "停下来。",
    "confirm": "确认。",
    "wiki": "在这个百科里搜索 SGLang，把第一段读给我听。",
    "wiki_real": "打开 Wikipedia 搜 SGLang，把第一段读给我听。",
    "change_wiki": "等等，改搜 vLLM。",
}
url, ref_wav, ref_text, out = sys.argv[1:5]
for name, text in UTTERANCES.items():
    body = {
        "model": "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        "voice": "default",
        "input": text,
        "response_format": "wav",
        "references": [{"audio_path": ref_wav, "text": ref_text}],
    }
    reply = httpx.post(f"{url}/audio/speech", json=body, timeout=300).raise_for_status()
    with wave.open(io.BytesIO(reply.content)) as wav:
        rate, pcm = wav.getframerate(), np.frombuffer(
            wav.readframes(wav.getnframes()), dtype=np.int16
        )
    pcm16k = (
        resample_poly(pcm.astype(np.float32), 16000, rate)
        .clip(-32768, 32767)
        .astype(np.int16)
    )
    with wave.open(f"{out}/{name}.wav", "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(pcm16k.tobytes())
    print(name, rate, round(len(pcm16k) / 16000, 2), "s")
