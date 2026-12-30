"""Repro: emoji in a Chinese reply reaches the Talker and adds a stray sound.

Run from the repository root on one GPU:
    python llada3_live_repro/repro_emoji_talker.py /path/to/LLaDA3.0-Live/thinker
It synthesizes "完成了🎉🎉" and "完成了" through the branch's own Talker stage and Reply.stream(),
saves both WAVs and prints the duration and per-80 ms RMS. The official runtime strips emoji
before text normalization for Chinese replies (talker/infer_reindex.py StreamingTextNormalizer),
so both texts give the same audio there.
"""
import sys, threading, wave

import numpy as np

from sglang_omni.models.llada3_live.speech import Reply, SpeechHooks
from sglang_omni.models.llada3_live.talker.speech_text import SpeechTextNormalizer
from sglang_omni.models.llada3_live.talker.stage import create_talker

TEXTS = {"emoji": "完成了🎉🎉", "plain": "完成了"}
normalizer = SpeechTextNormalizer()
print("text the Talker receives:", repr(normalizer.feed(TEXTS["emoji"]) + normalizer.finish()))
scheduler = create_talker(sys.argv[1], speaker="llada_female", max_sessions=1, max_output_lead_ms=400,
                          talker_compact_graphs=False, gpu_id=0)
synthesize = next(v for v in vars(scheduler).values() if isinstance(v, SpeechHooks)).synthesize
for name, text in TEXTS.items():
    reply = Reply(1)

    def feed():
        reply.fragments.put(text)
        reply.fragments.put(None)

    threading.Thread(target=feed, daemon=True).start()
    pcm = np.clip(np.concatenate(list(synthesize(reply.stream(), language="chinese", instruct=""))) * 32768,
                  -32768, 32767).astype("<i2")
    with wave.open(f"talker_{name}.wav", "wb") as f:
        f.setnchannels(1); f.setsampwidth(2); f.setframerate(24000); f.writeframes(pcm.tobytes())
    frames = pcm[: len(pcm) // 1920 * 1920].reshape(-1, 1920).astype(np.float64) / 32768
    db = [int(round(20 * np.log10(max(np.sqrt(np.mean(x ** 2)), 1e-5)))) for x in frames]
    print(f"{name}: {text} -> {len(pcm) / 24000:.2f} s, per-80 ms dB {db}")
