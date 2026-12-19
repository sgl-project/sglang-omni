"""Writes the LogMel fixture: mel_fixture.py <out_dir> — a 0.8 s synthetic voice-like
signal (PCM16 wav) and transformers' Cohere features of it without dither (float32 LE,
time-major [frames][128])."""

import sys

import numpy as np
import soundfile as sf
from transformers.models.cohere_asr.feature_extraction_cohere_asr import (
    CohereAsrFeatureExtractor,
)

out = sys.argv[1]
sr, n = 16000, 12800
t = np.arange(n) / sr
f0 = 140 + 60 * t  # a rising pitch with harmonics, an onset, and some noise
x = (
    sum(np.sin(2 * np.pi * k * f0 * t) / k for k in range(1, 12))
    * np.minimum(1, t / 0.1)
    * 0.2
)
x += np.random.default_rng(0).normal(0, 0.003, n)
pcm = np.round(np.clip(x, -1, 1) * 32767).astype(np.int16)
sf.write(f"{out}/ane-mel-16k.wav", pcm, sr, subtype="PCM_16")
a = pcm.astype(np.float32) / 32768
fe = CohereAsrFeatureExtractor(dither=0.0)
f = fe(a, sampling_rate=sr, return_tensors="pt")
feat = f["input_features"][0].numpy().astype("<f4")
print(feat.shape, int(f["attention_mask"][0].sum()))
feat.tofile(f"{out}/ane-mel-16k.f32")
