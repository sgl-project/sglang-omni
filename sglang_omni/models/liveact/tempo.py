# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import math

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

SEGMENT_MS = 82
OVERLAP_DIVISOR = 6.833
SEARCH_DIVISOR = 5.587


def tempo(audio: np.ndarray, rate_hz: int, factor: float) -> np.ndarray:
    # Note (Junnan Li): SoX's `tempo` effect (WSOLA, default profile, linear search), which LiveAct's audio features were trained on; torchaudio dropped its SoX bindings.
    segment = int(rate_hz * SEGMENT_MS / 1000 + 0.5)
    search = int(rate_hz * (SEGMENT_MS / SEARCH_DIVISOR) / 1000 + 0.5)
    overlap = int(max(rate_hz * (SEGMENT_MS / OVERLAP_DIVISOR) / 1000 + 4.5, 16)) & ~7
    if overlap * 2 > segment:
        overlap -= 8
    else:
        pass
    process_size = (
        max(math.ceil(factor * (segment - overlap)) + overlap, segment) + search
    )
    out_length = int(audio.size / factor + 0.5)
    # Note (Junnan Li): SoX carries samples as 32-bit integers, so it clips at full scale.
    samples = np.clip(audio.astype(np.float32), -1.0, 1.0)
    needed = search // 2 + audio.size + math.ceil(out_length * factor) + process_size
    signal = np.zeros(needed + process_size, dtype=np.float32)
    signal[search // 2 : search // 2 + audio.size] = samples
    fade_step = np.float32(1.0) / np.float32(overlap)
    fade_in = fade_step * np.arange(overlap, dtype=np.float32)
    fade_out = np.float32(1.0) - fade_in
    pieces = []
    produced = position = skip_total = segments = 0
    tail = np.zeros(overlap, dtype=np.float32)
    while produced < out_length:
        window = signal[position : position + process_size]
        if segments == 0:
            offset = search // 2
            pieces.append(window[offset : offset + overlap])
        else:
            candidates = sliding_window_view(window[: search + overlap - 1], overlap)
            offset = int(
                np.argmin(np.square(candidates - tail, dtype=np.float64).sum(axis=1))
            )
            pieces.append(tail * fade_out + window[offset : offset + overlap] * fade_in)
        pieces.append(window[offset + overlap : offset + segment - overlap])
        tail = window[offset + segment - overlap : offset + segment].copy()
        produced += segment - overlap
        segments += 1
        skip = int(factor * (segments * (segment - overlap)) + 0.5) - skip_total
        skip_total += skip
        position += skip
    return np.concatenate(pieces)[:out_length]


__all__ = ["tempo"]
