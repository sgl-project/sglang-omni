# SPDX-License-Identifier: Apache-2.0
"""Unit tests for VAD audio_end_ms stream position semantics."""

from __future__ import annotations

import struct

from sglang_omni.agent.adapters.audio_io import (
    EnergyVoiceActivityDetector,
    VadEventKind,
)


def pcm(amplitude: int, duration_ms: int, sr: int = 24000) -> bytes:
    n = sr * duration_ms // 1000
    return struct.pack(f"<{n}h", *([amplitude] * n))


def test_speech_stopped_end_ms_covers_stream_position_beyond_voice_tail():
    vad = EnergyVoiceActivityDetector(
        sample_rate_hz=24000,
        frame_ms=20,
        silence_duration_ms=1500,
        min_speech_ms=200,
        rms_threshold=500.0,
    )
    events = []
    # 6000 ms of continuous speech (no mid-pause), then 2000 ms silence
    events.extend(vad.feed(pcm(5000, 6000)))
    events.extend(vad.feed(pcm(0, 2000)))

    starts = [e for e in events if e.kind == VadEventKind.SPEECH_STARTED]
    stops = [e for e in events if e.kind == VadEventKind.SPEECH_STOPPED]
    assert len(starts) == 1
    assert len(stops) == 1
    stop = stops[0]
    assert stop.segment is not None
    # End position in input stream must include trailing silence (>= 7500 ms, ~8000 ms)
    assert stop.position_ms >= 7500
    assert stop.segment.end_ms == stop.position_ms
    assert stop.position_ms > 6500  # strictly past last voiced sample (~6s)


def test_short_noise_burst_filtered_by_voiced_duration_not_silence_span():
    vad = EnergyVoiceActivityDetector(
        sample_rate_hz=24000,
        frame_ms=20,
        silence_duration_ms=1500,
        min_speech_ms=200,
        rms_threshold=500.0,
    )
    events = list(vad.feed(pcm(5000, 60))) + list(vad.feed(pcm(0, 2000)))
    stops = [e for e in events if e.kind == VadEventKind.SPEECH_STOPPED]
    assert len(stops) == 1
    assert stops[0].segment is None  # only 60ms voiced, despite 1560ms segment span
