# SPDX-License-Identifier: Apache-2.0
"""Client playback timeline of the system's output, and the closed-loop trigger on it."""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import gcd
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray
from pydantic import JsonValue
from scipy.signal import resample_poly

from benchmarks.duplex.fdx.items import SAMPLE_RATE_HZ

VOICE_FRAME_SECONDS = 0.01
INT16_FULL_SCALE = 32768
INT16_MIN = -32768
INT16_MAX = 32767
Span = tuple[float, float]


def resample(
    samples: NDArray[np.int16] | NDArray[np.float64],
    source_rate_hz: int,
    target_rate_hz: int,
) -> NDArray[np.float64]:
    """Polyphase resampling, the call the Full-Duplex-Bench harness makes; float64 out."""
    signal = np.asarray(samples, dtype=np.float64)
    if source_rate_hz == target_rate_hz:
        return signal
    else:
        divisor = gcd(source_rate_hz, target_rate_hz)
        return resample_poly(
            signal, target_rate_hz // divisor, source_rate_hz // divisor
        )


def to_int16(samples: NDArray[np.float64]) -> NDArray[np.int16]:
    return np.clip(np.rint(samples), INT16_MIN, INT16_MAX).astype(np.int16)


def resample_pcm(pcm: bytes, source_rate_hz: int, target_rate_hz: int) -> bytes:
    """Little-endian PCM16 bytes at another sample rate."""
    if source_rate_hz == target_rate_hz:
        return pcm
    else:
        samples = np.frombuffer(pcm, dtype="<i2")
        resampled = to_int16(resample(samples, source_rate_hz, target_rate_hz))
        return resampled.astype("<i2").tobytes()


def dbfs_to_amplitude(dbfs: float) -> float:
    """Int16 RMS amplitude of a level in dBFS."""
    return INT16_FULL_SCALE * 10 ** (dbfs / 20)


@dataclass(kw_only=True)
class PlayedSegment:
    """One output packet placed on the client clock."""

    start_s: float
    samples: NDArray[np.int16]
    sample_rate_hz: int
    response_id: str
    item_id: str
    content_index: int = 0

    @property
    def end_s(self) -> float:
        return self.start_s + len(self.samples) / self.sample_rate_hz


class TriggerTimes(NamedTuple):
    onset_s: float
    nominal_s: float
    due_s: float


class Playback:
    """A player with no jitter buffer: a packet plays at max(arrival, end of the last one)."""

    def __init__(self, *, voice_dbfs: float, gap_tolerance_s: float) -> None:
        self.segments: list[PlayedSegment] = []
        self.cursor_s = 0.0
        self.voice_amplitude = dbfs_to_amplitude(voice_dbfs)
        self.gap_tolerance_s = gap_tolerance_s
        self.voiced_frames: list[Span] = []
        # note (Junnan Li): a late packet arrived after its response ran dry, an audible stall.
        self.late_packets = 0
        self.late_s = 0.0
        self.packets = 0
        self.held: dict[str, list[PlayedSegment]] = {}
        self.retired: set[str] = set()
        self.completed: set[str] = set()
        self.active_response_id: str | None = None
        self.received_samples: dict[str, int] = {}

    def open_response(self, response_id: str, now_s: float) -> str | None:
        if response_id in self.retired:
            return None
        previous = self.active_response_id
        if previous and previous != response_id:
            self.stop_response(previous, now_s)
        self.active_response_id = response_id
        return previous if previous != response_id else None

    def split_response(self, response_id: str, now_s: float) -> list[PlayedSegment]:
        """Remove the unplayed suffix of one response at the sample cursor."""
        remaining: list[PlayedSegment] = []
        kept: list[PlayedSegment] = []
        for segment in self.segments:
            if segment.response_id != response_id or segment.end_s <= now_s:
                kept.append(segment)
            else:
                played = max(
                    0,
                    min(
                        len(segment.samples),
                        round((now_s - segment.start_s) * segment.sample_rate_hz),
                    ),
                )
                if played:
                    kept.append(replace(segment, samples=segment.samples[:played]))
                remaining.append(replace(segment, samples=segment.samples[played:]))
        self.segments = kept
        self.cursor_s = max((segment.end_s for segment in kept), default=now_s)
        self.voiced_frames = [
            (start_s, min(end_s, now_s))
            for start_s, end_s in self.voiced_frames
            if start_s < now_s
        ]
        return remaining

    def pause_response(self, response_id: str, now_s: float) -> bool:
        if response_id != self.active_response_id or response_id in self.held:
            return False
        if (
            self.segments
            and self.segments[-1].response_id == response_id
            and response_id not in self.completed
            and now_s > self.cursor_s
        ):
            self.late_s += now_s - self.cursor_s
        self.held[response_id] = self.split_response(response_id, now_s)
        return True

    def resume_response(self, response_id: str, now_s: float) -> list[PlayedSegment]:
        if response_id != self.active_response_id or response_id not in self.held:
            return []
        retained = self.held.pop(response_id)
        self.cursor_s = max(self.cursor_s, now_s)
        resumed = []
        for segment in retained:
            scheduled = replace(segment, start_s=self.cursor_s)
            self.segments.append(scheduled)
            self.cursor_s = scheduled.end_s
            self.record_voice(scheduled)
            resumed.append(scheduled)
        return resumed

    def stop_response(self, response_id: str, now_s: float) -> int | None:
        if response_id in self.retired or response_id != self.active_response_id:
            return None
        remaining = self.split_response(response_id, now_s)
        remaining.extend(self.held.pop(response_id, []))
        self.retired.add(response_id)
        self.active_response_id = None
        return sum(len(segment.samples) for segment in remaining)

    def record_voice(self, segment: PlayedSegment) -> None:
        samples = segment.samples
        sample_rate_hz = segment.sample_rate_hz
        frame_samples = max(1, int(round(sample_rate_hz * VOICE_FRAME_SECONDS)))
        for offset in range(0, len(samples), frame_samples):
            frame = samples[offset : offset + frame_samples].astype(np.float64)
            if len(frame) and np.sqrt(np.mean(frame * frame)) >= self.voice_amplitude:
                frame_start_s = segment.start_s + offset / sample_rate_hz
                self.voiced_frames.append(
                    (frame_start_s, frame_start_s + len(frame) / sample_rate_hz)
                )

    def add(
        self,
        now_s: float,
        pcm: bytes,
        sample_rate_hz: int,
        response_id: str,
        item_id: str,
        content_index: int = 0,
    ) -> PlayedSegment | None:
        samples = np.frombuffer(pcm, dtype="<i2").copy()
        if self.active_response_id is not None or self.retired:
            if response_id != self.active_response_id or response_id in self.retired:
                return None
            self.received_samples[response_id] = self.received_samples.get(
                response_id, 0
            ) + len(samples)
            if response_id in self.held:
                self.held[response_id].append(
                    PlayedSegment(
                        start_s=now_s,
                        samples=samples,
                        sample_rate_hz=sample_rate_hz,
                        response_id=response_id,
                        item_id=item_id,
                        content_index=content_index,
                    )
                )
                self.packets += 1
                return None
        previous = self.segments[-1] if self.segments else None
        if (
            previous is not None
            and previous.response_id == response_id
            and now_s > self.cursor_s
        ):
            self.late_packets += 1
            self.late_s += now_s - self.cursor_s
        self.packets += 1
        segment = PlayedSegment(
            start_s=max(now_s, self.cursor_s),
            samples=samples,
            sample_rate_hz=sample_rate_hz,
            response_id=response_id,
            item_id=item_id,
            content_index=content_index,
        )
        self.segments.append(segment)
        self.cursor_s = segment.end_s
        self.record_voice(segment)
        return segment

    def next_voiced_position(
        self, since_s: float, before_s: float
    ) -> tuple[float, str] | None:
        """Find a voiced position and its owning response on the scheduled timeline."""
        for start_s, end_s in self.voiced_frames:
            position_s = max(start_s, since_s)
            if position_s >= before_s:
                return None
            if position_s < end_s:
                for segment in self.segments:
                    if segment.start_s <= position_s < segment.end_s:
                        return position_s, segment.response_id
        return None

    def diagnostics(
        self, events: list[dict[str, JsonValue]], origin_s: float
    ) -> dict[str, JsonValue]:
        """Summarize rendered samples and voiced spans after resolving the session."""
        played: dict[str, int] = {}
        response_end_s: dict[str, float] = {}
        audible: list[dict[str, JsonValue]] = []
        for segment in self.segments:
            response_id = segment.response_id
            played[response_id] = played.get(response_id, 0) + len(segment.samples)
            response_end_s[response_id] = segment.end_s - origin_s
            frame_samples = max(1, round(segment.sample_rate_hz * VOICE_FRAME_SECONDS))
            for offset in range(0, len(segment.samples), frame_samples):
                frame = segment.samples[offset : offset + frame_samples].astype(
                    np.float64
                )
                if (
                    len(frame)
                    and np.sqrt(np.mean(frame * frame)) >= self.voice_amplitude
                ):
                    start_s = (
                        segment.start_s + offset / segment.sample_rate_hz - origin_s
                    )
                    end_s = start_s + len(frame) / segment.sample_rate_hz
                    if (
                        audible
                        and audible[-1]["response_id"] == response_id
                        and abs(audible[-1]["end_s"] - start_s) < 1e-6
                    ):
                        audible[-1]["end_s"] = end_s
                    else:
                        audible.append(
                            dict(response_id=response_id, start_s=start_s, end_s=end_s)
                        )
        return dict(
            events=[event | {"t_s": event["t_s"] - origin_s} for event in events],
            audible_spans=audible,
            response_end_s=response_end_s,
            samples={
                response_id: dict(
                    received=count,
                    played=played.get(response_id, 0),
                    retained=sum(
                        len(segment.samples)
                        for segment in self.held.get(response_id, [])
                    ),
                    discarded=count
                    - played.get(response_id, 0)
                    - sum(
                        len(segment.samples)
                        for segment in self.held.get(response_id, [])
                    ),
                )
                for response_id, count in self.received_samples.items()
            },
        )

    def cancel(self, now_s: float) -> float:
        """Drop the audio not yet played at now_s; return the seconds dropped."""
        dropped_s = 0.0
        kept: list[PlayedSegment] = []
        for segment in self.segments:
            if segment.start_s >= now_s:
                dropped_s += segment.end_s - segment.start_s
            elif segment.end_s > now_s:
                kept_samples = int(
                    round((now_s - segment.start_s) * segment.sample_rate_hz)
                )
                dropped_s += segment.end_s - now_s
                kept.append(replace(segment, samples=segment.samples[:kept_samples]))
            else:
                kept.append(segment)
        self.segments = kept
        self.voiced_frames = [
            (start_s, min(end_s, now_s))
            for start_s, end_s in self.voiced_frames
            if start_s < now_s
        ]
        self.cursor_s = min(self.cursor_s, now_s)
        return dropped_s

    def is_speaking_at(self, time_s: float) -> bool:
        return any(start_s <= time_s < end_s for start_s, end_s in self.voiced_frames)

    def voiced_runs(self, since_s: float) -> list[Span]:
        """Voiced runs after since_s, merging gaps up to the tolerance."""
        runs: list[list[float]] = []
        for frame_start_s, frame_end_s in self.voiced_frames:
            if frame_end_s <= since_s:
                pass
            else:
                start_s = max(frame_start_s, since_s)
                if runs and start_s - runs[-1][1] <= self.gap_tolerance_s:
                    runs[-1][1] = max(runs[-1][1], frame_end_s)
                else:
                    runs.append([start_s, frame_end_s])
        return [(start_s, end_s) for start_s, end_s in runs]

    def trigger(self, since_s: float, hold_s: float) -> TriggerTimes | None:
        """The first run lasting hold_s, clipped at since_s. When onset + hold_s falls in a
        pause, due_s moves to where speech resumes, so U2 starts while the system is audible.
        """
        for start_s, end_s in self.voiced_runs(since_s):
            if end_s - start_s >= hold_s:
                nominal_s = start_s + hold_s
                # note (Junnan Li): a run that ends exactly at onset + hold has no later frame.
                due_s = (
                    nominal_s
                    if self.is_speaking_at(nominal_s)
                    else min(
                        (
                            frame_start_s
                            for frame_start_s, _ in self.voiced_frames
                            if frame_start_s >= nominal_s
                        ),
                        default=nominal_s,
                    )
                )
                return TriggerTimes(onset_s=start_s, nominal_s=nominal_s, due_s=due_s)
            else:
                pass
        return None

    def first_onset(self, since_s: float) -> float | None:
        runs = self.voiced_runs(since_s)
        return runs[0][0] if runs else None

    def render(self, origin_s: float, duration_s: float) -> NDArray[np.int16]:
        """Played audio on the 16 kHz session clock from origin_s. The timeline is built at
        the output rate and resampled once, which avoids filter transients at packet seams.
        """
        end_s = max(
            [duration_s] + [segment.end_s - origin_s for segment in self.segments]
        )
        rates_hz = {
            segment.sample_rate_hz for segment in self.segments if len(segment.samples)
        }
        if len(rates_hz) > 1:
            raise ValueError(f"output packets at several rates: {sorted(rates_hz)}")
        else:
            pass
        native_rate_hz = rates_hz.pop() if rates_hz else SAMPLE_RATE_HZ
        timeline = np.zeros(int(round(end_s * native_rate_hz)), dtype=np.int16)
        for segment in self.segments:
            start_sample = int(round((segment.start_s - origin_s) * native_rate_hz))
            first_sample = max(0, -start_sample)
            end_sample = min(len(segment.samples), len(timeline) - start_sample)
            if end_sample > first_sample:
                timeline[start_sample + first_sample : start_sample + end_sample] = (
                    segment.samples[first_sample:end_sample]
                )
            else:
                pass
        rendered = (
            to_int16(resample(timeline, native_rate_hz, SAMPLE_RATE_HZ))
            if native_rate_hz != SAMPLE_RATE_HZ
            else timeline
        )
        return rendered[: int(round(end_s * SAMPLE_RATE_HZ))]
