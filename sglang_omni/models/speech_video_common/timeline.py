# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.signal import resample_poly

from sglang_omni.proto.streams import SESSION_INPUT_SAMPLE_RATE_HZ

TIMELINE_RATE_HZ = SESSION_INPUT_SAMPLE_RATE_HZ
# Note (Junnan Li): scipy's resample_poly filter reaches 10 * max(up, down) samples of the upsampled signal to each side.
RESAMPLE_FILTER_HALF_WIDTH = 10


def timeline_sample(t_ms: float) -> int:
    return round(t_ms * TIMELINE_RATE_HZ / 1000)


class Resampler:
    def __init__(self, rate_hz: int) -> None:
        divisor = math.gcd(TIMELINE_RATE_HZ, rate_hz)
        self.up = TIMELINE_RATE_HZ // divisor
        self.down = rate_hz // divisor
        self.context = RESAMPLE_FILTER_HALF_WIDTH * max(self.up, self.down)

    def timeline_samples(self, native: int) -> int:
        return native * self.up // self.down

    def native_samples(self, timeline: int) -> int:
        return timeline * self.down // self.up

    def window(self, audio: np.ndarray, low: int, high: int) -> np.ndarray:
        if self.up == self.down:
            return audio[low:high]
        else:
            # Note (Junnan Li): Filter context on both sides makes consecutive windows join as one resampling of the whole audio would.
            first = max(low - self.context, 0) // self.up * self.up
        native = audio[
            first
            * self.down
            // self.up : math.ceil((high + self.context) * self.down / self.up)
        ]
        return resample_poly(native, self.up, self.down)[
            low - first : high - first
        ].astype(np.float32)


@dataclass(kw_only=True)
class Reply:
    turn: int | None
    audio: np.ndarray
    arrived_at: float
    start: int | None = None
    is_done: bool = False


@dataclass(kw_only=True)
class ReplyTrack:
    resampler: Resampler
    replies: list[Reply] = field(default_factory=list)
    interrupted_turns: set[int | None] = field(default_factory=set)

    @classmethod
    def at_rate(cls, rate_hz: int) -> ReplyTrack:
        return cls(resampler=Resampler(rate_hz))

    @property
    def nbytes(self) -> int:
        return sum(reply.audio.nbytes for reply in self.replies)

    def length(self, reply: Reply) -> int:
        return self.resampler.timeline_samples(reply.audio.size)

    def end(self, reply: Reply) -> int:
        assert reply.start is not None
        return reply.start + self.length(reply)

    def append(self, turn: int | None, samples: np.ndarray, *, now: float) -> None:
        reply = next(
            (
                reply
                for reply in self.replies
                if reply.turn == turn and not reply.is_done
            ),
            None,
        )
        if turn in self.interrupted_turns:
            pass
        elif reply is None:
            self.replies.append(Reply(turn=turn, audio=samples.copy(), arrived_at=now))
        else:
            reply.audio = np.concatenate([reply.audio, samples])
            reply.arrived_at = now

    def finish(self, turn: int | None) -> None:
        for reply in self.replies:
            if reply.turn == turn:
                reply.is_done = True
            else:
                pass

    def interrupt(self, turn: int | None, *, at: int) -> None:
        kept = []
        for reply in self.replies:
            if turn is not None and reply.turn != turn:
                kept.append(reply)
            elif reply.start is None:
                pass
            else:
                reply.audio = reply.audio[
                    : self.resampler.native_samples(max(at - reply.start, 0))
                ]
                reply.is_done = True
                kept.append(reply)
        # Note (Junnan Li): A turnless reply's later audio is a new reply, so only numbered turns stay cut.
        self.interrupted_turns |= {
            cut
            for cut in {turn, *(reply.turn for reply in self.replies)}
            if cut is not None and (turn is None or cut == turn)
        }
        self.replies = kept

    def drop_finished(self, before: int) -> None:
        self.replies = [
            reply
            for reply in self.replies
            if not reply.is_done or reply.start is None or self.end(reply) > before
        ]

    def window(self, start: int, length: int) -> np.ndarray:
        window = np.zeros(length, dtype=np.float32)
        for reply in self.replies:
            if reply.start is None:
                continue
            else:
                low = max(start, reply.start) - reply.start
                high = min(start + length, self.end(reply)) - reply.start
            if high > low:
                offset = reply.start + low - start
                window[offset : offset + high - low] = self.resampler.window(
                    reply.audio, low, high
                )
            else:
                pass
        return window

    def turn_at(self, start: int, length: int) -> int | None:
        return next(
            (
                reply.turn
                for reply in self.replies
                if reply.start is not None
                and reply.start < start + length
                and self.end(reply) > start
            ),
            None,
        )


@dataclass(kw_only=True)
class TimedTrack:
    """Audio that plays at its own stamps, the user's or a full-duplex model's, kept from where the oldest chunk that can still render again reads it."""

    resampler: Resampler
    audio: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    # Note (Junnan Li): the native sample audio[0] is, always a whole number of resampling periods so the timeline sample it maps to is whole.
    first: int = 0

    @classmethod
    def at_rate(cls, rate_hz: int) -> TimedTrack:
        return cls(resampler=Resampler(rate_hz))

    def write(self, start: int, samples: np.ndarray) -> None:
        """Audio from native sample start on."""
        end = start + samples.size
        low = max(start, self.first)
        if end <= low:
            return
        elif end - self.first > self.audio.size:
            self.audio = np.concatenate(
                [self.audio, np.zeros(end - self.first - self.audio.size, np.float32)]
            )
        else:
            pass
        self.audio[low - self.first : end - self.first] = samples[low - start :]

    def window(self, start: int, length: int) -> np.ndarray:
        """Timeline samples [start, start + length) of the audio; what has not arrived is silence."""
        window = np.zeros(length, dtype=np.float32)
        origin = self.resampler.timeline_samples(self.first)
        low = max(start, origin)
        high = min(
            start + length, origin + self.resampler.timeline_samples(self.audio.size)
        )
        if high > low:
            window[low - start : high - start] = self.resampler.window(
                self.audio, low - origin, high - origin
            )
        else:
            pass
        return window

    def drop_before(self, timeline: int) -> None:
        period = self.resampler.down
        # Note (Junnan Li): keeping a resampling filter's reach before the oldest window keeps that window as the whole audio would give it.
        first = (
            self.resampler.native_samples(max(timeline - self.resampler.context, 0))
            // period
            * period
        )
        if first > self.first:
            self.audio = self.audio[first - self.first :]
            self.first = first
        else:
            pass


__all__ = [
    "Reply",
    "ReplyTrack",
    "Resampler",
    "TimedTrack",
    "TIMELINE_RATE_HZ",
    "timeline_sample",
]
