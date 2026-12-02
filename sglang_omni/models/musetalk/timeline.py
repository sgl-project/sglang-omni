# SPDX-License-Identifier: Apache-2.0
"""The agent's replies of one Session on its input timeline, read back a window at a time at 16 kHz.

The timeline counts samples at the Session input's 16 kHz from the Session's
first input. A turn-based speech node sends each reply faster than real time
and without a place on the timeline; the node places each reply by its own
rule, and an interrupt cuts the replies of its turn and drops their later
audio. Windows of a reply at another rate are resampled with the filter
context of the whole reply on both sides, so consecutive windows join as one
resampling of the whole reply would.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.signal import resample_poly

from sglang_omni.proto.streams import SESSION_INPUT_SAMPLE_RATE_HZ

TIMELINE_RATE_HZ = SESSION_INPUT_SAMPLE_RATE_HZ
PCM16_SCALE = 32768
# scipy's resample_poly filter reaches 10 * max(up, down) samples of the upsampled signal to each side.
RESAMPLE_FILTER_HALF_WIDTH = 10


def timeline_sample(t_ms: float) -> int:
    return round(t_ms * TIMELINE_RATE_HZ / 1000)


class Resampler:
    """Audio at one rate as timeline samples at 16 kHz."""

    def __init__(self, rate_hz: int) -> None:
        divisor = math.gcd(TIMELINE_RATE_HZ, rate_hz)
        self.up = TIMELINE_RATE_HZ // divisor
        self.down = rate_hz // divisor
        self.context = RESAMPLE_FILTER_HALF_WIDTH * max(self.up, self.down)

    def timeline_samples(self, native: int) -> int:
        """The timeline samples `native` samples at the track's rate last."""
        return native * self.up // self.down

    def native_samples(self, timeline: int) -> int:
        """The samples at the track's rate in `timeline` timeline samples."""
        return timeline * self.down // self.up

    def window(self, audio: np.ndarray, low: int, high: int) -> np.ndarray:
        """Timeline samples [low, high) of audio at the track's rate whose first sample is timeline sample 0, with filter context on both sides, so windows join as one resampling of the whole audio would."""
        if self.up == self.down:
            return audio[low:high]
        else:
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
    """The agent's audio of one turn at the speech rate; start is the timeline sample its first sample plays at, None until placed."""

    turn: int | None
    audio: np.ndarray
    # When the reply's audio last arrived, on the node's clock.
    arrived_at: float
    start: int | None = None
    is_done: bool = False


@dataclass(kw_only=True)
class ReplyTrack:
    """The agent's replies of a turn-based speech node, in the order they arrived."""

    resampler: Resampler
    replies: list[Reply] = field(default_factory=list)
    # Turns an interrupt cut, whose later audio is dropped.
    interrupted_turns: set[int | None] = field(default_factory=set)

    @classmethod
    def at_rate(cls, rate_hz: int) -> ReplyTrack:
        return cls(resampler=Resampler(rate_hz))

    @property
    def nbytes(self) -> int:
        return sum(reply.audio.nbytes for reply in self.replies)

    def length(self, reply: Reply) -> int:
        """The timeline samples the reply's audio lasts."""
        return self.resampler.timeline_samples(reply.audio.size)

    def end(self, reply: Reply) -> int:
        """The timeline sample after a placed reply's last sample."""
        assert reply.start is not None
        return reply.start + self.length(reply)

    def append(self, turn: int | None, samples: np.ndarray, *, now: float) -> None:
        """Add audio to its turn's open reply, or open one, for the node to place."""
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
        """The turn's reply has all its audio."""
        for reply in self.replies:
            if reply.turn == turn:
                reply.is_done = True
            else:
                pass

    def interrupt(self, turn: int | None, *, at: int) -> None:
        """Cut the replies of `turn`, or every reply when it is None, at timeline sample `at`: a placed one keeps what plays before it, an unplaced one is dropped, and the later audio of their numbered turns is dropped."""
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
        # A turnless reply's later audio is a new reply, so only numbered turns stay cut.
        self.interrupted_turns |= {
            cut
            for cut in {turn, *(reply.turn for reply in self.replies)}
            if cut is not None and (turn is None or cut == turn)
        }
        self.replies = kept

    def drop_finished(self, before: int) -> None:
        """Forget the done, placed replies that end by `before`."""
        self.replies = [
            reply
            for reply in self.replies
            if not reply.is_done or reply.start is None or self.end(reply) > before
        ]

    def window(self, start: int, length: int) -> np.ndarray:
        """Timeline samples [start, start + length) of the placed replies at 16 kHz, silence where none plays."""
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
        """The turn of the first placed reply playing in [start, start + length), None when none plays."""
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


__all__ = [
    "PCM16_SCALE",
    "Reply",
    "ReplyTrack",
    "Resampler",
    "TIMELINE_RATE_HZ",
    "timeline_sample",
]
