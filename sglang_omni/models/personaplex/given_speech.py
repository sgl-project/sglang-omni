# SPDX-License-Identifier: Apache-2.0
"""Text a session was given to say, spoken through the model's own text stream.

The model writes one text token per 80 ms frame: a word piece, or a marker while a word is still being spoken or the agent is quiet. The depformer speaks whatever that stream says, so putting the given words there makes the model say them in its own voice, with no other synthesizer."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass, field

from sglang_omni.models.personaplex.architecture import TEXT_MARKER_IDS

# note (luojiaxuan): Measured on free moshika conversations: a pause of 10 frames or more always fell between two sentences, and 9 of 10 pauses between two words of a sentence were shorter than 6 frames. Waiting for the model's own word without a limit left gaps of up to 5.5 s inside a given text.
SENTENCE_PAUSE_FRAMES = 10
WORD_PAUSE_FRAMES = 6


@dataclass(frozen=True, kw_only=True)
class GivenPiece:
    token: int
    starts_word: bool


@dataclass(kw_only=True)
class GivenSpeech:
    pieces: deque[GivenPiece] = field(default_factory=deque)
    # note (luojiaxuan): Markers in a row up to the last frame.
    quiet_frames: int = 0
    is_speaking: bool = False

    def add(self, pieces: Iterable[GivenPiece]) -> None:
        self.pieces.extend(pieces)

    def drop(self) -> None:
        self.pieces.clear()
        self.is_speaking = False

    def next_token(self, sampled_token: int) -> int:
        """The frame's text token: the next given piece once it is due, else what the model sampled."""
        if self.is_due(sampled_token):
            token = self.pieces.popleft().token
            self.is_speaking = bool(self.pieces)
            return token
        else:
            return sampled_token

    def record(self, token: int) -> None:
        self.quiet_frames = self.quiet_frames + 1 if token in TEXT_MARKER_IDS else 0

    def is_due(self, sampled_token: int) -> bool:
        if not self.is_speaking:
            # note (luojiaxuan): The agent finishes its own sentence first.
            return self.quiet_frames >= SENTENCE_PAUSE_FRAMES
        elif self.quiet_frames >= WORD_PAUSE_FRAMES:
            return True
        else:
            # note (luojiaxuan): The pieces of a word follow one another frame by frame in the model's training data; between words the model's own word marks the moment to go on.
            return (
                not self.pieces[0].starts_word or sampled_token not in TEXT_MARKER_IDS
            )
