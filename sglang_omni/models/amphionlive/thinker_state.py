# SPDX-License-Identifier: Apache-2.0
"""Thinker session state and retained frame history."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import torch

from sglang_omni.models.amphionlive.reply_text import ActiveReplyState, ParsedToolCall
from sglang_omni.models.amphionlive.spec import DecodePresetSpec
from sglang_omni.proto.session import TimedChunk

DEFAULT_MAX_TOOL_TOKENS = 512
DEFAULT_REPLAY_MAX_FRAMES = 25
RECENT_USER_HISTORY_FRAMES = 64
BARGE_IN_QUIET_TOLERANCE_FRAMES = 3
USER_RUN_QUIET_TOLERANCE_FRAMES = 1


def frame_decode_budget(header_tokens: int) -> int:
    return header_tokens + DEFAULT_MAX_TOOL_TOKENS + 4


@dataclass(kw_only=True)
class DeferredOpening:
    reply_id: int | None
    text: str
    text_delta: str
    finished: bool
    tool_calls: list[ParsedToolCall]
    tool_call_error: str | None


@dataclass(kw_only=True)
class AmphionLiveSessionState:
    """Per-session 80 ms full-duplex state retained across streaming units."""

    decode_preset: DecodePresetSpec
    system_ids: list[int]
    previous_token_id: int
    idle_pause: bool
    replay_barge_in: bool
    # note (wangzihao): Absolute token and fusion tensor offsets avoid renumbering every surviving frame at each cut.
    frame_starts: list[tuple[int, int]] | None = None
    dropped_positions: int = 0
    dropped_rows: int = 0
    fusion_rows: list[torch.Tensor] = field(default_factory=list)
    opening_chunk: TimedChunk | None = None
    position_count: int = 0
    fusion_history: torch.Tensor | None = None
    yield_audio_history: torch.Tensor | None = None
    frame_index: int = 0
    yield_consumed: bool = False
    is_open: bool = False
    in_header: bool = False
    reply_counter: int = 0
    active_reply: ActiveReplyState | None = None
    deferred_opening: DeferredOpening | None = None
    pending_inserts: list[list[int]] = field(default_factory=list)
    first_block: int = 0
    block_listening: list[bool] = field(default_factory=list)
    block_talking_over: list[bool] = field(default_factory=list)
    last_voice_frame: int | None = None
    answered: bool = True
    recent_yield_probabilities: list[float] = field(default_factory=list)
    yield_pending: bool = False
    last_confirmed_speech: tuple[int, int] | None = None
    recent_users: deque[tuple[int, torch.Tensor, bool]] = field(
        default_factory=lambda: deque(maxlen=RECENT_USER_HISTORY_FRAMES)
    )
    pending_barge_frames: list[torch.Tensor] | None = None
    pending_replay_users: list[torch.Tensor] | None = None
    is_idle_paused: bool = False
    quiet_frames_since_reply: int = 0
    talker_speaking: bool = False
    yielded_reply_ids: set[int] = field(default_factory=set)

    def update_talker_speaking(
        self,
        speaking: bool,
        *,
        reply_id: int | None = None,
    ) -> None:
        """Update Stage 2 Talker playback status and retire finished replies once silent."""
        if (
            not speaking
            and reply_id is not None
            and self.active_reply is not None
            and reply_id != self.active_reply.reply_id
        ):
            return
        else:
            pass
        self.talker_speaking = speaking
        if (
            not self.talker_speaking
            and self.active_reply is not None
            and self.active_reply.text_finished
        ):
            self.active_reply = None
        else:
            pass

    def is_reply_speaking(self) -> bool:
        """Return whether the active reply can yield while speaking or generating text."""
        return (
            self.active_reply is not None
            and self.active_reply.reply_id not in self.yielded_reply_ids
            and not self.active_reply.speech_pending
            and (self.talker_speaking or not self.active_reply.text_finished)
        )

    def trim_vad_history(self, user_frame_lag: int) -> None:
        # note (wangzihao): Paused audio advances the speech clock even without a Thinker request.
        keep = user_frame_lag + max(
            RECENT_USER_HISTORY_FRAMES,
            (1 + USER_RUN_QUIET_TOLERANCE_FRAMES)
            * self.decode_preset.min_user_speech_frames,
        )
        discard = self.frame_index - self.first_block - keep
        if discard >= keep:
            del self.block_listening[:discard]
            del self.block_talking_over[:discard]
            self.first_block += discard
        else:
            pass

    def is_speech_at(self, block_index: int, *, over_reply: bool = False) -> bool:
        block_index -= self.first_block
        if not 0 <= block_index < len(self.block_listening):
            return False
        elif over_reply:
            return self.block_talking_over[block_index]
        else:
            return self.block_listening[block_index]

    def is_bias_open(self, frame_index: int, user_frame_lag: int) -> bool:
        if self.is_speech_at(frame_index - user_frame_lag, over_reply=False):
            self.last_voice_frame = frame_index
            self.answered = False
        else:
            pass
        if self.answered or self.last_voice_frame is None:
            return False
        else:
            frames_since_voice = frame_index - self.last_voice_frame
            bias_start, bias_end = self.decode_preset.bias_window
            return bias_start <= frames_since_voice <= bias_end

    def user_speech_run(
        self, frame_index: int, user_frame_lag: int, min_user_speech_frames: int
    ) -> int:
        block_index = frame_index - user_frame_lag
        speech_run = 0
        quiet_run = 0
        while (
            0 <= block_index - self.first_block < len(self.block_listening)
            and speech_run < min_user_speech_frames
        ):
            if self.is_speech_at(block_index, over_reply=True):
                speech_run += 1
                quiet_run = 0
            else:
                quiet_run += 1
                if quiet_run > USER_RUN_QUIET_TOLERANCE_FRAMES:
                    break
                else:
                    pass
            block_index -= 1
        return speech_run

    def collect_barge_frames(
        self, frame_index: int, user_frame_lag: int, reply: ActiveReplyState | None
    ) -> list[torch.Tensor] | None:
        if not self.replay_barge_in or reply is None:
            return None
        else:
            pass
        onset_frame: int | None = None
        quiet_frames = 0
        earliest_frame = max(
            reply.start_frame, frame_index - (RECENT_USER_HISTORY_FRAMES - 1)
        )
        for scan_frame in range(frame_index, earliest_frame - 1, -1):
            if self.is_speech_at(scan_frame - user_frame_lag, over_reply=True):
                onset_frame = scan_frame
                quiet_frames = 0
            else:
                quiet_frames += 1
                if (
                    quiet_frames > BARGE_IN_QUIET_TOLERANCE_FRAMES
                    and onset_frame is not None
                ):
                    break
                else:
                    pass
        if onset_frame is None:
            return None
        else:
            frames = [
                user_embedding
                for recorded_frame, user_embedding, was_closed in self.recent_users
                if onset_frame <= recorded_frame <= frame_index and not was_closed
            ]
            if not frames:
                return None
            else:
                return frames[-DEFAULT_REPLAY_MAX_FRAMES:]

    def advance_yield_decision(
        self,
        yield_probability: float,
        *,
        speaking: bool,
        consumed: bool,
        user_run: int,
    ) -> bool:
        """Return whether the speech-gated yield window triggers an interruption."""
        window_size = max(1, self.decode_preset.yield_window)
        if not consumed and speaking:
            self.recent_yield_probabilities = (
                self.recent_yield_probabilities + [yield_probability]
            )[-window_size:]
        else:
            self.recent_yield_probabilities = []
        keep_probability = math.prod(
            1.0 - probability for probability in self.recent_yield_probabilities
        )
        window_score = 1.0 - keep_probability
        fires = (
            bool(self.recent_yield_probabilities)
            and window_score >= self.decode_preset.yield_threshold
        )

        min_speech_frames = self.decode_preset.min_user_speech_frames
        if min_speech_frames > 0:
            confirmed = user_run >= min_speech_frames
            grace_frames = self.decode_preset.yield_speech_grace_frames
            if grace_frames > 0:
                if not speaking or consumed:
                    self.last_confirmed_speech = None
                elif confirmed and self.active_reply is not None:
                    self.last_confirmed_speech = (
                        self.active_reply.reply_id,
                        self.frame_index,
                    )
                elif (
                    fires
                    and self.last_confirmed_speech is not None
                    and self.active_reply is not None
                ):
                    recorded_reply_id, recorded_frame = self.last_confirmed_speech
                    confirmed = (
                        recorded_reply_id == self.active_reply.reply_id
                        and 0 < self.frame_index - recorded_frame <= grace_frames
                    )
                else:
                    pass
            else:
                pass

            if not speaking or consumed:
                self.yield_pending = False
            elif fires or self.yield_pending:
                if confirmed:
                    fires = True
                    self.yield_pending = False
                else:
                    fires = False
                    self.yield_pending = user_run > 0
            else:
                pass
        else:
            pass
        return fires
