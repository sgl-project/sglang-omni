# SPDX-License-Identifier: Apache-2.0
"""Session state, unit requests and their retained fusion rows."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import torch

from sglang_omni.models.amphionlive.prompt_layout import SessionMode
from sglang_omni.models.amphionlive.reply_text import ActiveReplyState, ParsedToolCall
from sglang_omni.models.amphionlive.spec import DecodePresetSpec
from sglang_omni.proto.session import TimedChunk

DEFAULT_MAX_TOOL_TOKENS = 512
DEFAULT_VOICE_RMS_THRESHOLD = 0.02
DEFAULT_REPLAY_MAX_FRAMES = 25
RECENT_USER_HISTORY_FRAMES = 64
BARGE_IN_QUIET_TOLERANCE_FRAMES = 3
USER_RUN_QUIET_TOLERANCE_FRAMES = 1


@dataclass(kw_only=True)
class DeferredOpening:
    reply_id: int | None
    forced: bool
    first_token_id: int | None
    text: str
    text_delta: str
    finished: bool
    tool_calls: list[ParsedToolCall]
    tool_call_error: str | None


@dataclass(kw_only=True)
class AmphionLiveSessionState:
    """Per-session 80 ms full-duplex state retained across streaming units."""

    mode: SessionMode
    decode_preset: DecodePresetSpec
    system_ids: list[int]
    prev_token_id: int
    idle_pause: bool = False
    replay_barge_in: bool = True
    replay_max_frames: int = DEFAULT_REPLAY_MAX_FRAMES
    max_tool_tokens: int = DEFAULT_MAX_TOOL_TOKENS
    voice_rms_threshold: float = DEFAULT_VOICE_RMS_THRESHOLD
    yield_null_logit_penalty: float = 0.0
    force_reply_frames: int = 0
    force_min_speech_blocks: int = 5
    force_result_frames: int = 0
    force_yield_blocks: int = 0
    apply_bias_window: bool = True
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
    block_listening: list[bool] = field(default_factory=list)
    block_talking_over: list[bool] = field(default_factory=list)
    last_voice_frame: int | None = None
    answered: bool = True
    recent_yield_probs: list[float] = field(default_factory=list)
    yield_pending: bool = False
    yields_held: int = 0
    last_confirmed_speech: tuple[int, int] | None = None
    force_voice_blocks: int = 0
    force_speech_run: int = 0
    force_last_voice_frame: int | None = None
    result_wait_frames: int | None = None
    talk_over_run: int = 0
    talk_over_quiet: int = 0
    recent_users: deque[tuple[int, torch.Tensor, bool]] = field(
        default_factory=lambda: deque(maxlen=RECENT_USER_HISTORY_FRAMES)
    )
    pending_barge_frames: list[torch.Tensor] | None = None
    pending_replay_users: list[torch.Tensor] | None = None
    is_idle_paused: bool = False
    quiet_frames_since_reply: int = 0
    talker_speaking: bool = False
    talker_speaking_reply_id: int | None = None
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
        self.talker_speaking = bool(speaking)
        self.talker_speaking_reply_id = reply_id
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

    def is_speech_at(self, block_index: int, *, over_reply: bool = False) -> bool:
        if not 0 <= block_index < len(self.block_listening):
            return False
        elif over_reply:
            return self.block_talking_over[block_index]
        else:
            return self.block_listening[block_index]

    def is_bias_open(self, frame_index: int, user_frame_lag: int) -> bool:
        if not self.apply_bias_window:
            return True
        else:
            pass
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
            0 <= block_index < len(self.block_listening)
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

    def is_result_unanswered(self, frame_index: int, user_frame_lag: int) -> bool:
        if self.result_wait_frames is None:
            return False
        else:
            pass
        user_talking = self.is_speech_at(frame_index - user_frame_lag, over_reply=False)
        if (
            self.active_reply is not None
            or self.is_open
            or self.in_header
            or self.yield_consumed
            or user_talking
        ):
            self.result_wait_frames = 0
            return False
        else:
            self.result_wait_frames += 1
            return self.result_wait_frames >= self.force_result_frames

    def should_force_reply(self, frame_index: int, user_frame_lag: int) -> bool:
        if self.is_result_unanswered(frame_index, user_frame_lag):
            return True
        elif self.force_reply_frames <= 0:
            return False
        else:
            pass
        block_index = frame_index - user_frame_lag
        if self.active_reply is None and 0 <= block_index < len(self.block_listening):
            if self.is_speech_at(block_index, over_reply=False):
                self.force_speech_run += 1
                if self.force_speech_run >= self.force_min_speech_blocks:
                    self.force_voice_blocks = max(
                        self.force_voice_blocks, self.force_speech_run
                    )
                else:
                    pass
                if self.force_voice_blocks >= self.force_min_speech_blocks:
                    self.force_last_voice_frame = frame_index
                else:
                    pass
            else:
                self.force_speech_run = 0
        else:
            pass
        if (
            self.force_last_voice_frame is None
            or self.force_voice_blocks < self.force_min_speech_blocks
        ):
            return False
        elif (
            self.active_reply is not None
            or self.is_open
            or self.in_header
            or self.yield_consumed
        ):
            return False
        else:
            return frame_index - self.force_last_voice_frame >= self.force_reply_frames

    def mark_answered(self) -> None:
        self.answered = True
        self.result_wait_frames = None
        self.force_voice_blocks = 0
        self.force_last_voice_frame = None
        self.force_speech_run = 0

    def check_talked_over(
        self, frame_index: int, user_frame_lag: int, *, speaking: bool
    ) -> bool:
        if self.force_yield_blocks <= 0 or not speaking:
            self.talk_over_run = 0
            self.talk_over_quiet = 0
            return False
        else:
            pass
        if self.is_speech_at(frame_index - user_frame_lag, over_reply=True):
            self.talk_over_run += 1
            self.talk_over_quiet = 0
        else:
            self.talk_over_quiet += 1
            if self.talk_over_quiet > BARGE_IN_QUIET_TOLERANCE_FRAMES:
                self.talk_over_run = 0
                self.talk_over_quiet = 0
            else:
                pass
        return self.talk_over_run >= self.force_yield_blocks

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
                return frames[-self.replay_max_frames :]

    def advance_yield_decision(
        self,
        yield_prob: float,
        *,
        speaking: bool,
        consumed: bool,
        user_run: int,
    ) -> tuple[bool, float]:
        """Return the speech-gated yield decision and its window score."""
        window_size = max(1, int(self.decode_preset.yield_window))
        if not consumed and speaking:
            self.recent_yield_probs = (self.recent_yield_probs + [float(yield_prob)])[
                -window_size:
            ]
        else:
            self.recent_yield_probs = []
        keep_probability = 1.0
        for probability in self.recent_yield_probs:
            keep_probability *= 1.0 - probability
        window_score = 1.0 - keep_probability
        fires = (
            bool(self.recent_yield_probs)
            and window_score >= self.decode_preset.yield_threshold
        )

        min_speech_frames = int(self.decode_preset.min_user_speech_frames)
        if min_speech_frames > 0:
            confirmed = user_run >= min_speech_frames
            grace_frames = int(self.decode_preset.yield_speech_grace_frames)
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
                    self.yields_held += int(fires)
                    fires = False
                    self.yield_pending = user_run > 0
            else:
                pass
        else:
            pass
        return fires, window_score
