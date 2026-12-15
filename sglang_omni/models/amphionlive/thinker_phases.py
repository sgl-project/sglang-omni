# SPDX-License-Identifier: Apache-2.0
"""Thinker reply and tool burst transitions."""

from __future__ import annotations

from transformers import PreTrainedTokenizerBase

from sglang_omni.models.amphionlive.prefill_fusion import AmphionLiveUnitRequestData
from sglang_omni.models.amphionlive.prompt_layout import SessionPromptLayout
from sglang_omni.models.amphionlive.reply_text import (
    ActiveReplyState,
    advance_reply_text,
    checked_tool_call,
    decode_tokens_text,
)
from sglang_omni.models.amphionlive.spec import AmphionLiveSpec
from sglang_omni.models.amphionlive.thinker_state import AmphionLiveSessionState


class ThinkerPhasesMixin:
    """Advance reply state through frame, header, decision and tool phases."""

    decision_with_word: bool
    header_last_token_id: int
    header_tail: list[int]
    layout: SessionPromptLayout
    spec: AmphionLiveSpec
    tokenizer: PreTrainedTokenizerBase

    def finalize_frame_transition(
        self,
        unit_data: AmphionLiveUnitRequestData,
        state: AmphionLiveSessionState,
        final_token_id: int,
    ) -> None:
        """Apply multi-frame header fallback, yield stop, and next-frame token carry."""
        spec = self.spec
        if not self.header_tail:
            if final_token_id == spec.im_start_token_id:
                state.in_header = True
            elif state.in_header and final_token_id == self.header_last_token_id:
                state.in_header = False
                self.open_new_reply(unit_data, state, force_start=unit_data.force_start)
            else:
                pass
        else:
            pass

        if unit_data.yield_fired:
            state.pending_barge_frames = state.collect_barge_frames(
                unit_data.frame_index, spec.user_frame_lag, state.active_reply
            )
            if state.active_reply is not None:
                state.yielded_reply_ids.add(state.active_reply.reply_id)
                unit_data.reply_id = state.active_reply.reply_id
                unit_data.reply_finished = True
                unit_data.reply_done_reason = "yield"
                unit_data.reply_text = decode_tokens_text(
                    self.tokenizer, state.active_reply.token_ids
                )
                state.active_reply = None
                state.talker_speaking = False
                state.talker_speaking_reply_id = None
            else:
                pass
        else:
            pass

        if unit_data.yield_fired:
            state.prev_token_id = spec.pad_token_id
        else:
            state.prev_token_id = final_token_id
        state.yield_consumed = unit_data.yield_fired
        state.frame_index += 1
        unit_data.final_frame_token_id = final_token_id
        unit_data.is_unit_done = True

    def open_new_reply(
        self,
        unit_data: AmphionLiveUnitRequestData,
        state: AmphionLiveSessionState,
        *,
        force_start: bool,
    ) -> ActiveReplyState:
        """Close any previous open reply and start a new ActiveReplyState."""
        if state.active_reply is not None and not state.active_reply.text_finished:
            unit_data.previous_reply_finished = True
            unit_data.previous_reply_id = state.active_reply.reply_id
            unit_data.previous_reply_done_reason = "next_reply"
            unit_data.previous_reply_text = decode_tokens_text(
                self.tokenizer, state.active_reply.token_ids
            )
        else:
            pass
        state.reply_counter += 1
        state.mark_answered()
        new_reply = ActiveReplyState(
            reply_id=state.reply_counter,
            start_frame=unit_data.frame_index,
        )
        state.active_reply = new_reply
        unit_data.reply_id = new_reply.reply_id
        unit_data.reply_started = True
        unit_data.reply_forced = force_start
        return new_reply

    def step_frame_phase(
        self,
        unit_data: AmphionLiveUnitRequestData,
        state: AmphionLiveSessionState,
        sampled_token_id: int,
        yield_prob: float,
    ) -> int:
        spec = self.spec
        frame_index = unit_data.frame_index
        token_id = sampled_token_id
        force_start = token_id == spec.pad_token_id and state.should_force_reply(
            frame_index, spec.user_frame_lag
        )
        if force_start:
            token_id = spec.im_start_token_id
        else:
            pass
        unit_data.force_start = force_start
        unit_data.yield_prob = yield_prob

        if unit_data.yield_consumed:
            token_id = spec.pad_token_id
        else:
            pass

        if (
            state.active_reply is not None
            and state.active_reply.text_finished
            and not state.talker_speaking
        ):
            state.active_reply = None
        else:
            pass
        speaking = state.is_reply_speaking()
        if state.decode_preset.min_user_speech_frames > 0:
            user_run = state.user_speech_run(
                frame_index,
                spec.user_frame_lag,
                state.decode_preset.min_user_speech_frames,
            )
        else:
            user_run = 0
        yield_fired, yield_score = state.advance_yield_decision(
            yield_prob,
            speaking=speaking,
            consumed=unit_data.yield_consumed,
            user_run=user_run,
        )
        if (
            state.check_talked_over(
                frame_index,
                spec.user_frame_lag,
                speaking=speaking and not unit_data.yield_consumed,
            )
            and not yield_fired
        ):
            yield_fired = True
            yield_score = 1.0
        else:
            pass
        unit_data.yield_fired = yield_fired
        if yield_fired:
            unit_data.yield_prob = yield_score
        else:
            pass

        if (
            state.active_reply is not None
            and not state.active_reply.text_finished
            and token_id not in (spec.pad_token_id, spec.tool_open_token_id)
        ):
            if token_id == spec.im_end_token_id:
                state.active_reply.text_finished = True
                unit_data.reply_id = state.active_reply.reply_id
                unit_data.reply_finished = True
                unit_data.reply_done_reason = "eos"
                unit_data.reply_text = decode_tokens_text(
                    self.tokenizer, state.active_reply.token_ids
                )
                if not state.talker_speaking:
                    state.active_reply = None
                else:
                    pass
            else:
                state.active_reply.speech_pending = False
                state.active_reply.token_ids.append(token_id)
                unit_data.reply_id = state.active_reply.reply_id
                unit_data.reply_token_id = token_id
                delta, full_text = advance_reply_text(
                    self.tokenizer, state.active_reply
                )
                unit_data.reply_text_delta = delta
                unit_data.reply_text = full_text
        else:
            pass

        if (
            self.header_tail
            and token_id == spec.im_start_token_id
            and not unit_data.yield_consumed
        ):
            unit_data.phase = "header_burst"
            unit_data.header_step_index = 0
            unit_data.next_decode_input_token_id = spec.im_start_token_id
            return token_id
        elif token_id == spec.tool_open_token_id and not unit_data.yield_consumed:
            unit_data.start_tool_burst(spec.tool_open_token_id)
            return token_id
        else:
            self.finalize_frame_transition(unit_data, state, token_id)
            return token_id

    def step_header_burst_phase(
        self,
        unit_data: AmphionLiveUnitRequestData,
        state: AmphionLiveSessionState,
    ) -> int:
        forced_token_id = self.header_tail[unit_data.header_step_index]
        unit_data.header_step_index += 1
        if unit_data.header_step_index < len(self.header_tail):
            unit_data.next_decode_input_token_id = forced_token_id
            return forced_token_id
        else:
            state.is_open = True
            state.in_header = True
            if self.decision_with_word:
                unit_data.phase = "decision_word"
                unit_data.next_decode_input_token_id = self.header_tail[-1]
                return forced_token_id
            else:
                self.finalize_frame_transition(unit_data, state, self.header_tail[-1])
                return forced_token_id

    def step_decision_word_phase(
        self,
        unit_data: AmphionLiveUnitRequestData,
        state: AmphionLiveSessionState,
        first_token_id: int,
    ) -> int:
        spec = self.spec
        state.in_header = False
        is_tool_only = (
            first_token_id == spec.tool_open_token_id and spec.fused_call_after_reply
        )
        if is_tool_only:
            unit_data.start_tool_burst(first_token_id)
            return first_token_id
        else:
            reply = self.open_new_reply(
                unit_data, state, force_start=unit_data.force_start
            )
            if first_token_id == spec.im_end_token_id:
                reply.text_finished = True
                unit_data.reply_finished = True
                unit_data.reply_done_reason = "eos"
                unit_data.reply_text = ""
                state.active_reply = None
                self.finalize_frame_transition(unit_data, state, first_token_id)
                return first_token_id
            elif first_token_id == spec.tool_open_token_id:
                unit_data.start_tool_burst(first_token_id)
                return first_token_id
            else:
                reply.speech_pending = False
                reply.token_ids.append(first_token_id)
                unit_data.reply_token_id = first_token_id
                delta, full_text = advance_reply_text(self.tokenizer, reply)
                unit_data.reply_text_delta = delta
                unit_data.reply_text = full_text
                self.finalize_frame_transition(unit_data, state, first_token_id)
                return first_token_id

    def step_tool_burst_phase(
        self,
        unit_data: AmphionLiveUnitRequestData,
        state: AmphionLiveSessionState,
        next_token_id: int,
    ) -> int:
        spec = self.spec
        forbidden_ids = {
            spec.pad_token_id,
            spec.im_start_token_id,
            spec.im_end_token_id,
            spec.tool_open_token_id,
        }
        if next_token_id in forbidden_ids:
            unit_data.tool_call_error = (
                "Invalid generated tool call: unexpected control boundary"
            )
            self.finalize_frame_transition(unit_data, state, spec.pad_token_id)
            return next_token_id
        else:
            unit_data.tool_call_tokens.append(next_token_id)
            if next_token_id == spec.tool_close_token_id:
                raw_text = decode_tokens_text(
                    self.tokenizer, unit_data.tool_call_tokens, keep_special=True
                )
                try:
                    parsed_call = checked_tool_call(
                        raw_text, delegate_mode=self.layout.delegate_mode
                    )
                except ValueError as validation_error:
                    unit_data.tool_call_error = str(validation_error)
                    self.finalize_frame_transition(unit_data, state, spec.pad_token_id)
                    return next_token_id
                else:
                    if (
                        parsed_call.name == "memory"
                        and self.layout.suppress_memory_calls
                    ):
                        pass
                    else:
                        unit_data.tool_calls.append(parsed_call)
                    should_close_tool_message = spec.fused_call_after_reply and (
                        state.active_reply is None
                        or bool(state.active_reply.token_ids)
                        or state.active_reply.text_finished
                    )
                    if should_close_tool_message:
                        unit_data.phase = "tool_close_tail"
                        unit_data.next_decode_input_token_id = spec.tool_close_token_id
                        return next_token_id
                    else:
                        self.finalize_frame_transition(
                            unit_data, state, spec.tool_close_token_id
                        )
                        return next_token_id
            elif len(unit_data.tool_call_tokens) >= state.max_tool_tokens:
                unit_data.tool_call_error = (
                    "Invalid generated tool call: "
                    f"exceeded {state.max_tool_tokens} tokens without closing"
                )
                self.finalize_frame_transition(unit_data, state, spec.pad_token_id)
                return next_token_id
            else:
                unit_data.next_decode_input_token_id = next_token_id
                return next_token_id
