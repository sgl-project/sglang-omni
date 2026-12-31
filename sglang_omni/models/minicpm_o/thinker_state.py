# SPDX-License-Identifier: Apache-2.0
"""MiniCPM-o thinker session history and bounded unit request state."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

import torch

from sglang_omni.audio.vad import StatelessVAD
from sglang_omni.models.minicpm_o.native_config import MiniCPMODuplexSampling
from sglang_omni.scheduling.sglang_backend.history_cut import HistoryCut
from sglang_omni.scheduling.sglang_backend.request_data import (
    EmbeddingSpan,
    SGLangARRequestData,
)


@dataclass(frozen=True, kw_only=True)
class PendingPromptUpdate:
    """A queued system instruction update waiting for its audio boundary."""

    apply_from_ms: float
    prompt_ids: tuple[int, ...]
    instructions: str
    update_id: int = 0


@dataclass(kw_only=True)
class ReplyUnit:
    """A unit since the latest reply began: its own ids and spans, so a cut before it can re-feed it as a listen unit, and while it is spoken, where its output begins and the sampler state from before it."""

    unit_index: int
    is_spoken: bool
    kept_token_count: int
    perception_token_ids: list[int]
    perception_embedding_spans: list[EmbeddingSpan]
    is_turn_ended_at_start: bool
    generated_history_at_start: list[int]


@dataclass(kw_only=True)
class MiniCPMOThinkerSessionState:
    sampling: MiniCPMODuplexSampling
    is_turn_ended: bool = True
    is_prefix_pending: bool = True
    is_interrupt_pending: bool = False
    # Note (ruoyu): After a client stop the model, hearing only silence, resumes the stopped answer, so every unit listens until one carries the user's voice.
    is_listen_held: bool = False
    # note (luojiaxuan): One detector per session, since silero carries its recurrent state from one frame to the next.
    speech_detector: StatelessVAD
    drain_units_left: int = 0
    force_listen_counter: int = 0
    # note (bianyutong): Only a session whose drafts are verified needs the draft and the verify to share draws; None takes one unseeded draw per batch.
    noise_seed: int | None = None
    # note (bianyutong): Audio units built so far; images and controls share the chunk sequence, so the sampler noise counts units here.
    built_unit_count: int = 0
    generated_history: list[int] = field(default_factory=list)
    reply_units: list[ReplyUnit] = field(default_factory=list)
    is_latest_reply_ended: bool = False
    units_since_last_spoken: int = 0
    # note (MayDomine): P(speak | listen, speak) at this unit's decision position,
    # when binary mode or log_prob computed it; None leaves the legacy path silent.
    speak_probability: float | None = None
    # note (ruoyu): After a cut names a unit the client never heard, the next unit keeps this many native tokens and refills the dropped units with these ids and spans before its own.
    kept_token_count: int | None = None
    refill_token_ids: list[int] = field(default_factory=list)
    refill_embedding_spans: list[EmbeddingSpan] = field(default_factory=list)
    # note (0xtoward): Session position of each retained finished unit's <unit>; the first ends the system prompt and reference audio, which always stay.
    unit_starts: list[int] = field(default_factory=list)
    # note (cuzmi): A delegate span can close units after it opens, so its task ids collect here; None outside a span.
    delegate_task_ids: list[int] | None = None
    # A delegate opened inside an open delegate leaves the span without a task.
    is_delegate_malformed: bool = False
    # note (cuzmi): The client ran the task whatever became of the reply, so its result waits for the model's next idle unit through any stop.
    backend_token_ids: list[int] = field(default_factory=list)
    # Mid-session injected text waits for the next idle unit but is cleared on an interrupt.
    injected_token_ids: list[int] = field(default_factory=list)
    draft_token_ids: list[int] = field(default_factory=list)
    # Leading system prompt token ids and text currently committed in the session before reference audio.
    committed_prompt_ids: list[int] | None = None
    committed_instructions: str = ""
    # Queued instruction updates waiting for their audio boundary.
    pending_prompt_updates: list[PendingPromptUpdate] = field(default_factory=list)
    # Instructions and update ID of the prefix replacement currently staged for the in-flight unit.
    pending_replacement_instructions: str | None = None
    pending_replacement_update_id: int = 0
    # Token count of one standard audio-only unit (<unit> plus audio placeholders), learned on unit 0.
    unit_audio_token_count: int = 0
    # Scheduler input-length limits observed via control validation when attached to an ARSessionBridge.
    scheduler_max_req_len: int | None = None
    scheduler_max_req_input_len: int | None = None
    speculative_reserve_tokens: int = 0
    # note (MayDomine): FC (O5.5 agent slot protocol) session and per-unit state.
    fc_tools: list[dict[str, object]] = field(default_factory=list)
    fc_pending_events: list[dict[str, object]] = field(default_factory=list)
    fc_call_serial: int = 0
    fc_phase: str = "idle"
    fc_close_queue: list[int] = field(default_factory=list)
    fc_spoken_count: int = 0
    fc_non_spoken_count: int = 0
    fc_is_speaking: bool = False
    fc_turn_eos: bool = False
    fc_spoken_ids: list[int] = field(default_factory=list)
    fc_non_spoken_ids: list[int] = field(default_factory=list)
    fc_step_kind: str = ""
    fc_in_tool_call: bool = False
    fc_tool_call_buf: list[int] = field(default_factory=list)

    def drop_units(
        self, drop_order: Iterable[int], next_unit_start: int, target_start: int
    ) -> HistoryCut | None:
        """Drop finished units in drop_order until the next unit starts at or below target_start.

        The newest finished unit stays: its outputs join the session ids only with the next unit.
        """
        dropped: set[int] = set()
        for index in drop_order:
            if next_unit_start <= target_start:
                break
            elif index + 1 < len(self.unit_starts):
                dropped.add(index)
                next_unit_start -= self.unit_starts[index + 1] - self.unit_starts[index]
            else:
                pass
        ranges: list[tuple[int, int]] = []
        for index in sorted(dropped):
            start, end = self.unit_starts[index], self.unit_starts[index + 1]
            if ranges and ranges[-1][1] == start:
                ranges[-1] = (ranges[-1][0], end)
            else:
                ranges.append((start, end))
        if not ranges:
            return None
        else:
            cut = HistoryCut(tuple(ranges))
            self.unit_starts = [
                cut.new_position(unit_start)
                for index, unit_start in enumerate(self.unit_starts)
                if index not in dropped
            ]
            self.reply_units = [
                unit
                for unit in self.reply_units
                if not any(
                    start < unit.kept_token_count <= end for start, end in cut.ranges
                )
            ]
            for unit in self.reply_units:
                unit.kept_token_count = cut.new_position(unit.kept_token_count)
            return cut


@dataclass(kw_only=True)
class DuplexUnitRequestData(SGLangARRequestData):
    """One bounded generated unit appended to an SGLang streaming session."""

    thinker_state: MiniCPMOThinkerSessionState
    # note (0xtoward): Index of the unit's <unit> among its own token ids.
    unit_token_index: int
    # note (Junnan Li): Each entry is (token id, thinker hidden state, ends the turn).
    talker_conditions: list[tuple[int, torch.Tensor, bool]] = field(
        default_factory=list
    )
    generated_unit_ids: list[int] = field(default_factory=list)
    pending_unit_token: int | None = None
    is_draft: bool = False
    is_listen_forced: bool = False
    is_interrupted: bool = False
    hears_user: bool = False
    unit_index: int = 0
    # note (bianyutong): The session's count of audio units up to this one, which seeds its sampler noise; unit_index follows the chunk sequence.
    noise_unit_index: int = 0
    perception_token_ids: list[int] = field(default_factory=list)
    perception_embedding_spans: list[EmbeddingSpan] = field(default_factory=list)
    is_turn_ended_at_start: bool = True
    generated_history_at_start: list[int] = field(default_factory=list)
    enforce_request_limits: bool = True
    # note (bianyutong): Prompt ids past the unit's own; the prefill accepts the leading ones the sampler would have produced.
    draft_token_ids: list[int] = field(default_factory=list)
    accepted_draft_count: int = 0
    # Deferred instruction rejection payload emitted on this unit's result when a staged replacement cannot fit.
    instruction_update_rejection: dict[str, str | int] | None = None
