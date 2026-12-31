# SPDX-License-Identifier: Apache-2.0
"""MiniCPM-o unit conversion for the shared session runtime."""

import json
import logging
import re
from array import array
from dataclasses import dataclass, field, replace
from functools import partial
from hashlib import sha256
from itertools import compress
from pathlib import Path
from typing import Literal
from xml.etree import ElementTree

import torch
from sglang.srt.layers.rotary_embedding.base import RotaryEmbedding
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.sampling.sampling_params import SamplingParams
from transformers import PreTrainedTokenizerBase

from sglang_omni.audio.vad import StatelessVAD, VADConfig
from sglang_omni.client.client import Client
from sglang_omni.models.minicpm_o.canvas_positions import (
    CanvasSpecialTokens,
    canvas_position_ids,
)
from sglang_omni.models.minicpm_o.components.code2wav import OUTPUT_SAMPLE_RATE
from sglang_omni.models.minicpm_o.components.streaming_perception import (
    SAMPLE_RATE,
    UNIT_MS,
    UNIT_SAMPLES,
    PerceptionStepPlan,
    encode_system_prompt,
)
from sglang_omni.models.minicpm_o.generation_defaults import duplex_sampling_defaults
from sglang_omni.models.minicpm_o.hf_config import checkpoint_uses_hybrid_backbone
from sglang_omni.models.minicpm_o.native_config import (
    MAX_DRAIN_UNITS,
    THINKER_CONTEXT_LENGTH,
    MiniCPMODuplexPipelineConfig,
    MiniCPMODuplexSampling,
    MiniCPMODuplexWindow,
)
from sglang_omni.models.minicpm_o.realtime_warmup import warm_up_minicpm_session
from sglang_omni.models.minicpm_o.request_builders import canvas_special_tokens
from sglang_omni.models.minicpm_o.routing import THINKER_STAGE
from sglang_omni.models.minicpm_o.special_tokens import (
    DELEGATE_SPECIAL_TOKENS,
    REQUIRED_SPECIAL_TOKENS,
    MiniCPMOSpecialTokenIds,
    resolve_special_token_ids,
)
from sglang_omni.models.minicpm_o.thinker_state import (
    DuplexUnitRequestData,
    MiniCPMOThinkerSessionState,
    PendingPromptUpdate,
    ReplyUnit,
)
from sglang_omni.pipeline.types import SessionControlRejectedError
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import (
    OutputChunk,
    SessionIdentity,
    SessionLimits,
    TimedChunk,
)
from sglang_omni.proto.streams import (
    CONFIGURE,
    CONTROL,
    INJECT_TEXT,
    INTERRUPT,
    PCM16_BYTES_PER_SAMPLE,
    SESSION_CONTROL,
    TOOL_RESPONSE,
    TRUNCATE,
    control_type,
)
from sglang_omni.proto.tools import ToolResponse, tool_response_chunk, tool_responses_of
from sglang_omni.scheduling.sglang_backend.ar_session import (
    ARSessionAdapter,
    ARSessionPreparation,
    PrefixReplacement,
)
from sglang_omni.scheduling.sglang_backend.history_cut import HistoryCut
from sglang_omni.scheduling.sglang_backend.request_data import EmbeddingSpan
from sglang_omni.serve.realtime.adapters import CoordinatorAdapter
from sglang_omni.serve.realtime.manager import (
    RealtimeDeployment,
    runtime_limits_for_pipeline,
)
from sglang_omni.serve.realtime.output import (
    AudioDelta,
    AudioFinished,
    FunctionCallFinished,
    InstructionUpdateRejected,
    OutputEvent,
    ResponseFinished,
    ResponseStarted,
    ResponseStatus,
    TextDelta,
    TextFinished,
    UnitDecision,
)
from sglang_omni.serve.realtime.schema import SessionConfiguration
from sglang_omni.serve.realtime.types import (
    Capabilities,
    OutputSink,
    ProtocolError,
    Unit,
    samples_to_ms,
)

logger = logging.getLogger(__name__)

# note (ruoyu): A client's truncate follows its stop within a unit or two; this many listen units after a reply's last spoken unit, a cut would re-feed more audio than any stop needs, so the reply is no longer cut.
TRUNCATE_WINDOW_UNITS = 10
# note (CuzMi): A stacked unit carries its first frame and one stacked frame of the rest.
STACKED_UNIT_IMAGES = 2
DELEGATE_FUNCTION_NAME = "delegate"
# note (cuzmi): The checkpoint's own task runner hands the model no longer result than this.
MAX_CALL_OUTPUT_CHARS = 3000
DEFAULT_INSTRUCTIONS = "Streaming Omni Conversation."
APPLY_FROM_MS = "apply_from_ms"
UPDATE_ID = "update_id"
PROTOCOL_TOKENS = (*REQUIRED_SPECIAL_TOKENS, *DELEGATE_SPECIAL_TOKENS)
# note (bianyutong): Eight digest bytes give the sampler a 64-bit seed per session, drawn from the server seed and the session's identity.
NOISE_SEED_BYTES = 8
BARGE_IN_VAD_THRESHOLD = 0.6
BARGE_IN_VAD_MIN_FRAMES = 8


def sanitize_protocol_text(text: str) -> str:
    """Strip MiniCPM-o protocol tokens until none remain, even when nested."""
    sanitized = text
    while any(token in sanitized for token in PROTOCOL_TOKENS):
        for token in PROTOCOL_TOKENS:
            sanitized = sanitized.replace(token, "")
    return sanitized


def plan_embedding_spans(
    plan: PerceptionStepPlan, token_offset: int
) -> list[EmbeddingSpan]:
    """The plan's embedding spans, placed token_offset tokens into the unit's ids."""
    return [
        EmbeddingSpan(
            start=span["token_start"] + token_offset,
            end=span["token_end"] + token_offset,
            input_embeds=plan["input_embeds"][
                span["embedding_start"] : span["embedding_end"]
            ],
        )
        for span in plan["embedding_spans"]
    ]


def duplex_unit_canvas_positions(
    token_ids: list[int],
    plan: PerceptionStepPlan,
    token_offset: int,
    special: CanvasSpecialTokens | None,
) -> torch.Tensor | None:
    """The unit's canvas positions, relative to its start, or None when it carries no image."""
    if special is None:
        return None
    else:
        pass
    bounds = plan.get("image_bounds")
    target_sizes = plan.get("image_tgt_sizes")
    if (
        bounds is None
        or target_sizes is None
        or bounds.numel() == 0
        or target_sizes.numel() == 0
    ):
        return None
    else:
        pass
    if bounds.ndim != 2 or bounds.shape[1] != 2 or target_sizes.shape != bounds.shape:
        raise ValueError("canvas image bounds and target sizes must be N x 2 tensors")
    else:
        pass
    return canvas_position_ids(
        torch.tensor(token_ids, dtype=torch.long),
        bounds.to(dtype=torch.long, device="cpu") + token_offset,
        target_sizes.to(dtype=torch.long, device="cpu"),
        special,
    )


def keep_through_unit_of(event: TimedChunk) -> int | None:
    """The unit a stop or truncate control keeps the reply through; None when the payload carries none, as any session client may send."""
    keep_through_unit = event.payload.get("keep_through_unit")
    if isinstance(keep_through_unit, int):
        return keep_through_unit
    else:
        return None


class BargeInDetector:
    """Detect sustained user speech while an FC reply is open for automatic barge-in."""

    def __init__(
        self,
        *,
        threshold: float = BARGE_IN_VAD_THRESHOLD,
        min_frames: int = BARGE_IN_VAD_MIN_FRAMES,
        model: object | None = None,
    ) -> None:
        self.vad = StatelessVAD(
            VADConfig(
                threshold=threshold,
                prefix_padding_ms=0,
                silence_duration_ms=0,
            ),
            model=model,
        )
        self.threshold = threshold
        self.min_frames = min_frames
        self.speech_frames = 0

    def hears_user(self, pcm_bytes: bytes, start_sample: int) -> bool:
        for frame in self.vad.score(pcm_bytes, start_sample):
            if frame.probability >= self.threshold:
                self.speech_frames += 1
                if self.speech_frames >= self.min_frames:
                    return True
                else:
                    pass
            else:
                self.speech_frames = 0
        return False

    def reset(self) -> None:
        self.vad.reset()
        self.speech_frames = 0


class ThinkerAdapter(ARSessionAdapter):
    canvas_mrope: bool = False

    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        vocab_size: int,
        *,
        window: MiniCPMODuplexWindow,
        rotary_embedding: RotaryEmbedding | None,
        random_seed: int,
        is_draft_enabled: bool,
        max_context_tokens: int = THINKER_CONTEXT_LENGTH,
        canvas_mrope: bool = False,
    ) -> None:
        # note (MayDomine): the dense backbone uses full-width neox RoPE; a hybrid
        # backbone rotates only the first rotary_dim of each head.
        if rotary_embedding is None:
            assert (
                window.sliding_window_mode == "off" or window.cut_strategy == "replay"
            ), (
                "the thinker window shifts retained keys with the backbone's neox RoPE; "
                "none was found"
            )
        else:
            assert rotary_embedding.is_neox_style and (
                0 < rotary_embedding.rotary_dim <= rotary_embedding.head_size
            ), "the thinker window shifts keys with neox RoPE"
        self.tokenizer: PreTrainedTokenizerBase = tokenizer
        self.vocab_size: int = vocab_size
        self.window: MiniCPMODuplexWindow = window
        self.rotary_embedding: RotaryEmbedding | None = rotary_embedding
        self.random_seed: int = random_seed
        self.is_draft_enabled: bool = is_draft_enabled
        self.max_context_tokens: int = max_context_tokens
        self.canvas_mrope: bool = canvas_mrope
        self.special: MiniCPMOSpecialTokenIds = resolve_special_token_ids(
            tokenizer, bad_token_ids=tuple(tokenizer.bad_token_ids)
        )
        self.canvas_special: CanvasSpecialTokens | None = None
        self.is_canvas_special_checked: bool = False
        self.states: dict[SessionIdentity, MiniCPMOThinkerSessionState] = {}
        self.silence_unit_plan: PerceptionStepPlan | None = None

    def unit_canvas_positions(
        self, token_ids: list[int], plan: PerceptionStepPlan, token_offset: int
    ) -> torch.Tensor | None:
        """The unit's canvas positions when it carries image geometry, else None."""
        if not self.canvas_mrope:
            return None
        else:
            pass
        bounds = plan.get("image_bounds")
        target_sizes = plan.get("image_tgt_sizes")
        if (
            bounds is None
            or target_sizes is None
            or bounds.numel() == 0
            or target_sizes.numel() == 0
        ):
            return None
        else:
            pass
        if not self.is_canvas_special_checked:
            self.canvas_special = canvas_special_tokens(self.tokenizer)
            self.is_canvas_special_checked = True
        else:
            pass
        return duplex_unit_canvas_positions(
            token_ids, plan, token_offset, self.canvas_special
        )

    def open(self, session_identity: SessionIdentity, request: OmniRequest) -> None:
        initial_instructions = request.params.get("instructions")
        committed_prompt_ids = (
            encode_system_prompt(self.tokenizer, initial_instructions)
            if isinstance(initial_instructions, str)
            else None
        )
        committed_instructions = (
            initial_instructions
            if isinstance(initial_instructions, str)
            else DEFAULT_INSTRUCTIONS
        )
        state = MiniCPMOThinkerSessionState(
            sampling=MiniCPMODuplexSampling.model_validate(
                {
                    key: request.params[key]
                    for key in MiniCPMODuplexSampling.model_fields
                }
            ),
            speech_detector=StatelessVAD(),
            noise_seed=(
                int.from_bytes(
                    sha256(
                        f"{self.random_seed}:{session_identity.open_index}:{session_identity.id}".encode()
                    ).digest()[:NOISE_SEED_BYTES],
                    "big",
                )
                if self.is_draft_enabled
                else None
            ),
            committed_prompt_ids=committed_prompt_ids,
            committed_instructions=committed_instructions,
        )
        if state.sampling.duplex_protocol == "fc":
            state.fc_tools = list(request.params.get("tools") or [])
        else:
            pass
        self.states[session_identity] = state

    def close(self, session_identity: SessionIdentity) -> None:
        self.states.pop(session_identity, None)

    def max_unit_input_tokens(
        self,
        max_new_tokens: int,
        *,
        max_req_len: int | None = None,
        max_req_input_len: int | None = None,
        speculative_reserve_tokens: int = 0,
    ) -> int:
        """Return the largest origin_input_ids length accepted by OmniScheduler for a unit."""
        effective_max_req_len = (
            self.max_context_tokens - 1 if max_req_len is None else max_req_len
        )
        effective_max_req_input_len = (
            effective_max_req_len - 1
            if max_req_input_len is None
            else max_req_input_len
        )
        max_input_tokens = max(
            0, effective_max_req_input_len - speculative_reserve_tokens
        )
        # validate_input_length rejects len(origin_input_ids) >= max_input_tokens.
        max_prompt_tokens = max(0, max_input_tokens - 1)
        max_decode_input_tokens = (
            effective_max_req_len + 1 - max_new_tokens - speculative_reserve_tokens
        )
        return min(max_prompt_tokens, max_decode_input_tokens)

    def validate_control(
        self,
        session_identity: SessionIdentity,
        event: TimedChunk,
        *,
        retained_history_length: int,
        max_req_len: int,
        max_req_input_len: int,
        speculative_reserve_tokens: int,
    ) -> str | None:
        if control_type(event) != CONFIGURE:
            return None
        else:
            pass
        instructions = event.payload.get("instructions")
        if not isinstance(instructions, str):
            return None
        else:
            pass
        state = self.states[session_identity]
        state.scheduler_max_req_len = max_req_len
        state.scheduler_max_req_input_len = max_req_input_len
        state.speculative_reserve_tokens = speculative_reserve_tokens
        prompt_ids = encode_system_prompt(
            self.tokenizer, instructions or DEFAULT_INSTRUCTIONS
        )
        if (
            state.committed_prompt_ids is not None
            and prompt_ids == state.committed_prompt_ids
        ):
            return None
        else:
            pass
        max_total_input = self.max_unit_input_tokens(
            state.sampling.max_new_tokens_per_unit,
            max_req_len=max_req_len,
            max_req_input_len=max_req_input_len,
            speculative_reserve_tokens=speculative_reserve_tokens,
        )
        if state.is_prefix_pending or retained_history_length == 0:
            im_end_len = len(
                self.tokenizer.encode("<|im_end|>", add_special_tokens=False)
            )
            # Minimum unit-0 tokens after the system prompt: audio_start, audio_end, im_end, unit, and at least one audio token.
            # Pending backend or injected tokens are only drained on idle units, so their exact budget is enforced at build time.
            min_unit0_tail = 4 + im_end_len
            min_required = len(prompt_ids) + min_unit0_tail
            if min_required > max_total_input:
                return (
                    f"instructions require at least {min_required} tokens, "
                    f"exceeding maximum allowed input length ({max_total_input} tokens)"
                )
            else:
                return None
        else:
            committed_prompt_ids = (
                state.committed_prompt_ids
                if state.committed_prompt_ids is not None
                else encode_system_prompt(self.tokenizer, DEFAULT_INSTRUCTIONS)
            )
            old_length = len(committed_prompt_ids)
            if state.kept_token_count is not None:
                effective_retained = state.kept_token_count
                effective_unit_starts = [
                    start
                    for start in state.unit_starts
                    if start < state.kept_token_count
                ]
                extra_prefix_tokens = len(state.refill_token_ids)
            else:
                effective_retained = retained_history_length
                effective_unit_starts = state.unit_starts
                extra_prefix_tokens = 0
            if self.silence_unit_plan is not None:
                unit_plan_tokens = len(self.silence_unit_plan["token_ids"])
            elif state.unit_audio_token_count > 0:
                unit_plan_tokens = state.unit_audio_token_count
            else:
                unit_plan_tokens = 2
            interrupt_suffix_tokens = (
                1 if state.is_interrupt_pending and not state.is_turn_ended else 0
            )
            # Pending backend or injected tokens are only drained when the unit is idle, so exact pending-token overflow is handled at prefix-replacement time.
            next_unit_tokens = (
                extra_prefix_tokens + 1 + unit_plan_tokens + interrupt_suffix_tokens
            )
            rebuilt_history_length = effective_retained + len(prompt_ids) - old_length
            history_capacity = max_total_input - next_unit_tokens
            if rebuilt_history_length <= history_capacity:
                return None
            elif self.window.sliding_window_mode == "off":
                return (
                    f"instructions require {rebuilt_history_length + next_unit_tokens} tokens, "
                    f"exceeding maximum allowed input length ({max_total_input} tokens)"
                )
            else:
                droppable_tokens = (
                    effective_unit_starts[-1] - effective_unit_starts[0]
                    if len(effective_unit_starts) >= 2
                    else 0
                )
                if rebuilt_history_length - droppable_tokens <= history_capacity:
                    return None
                else:
                    min_total = (
                        rebuilt_history_length - droppable_tokens + next_unit_tokens
                    )
                    return (
                        f"instructions require at least {min_total} tokens after history trimming, "
                        f"exceeding maximum allowed input length ({max_total_input} tokens)"
                    )

    def control(self, session_identity: SessionIdentity, event: TimedChunk) -> None:
        if control_type(event) == INTERRUPT:
            state = self.states[session_identity]
            state.is_interrupt_pending = True
            state.is_listen_held = True
            if state.sampling.duplex_protocol == "fc":
                # note (0xtoward): FC has no turn_eos suffix; close the open turn here
                # so the next unit listens instead of locking speak.
                state.is_turn_ended = True
                state.fc_in_tool_call = False
                state.fc_tool_call_buf = []
            else:
                pass
            # note (luojiaxuan): The detector hears no unit between holds, so each hold starts it afresh.
            state.speech_detector.reset()
            state.drain_units_left = 0
            state.is_latest_reply_ended = True
            # note (cuzmi): A stop ends the turn, and a task the model had not finished writing is no task.
            state.delegate_task_ids = None
            state.is_delegate_malformed = False
            # Drop queued mid-session injections so a prompt queued before an interrupt is not spoken later; delegate results in backend_token_ids survive stops.
            state.injected_token_ids = []
            self.cut_reply(state, keep_through_unit_of(event))
        elif control_type(event) == TRUNCATE:
            state = self.states[session_identity]
            if state.is_latest_reply_ended:
                self.cut_reply(state, keep_through_unit_of(event))
            else:
                # note (ruoyu): The truncate names a reply that ended, but the model may already have begun the next one, whose units the client will hear.
                pass
        elif control_type(event) == CONFIGURE:
            state = self.states[session_identity]
            instructions = event.payload.get("instructions")
            if isinstance(instructions, str):
                if state.committed_prompt_ids is None:
                    state.committed_prompt_ids = encode_system_prompt(
                        self.tokenizer, DEFAULT_INSTRUCTIONS
                    )
                    state.committed_instructions = DEFAULT_INSTRUCTIONS
                else:
                    pass
                effective_instructions = instructions or DEFAULT_INSTRUCTIONS
                prompt_ids = encode_system_prompt(
                    self.tokenizer, effective_instructions
                )
                raw_apply_from = event.payload.get(APPLY_FROM_MS, 0.0)
                apply_from_ms = (
                    float(raw_apply_from)
                    if isinstance(raw_apply_from, (int, float))
                    else 0.0
                )
                raw_update_id = event.payload.get(UPDATE_ID, 0)
                update_id = (
                    raw_update_id
                    if isinstance(raw_update_id, int)
                    and not isinstance(raw_update_id, bool)
                    else 0
                )
                state.draft_token_ids = []
                state.pending_prompt_updates = [
                    queued
                    for queued in state.pending_prompt_updates
                    if queued.apply_from_ms < apply_from_ms
                ]
                state.pending_prompt_updates.append(
                    PendingPromptUpdate(
                        apply_from_ms=apply_from_ms,
                        prompt_ids=tuple(prompt_ids),
                        instructions=effective_instructions,
                        update_id=update_id,
                    )
                )
            else:
                pass
        elif event.format == TOOL_RESPONSE:
            state = self.states[session_identity]
            if state.sampling.duplex_protocol == "fc":
                for response in tool_responses_of(event):
                    state.fc_pending_events.append(
                        {"call_id": response.id, "content": response.response}
                    )
                return
            else:
                pass
            delegate_tokens = self.special.delegate_tokens
            token_ids: list[int] = []
            for response in tool_responses_of(event):
                assert isinstance(response.response, str)
                assert delegate_tokens is not None
                # note (cuzmi): No text in a result's backend span reads as a special token, so a result can neither open a span nor switch the model between speaking and listening.
                sanitized = sanitize_protocol_text(response.response)
                token_ids += [
                    delegate_tokens.backend_start,
                    *self.tokenizer.encode(
                        sanitized.strip(),
                        add_special_tokens=False,
                        split_special_tokens=True,
                    ),
                    delegate_tokens.backend_end,
                ]
            self.queue_pending_tokens(state, token_ids, is_injection=False)
        elif control_type(event) == INJECT_TEXT:
            state = self.states[session_identity]
            payload = event.payload
            if isinstance(payload, dict):
                if payload.get("clear"):
                    state.injected_token_ids = []
                else:
                    role = payload.get("role", "system")
                    text = payload.get("text", "")
                    if isinstance(role, str) and isinstance(text, str):
                        self.queue_pending_tokens(
                            state,
                            self.encode_injected_text(text, role=role),
                            is_injection=True,
                        )
                    else:
                        pass
            else:
                pass
        else:
            pass

    def queue_pending_tokens(
        self,
        state: MiniCPMOThinkerSessionState,
        token_ids: list[int],
        *,
        is_injection: bool,
    ) -> None:
        """Append delegate result or mid-session injected tokens to the pending idle-unit queue."""
        if not token_ids:
            return
        else:
            pass
        if state.backend_token_ids or state.injected_token_ids:
            pass
        else:
            # note (cuzmi): Like a hold, a result's wait may follow units the detector never heard, so it starts the detector afresh.
            state.speech_detector.reset()
        if is_injection:
            # Explicit mid-session text injection arriving after a stop should be spoken on the next idle unit rather than staying blocked behind the cancelled reply's listen hold.
            state.is_listen_held = False
            state.injected_token_ids += token_ids
        else:
            state.backend_token_ids += token_ids

    def encode_injected_text(self, text: str, *, role: str) -> list[int]:
        """Encode mid-session injected text with protocol tokens stripped.

        Always uses a bracketed role prefix rather than delegate backend tokens so
        non-tool system messages (e.g. confirmation prompts) are not confused with
        completed delegate tool results on Venus checkpoints.
        """
        sanitized = sanitize_protocol_text(text).strip()
        if not sanitized:
            return []
        else:
            pass
        return list(
            self.tokenizer.encode(
                f"[{role}] {sanitized}\n",
                add_special_tokens=False,
                split_special_tokens=True,
            )
        )

    def cut_reply(
        self, state: MiniCPMOThinkerSessionState, keep_through_unit: int | None
    ) -> None:
        """Drop the latest reply's spoken units past keep_through_unit: the next unit rewinds the session to where the first of them began, refills that unit as the official forced listen, turn_eos first when the turn was open before it, and re-feeds every later unit's own ids followed by a listen, so the user's audio of those seconds stays in context."""
        dropped_positions = [
            position
            for position, unit in enumerate(state.reply_units)
            if keep_through_unit is not None
            and unit.is_spoken
            and unit.unit_index > keep_through_unit
        ]
        if not dropped_positions:
            pass
        else:
            is_fc = state.sampling.duplex_protocol == "fc"
            if is_fc:
                fc = self.special.fc
                assert fc is not None
                forced_listen_tail = [
                    self.special.listen,
                    self.special.ai_spoken_slot_end,
                    fc.ai_non_spoken_slot_start,
                    fc.ai_non_spoken_slot_end,
                ]
                no_turn_tail = list(forced_listen_tail)
                with_turn_tail = [self.special.turn_eos, *forced_listen_tail]
            else:
                no_turn_tail = [self.special.listen]
                with_turn_tail = [self.special.turn_eos, self.special.listen]
            first_dropped_unit = state.reply_units[dropped_positions[0]]
            refill_token_ids = (
                list(no_turn_tail)
                if first_dropped_unit.is_turn_ended_at_start
                else list(with_turn_tail)
            )
            refill_embedding_spans: list[EmbeddingSpan] = []
            for later_unit in state.reply_units[dropped_positions[0] + 1 :]:
                refill_token_ids.append(self.special.unit_end)
                refill_embedding_spans.extend(
                    EmbeddingSpan(
                        start=span.start + len(refill_token_ids),
                        end=span.end + len(refill_token_ids),
                        input_embeds=span.input_embeds,
                    )
                    for span in later_unit.perception_embedding_spans
                )
                refill_token_ids.extend(later_unit.perception_token_ids)
                if is_fc:
                    refill_token_ids.extend(forced_listen_tail)
                else:
                    refill_token_ids.append(self.special.listen)
            state.kept_token_count = first_dropped_unit.kept_token_count
            state.refill_token_ids = refill_token_ids
            state.refill_embedding_spans = refill_embedding_spans
            state.is_turn_ended = True
            state.generated_history = list(
                first_dropped_unit.generated_history_at_start
            )
            for position in dropped_positions:
                state.reply_units[position].is_spoken = False

    def take_pending_prompt(
        self, state: MiniCPMOThinkerSessionState, unit_start_ms: float
    ) -> PendingPromptUpdate | None:
        """Consume all queued instruction updates due by unit_start_ms and return the latest distinct update."""
        latest_update: PendingPromptUpdate | None = None
        remaining: list[PendingPromptUpdate] = []
        for queued in state.pending_prompt_updates:
            if queued.apply_from_ms <= unit_start_ms:
                latest_update = queued
            else:
                remaining.append(queued)
        state.pending_prompt_updates = remaining
        if (
            latest_update is None
            or list(latest_update.prompt_ids) == state.committed_prompt_ids
        ):
            return None
        else:
            return latest_update

    def prepare_unit(
        self,
        session_identity: SessionIdentity,
        chunk: TimedChunk,
        payload: StagePayload,
    ) -> ARSessionPreparation:
        if chunk.eos and chunk.duration_ms == 0:
            return ARSessionPreparation()
        else:
            pass
        state = self.states[session_identity]
        state.pending_replacement_instructions = None
        state.pending_replacement_update_id = 0
        kept_token_count = state.kept_token_count
        state.kept_token_count = None
        if kept_token_count is not None:
            state.unit_starts = [
                start for start in state.unit_starts if start < kept_token_count
            ]
        else:
            pass
        prefix_replacement: PrefixReplacement | None = None
        if not state.is_prefix_pending and state.pending_prompt_updates:
            pending_update = self.take_pending_prompt(state, chunk.t_start_ms)
            if pending_update is not None:
                assert state.committed_prompt_ids is not None
                prefix_replacement = PrefixReplacement(
                    old_length=len(state.committed_prompt_ids),
                    new_token_ids=pending_update.prompt_ids,
                )
                state.pending_replacement_instructions = pending_update.instructions
                state.pending_replacement_update_id = pending_update.update_id
            else:
                pass
        else:
            pass
        return ARSessionPreparation(
            kept_token_count=kept_token_count,
            prefix_replacement=prefix_replacement,
        )

    def can_fit_prefix_replacement(
        self,
        session_identity: SessionIdentity,
        request_data: DuplexUnitRequestData,
        replacement: PrefixReplacement,
        rebuilt_history_length: int,
        history_capacity: int,
    ) -> bool:
        if rebuilt_history_length <= history_capacity:
            return True
        elif self.window.sliding_window_mode == "off":
            return False
        else:
            state = self.states[session_identity]
            droppable_tokens = (
                state.unit_starts[-1] - state.unit_starts[0]
                if len(state.unit_starts) >= 2
                else 0
            )
            return rebuilt_history_length - droppable_tokens <= history_capacity

    def on_prefix_replacement_committed(
        self, session_identity: SessionIdentity, replacement: PrefixReplacement
    ) -> None:
        state = self.states[session_identity]
        delta = len(replacement.new_token_ids) - replacement.old_length
        state.committed_prompt_ids = list(replacement.new_token_ids)
        if state.pending_replacement_instructions is not None:
            state.committed_instructions = state.pending_replacement_instructions
            state.pending_replacement_instructions = None
        else:
            pass
        state.pending_replacement_update_id = 0
        state.unit_starts = [start + delta for start in state.unit_starts]
        for reply_unit in state.reply_units:
            reply_unit.kept_token_count += delta

    def on_prefix_replacement_rejected(
        self,
        session_identity: SessionIdentity,
        request_data: DuplexUnitRequestData,
        replacement: PrefixReplacement,
        rebuilt_history_length: int,
        history_capacity: int,
        *,
        reason: str | None = None,
    ) -> None:
        state = self.states[session_identity]
        rejected_update_id = state.pending_replacement_update_id
        state.pending_replacement_instructions = None
        state.pending_replacement_update_id = 0
        if reason is None:
            unit_tokens = len(request_data.req.origin_input_ids)
            max_allowed_tokens = history_capacity + unit_tokens
            if self.window.sliding_window_mode == "off":
                required_tokens = rebuilt_history_length + unit_tokens
                reason = (
                    f"instructions require {required_tokens} input tokens, "
                    f"exceeding maximum allowed input length ({max_allowed_tokens} tokens)"
                )
            else:
                droppable_tokens = (
                    state.unit_starts[-1] - state.unit_starts[0]
                    if len(state.unit_starts) >= 2
                    else 0
                )
                min_required = rebuilt_history_length - droppable_tokens + unit_tokens
                reason = (
                    f"instructions require at least {min_required} input tokens after history trimming, "
                    f"exceeding maximum allowed input length ({max_allowed_tokens} tokens)"
                )
        else:
            pass
        request_data.instruction_update_rejection = {
            "reason": reason,
            "instructions": state.committed_instructions,
            "update_id": rejected_update_id,
        }

    def finish_input(
        self, session_identity: SessionIdentity, payload: StagePayload
    ) -> StagePayload:
        payload.data = dict(
            talker_conditions=[],
            text="",
            is_listen=True,
            end_of_turn=True,
            is_interrupted=self.states[session_identity].is_interrupt_pending,
            hears_user=False,
            delegates=[],
        )
        return payload

    def chunk_hears_user(
        self, state: MiniCPMOThinkerSessionState, chunk: TimedChunk
    ) -> bool:
        """Whether the unit's audio carries the user's voice, for a listen hold."""
        pcm = chunk.payload["pcm"] if isinstance(chunk.payload, dict) else chunk.payload
        return any(
            state.speech_detector.step(frame, in_speech=False) is not None
            for frame in state.speech_detector.score(
                pcm, round(chunk.t_start_ms * SAMPLE_RATE / 1000)
            )
        )

    def build(
        self,
        session_identity: SessionIdentity,
        chunk: TimedChunk,
        payload: StagePayload,
    ) -> DuplexUnitRequestData:
        state = self.states[session_identity]
        if state.sampling.duplex_protocol == "fc":
            return self.build_fc(session_identity, chunk, payload)
        else:
            pass
        # note (MayDomine): Each unit decides once; a stale probability would describe
        # the previous unit when this one does not compute one.
        state.speak_probability = None
        plan: PerceptionStepPlan = payload.data
        silence_unit_plan = plan.get("silence_unit_plan")
        if silence_unit_plan is not None:
            self.silence_unit_plan = silence_unit_plan
        else:
            pass
        audio_spans = [
            span for span in plan["embedding_spans"] if span["modality"] == "audio"
        ]
        if audio_spans:
            last_audio_span = audio_spans[-1]
            # One standard audio-only unit carries the unit marker plus its audio placeholder tokens.
            state.unit_audio_token_count = (
                1 + last_audio_span["token_end"] - last_audio_span["token_start"]
            )
        else:
            pass
        is_interrupted = state.is_interrupt_pending
        state.is_interrupt_pending = False
        is_reply_draining = state.drain_units_left > 0
        if (
            state.is_listen_held
            or is_reply_draining
            or (
                state.is_turn_ended
                and (state.backend_token_ids or state.injected_token_ids)
            )
        ):
            hears_user = self.chunk_hears_user(state, chunk)
        else:
            hears_user = False
        state.is_listen_held = state.is_listen_held and not hears_user
        state.drain_units_left = 0 if hears_user else max(state.drain_units_left - 1, 0)
        closing_token_ids = [
            token_id
            for token_id in (self.special.ai_spoken_slot_end, self.special.unit_end)
            if token_id is not None
        ]
        prefix = (
            []
            if state.is_prefix_pending
            else [*state.refill_token_ids, *closing_token_ids]
        )
        refill_embedding_spans = state.refill_embedding_spans
        state.refill_token_ids = []
        state.refill_embedding_spans = []
        if is_interrupted and not state.is_turn_ended:
            # note (ruoyu): Without turn_eos the model reads the stop as a pause in its own turn.
            suffix = [self.special.turn_eos]
        else:
            suffix = []
        sampling = state.sampling
        is_listen_forced = (
            is_interrupted
            or state.is_listen_held
            or state.force_listen_counter < sampling.force_listen_count
        )
        if (
            state.is_turn_ended
            and not is_reply_draining
            and not is_listen_forced
            and not hears_user
        ):
            # note (cuzmi): A result waits for a unit in which no one speaks and the model is free to answer it; otherwise the answer talks over the user or over the reply still playing, or a forced listen right after it reads as the model passing it over.
            pending_token_ids = [*state.backend_token_ids, *state.injected_token_ids]
            state.backend_token_ids = []
            state.injected_token_ids = []
        else:
            pending_token_ids = []
        instruction_update_rejection: dict[str, str | int] | None = None
        prompt_delta = 0
        if state.is_prefix_pending and state.pending_prompt_updates:
            pending_update = self.take_pending_prompt(state, chunk.t_start_ms)
        else:
            pending_update = None
        if pending_update is not None:
            assert state.committed_prompt_ids is not None
            new_prompt_ids = list(pending_update.prompt_ids)
            old_length = len(state.committed_prompt_ids)
            rebuilt_input_tokens = (
                len(new_prompt_ids)
                + (len(plan["token_ids"]) - old_length)
                + len(pending_token_ids)
            )
            max_unit0_input_tokens = self.max_unit_input_tokens(
                sampling.max_new_tokens_per_unit,
                max_req_len=state.scheduler_max_req_len,
                max_req_input_len=state.scheduler_max_req_input_len,
                speculative_reserve_tokens=state.speculative_reserve_tokens,
            )
            if rebuilt_input_tokens > max_unit0_input_tokens:
                reason = (
                    f"instructions require {rebuilt_input_tokens} input tokens, "
                    f"exceeding maximum allowed input length ({max_unit0_input_tokens} tokens)"
                )
                logger.warning(
                    f"Session {session_identity.id}: rejecting pre-unit-0 instruction update ({reason}); keeping existing instructions"
                )
                instruction_update_rejection = {
                    "reason": reason,
                    "instructions": state.committed_instructions,
                    "update_id": pending_update.update_id,
                }
                plan_token_ids = plan["token_ids"]
                plan_spans_at_zero = plan_embedding_spans(plan, 0)
            else:
                delta = len(new_prompt_ids) - old_length
                prompt_delta = delta
                plan_token_ids = [*new_prompt_ids, *plan["token_ids"][old_length:]]
                plan_spans_at_zero = [
                    EmbeddingSpan(
                        start=span.start + delta,
                        end=span.end + delta,
                        input_embeds=span.input_embeds,
                    )
                    for span in plan_embedding_spans(plan, 0)
                ]
                state.committed_prompt_ids = new_prompt_ids
                state.committed_instructions = pending_update.instructions
        else:
            plan_token_ids = plan["token_ids"]
            plan_spans_at_zero = plan_embedding_spans(plan, 0)
        own_token_ids = [*plan_token_ids, *pending_token_ids]
        if is_listen_forced:
            # note (bianyutong): A forced listen ends the unit at its first token, so no draft can be accepted.
            draft_token_ids = []
        elif pending_token_ids:
            # note (bianyutong): The draft read the silence unit alone, so a unit that reads a result does not verify it.
            draft_token_ids = []
        else:
            draft_token_ids = state.draft_token_ids[
                : sampling.max_new_tokens_per_unit - 1
            ]
        state.draft_token_ids = []
        token_ids = [*prefix, *own_token_ids, *suffix, *draft_token_ids]
        noise_unit_index = state.built_unit_count
        state.built_unit_count += 1
        return DuplexUnitRequestData(
            req=self.unit_request(payload.request_id, token_ids, sampling),
            input_ids=torch.tensor(token_ids),
            max_new_tokens=sampling.max_new_tokens_per_unit,
            stage_payload=payload,
            thinker_state=state,
            # note (0xtoward): The last <unit> in the plan is the unit's own; a system prompt ahead of it may spell one.
            unit_token_index=len(prefix)
            + max(
                index
                for index, token_id in enumerate(plan_token_ids)
                if token_id == self.special.unit
            ),
            unit_embedding_spans=[
                *refill_embedding_spans,
                *(
                    EmbeddingSpan(
                        start=span.start + len(prefix),
                        end=span.end + len(prefix),
                        input_embeds=span.input_embeds,
                    )
                    for span in plan_spans_at_zero
                ),
            ],
            is_listen_forced=is_listen_forced,
            is_interrupted=is_interrupted,
            hears_user=hears_user,
            unit_index=chunk.seq,
            noise_unit_index=noise_unit_index,
            # note (cuzmi): A cut re-feeds a unit from these ids, so the result it read stays read.
            perception_token_ids=own_token_ids,
            perception_embedding_spans=plan_spans_at_zero,
            is_turn_ended_at_start=state.is_turn_ended,
            generated_history_at_start=list(state.generated_history),
            draft_token_ids=draft_token_ids,
            instruction_update_rejection=instruction_update_rejection,
            unit_mrope_positions=self.unit_canvas_positions(
                token_ids, plan, len(prefix) + prompt_delta
            ),
        )

    def build_draft(
        self,
        session_identity: SessionIdentity,
        payload: StagePayload,
        chunk: TimedChunk,
    ) -> DuplexUnitRequestData | None:
        """The unit after chunk under silence, sampled on a copy of the session's sampler state; None when drafts are off, while the model speaks, or when the next unit cannot take a draft: no plan, a forced listen, a pending cut, or a result the next unit may read."""
        state = self.states[session_identity]
        silence_plan = self.silence_unit_plan
        sampling = state.sampling
        if sampling.duplex_protocol == "fc":
            return None
        else:
            pass
        # note (bianyutong): While the model speaks, a draft competes with the talker for forwards and shortens nothing the user hears.
        if (
            not self.is_draft_enabled
            or silence_plan is None
            or (bool(state.reply_units) and state.reply_units[-1].is_spoken)
            or state.is_interrupt_pending
            or state.is_listen_held
            or state.force_listen_counter < sampling.force_listen_count
            or state.kept_token_count is not None
            or bool(state.pending_prompt_updates)
            or (
                state.is_turn_ended
                and bool(state.backend_token_ids or state.injected_token_ids)
            )
        ):
            return None
        else:
            token_ids = [self.special.unit_end, *silence_plan["token_ids"]]
            return DuplexUnitRequestData(
                req=self.unit_request(payload.request_id, token_ids, sampling),
                input_ids=torch.tensor(token_ids),
                max_new_tokens=sampling.max_new_tokens_per_unit,
                stage_payload=payload,
                # note (bianyutong): The sampler mutates the state it samples with, so a draft samples on a copy; the lists it shares are never touched by the sampler.
                thinker_state=replace(
                    state, generated_history=list(state.generated_history)
                ),
                unit_token_index=1 + silence_plan["token_ids"].index(self.special.unit),
                is_draft=True,
                unit_index=chunk.seq + 1,
                noise_unit_index=state.built_unit_count,
                unit_embedding_spans=plan_embedding_spans(silence_plan, 1),
            )

    def keep_draft(
        self, session_identity: SessionIdentity, output_ids: list[int]
    ) -> None:
        """Keep a draft unit's tokens for the next unit to verify: the terminator that closed it is the next unit's own to decide."""
        self.states[session_identity].draft_token_ids = [
            token_id
            for token_id in output_ids
            if token_id not in self.special.chunk_terminators
        ]

    def unit_request(
        self,
        request_id: str,
        token_ids: list[int],
        sampling: MiniCPMODuplexSampling,
        *,
        max_new_tokens: int | None = None,
        stop_token_ids: frozenset[int] | None = None,
    ) -> Req:
        """The native request of one unit, sampled by the duplex sampler up to the unit's token budget."""
        sampling_params = SamplingParams(
            max_new_tokens=(
                sampling.max_new_tokens_per_unit
                if max_new_tokens is None
                else max_new_tokens
            ),
            temperature=1.0,
            top_p=1.0,
            top_k=-1,
            repetition_penalty=1.0,
            stop_token_ids=set(
                self.special.chunk_terminators
                if stop_token_ids is None
                else stop_token_ids
            ),
            no_stop_trim=True,
            skip_special_tokens=False,
        )
        sampling_params.normalize(self.tokenizer)
        request = Req(
            request_id,
            "",
            array("q", token_ids),
            sampling_params,
            vocab_size=self.vocab_size,
        )
        request.tokenizer = self.tokenizer
        request.return_hidden_states = True
        return request

    def plan_history_cut(
        self,
        session_identity: SessionIdentity,
        request_data: DuplexUnitRequestData,
        history_length: int,
        history_capacity: int,
    ) -> HistoryCut | None:
        """The checkpoint's StreamDecoder.enforce_window: past the high watermark, the oldest units go until the low one.

        It also cuts early when the next unit would not fit in the context.
        """
        window = self.window
        # note (bianyutong): The draft uses only the space left after the real input and its full output budget, so it never forces a cut.
        draft_token_count = len(request_data.draft_token_ids)
        # note (0xtoward): The checkpoint checks its cache length after </unit>, which here comes with the next unit, so that length is the next <unit>'s position.
        next_unit_start = history_length + request_data.unit_token_index
        fitting_start = (
            history_capacity + draft_token_count + request_data.unit_token_index
        )
        if window.sliding_window_mode == "off" or (
            next_unit_start <= window.basic_window_high_tokens
            and next_unit_start <= fitting_start
        ):
            cut = None
        else:
            state = self.states[session_identity]
            cut = state.drop_units(
                range(len(state.unit_starts)),
                next_unit_start,
                min(window.basic_window_low_tokens, fitting_start),
            )
        retained_history_length = history_length - (cut.length if cut else 0)
        if retained_history_length > history_capacity:
            self.drop_draft(request_data)
        else:
            pass
        return cut

    def drop_draft(self, request_data: DuplexUnitRequestData) -> int:
        """Take the draft tokens off the unit's prompt, native ids included; returns how many went, for the capacity check."""
        request = request_data.req
        removed_token_count = len(request_data.draft_token_ids)
        if removed_token_count:
            request_data.draft_token_ids = []
            # note (bianyutong): A native session request aliases its unpadded ids to its origin ids.
            assert request.origin_input_ids_unpadded is request.origin_input_ids
            del request.origin_input_ids[-removed_token_count:]
            request.refresh_fill_ids()
            request_data.input_ids = request_data.input_ids[:-removed_token_count]
        else:
            pass
        return removed_token_count

    def cuts_hybrid_history_in_place(self) -> bool:
        """The hybrid thinker cuts KV only by default; window.cut_strategy replay releases and re-prefills instead."""
        return self.window.cut_strategy == "kv_only"

    def shift_key_positions(
        self, keys: torch.Tensor, distances: torch.Tensor
    ) -> torch.Tensor:
        assert (
            self.rotary_embedding is not None
        ), "the thinker window shifts retained keys with the backbone's neox RoPE"
        rotary_dim = self.rotary_embedding.rotary_dim
        cosine, sine = (
            self.rotary_embedding.cos_sin_cache[distances]
            .to(torch.float32)
            .unsqueeze(1)
            .chunk(2, dim=-1)
        )
        rotating, passed = keys[..., :rotary_dim], keys[..., rotary_dim:]
        first_half, second_half = rotating.to(torch.float32).chunk(2, dim=-1)
        shifted = torch.cat(
            (
                first_half * cosine + second_half * sine,
                second_half * cosine - first_half * sine,
            ),
            dim=-1,
        ).to(keys.dtype)
        if passed.shape[-1]:
            return torch.cat((shifted, passed), dim=-1)
        else:
            return shifted

    def result(
        self, session_identity: SessionIdentity, data: DuplexUnitRequestData
    ) -> StagePayload:
        state = self.states[session_identity]
        if state.sampling.duplex_protocol == "fc":
            return self.fc_result(session_identity, data)
        else:
            pass
        state.is_prefix_pending = False
        state.unit_starts.append(data.session_history_length + data.unit_token_index)
        if data.is_interrupted:
            # note (ruoyu): Without the ended turn, the next sampled listen is rewritten into speech and the stopped reply resumes.
            state.is_turn_ended = True
        else:
            pass
        output_token_ids = [int(token_id) for token_id in data.output_ids]
        is_spoken, tasks = self.split_delegates(state, data.generated_unit_ids)
        for task in tasks:
            logger.info(
                f"Session {session_identity.id} unit {data.unit_index} delegates {task!r}"
            )
        ends_own_turn = not data.is_interrupted and (
            self.special.turn_eos in output_token_ids
            or any(ends_turn for _, _, ends_turn in data.talker_conditions)
        )
        is_turn_ending = data.is_interrupted or ends_own_turn
        if ends_own_turn:
            state.drain_units_left = MAX_DRAIN_UNITS
            state.speech_detector.reset()
        else:
            pass
        if data.generated_unit_ids and data.is_turn_ended_at_start:
            # note (ruoyu): A new reply begins here, so the reply before it can no longer be cut.
            state.reply_units = []
            state.is_latest_reply_ended = False
        else:
            pass
        if data.generated_unit_ids or state.reply_units:
            state.reply_units.append(
                ReplyUnit(
                    unit_index=data.unit_index,
                    is_spoken=bool(data.generated_unit_ids),
                    # note (ruoyu): The native request's prompt is the retained turns plus this unit's ids, so dropping the unit's output keeps exactly that many tokens.
                    kept_token_count=len(data.req.origin_input_ids),
                    perception_token_ids=data.perception_token_ids,
                    perception_embedding_spans=data.perception_embedding_spans,
                    is_turn_ended_at_start=data.is_turn_ended_at_start,
                    generated_history_at_start=data.generated_history_at_start,
                )
            )
            if data.generated_unit_ids:
                state.units_since_last_spoken = 0
            elif state.units_since_last_spoken < TRUNCATE_WINDOW_UNITS:
                state.units_since_last_spoken += 1
            else:
                state.reply_units = []
                state.is_latest_reply_ended = False
        else:
            pass
        if is_turn_ending and state.reply_units:
            # note (ruoyu): A reply the model ended on hearing the user is cut by a truncate like a stopped one.
            state.is_latest_reply_ended = True
        else:
            pass
        result_payload: dict[str, object] = dict(
            # note (cuzmi): The talker conditions pair one to one, in order, with the generated ids.
            talker_conditions=list(compress(data.talker_conditions, is_spoken)),
            text=self.tokenizer.decode(
                list(compress(data.generated_unit_ids, is_spoken)),
                skip_special_tokens=True,
            ),
            is_listen=bool(
                output_token_ids and output_token_ids[0] == self.special.listen
            ),
            end_of_turn=is_turn_ending,
            is_interrupted=data.is_interrupted,
            hears_user=data.hears_user,
            delegates=tasks,
        )
        if data.instruction_update_rejection is not None:
            result_payload["instruction_update_rejection"] = (
                data.instruction_update_rejection
            )
        else:
            pass
        if state.speak_probability is not None:
            # note (MayDomine): Reported when binary or log_prob computed it, so a
            # threshold can be swept offline; absent on the untouched legacy path.
            # The speech stage forwards it through the voice chunk to the
            # realtime UnitDecision event (sglang.unit.decision) in recordings.
            result_payload["speak_probability"] = state.speak_probability
        else:
            pass
        data.stage_payload.data = result_payload
        return data.stage_payload

    def fc_event_token_ids(self, state: MiniCPMOThinkerSessionState) -> list[int]:
        """Render one unit's input_event slot from the tool results received since the last unit."""
        fc = self.special.fc
        assert fc is not None, "the FC protocol needs the FC special tokens"
        events = state.fc_pending_events
        state.fc_pending_events = []
        if not events:
            return []
        else:
            pass
        token_ids = [fc.input_event_slot_start]
        for event in events:
            call_id = str(event["call_id"])
            content = str(event["content"])
            token_ids.extend([fc.tool_response_event_start, fc.tool_call_id_start])
            token_ids.extend(
                self.tokenizer.encode(
                    call_id, add_special_tokens=False, split_special_tokens=True
                )
            )
            token_ids.append(fc.tool_call_id_end)
            token_ids.append(fc.tool_response_start)
            token_ids.extend(
                self.tokenizer.encode(
                    content, add_special_tokens=False, split_special_tokens=True
                )
            )
            token_ids.extend([fc.tool_response_end, fc.tool_response_event_end])
        token_ids.append(fc.input_event_slot_end)
        return token_ids

    def build_fc(
        self,
        session_identity: SessionIdentity,
        chunk: TimedChunk,
        payload: StagePayload,
    ) -> DuplexUnitRequestData:
        state = self.states[session_identity]
        fc = self.special.fc
        assert fc is not None, "the FC protocol needs the FC special tokens"
        assert self.special.ai_spoken_slot_start is not None
        assert self.special.ai_spoken_slot_end is not None
        plan: PerceptionStepPlan = payload.data
        state.fc_phase = "spoken"
        state.fc_close_queue = []
        state.fc_spoken_count = 0
        state.fc_non_spoken_count = 0
        state.fc_is_speaking = False
        state.fc_turn_eos = False
        state.fc_spoken_ids = []
        state.fc_non_spoken_ids = []
        state.fc_step_kind = ""
        state.speak_probability = None
        is_interrupted = state.is_interrupt_pending
        state.is_interrupt_pending = False
        if state.is_listen_held:
            hears_user = self.chunk_hears_user(state, chunk)
        else:
            hears_user = False
        state.is_listen_held = state.is_listen_held and not hears_user
        plan_token_ids = list(plan["token_ids"])
        event_token_ids = self.fc_event_token_ids(state)
        own_token_ids = [
            *plan_token_ids,
            *event_token_ids,
            self.special.ai_spoken_slot_start,
        ]
        refill_token_ids = state.refill_token_ids
        refill_embedding_spans = state.refill_embedding_spans
        state.refill_token_ids = []
        state.refill_embedding_spans = []
        prefix = (
            []
            if state.is_prefix_pending
            else [*refill_token_ids, self.special.unit_end]
        )
        token_ids = [*prefix, *own_token_ids]
        sampling = state.sampling
        # note (MayDomine): With force_listen_count, the first spoken slots force a
        # listen while no turn is open; the sampler ignores the flag once a turn is open.
        # After a client stop, silence keeps the listen hold until the user speaks,
        # matching the chat protocol, so the model cannot reopen a turn on its own.
        is_listen_forced = (
            is_interrupted
            or state.is_listen_held
            or state.force_listen_counter < sampling.force_listen_count
        )
        max_new_tokens = (
            sampling.max_new_tokens_per_unit
            + max(
                sampling.non_spoken_budget_while_listening,
                sampling.non_spoken_budget_while_speaking,
            )
            + 8
        )
        unit_token_index = len(prefix) + max(
            index
            for index, token_id in enumerate(plan_token_ids)
            if token_id == self.special.unit
        )
        noise_unit_index = state.built_unit_count
        state.built_unit_count += 1
        return DuplexUnitRequestData(
            req=self.unit_request(
                payload.request_id,
                token_ids,
                sampling,
                max_new_tokens=max_new_tokens,
                stop_token_ids=frozenset({fc.ai_non_spoken_slot_end}),
            ),
            input_ids=torch.tensor(token_ids),
            max_new_tokens=max_new_tokens,
            stage_payload=payload,
            thinker_state=state,
            unit_token_index=unit_token_index,
            unit_embedding_spans=[
                *refill_embedding_spans,
                *plan_embedding_spans(plan, len(prefix)),
            ],
            is_listen_forced=is_listen_forced,
            is_interrupted=is_interrupted,
            hears_user=hears_user,
            unit_index=chunk.seq,
            noise_unit_index=noise_unit_index,
            perception_token_ids=own_token_ids,
            perception_embedding_spans=plan_embedding_spans(plan, 0),
            is_turn_ended_at_start=state.is_turn_ended,
            generated_history_at_start=list(state.generated_history),
            draft_token_ids=[],
            unit_mrope_positions=self.unit_canvas_positions(
                token_ids, plan, len(prefix)
            ),
        )

    def coerce_fc_argument(
        self,
        tools: list[dict[str, object]],
        name: str,
        key: str,
        raw: str,
    ) -> object:
        schema: dict[str, object] = {}
        for tool in tools:
            function = tool.get("function") if isinstance(tool, dict) else None
            target = function if isinstance(function, dict) else tool
            if isinstance(target, dict) and target.get("name") == name:
                parameters = target.get("parameters") or {}
                schema = (parameters.get("properties") or {}).get(key) or {}
                break
            else:
                pass
        else:
            schema = {}
        kind = schema.get("type")
        if isinstance(kind, list):
            kind = next((item for item in kind if item != "null"), None)
        else:
            pass
        if kind == "integer":
            try:
                return int(raw.strip())
            except ValueError:
                try:
                    return int(float(raw.strip()))
                except ValueError:
                    return raw
        elif kind == "number":
            try:
                return float(raw.strip())
            except ValueError:
                return raw
        elif kind == "boolean":
            return raw.strip().lower() in ("true", "1")
        elif kind in ("array", "object"):
            try:
                return json.loads(raw)
            except ValueError:
                return raw
        elif kind == "string":
            return raw
        else:
            stripped = raw.strip()
            if stripped[:1] in ("{", "[") or stripped in ("true", "false", "null"):
                try:
                    return json.loads(stripped)
                except ValueError:
                    return raw
            else:
                return raw

    def strip_fc_argument_newlines(self, raw_value: str) -> str:
        """Remove one formatting newline at each end of a generated parameter value."""
        if raw_value.startswith("\n"):
            raw_value = raw_value[1:]
        else:
            pass
        if raw_value.endswith("\n"):
            raw_value = raw_value[:-1]
        else:
            pass
        return raw_value

    def coerce_fc_arguments(
        self,
        tools: list[dict[str, object]],
        function_name: str,
        raw_arguments: dict[str, str],
    ) -> dict[str, object]:
        arguments: dict[str, object] = {}
        for argument_name, raw_value in raw_arguments.items():
            arguments[argument_name] = self.coerce_fc_argument(
                tools, function_name, argument_name, raw_value
            )
        return arguments

    def parse_fc_xml_functions(self, block: str) -> list[ElementTree.Element]:
        """Parse the function elements of a MiniCPM4 XML tool-call block, tolerating text around them."""
        try:
            root = ElementTree.fromstring(f"<root>{block}</root>")
        except ElementTree.ParseError:
            functions: list[ElementTree.Element] = []
            for match in re.finditer(
                r"<function\b[^>]*>.*?</function\s*>", block, re.S
            ):
                try:
                    functions.append(ElementTree.fromstring(match.group(0)))
                except ElementTree.ParseError:
                    continue
                else:
                    pass
            return functions
        else:
            return list(root.iter("function"))

    def parse_fc_tool_calls_xml(
        self, block: str, tools: list[dict[str, object]]
    ) -> list[tuple[str, dict[str, object]]]:
        """Parse MiniCPM4 XML function calls: function name attributes with param name attributes."""
        calls: list[tuple[str, dict[str, object]]] = []
        for function in self.parse_fc_xml_functions(block):
            function_name = function.get("name")
            if function_name is None:
                continue
            else:
                pass
            function_name = function_name.strip()
            if not function_name:
                continue
            else:
                pass
            raw_arguments: dict[str, str] = {}
            for parameter in function.findall("param"):
                argument_name = parameter.get("name")
                if argument_name is None:
                    continue
                else:
                    pass
                argument_name = argument_name.strip()
                if not argument_name:
                    continue
                else:
                    pass
                raw_value = "".join(parameter.itertext())
                raw_arguments[argument_name] = self.strip_fc_argument_newlines(
                    raw_value
                )
            calls.append(
                (
                    function_name,
                    self.coerce_fc_arguments(tools, function_name, raw_arguments),
                )
            )
        return calls

    def parse_fc_tool_calls_legacy(
        self, block: str, tools: list[dict[str, object]]
    ) -> list[tuple[str, dict[str, object]]]:
        """Parse the legacy Qwen-style function= and parameter= tags."""
        calls: list[tuple[str, dict[str, object]]] = []
        name_matches = list(re.finditer(r"<function=([^>\s<]+)>?", block))
        for index, name_match in enumerate(name_matches):
            if index + 1 < len(name_matches):
                function_block_end = name_matches[index + 1].start()
            else:
                function_block_end = len(block)
            function_block = block[name_match.end() : function_block_end]
            function_name = name_match.group(1).strip()
            raw_arguments: dict[str, str] = {}
            for parameter in re.finditer(
                r"<parameter=([^>]+)>(.*?)(?=</parameter>)", function_block, re.S
            ):
                argument_name = parameter.group(1).strip()
                raw_arguments[argument_name] = self.strip_fc_argument_newlines(
                    parameter.group(2)
                )
            calls.append(
                (
                    function_name,
                    self.coerce_fc_arguments(tools, function_name, raw_arguments),
                )
            )
        return calls

    def parse_fc_tool_call_block(
        self, block: str, tools: list[dict[str, object]]
    ) -> list[tuple[str, dict[str, object]]]:
        """Parse one tool_call block in the MiniCPM4 XML format, falling back to the legacy Qwen style."""
        stripped = block.strip()
        if stripped.startswith("<tool_call>"):
            stripped = stripped[len("<tool_call>") :]
        else:
            pass
        if stripped.endswith("</tool_call>"):
            stripped = stripped[: -len("</tool_call>")]
        else:
            pass
        stripped = stripped.strip()
        xml_calls = self.parse_fc_tool_calls_xml(stripped, tools)
        if xml_calls:
            return xml_calls
        elif "<function=" in stripped:
            return self.parse_fc_tool_calls_legacy(stripped, tools)
        else:
            return []

    def parse_fc_tool_calls(
        self, session_identity: SessionIdentity, state: MiniCPMOThinkerSessionState
    ) -> list[dict[str, object]]:
        fc = self.special.fc
        assert fc is not None, "the FC protocol needs the FC special tokens"
        calls: list[dict[str, object]] = []
        special_ids = self.special.protocol_token_ids()
        for token_id in state.fc_non_spoken_ids:
            if state.fc_in_tool_call and token_id == fc.non_spoken_abort:
                # note (0xtoward): An aborted block is not a call; drop it so the next
                # unit cannot extend the stale buffer into a new call.
                state.fc_in_tool_call = False
                state.fc_tool_call_buf = []
                continue
            elif state.fc_in_tool_call and token_id == fc.non_spoken_budget_reached:
                # A tool call may span several units: the non-spoken budget can end
                # this unit mid-call and the next unit continues the same block.
                continue
            else:
                pass
            if not state.fc_in_tool_call:
                if token_id == fc.tool_call_start:
                    state.fc_in_tool_call = True
                    state.fc_tool_call_buf = []
                else:
                    pass
            elif token_id == fc.tool_call_end:
                text = self.tokenizer.decode(
                    state.fc_tool_call_buf, skip_special_tokens=False
                )
                state.fc_in_tool_call = False
                state.fc_tool_call_buf = []
                for name, arguments in self.parse_fc_tool_call_block(
                    text, state.fc_tools
                ):
                    call_id = f"{session_identity.id}-fc-call-{state.fc_call_serial}"
                    state.fc_call_serial += 1
                    calls.append(
                        {"call_id": call_id, "name": name, "arguments": arguments}
                    )
            elif token_id in special_ids:
                continue
            else:
                state.fc_tool_call_buf.append(token_id)
        return calls

    def fc_result(
        self, session_identity: SessionIdentity, data: DuplexUnitRequestData
    ) -> StagePayload:
        state = self.states[session_identity]
        state.is_prefix_pending = False
        state.unit_starts.append(data.session_history_length + data.unit_token_index)
        tool_calls = self.parse_fc_tool_calls(session_identity, state)
        text = self.tokenizer.decode(data.generated_unit_ids, skip_special_tokens=True)
        first_spoken_token_id = state.fc_spoken_ids[0] if state.fc_spoken_ids else None
        if first_spoken_token_id == self.special.listen:
            is_listen: bool | None = True
        elif first_spoken_token_id in (
            self.special.turn_eos,
            self.special.chunk_eos,
            None,
        ) or (not data.generated_unit_ids and state.fc_turn_eos):
            # An empty turn end chose no spoken content, so the unit named neither listen nor speak.
            is_listen = None
        else:
            is_listen = False
        is_turn_ending = state.fc_turn_eos or data.is_interrupted
        # note (MayDomine): Match commit_candidate_token: turn_eos ends the turn,
        # ordinary spoken tokens reopen it, and a listen-only unit leaves it as it was.
        if is_turn_ending:
            state.is_turn_ended = True
        elif any(
            token_id not in self.special.chunk_terminators
            for token_id in state.fc_spoken_ids
        ):
            state.is_turn_ended = False
        else:
            pass
        if data.generated_unit_ids and data.is_turn_ended_at_start:
            # note (0xtoward): A new FC reply begins here; the previous one can no
            # longer be cut.
            state.reply_units = []
            state.is_latest_reply_ended = False
        else:
            pass
        if data.generated_unit_ids or state.reply_units:
            state.reply_units.append(
                ReplyUnit(
                    unit_index=data.unit_index,
                    is_spoken=bool(data.generated_unit_ids),
                    kept_token_count=len(data.req.origin_input_ids),
                    perception_token_ids=data.perception_token_ids,
                    perception_embedding_spans=data.perception_embedding_spans,
                    is_turn_ended_at_start=data.is_turn_ended_at_start,
                    generated_history_at_start=data.generated_history_at_start,
                )
            )
            if data.generated_unit_ids:
                state.units_since_last_spoken = 0
            elif state.units_since_last_spoken < TRUNCATE_WINDOW_UNITS:
                state.units_since_last_spoken += 1
            else:
                state.reply_units = []
                state.is_latest_reply_ended = False
        else:
            pass
        if is_turn_ending and state.reply_units:
            state.is_latest_reply_ended = True
        else:
            pass
        data.stage_payload.data = dict(
            talker_conditions=list(data.talker_conditions),
            text=text,
            is_listen=is_listen,
            end_of_turn=is_turn_ending,
            is_interrupted=data.is_interrupted,
            hears_user=data.hears_user,
            delegates=[],
            tool_calls=tool_calls,
        )
        if data.instruction_update_rejection is not None:
            data.stage_payload.data["instruction_update_rejection"] = (
                data.instruction_update_rejection
            )
        else:
            pass
        if state.speak_probability is not None:
            data.stage_payload.data["speak_probability"] = state.speak_probability
        else:
            pass
        return data.stage_payload

    def split_delegates(
        self, state: MiniCPMOThinkerSessionState, generated_unit_ids: list[int]
    ) -> tuple[list[bool], list[str]]:
        """Whether each of a unit's generated ids is speech, and the task of each delegate span the unit closes; a span is never spoken, and it may open and close in different units."""
        delegate_tokens = self.special.delegate_tokens
        if delegate_tokens is None:
            return [True] * len(generated_unit_ids), []
        else:
            is_spoken: list[bool] = []
            tasks: list[str] = []
            for token_id in generated_unit_ids:
                if token_id == delegate_tokens.delegate_start:
                    if state.delegate_task_ids is None:
                        state.delegate_task_ids = []
                    else:
                        state.is_delegate_malformed = True
                    is_spoken.append(False)
                elif state.delegate_task_ids is not None and token_id in (
                    delegate_tokens.delegate_end,
                    self.special.turn_eos,
                ):
                    task = self.tokenizer.decode(
                        state.delegate_task_ids, skip_special_tokens=True
                    ).strip()
                    if task and not state.is_delegate_malformed:
                        tasks.append(task)
                    else:
                        pass
                    state.delegate_task_ids = None
                    state.is_delegate_malformed = False
                    # note (cuzmi): The checkpoint may close a task with turn_eos instead of its end token, and the turn still ends there.
                    is_spoken.append(token_id == self.special.turn_eos)
                elif state.delegate_task_ids is not None:
                    state.delegate_task_ids.append(token_id)
                    is_spoken.append(False)
                else:
                    is_spoken.append(token_id != delegate_tokens.delegate_end)
            return is_spoken, tasks


@dataclass(frozen=True, kw_only=True)
class KeptReply:
    """A reply a client stop or truncate cuts: its turn, and the last unit it keeps, the last one the client received or the last one it played, whichever is earlier."""

    turn: int | None
    keep_through_unit: int


@dataclass(frozen=True, kw_only=True)
class DeliveredUnit:
    """A unit whose output the client received, and where its audio ends in the reply's audio."""

    unit_index: int
    audio_end_ms: float
    is_partial: bool = False


@dataclass(kw_only=True)
class Reply:
    """The latest reply: its ids and turn, what the client received of it, and the unit a stop or a truncate keeps it through."""

    response_id: str
    item_id: str
    turn: int | None
    text: str = ""
    has_audio: bool = False
    audio_samples: int = 0
    is_open: bool = True
    is_cancelled: bool = False
    call_count: int = 0
    delivered_units: list[DeliveredUnit] = field(default_factory=list)
    keep_through_unit: int | None = None
    completed_input_unit_index: int | None = None

    @property
    def last_delivered_unit(self) -> int:
        latest = self.delivered_units[-1]
        if latest.is_partial:
            return self.played_through_unit(latest.audio_end_ms)
        else:
            return latest.unit_index

    def played_through_unit(self, audio_end_ms: float) -> int:
        """The last delivered unit whose audio had fully ended at audio_end_ms, so a position inside a unit rounds down; the unit before the first one when none had."""
        played_unit_indices = [
            unit.unit_index
            for unit in self.delivered_units
            if not unit.is_partial and unit.audio_end_ms <= audio_end_ms
        ]
        if played_unit_indices:
            return played_unit_indices[-1]
        else:
            return self.delivered_units[0].unit_index - 1


class OutputConverter:
    def __init__(self) -> None:
        self.reply: Reply | None = None
        self.serial: int = 0
        self.call_serial: int = 0
        self.unanswered_call_ids: set[str] = set()
        self.tail_cap_reached = False

    def cancel(self) -> KeptReply | None:
        """Mark the open reply cancelled and keep it through the last unit the client received; None when no reply is open or it is already cancelled."""
        reply = self.reply
        if reply is None or not reply.is_open or reply.is_cancelled:
            return None
        else:
            reply.is_cancelled = True
            reply.keep_through_unit = reply.last_delivered_unit
            return KeptReply(turn=reply.turn, keep_through_unit=reply.keep_through_unit)

    def truncate(self, item_id: str, audio_end_ms: float) -> KeptReply | None:
        """Keep the latest reply, when item_id names it and the client stopped it or the model ended it, through the last unit the client had played at audio_end_ms, never past a unit it received or a unit already kept; None when the position does not move back."""
        reply = self.reply
        if (
            reply is None
            or reply.item_id != item_id
            or (reply.is_open and not reply.is_cancelled)
        ):
            # note (luojiaxuan): Only the latest reply's units are still in reach of a cut, and an open reply the client has not stopped goes on past any cut.
            return None
        else:
            keep_through_unit = reply.played_through_unit(audio_end_ms)
            if (
                reply.keep_through_unit is not None
                and keep_through_unit >= reply.keep_through_unit
            ):
                return None
            else:
                reply.keep_through_unit = keep_through_unit
                return KeptReply(turn=reply.turn, keep_through_unit=keep_through_unit)

    def finish(
        self,
        is_speech_cut: bool,
        *,
        input_unit_index: int,
        is_input_end: bool = False,
    ) -> list[OutputEvent]:
        """End the open response: cancelled when the client stopped it, incomplete when the talker's budget cut its speech."""
        reply = self.reply
        if reply is None or not reply.is_open:
            return []
        else:
            if reply.is_cancelled:
                status: ResponseStatus = "cancelled"
                reason = "interrupted"
            elif self.tail_cap_reached:
                status = "incomplete"
                reason = "max_output_tokens"
            elif is_speech_cut:
                status = "incomplete"
                reason = "input_end" if is_input_end else "max_output_tokens"
            else:
                status = "completed"
                reason = "stop"
            events: list[OutputEvent] = [
                TextFinished(reply.response_id, reply.item_id, reply.text)
            ]
            if reply.has_audio:
                events.append(AudioFinished(reply.response_id, reply.item_id))
            else:
                pass
            events.append(
                ResponseFinished(
                    reply.response_id,
                    reply.item_id,
                    reply.text,
                    reply.has_audio,
                    status,
                    reason,
                )
            )
            reply.is_open = False
            reply.completed_input_unit_index = input_unit_index
            return events

    def __call__(self, output: OutputChunk) -> list[OutputEvent]:
        value = output.payload
        reply = self.reply
        events: list[OutputEvent] = []
        is_partial = value.get("is_partial_unit", False)
        if (
            reply is not None
            and reply.is_open
            and reply.is_cancelled
            and output.turn == reply.turn
        ):
            # note (ruoyu): The client stopped this reply, so what the pipeline still produces for its turn is not played.
            pass
        elif (
            value["text"]
            or value["pcm"]
            or value["delegates"]
            or value.get("tool_calls")
        ):
            # note (cuzmi): A unit that only hands off a task still reached the client, so a stop keeps it in the history the task's result answers.
            if reply is None or not reply.is_open:
                response_id = f"{output.session_identity.id}-response-{self.serial}"
                reply = Reply(
                    response_id=response_id,
                    item_id=response_id + "-message",
                    turn=output.turn,
                )
                self.reply = reply
                self.serial += 1
                events.append(ResponseStarted(response_id))
            else:
                pass
            reply.audio_samples += len(value["pcm"]) // PCM16_BYTES_PER_SAMPLE
            delivered_unit = DeliveredUnit(
                unit_index=output.input_seq,
                audio_end_ms=samples_to_ms(reply.audio_samples, OUTPUT_SAMPLE_RATE),
                is_partial=is_partial,
            )
            if (
                reply.delivered_units
                and reply.delivered_units[-1].unit_index == output.input_seq
            ):
                # note (ruoyu): A unit vocoded in several chunks ends where its last chunk ends, so a position between its chunks still rounds down to the unit before it.
                reply.delivered_units[-1] = delivered_unit
            else:
                reply.delivered_units.append(delivered_unit)
            if value["text"]:
                reply.text += value["text"]
                events.append(
                    TextDelta(reply.response_id, reply.item_id, value["text"])
                )
            else:
                pass
            if value["pcm"]:
                reply.has_audio = True
                events.append(
                    AudioDelta(reply.response_id, reply.item_id, value["pcm"])
                )
            else:
                pass
            for task in value["delegates"]:
                reply.call_count += 1
                call_id = f"{output.session_identity.id}-call-{self.call_serial}"
                self.call_serial += 1
                self.unanswered_call_ids.add(call_id)
                events.append(
                    FunctionCallFinished(
                        reply.response_id,
                        item_id=f"{reply.response_id}-function-call-{reply.call_count}",
                        # note (cuzmi): The message is the response's first output item and its calls follow it.
                        output_index=reply.call_count,
                        call_id=call_id,
                        name=DELEGATE_FUNCTION_NAME,
                        arguments=json.dumps({"task": task}),
                    )
                )
            for call in value.get("tool_calls") or []:
                reply.call_count += 1
                call_id = call["call_id"]
                self.unanswered_call_ids.add(call_id)
                events.append(
                    FunctionCallFinished(
                        reply.response_id,
                        item_id=f"{reply.response_id}-function-call-{reply.call_count}",
                        output_index=reply.call_count,
                        call_id=call_id,
                        name=call["name"],
                        arguments=json.dumps(call["arguments"], ensure_ascii=False),
                    )
                )
        elif (
            reply is not None
            and reply.is_open
            and reply.delivered_units
            and reply.delivered_units[-1].unit_index == output.input_seq
            and reply.delivered_units[-1].is_partial
            and not is_partial
        ):
            reply.delivered_units[-1] = replace(
                reply.delivered_units[-1], is_partial=False
            )
        else:
            pass
        if value.get("speak_probability") is not None:
            # note (MayDomine): Report the unit's decision probability as its own event, so a threshold can be swept from a recording whether or not the unit spoke.
            events.append(
                UnitDecision(
                    float(value["speak_probability"]),
                    is_listen=value.get("is_listen"),
                    end_of_turn=value.get("end_of_turn"),
                )
            )
        else:
            pass
        if value["end_of_turn"] or output.eos:
            events.extend(
                self.finish(
                    value["is_speech_cut"],
                    input_unit_index=output.input_seq,
                    is_input_end=output.eos,
                )
            )
        else:
            pass
        rejection = value.get("instruction_update_rejection")
        if not is_partial and isinstance(rejection, dict):
            raw_update_id = rejection.get("update_id", 0)
            rejected_update_id = (
                raw_update_id
                if isinstance(raw_update_id, int)
                and not isinstance(raw_update_id, bool)
                else 0
            )
            events.append(
                InstructionUpdateRejected(
                    message=str(rejection["reason"]),
                    instructions=str(rejection["instructions"]),
                    rejected_update_id=rejected_update_id,
                )
            )
        else:
            pass
        return events


class RealtimeAdapter(CoordinatorAdapter):
    """The coordinator adapter with the client stop, the client truncate, hot instruction updates, mid-session text injection, and the client's answers to the calls of a native duplex reply."""

    output_converter: OutputConverter
    has_pending_injection: bool = False
    current_instructions: str = DEFAULT_INSTRUCTIONS
    instruction_update_serial: int = 0
    latest_instruction_update_id: int = 0
    barge_in_detector: BargeInDetector | None = None

    async def open(
        self, session_id: str, config: SessionConfiguration, emit: OutputSink
    ) -> None:
        self.has_pending_injection = False
        self.current_instructions = config.get("instructions") or DEFAULT_INSTRUCTIONS
        self.instruction_update_serial = 0
        self.latest_instruction_update_id = 0
        await super().open(session_id, config, emit)

    async def process(self, unit: Unit) -> int:
        detector = self.barge_in_detector
        if detector is not None and unit.real_samples > 0 and not unit.eos:
            reply = self.output_converter.reply
            if reply is not None and reply.is_open and not reply.is_cancelled:
                if detector.hears_user(unit.pcm, unit.start_sample):
                    detector.reset()
                    await self.cancel()
                else:
                    pass
            else:
                detector.reset()
        else:
            pass
        return await super().process(unit)

    async def update_at_input(
        self, config: SessionConfiguration, accepted_samples: int
    ) -> None:
        """Replace the session's system instructions from the first unit containing input received after this update."""
        assert self.session_identity is not None
        instructions = config.get("instructions") or DEFAULT_INSTRUCTIONS
        if instructions != self.current_instructions:
            apply_from_ms = samples_to_ms(accepted_samples, SAMPLE_RATE)
            update_id = self.instruction_update_serial + 1
            self.instruction_update_serial = update_id
            try:
                await self.client.control_session(
                    self.session_identity,
                    TimedChunk(
                        CONTROL,
                        0,
                        0,
                        0,
                        {
                            "type": CONFIGURE,
                            "instructions": instructions,
                            APPLY_FROM_MS: apply_from_ms,
                            UPDATE_ID: update_id,
                        },
                        format=SESSION_CONTROL,
                    ),
                    stages=[THINKER_STAGE],
                )
            except SessionControlRejectedError as exc:
                raise ProtocolError(
                    "invalid_request", str(exc), "session.instructions"
                ) from exc
            self.current_instructions = instructions
            self.latest_instruction_update_id = update_id
        else:
            pass

    def restore_instructions(
        self, instructions: str, *, rejected_update_id: int
    ) -> bool:
        """Restore tracked instructions only when the rejected update ID matches the latest update."""
        if (
            rejected_update_id > 0
            and self.latest_instruction_update_id == rejected_update_id
        ):
            self.current_instructions = instructions
            self.latest_instruction_update_id = 0
            return True
        else:
            return False

    async def finish_tail(self, last_unit: Unit, max_tail_units: int) -> None:
        """Feed bounded silence so the reply can end without more client audio."""
        assert self.input_sample_rate_hz is not None
        next_unit_index = last_unit.index + (1 if last_unit.real_samples else 0)
        last_input_unit_index = (
            last_unit.index
            if last_unit.real_samples or last_unit.images
            else last_unit.index - 1
        )
        start_sample = (
            last_unit.start_sample + len(last_unit.pcm) // PCM16_BYTES_PER_SAMPLE
        )
        reply = self.output_converter.reply
        for tail_unit_index in range(max_tail_units):
            if reply is not None and (
                (
                    reply.is_open
                    and reply.is_cancelled
                    and reply.last_delivered_unit >= last_input_unit_index
                )
                or (
                    not reply.is_open
                    and reply.completed_input_unit_index is not None
                    and reply.completed_input_unit_index >= last_input_unit_index
                )
            ):
                break
            else:
                pass
            await super().process(
                Unit(
                    index=next_unit_index,
                    start_sample=start_sample,
                    pcm=b"\0" * (UNIT_SAMPLES * PCM16_BYTES_PER_SAMPLE),
                    real_samples=UNIT_SAMPLES,
                    output_modalities=last_unit.output_modalities,
                    images=(
                        last_unit.images
                        if tail_unit_index == 0 and not last_unit.real_samples
                        else ()
                    ),
                )
            )
            next_unit_index += 1
            start_sample += UNIT_SAMPLES
            reply = self.output_converter.reply
        self.output_converter.tail_cap_reached = (
            reply is None
            or reply.completed_input_unit_index is None
            or reply.completed_input_unit_index < last_input_unit_index
        )
        try:
            await super().process(
                Unit(
                    index=next_unit_index,
                    start_sample=start_sample,
                    pcm=b"",
                    real_samples=0,
                    eos=True,
                    output_modalities=last_unit.output_modalities,
                )
            )
        finally:
            self.output_converter.tail_cap_reached = False

    async def cancel(self) -> None:
        """Interrupt the open reply's turn: the turn's later audio is dropped, and the thinker forgets the units the client did not receive, then listens until the user speaks again."""
        assert self.session_identity is not None
        kept_reply = self.output_converter.cancel()
        if kept_reply is None:
            if self.has_pending_injection:
                self.has_pending_injection = False
                # No open reply to cut, but still clear any queued mid-session text injections so a cancelled prompt is not spoken on the next idle unit.
                await self.client.control_session(
                    self.session_identity,
                    TimedChunk(
                        CONTROL,
                        0,
                        0,
                        0,
                        {"type": INJECT_TEXT, "clear": True},
                        format=SESSION_CONTROL,
                    ),
                    stages=[THINKER_STAGE],
                )
            else:
                pass
        else:
            self.has_pending_injection = False
            await self.client.control_session(
                self.session_identity,
                TimedChunk(
                    CONTROL,
                    0,
                    0,
                    0,
                    {
                        "type": INTERRUPT,
                        "keep_through_unit": kept_reply.keep_through_unit,
                    },
                    format=SESSION_CONTROL,
                    turn=kept_reply.turn,
                ),
            )

    async def truncate(self, item_id: str, audio_end_ms: float) -> None:
        """Cut the reply item_id names where the client stopped playing it: the thinker keeps it through the last unit whose audio had ended by then and forgets the rest, never more than the stop already kept."""
        assert self.session_identity is not None
        kept_reply = self.output_converter.truncate(item_id, audio_end_ms)
        if kept_reply is None:
            pass
        else:
            await self.client.control_session(
                self.session_identity,
                TimedChunk(
                    CONTROL,
                    0,
                    0,
                    0,
                    {
                        "type": TRUNCATE,
                        "t_ms": audio_end_ms,
                        "keep_through_unit": kept_reply.keep_through_unit,
                    },
                    format=SESSION_CONTROL,
                    turn=kept_reply.turn,
                ),
            )

    async def answer_call(self, call_id: str, output: str) -> None:
        """Hand the thinker the result of a call the model made; the model reads it at its next idle unit, so a reply it is speaking goes on."""
        assert self.session_identity is not None
        if not output.strip():
            raise ProtocolError(
                "invalid_request", "function call output is blank", "item.output"
            )
        elif len(output) > MAX_CALL_OUTPUT_CHARS:
            raise ProtocolError(
                "invalid_request",
                f"function call output exceeds {MAX_CALL_OUTPUT_CHARS} characters",
                "item.output",
            )
        elif call_id not in self.output_converter.unanswered_call_ids:
            raise ProtocolError(
                "invalid_request",
                "call_id names no function call awaiting output",
                "item.call_id",
            )
        else:
            self.output_converter.unanswered_call_ids.remove(call_id)
        await self.client.control_session(
            self.session_identity,
            tool_response_chunk(
                [
                    ToolResponse(
                        id=call_id, name=DELEGATE_FUNCTION_NAME, response=output
                    )
                ],
                None,
            ),
            stages=[THINKER_STAGE],
        )

    async def create_item(self, role: Literal["user", "system"], text: str) -> None:
        """Inject a text message into the running thinker at its next idle unit."""
        assert self.session_identity is not None
        if not text.strip():
            raise ProtocolError(
                "invalid_request", "injected message text is blank", "item.content"
            )
        elif len(text) > MAX_CALL_OUTPUT_CHARS:
            raise ProtocolError(
                "invalid_request",
                f"injected message exceeds {MAX_CALL_OUTPUT_CHARS} characters",
                "item.content",
            )
        else:
            pass
        self.has_pending_injection = True
        try:
            await self.client.control_session(
                self.session_identity,
                TimedChunk(
                    CONTROL,
                    0,
                    0,
                    0,
                    {"type": INJECT_TEXT, "role": role, "text": text},
                    format=SESSION_CONTROL,
                ),
                stages=[THINKER_STAGE],
            )
        except Exception:
            self.has_pending_injection = False
            raise


FC_DEFAULT_INSTRUCTIONS = (
    "You are operating in duplex Agent mode. The timeline is organized into units of "
    "approximately one second. In the user_audio_slot, you receive the user's speech "
    "for the current unit. When you need to speak, make a speak decision in the "
    "ai_spoken_slot and generate the text to be spoken during the current unit; "
    "otherwise, make a listen decision. In the ai_non_spoken_slot, you may generate "
    "tool_call content, but you must not generate think content; if no additional "
    "action is needed, generate no_action. In the input_event_slot, you receive tool "
    "results or other independent event information. Unless there are other special "
    "requirements, you must follow these interaction principles: you should not speak "
    "while the user is speaking. You should begin replying to the user in the unit "
    "where the user finishes expressing their intent. If the user's intent can be "
    "answered without any tool call, you should only generate the text to be spoken "
    "in the ai_spoken_slot. If the user's request requires a tool call to fulfill, "
    "then in that same unit you should begin generating a short filler sentence in "
    "the ai_spoken_slot to acknowledge the task, and at the same time begin "
    "generating the tool call content in the ai_non_spoken_slot of that unit. "
    "Speak using the voice in the following audio."
)

FC_SAMPLING_FIELDS = frozenset(
    {
        "duplex_protocol",
        "non_spoken_budget_while_listening",
        "non_spoken_budget_while_speaking",
        "tts_pad_protocol",
    }
)


def build_realtime_deployment(
    client: Client, config: MiniCPMODuplexPipelineConfig
) -> RealtimeDeployment:
    model_path = str(config.model_path)
    if Path(model_path).exists() or "/" in model_path:
        try:
            supports_fc = checkpoint_uses_hybrid_backbone(model_path)
        except Exception:
            # An unresolvable repo id cannot be inspected here; keep the fields
            # advertised and let the tokenizer check at session open.
            supports_fc = True
    else:
        supports_fc = True
    if config.sampling.duplex_protocol == "fc" and not supports_fc:
        raise ValueError(
            "MiniCPM-o FC duplex protocol needs a 5.5 hybrid checkpoint; "
            f"{config.model_path} uses the chat protocol"
        )
    else:
        pass
    sampling_fields = tuple(
        name
        for name in MiniCPMODuplexSampling.model_fields
        if supports_fc or name not in FC_SAMPLING_FIELDS
    )

    def request_for_session(session: dict[str, object]) -> OmniRequest:
        sglang = session.get("sglang") or {}
        if not isinstance(sglang, dict):
            sglang = {}
        else:
            pass
        sampling = {
            **duplex_sampling_defaults(config),
            **(sglang.get("sampling") or {}),
        }
        default_instructions = (
            FC_DEFAULT_INSTRUCTIONS
            if sampling.get("duplex_protocol") == "fc"
            else DEFAULT_INSTRUCTIONS
        )
        params: dict[str, object] = {
            "instructions": session.get("instructions") or default_instructions,
            **sampling,
            **{
                field: reference.data
                for field in ("reference_audio", "tts_reference_audio")
                if (reference := sglang.get(field)) is not None
            },
            "max_slice_nums": sglang.get(
                "max_slice_nums", config.vision.max_slice_nums
            ),
            **(
                {"post_audio_instructions": sglang["post_audio_instructions"]}
                if sglang.get("post_audio_instructions") is not None
                else {}
            ),
            **({"tools": session["tools"]} if session.get("tools") else {}),
            "stack_frames": sglang.get("stack_frames", 1),
        }
        return OmniRequest(None, params=params)

    def factory(session_limits: SessionLimits | None = None) -> RealtimeAdapter:
        adapter = RealtimeAdapter(
            client,
            request_builder=request_for_session,
            output_converter=OutputConverter(),
            deliver_partial_audio=config.speech.deliver_partial_audio,
            defer_output_conversion=(
                config.speech.stream_decode_chunks
                and not config.speech.deliver_partial_audio
            ),
            input_sample_rate_hz=SAMPLE_RATE,
            atomic_consumption=True,
            limits=session_limits,
        )
        if config.sampling.duplex_protocol == "fc":
            adapter.barge_in_detector = BargeInDetector()
        else:
            pass
        return adapter

    image_frames_per_unit = tuple(
        min(
            config.vision.max_frames_per_unit,
            config.vision.max_tiles_per_unit // (1 if slices == 1 else slices + 1),
        )
        for slices in range(1, config.vision.max_slice_nums_limit + 1)
    )
    stacking_slice_counts = [
        slice_count
        for slice_count, frame_count in enumerate(image_frames_per_unit, start=1)
        if frame_count >= STACKED_UNIT_IMAGES
    ]
    capabilities = Capabilities(
        native_unit_ms=UNIT_MS,
        output_sample_rate_hz=OUTPUT_SAMPLE_RATE,
        output_modalities=("audio", "text"),
        input_modalities=("audio", "image"),
        image_frames_per_unit=image_frames_per_unit,
        default_max_slice_nums=config.vision.max_slice_nums,
        # note (CuzMi): A deployment without room for two frames per unit cannot carry a stacked frame.
        max_stack_frames=(
            config.vision.stack_frames_limit if stacking_slice_counts else 1
        ),
        max_stack_slice_nums=max(stacking_slice_counts, default=1),
        tail_policy="pad",
        supports_natural_finish=True,
        supports_reference_audio=True,
        supports_instruction_updates=True,
        supports_text_injection=True,
        supports_truncate=True,
        supports_cancel=True,
        sampling_parameters=sampling_fields,
        function_names=(DELEGATE_FUNCTION_NAME,),
        accepts_client_tools=supports_fc and config.sampling.duplex_protocol == "fc",
    )
    limits = runtime_limits_for_pipeline(config)

    async def warmup(timeout_seconds: float) -> None:
        await warm_up_minicpm_session(
            capabilities,
            partial(factory, SessionLimits(operation_timeout_s=timeout_seconds)),
            limits,
            timeout_seconds,
        )

    return RealtimeDeployment(
        capabilities,
        factory,
        limits=limits,
        max_connections=config.max_sessions,
        warmup=warmup,
    )
