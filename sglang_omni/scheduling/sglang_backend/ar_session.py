# SPDX-License-Identifier: Apache-2.0
"""Bridge pipeline units to streaming sessions."""

from __future__ import annotations

import logging
from array import array
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Protocol

import torch
from sglang.srt.managers.io_struct import (
    CloseSessionReqInput,
    OpenSessionReqInput,
    SessionParams,
    TokenizedGenerateReqInput,
)
from sglang.srt.managers.schedule_batch import FINISH_ABORT, MultimodalInputs, Req
from sglang.srt.managers.schedule_policy import AddReqResult, PrefillAdder
from sglang.srt.managers.scheduler_components.request_list import IndexedReqList
from sglang.srt.mem_cache.base_prefix_cache import window_sub_pool_of
from sglang.srt.mem_cache.memory_pool import HybridReqToTokenPool
from sglang.srt.session.session_controller import Session, SessionController
from sglang.srt.utils.common import ceil_align

from sglang_omni.admission import (
    REQUEST_TO_TOKEN_SLOTS_RESERVED_FOR_RETAINED_KV,
    QueueFullError,
)
from sglang_omni.profiler.event_recorder import get_recorder
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import (
    SessionIdentity,
    SessionOperation,
    TimedChunk,
    find_session_operation,
)
from sglang_omni.scheduling.message import OutgoingMessage
from sglang_omni.scheduling.sglang_backend.history_cut import (
    DraftSessionKV,
    HistoryCut,
    LayerKVCache,
    RetainedKV,
    SessionRows,
    cut_retained_kv,
    cut_token_ids,
    retained_history_length,
    truncate_kv_row,
)
from sglang_omni.scheduling.sglang_backend.request_data import (
    EmbeddingSpan,
    SGLangARRequestData,
)
from sglang_omni.scheduling.sglang_backend.session_positions import (
    cut_session_positions,
    extend_session_positions,
    linear_positions,
    request_positions,
    rewind_session_positions,
)
from sglang_omni.scheduling.types import RequestOutput

SESSION_STRING_LENGTH_LIMIT_CHARACTERS = 0


logger = logging.getLogger(__name__)


class SessionKV(RetainedKV, Protocol):
    holds_kv: bool

    def get_evicted_seqlen(self, sub_pool: str) -> int:
        pass

    def truncate_committed(self, end: int) -> None:
        pass


class SessionTreeCache(SessionRows, Protocol):
    def session_records(self) -> Mapping[str, SessionKV]:
        pass

    def release_session(self, session_id: str) -> None:
        pass

    def evictable_size(self) -> int:
        pass


class RequestToTokenPool(Protocol):
    free_slots: list[int]


class TokenToKVPoolAllocator(Protocol):
    size: int
    page_size: int

    def available_size(self) -> int:
        pass

    def get_kvcache(self) -> LayerKVCache:
        pass


class ModelVocabulary(Protocol):
    vocab_size: int


class BridgeScheduler(Protocol):
    """The scheduler surface the bridge drives; OmniScheduler satisfies it."""

    session_controller: SessionController
    tree_cache: SessionTreeCache
    req_to_token_pool: RequestToTokenPool
    token_to_kv_pool_allocator: TokenToKVPoolAllocator
    model_config: ModelVocabulary
    waiting_queue: IndexedReqList
    deferred_request_payloads: dict[str, StagePayload]
    dirty_deferred_request_ids: set[str]
    max_running_requests: int
    max_req_len: int

    def abort(self, request_id: str) -> None:
        pass

    def release_request_kv_cache(self, req: Req) -> None:
        pass

    def run_abort_callback(self, request_id: str) -> None:
        pass

    def synchronize_launched_decode(self) -> None:
        pass

    def resolve_pending_async(self) -> None:
        pass


def additional_kv_slots(
    final_token_count: int, allocated_token_count: int, page_size: int
) -> int:
    """Return additional token slots needed in whole KV pages."""
    return max(
        0,
        ceil_align(final_token_count, page_size)
        - ceil_align(allocated_token_count, page_size),
    )


def replace_prefix_positions(
    positions: torch.Tensor | None,
    old_length: int,
    new_length: int,
    total_length: int,
) -> torch.Tensor | None:
    """Shift canvas MRoPE positions after replacing the leading old_length text tokens with new_length tokens."""
    if positions is None:
        return None
    else:
        extended = extend_session_positions(positions, total_length)
        delta = new_length - old_length
        return torch.cat(
            (linear_positions(0, new_length), extended[:, old_length:] + delta),
            dim=1,
        )


class SessionPrefillAdder(PrefillAdder):
    """Mark the session unit that SGLang's prefill KV budget refuses while nothing is running."""

    def mark_kv_admission_refused(self, req: Req, result: AddReqResult) -> None:
        if req.session is not None and req.session.streaming:
            # Note (Junnan Li): Sessions keep their KV until they close, so waiting frees nothing for a unit refused with no request running or admitted.
            req.omni_data.kv_admission_refused = (
                result == AddReqResult.NO_TOKEN
                and not self.can_run_list
                and self.running_batch.is_empty()
            )
        else:
            pass

    def add_one_req(
        self, req: Req, has_chunked_req: bool, truncation_align_size: int | None
    ) -> AddReqResult:
        result = super().add_one_req(req, has_chunked_req, truncation_align_size)
        self.mark_kv_admission_refused(req, result)
        return result


def is_close_request(payload: StagePayload) -> bool:
    """Return whether the payload carries a session close."""
    operation_metadata = find_session_operation(payload.request.metadata)
    if operation_metadata is None:
        return False
    else:
        return operation_metadata.operation == "close"


@dataclass(frozen=True, kw_only=True)
class PrefixReplacement:
    """Replace the session's leading old_length tokens with new_token_ids and rebuild KV from position 0."""

    old_length: int
    new_token_ids: tuple[int, ...]


@dataclass(frozen=True, kw_only=True)
class ARSessionPreparation:
    reset_history: bool = False
    bypass_generation: bool = False
    # note (ruoyu): The native tokens to keep before the unit is appended, a prefix of the last unit's prompt that ends between units; the tokens past it leave the session's arrays, spans and KV.
    kept_token_count: int | None = None
    prefix_replacement: PrefixReplacement | None = None


class ARSessionAdapter:
    """Convert unit inputs and outputs without mutating streaming session state."""

    def open(
        self, session_identity: SessionIdentity, request: OmniRequest
    ) -> TimedChunk | None:
        """Return an optional opening unit whose completion acknowledges the session."""
        return None

    def close(self, session_identity: SessionIdentity) -> None:
        """Release auxiliary history after streaming session work and KV are released."""

    def control(self, session_identity: SessionIdentity, event: TimedChunk) -> None:
        """Handle a control event; an adapter without control semantics lets it pass."""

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
        """Return an error reason to reject a control event without failing the session, or None to accept."""
        return None

    def prepare_unit(
        self,
        session_identity: SessionIdentity,
        chunk: TimedChunk,
        payload: StagePayload,
    ) -> ARSessionPreparation:
        """Select a fresh model turn or relay a unit that needs no generation."""
        return ARSessionPreparation()

    def complete_without_generation(
        self,
        session_identity: SessionIdentity,
        chunk: TimedChunk,
        payload: StagePayload,
    ) -> StagePayload:
        """The result of a unit its model cannot generate for."""
        return payload

    def finish_input(
        self, session_identity: SessionIdentity, payload: StagePayload
    ) -> StagePayload | None:
        """Return a relayed EOS payload, or None to use normal generation."""
        return None

    def bind_request(
        self,
        session_identity: SessionIdentity,
        request_data: SGLangARRequestData,
        unit: "SessionUnit",
    ) -> None:
        """Attach model-specific inputs to the native request once retained turns precede the unit's ids."""

    def on_abort(self, session_identity: SessionIdentity, unit: "SessionUnit") -> None:
        """Take what an aborted unit generated before its native request is dropped."""

    def build_draft(
        self,
        session_identity: SessionIdentity,
        payload: StagePayload,
        chunk: TimedChunk,
    ) -> SGLangARRequestData | None:
        """The request of a draft unit, run on a draft of the session's input after chunk while the session waits for it; None when there is no draft."""
        return None

    def keep_draft(
        self, session_identity: SessionIdentity, output_ids: list[int]
    ) -> None:
        """Take what a finished or stopped draft unit generated; nothing of it leaves the stage."""

    def drop_draft(self, request_data: SGLangARRequestData) -> int:
        """Take the draft tokens off a unit's prompt; returns how many went, for the capacity check."""
        return 0

    def build(
        self,
        session_identity: SessionIdentity,
        chunk: TimedChunk,
        payload: StagePayload,
    ) -> SGLangARRequestData:
        raise NotImplementedError

    def plan_history_cut(
        self,
        session_identity: SessionIdentity,
        request_data: SGLangARRequestData,
        history_length: int,
        history_capacity: int,
    ) -> HistoryCut | None:
        """Choose whole units of retained history to drop before this unit joins the session.

        history_length tokens come ahead of the unit now; it can still finish with at most history_capacity of them.
        """
        return None

    def on_history_cut(
        self, session_identity: SessionIdentity, cut: HistoryCut
    ) -> None:
        """Rebase model-owned frame history after the native session has been shortened."""

    def can_fit_prefix_replacement(
        self,
        session_identity: SessionIdentity,
        request_data: SGLangARRequestData,
        replacement: PrefixReplacement,
        rebuilt_history_length: int,
        history_capacity: int,
    ) -> bool:
        """Return whether a prefix replacement can fit within history_capacity after any allowed history cut."""
        return rebuilt_history_length <= history_capacity

    def on_prefix_replacement_committed(
        self, session_identity: SessionIdentity, replacement: PrefixReplacement
    ) -> None:
        """Commit model-owned prompt offsets once a feasible prefix replacement is accepted."""

    def on_prefix_replacement_rejected(
        self,
        session_identity: SessionIdentity,
        request_data: SGLangARRequestData,
        replacement: PrefixReplacement,
        rebuilt_history_length: int,
        history_capacity: int,
        *,
        reason: str | None = None,
    ) -> None:
        """Record that a staged prefix replacement could not fit so the stage can report the rejection."""

    def shift_key_positions(
        self, keys: torch.Tensor, distances: torch.Tensor
    ) -> torch.Tensor:
        """Re-encode each cached key distances[i] positions earlier, in its dtype."""
        raise NotImplementedError

    def cuts_hybrid_history_in_place(self) -> bool:
        """Whether a cut on a hybrid cache moves its full-attention KV in place and keeps the linear-attention state.

        A false adapter releases the hybrid session's KV and recurrent state, so the next
        unit re-prefills the kept history.
        """
        return False

    def early_result(
        self, session_identity: SessionIdentity, request_data: SGLangARRequestData
    ) -> StagePayload | None:
        """Optionally answer a nonterminal stage while its request continues decoding."""
        return None

    def finish_continuation(self, request_data: SGLangARRequestData) -> None:
        """Commit internal decode output for the next append without sending a second result."""
        raise NotImplementedError

    def result(
        self, session_identity: SessionIdentity, request_data: SGLangARRequestData
    ) -> StagePayload:
        raise NotImplementedError

    def stream(
        self,
        session_identity: SessionIdentity,
        request_data: SGLangARRequestData,
        output: RequestOutput,
    ) -> Iterable[TimedChunk]:
        return ()

    def flush(
        self, session_identity: SessionIdentity, request_data: SGLangARRequestData
    ) -> Iterable[TimedChunk]:
        return ()


@dataclass(kw_only=True)
class SessionUnit:
    request_id: str
    session_identity: SessionIdentity
    stages: tuple[str, ...]
    chunk: TimedChunk
    # Note (chenyang):
    # There are multiple requests in SGLang Omni. Let's make a distinction between them.
    # payload.request is the user's OmniRequest: inputs, params, and metadata. It is not queued.
    # The session scheduler creates session_request with Session.create_req and queues that same
    # SGLang Req. create_req builds it from token ids produced from the OmniRequest, joins tokens
    # from earlier turns, and binds it to the streaming session.
    session_request: Req | None = None
    # Note (Junnan Li): A deferred payload passes through routing again; the unit is prepared once.
    is_prepared: bool = False
    is_enqueued: bool = False
    is_opening: bool = False
    is_continuation: bool = False
    waiting_request_id: str | None = None
    # note (Junnan Li): Only completed units commit their spans to retained history.
    embedding_spans: list[EmbeddingSpan] = field(default_factory=list)
    native_offset: int = 0
    prompt_length: int = 0
    # note (bianyutong): A draft borrows the session's KV record and hands it back on completion or preemption.
    is_draft: bool = False
    # note (MayDomine): The full MRoPE positions of this unit's prompt; only the session carries them while a canvas checkpoint serves images.
    mrope_positions: torch.Tensor | None = None


@dataclass(kw_only=True)
class BridgeSession:
    session_identity: SessionIdentity
    unit: SessionUnit | None = None
    continuation_failure: str | None = None
    # note (Junnan Li): KV rebuilds need embeddings from every completed unit.
    embedding_spans: list[EmbeddingSpan] = field(default_factory=list)
    # Candidate leading prefix replacement validated in prepare_unit and committed in create_session_request if feasible.
    pending_prefix_replacement: PrefixReplacement | None = None
    # Rebuilt history preserved when a prefix-replacement unit is cancelled or fails admission after the native session was reset; re-fed on the next unit.
    deferred_history_ids: list[int] | None = None
    # The session's read; an AR stage emits only inside appends, so the close answers it.
    output_read: StagePayload | None = None
    # note (bianyutong): The finished unit a draft unit follows, until the draft starts or the next input arrives first.
    draft_source_unit: SessionUnit | None = None
    # note (MayDomine): Committed MRoPE positions for the session's prompt tokens.
    mrope_positions: torch.Tensor | None = None


class ARSessionBridge:
    """Map pipeline open, append, and close onto one SGLang streaming session."""

    def __init__(
        self,
        bridge_scheduler: BridgeScheduler,
        adapter: ARSessionAdapter,
        *,
        speculative_reserve_tokens: int = 0,
        draft_kv: DraftSessionKV | None = None,
    ) -> None:
        self.bridge_scheduler = bridge_scheduler
        self.adapter = adapter
        self.speculative_reserve_tokens = speculative_reserve_tokens
        self.draft_kv = draft_kv
        self.sessions: dict[str, BridgeSession] = {}
        self.units_by_request_id: dict[str, SessionUnit] = {}
        self.cancelling_request_id: str | None = None

    def drain(self) -> None:
        self.bridge_scheduler.synchronize_launched_decode()
        self.bridge_scheduler.resolve_pending_async()

    def scheduler_max_req_input_len(self) -> int:
        """Return the scheduler's max_req_input_len, falling back to max_req_len - 1."""
        raw_max_req_input_len = getattr(
            self.bridge_scheduler, "max_req_input_len", None
        )
        if isinstance(raw_max_req_input_len, int) and not isinstance(
            raw_max_req_input_len, bool
        ):
            return raw_max_req_input_len
        else:
            return self.bridge_scheduler.max_req_len - 1

    def max_input_tokens_for_request(self, max_new_tokens: int) -> int:
        """Return the largest origin_input_ids length accepted by OmniScheduler for a request."""
        max_input_tokens = max(
            0,
            self.scheduler_max_req_input_len() - self.speculative_reserve_tokens,
        )
        # validate_input_length rejects len(origin_input_ids) >= max_input_tokens.
        max_prompt_tokens = max(0, max_input_tokens - 1)
        # note (ratish): the whole max_new_tokens is granted only while the forwarded tokens fit max_req_len; the last sampled token is never forwarded.
        max_decode_input_tokens = (
            self.bridge_scheduler.max_req_len
            + 1
            - max_new_tokens
            - self.speculative_reserve_tokens
        )
        return min(max_prompt_tokens, max_decode_input_tokens)

    def retained_history_tokens(self, session_id: str) -> int:
        """Return retained history length from deferred rebuilt history or the active native session."""
        session = self.sessions.get(session_id)
        if session is not None and session.deferred_history_ids is not None:
            return len(session.deferred_history_ids)
        else:
            native_session = self.bridge_scheduler.session_controller.get(session_id)
            if native_session is not None:
                return retained_history_length(native_session)
            else:
                return 0

    def apply_operation(
        self, payload: StagePayload, operation: SessionOperation
    ) -> list[StagePayload]:
        """Apply an operation other than append; returns the operations it answers, none for a read the close answers."""
        session_identity = operation.session_identity
        operation_kind = operation.operation
        session = self.sessions.get(session_identity.id)
        if (
            session is not None
            and session_identity.open_index != session.session_identity.open_index
        ):
            raise ValueError("stale session open index")
        elif operation_kind == "open":
            if session is not None:
                raise ValueError("session already opened")
            elif len(self.sessions) >= self.bridge_scheduler.max_running_requests:
                raise QueueFullError()
            elif self.open_streaming_session(session_identity.id):
                session = BridgeSession(session_identity=session_identity)
                self.sessions[session_identity.id] = session
                try:
                    opening_chunk = self.adapter.open(session_identity, payload.request)
                except Exception:
                    self.close_session(session)
                    raise
                if isinstance(opening_chunk, TimedChunk):
                    unit = self.accept(
                        payload,
                        SessionOperation(
                            "append", session_identity, operation.stages, opening_chunk
                        ),
                    )
                    unit.is_opening = True
                    return []
                else:
                    pass
                payload.data = {"opened": True}
                return [payload]
            else:
                raise ValueError("streaming session open failed")
        elif operation_kind == "close":
            payload.data = {"closed": True}
            if session is not None:
                return [*self.close_session(session), payload]
            else:
                # note (chenyang): coding style, each if should be closed by else.
                return [payload]
        elif session is None:
            raise ValueError("unknown session open index")
        elif operation_kind == "read":
            if session.output_read is not None:
                raise ValueError("session already has an output reader")
            else:
                session.output_read = payload
                return []
        elif operation_kind == "control":
            assert operation.chunk is not None, "control operation carries no event"
            has_control_validator = (
                isinstance(self.adapter, ARSessionAdapter)
                and type(self.adapter).validate_control
                is not ARSessionAdapter.validate_control
            )
            if has_control_validator:
                rejection = self.adapter.validate_control(
                    session_identity,
                    operation.chunk,
                    retained_history_length=self.retained_history_tokens(
                        session_identity.id
                    ),
                    max_req_len=self.bridge_scheduler.max_req_len,
                    max_req_input_len=self.scheduler_max_req_input_len(),
                    speculative_reserve_tokens=self.speculative_reserve_tokens,
                )
            else:
                rejection = None
            if rejection is not None:
                payload.data = {"controlled": False, "error": rejection}
                return [payload]
            else:
                pass
            if operation.should_preempt and session.unit is not None:
                self.cancel(session.unit.request_id)
            else:
                pass
            self.adapter.control(session_identity, operation.chunk)
            payload.data = {"controlled": True}
            return [payload]
        else:
            raise ValueError("unknown session operation")

    def continuation_for_append(self, identity: SessionIdentity) -> SessionUnit | None:
        session = self.sessions.get(identity.id)
        if session is None or session.session_identity != identity:
            return None
        elif session.unit is None or not session.unit.is_continuation:
            return None
        elif (
            session.unit.waiting_request_id
            in self.bridge_scheduler.deferred_request_payloads
        ):
            raise ValueError("session already has a pending append")
        else:
            return session.unit

    def defer_append(self, unit: SessionUnit, payload: StagePayload) -> None:
        unit.waiting_request_id = payload.request_id
        self.bridge_scheduler.deferred_request_payloads[payload.request_id] = payload

    def take_waiting_request_id(self, unit: SessionUnit) -> str | None:
        request_id = unit.waiting_request_id
        unit.waiting_request_id = None
        if (
            request_id is not None
            and request_id in self.bridge_scheduler.deferred_request_payloads
        ):
            return request_id
        else:
            return None

    def fail_continuation(self, unit: SessionUnit, error: Exception) -> str | None:
        # note (bianyutong): A failed continuation invalidates history even when a waiting append receives the error.
        self.sessions[unit.session_identity.id].continuation_failure = str(error)
        waiting_request_id = self.take_waiting_request_id(unit)
        if waiting_request_id is not None:
            self.bridge_scheduler.abort(waiting_request_id)
        else:
            pass
        return waiting_request_id

    def accept(self, payload: StagePayload, operation: SessionOperation) -> SessionUnit:
        chunk = operation.chunk
        assert (
            chunk is not None
        ), f"session append {payload.request_id} requires a chunk"
        session_identity = operation.session_identity
        session = self.sessions.get(session_identity.id)
        if session is None or session_identity != session.session_identity:
            raise ValueError("unknown or stale session open index")
        elif session.continuation_failure is not None:
            raise ValueError(
                f"Session continuation failed: {session.continuation_failure}"
            )
        else:
            session.draft_source_unit = None
            # note (bianyutong): Drafts only fill time no unit needs, so an input stops every running draft, which keeps what it generated.
            for other_session in list(self.sessions.values()):
                if other_session.unit is not None and other_session.unit.is_draft:
                    self.cancel(other_session.unit.request_id)
                else:
                    pass
            if session.unit is None:
                session.unit = SessionUnit(
                    request_id=payload.request_id,
                    session_identity=session_identity,
                    stages=operation.stages,
                    chunk=chunk,
                )
                self.units_by_request_id[payload.request_id] = session.unit
                return session.unit
            elif session.unit.request_id != payload.request_id:
                raise ValueError("session already has an active request")
            else:
                return session.unit

    def prepare_unit(self, unit: SessionUnit, payload: StagePayload) -> bool:
        if unit.is_prepared:
            return False
        else:
            unit.is_prepared = True
        preparation = self.adapter.prepare_unit(
            unit.session_identity, unit.chunk, payload
        )
        if preparation.reset_history:
            session_id = unit.session_identity.id
            session = self.sessions[session_id]
            session.embedding_spans.clear()
            session.pending_prefix_replacement = None
            session.deferred_history_ids = None
            session.mrope_positions = None
            self.release_streaming_session(session_id)
            if not self.open_streaming_session(session_id):
                raise RuntimeError("native session reset failed")
            else:
                pass
        else:
            if preparation.kept_token_count is not None:
                self.rewind_streaming_session(
                    unit.session_identity.id, preparation.kept_token_count
                )
            else:
                pass
            if preparation.prefix_replacement is not None:
                self.stage_prefix_replacement(
                    unit.session_identity.id, preparation.prefix_replacement
                )
            else:
                pass
        return preparation.bypass_generation

    def open_streaming_session(self, session_id: str) -> bool:
        result = self.bridge_scheduler.session_controller.open(
            OpenSessionReqInput(
                session_id=session_id,
                capacity_of_str_len=SESSION_STRING_LENGTH_LIMIT_CHARACTERS,
                streaming=True,
                timeout=None,
            )
        )
        return result.success

    def release_streaming_session(self, session_id: str) -> None:
        self.drain()
        self.bridge_scheduler.session_controller.close(
            CloseSessionReqInput(session_id=session_id)
        )
        if (
            self.bridge_scheduler.session_controller.get(session_id) is not None
            or session_id in self.bridge_scheduler.tree_cache.session_records()
        ):
            raise RuntimeError("streaming session close is still pending")
        else:
            pass

    def rewind_streaming_session(self, session_id: str, kept_token_count: int) -> None:
        """Rewind the native session to its first kept_token_count tokens, a prefix of the last unit's prompt that ends between units: the last request's generated tokens, the session's committed array lengths, its KV record and the retained spans shrink together, so the next unit extends the kept tokens without a re-prefill; a replay hybrid cache instead releases its record and recurrent state, so the next unit re-prefills the kept tokens."""
        native_session = self.bridge_scheduler.session_controller.get(session_id)
        session = self.sessions[session_id]
        if session.deferred_history_ids is not None and not native_session.turns:
            committed_token_count = len(session.deferred_history_ids)
            if not (0 < kept_token_count <= committed_token_count):
                raise ValueError(
                    "a session rewind keeps a prefix of the last unit's prompt"
                )
            elif any(
                span.start < kept_token_count < span.end
                for span in session.embedding_spans
            ):
                raise ValueError(
                    "a session rewind lands between units, outside every span"
                )
            else:
                session.deferred_history_ids = session.deferred_history_ids[
                    :kept_token_count
                ]
                session.embedding_spans = [
                    span
                    for span in session.embedding_spans
                    if span.end <= kept_token_count
                ]
                session.mrope_positions = rewind_session_positions(
                    getattr(session, "mrope_positions", None), kept_token_count
                )
                return
        else:
            pass
        [last_request] = native_session.turns.values()
        # note (ruoyu): The shared token array may still hold an aborted append's tokens until the next create_req trims it, so the finished prompt's length is the committed one.
        committed_token_count = native_session.committed_origin_len
        if committed_token_count is None or not (
            0 < kept_token_count <= committed_token_count
        ):
            raise ValueError(
                "a session rewind keeps a prefix of the last unit's prompt"
            )
        elif any(
            span.start < kept_token_count < span.end for span in session.embedding_spans
        ):
            raise ValueError("a session rewind lands between units, outside every span")
        else:
            # note (ruoyu): The streaming session trims its shared token arrays to the committed lengths on the next append and matches its KV by length alone, so all of them shrink to the kept count together or the next unit reuses rows computed for the dropped tokens.
            last_request.output_ids = last_request.output_ids[:0]
            native_session.committed_origin_len = kept_token_count
            native_session.committed_unpadded_len = kept_token_count
            native_session.committed_fill_len = kept_token_count
            if (
                isinstance(
                    self.bridge_scheduler.req_to_token_pool, HybridReqToTokenPool
                )
                and not self.adapter.cuts_hybrid_history_in_place()
            ):
                # note (MayDomine): A replay hybrid rewind cannot truncate recurrent state, so the slot's attention KV and linear-attention state are released together and the next unit re-prefills the kept history.
                self.bridge_scheduler.tree_cache.release_session(session_id)
            else:
                # note (bianyutong): A failed forward's release drops the session's KV record; the next input still rewinds the retained tokens.
                # note (MayDomine): An in-place hybrid rewind truncates the attention KV row and keeps the linear-attention state as it is, which still covers the dropped tail.
                record = self.bridge_scheduler.tree_cache.session_records().get(
                    session_id
                )
                if record is not None:
                    record.truncate_committed(kept_token_count)
                else:
                    pass
            session.embedding_spans = [
                span for span in session.embedding_spans if span.end <= kept_token_count
            ]
            session.mrope_positions = rewind_session_positions(
                getattr(session, "mrope_positions", None), kept_token_count
            )

    def build_rebuilt_history(
        self, session_id: str, replacement: PrefixReplacement
    ) -> tuple[list[int], list[EmbeddingSpan], torch.Tensor | None]:
        """Validate replacement boundaries and build candidate rebuilt history ids, spans, and positions without mutating KV."""
        native_session = self.bridge_scheduler.session_controller.get(session_id)
        session = self.sessions[session_id]
        if session.deferred_history_ids is not None:
            retained_ids = list(session.deferred_history_ids)
            committed_token_count: int | None = len(retained_ids)
        elif native_session.turns:
            [last_request] = native_session.turns.values()
            committed_token_count = native_session.committed_origin_len
            retained_ids = (
                [
                    *last_request.origin_input_ids[:committed_token_count],
                    *last_request.output_ids[
                        : last_request.sampling_params.max_new_tokens
                    ],
                ]
                if committed_token_count is not None
                else []
            )
        else:
            raise ValueError("a session prefix replacement requires committed history")
        if committed_token_count is None or not (
            0 <= replacement.old_length <= committed_token_count
        ):
            raise ValueError(
                "a session prefix replacement must stay within committed tokens"
            )
        elif any(
            span.start < replacement.old_length for span in session.embedding_spans
        ):
            raise ValueError(
                "a session prefix replacement cannot cut across an embedding span"
            )
        else:
            delta = len(replacement.new_token_ids) - replacement.old_length
            rebuilt_ids = [
                *replacement.new_token_ids,
                *retained_ids[replacement.old_length :],
            ]
            rebuilt_spans = [
                EmbeddingSpan(
                    start=span.start + delta,
                    end=span.end + delta,
                    input_embeds=span.input_embeds,
                )
                for span in session.embedding_spans
            ]
            rebuilt_mrope_positions = replace_prefix_positions(
                getattr(session, "mrope_positions", None),
                replacement.old_length,
                len(replacement.new_token_ids),
                len(retained_ids),
            )
            return rebuilt_ids, rebuilt_spans, rebuilt_mrope_positions

    def can_fit_prefix_replacement_kv(
        self,
        unit: SessionUnit,
        adapter_request: Req,
        rebuilt_length: int,
        *,
        needs_native_reset: bool,
    ) -> str | None:
        """Check whether releasing and rebuilding this session will fit request slots and KV pool before mutating KV."""
        allocator = self.bridge_scheduler.token_to_kv_pool_allocator
        page_size = getattr(allocator, "page_size", None)
        if (
            not isinstance(page_size, int)
            or isinstance(page_size, bool)
            or page_size <= 0
        ):
            return None
        else:
            pass
        cache = self.bridge_scheduler.tree_cache
        available_size = allocator.available_size()
        evictable_size = cache.evictable_size()
        free_request_slots = self.bridge_scheduler.req_to_token_pool.free_slots
        if (
            not isinstance(available_size, int)
            or isinstance(available_size, bool)
            or not isinstance(evictable_size, int)
            or isinstance(evictable_size, bool)
            or not isinstance(free_request_slots, list)
        ):
            return None
        else:
            pass
        records = cache.session_records()
        record = records.get(unit.session_identity.id)
        retained_kv_tokens = (
            record.kv_allocated_len if needs_native_reset and record is not None else 0
        )
        holds_kv = bool(needs_native_reset and record is not None and record.holds_kv)
        unallocated_request_count = sum(
            active_append_unit is not unit
            and active_append_unit.session_request is not None
            and not active_append_unit.session_request.kv.holds_kv
            and active_append_unit.session_identity.id not in records
            for active_append_unit in self.units_by_request_id.values()
        )
        projected_free_slots = len(free_request_slots) + (1 if holds_kv else 0)
        if (
            projected_free_slots
            <= unallocated_request_count
            + REQUEST_TO_TOKEN_SLOTS_RESERVED_FOR_RETAINED_KV
        ):
            return (
                "session request-to-token slots exhausted "
                "(one slot kept for a session that already holds KV)"
            )
        else:
            pass
        output_token_budget = int(adapter_request.sampling_params.max_new_tokens or 0)
        required_kv_slots = additional_kv_slots(
            rebuilt_length
            + len(adapter_request.origin_input_ids)
            + output_token_budget
            + self.speculative_reserve_tokens,
            0,
            page_size,
        )
        reserved_kv_slots = 0
        for active_append_unit in self.units_by_request_id.values():
            if active_append_unit is unit or active_append_unit.session_request is None:
                continue
            else:
                active_session_request = active_append_unit.session_request
                active_record = records.get(active_append_unit.session_identity.id)
                allocated_kv_tokens = active_session_request.kv.kv_allocated_len + (
                    active_record.kv_allocated_len
                    if active_record is not None
                    and not active_session_request.kv.holds_kv
                    else 0
                )
                reserved_kv_slots += additional_kv_slots(
                    len(active_session_request.origin_input_ids)
                    + int(active_session_request.sampling_params.max_new_tokens or 0)
                    + self.speculative_reserve_tokens,
                    allocated_kv_tokens,
                    page_size,
                )
        freed_kv_slots = (
            ceil_align(retained_kv_tokens, page_size) if retained_kv_tokens > 0 else 0
        )
        available_kv_slots = available_size + evictable_size + freed_kv_slots
        if required_kv_slots + reserved_kv_slots > available_kv_slots:
            return "session KV capacity exhausted"
        else:
            return None

    def stage_prefix_replacement(
        self, session_id: str, replacement: PrefixReplacement
    ) -> None:
        """Validate a prefix replacement and stage it for feasibility checking before KV is released."""
        self.build_rebuilt_history(session_id, replacement)
        self.sessions[session_id].pending_prefix_replacement = replacement

    def create_session_request(
        self, payload: StagePayload, request_data: SGLangARRequestData
    ) -> None:
        self.drain()
        unit = self.units_by_request_id[payload.request_id]
        adapter_request = request_data.req
        assert (
            adapter_request.rid == payload.request_id
        ), f"session adapter changed request ID: expected {payload.request_id}, got {adapter_request.rid}"
        if (
            adapter_request.input_embeds is not None
            or adapter_request.multimodal_inputs is not None
        ):
            raise ValueError(
                "a session unit carries its embeddings as spans, not as input_embeds or multimodal inputs"
            )
        elif request_data.prefill_input_embeds is not None:
            prompt = request_data.prefill_input_embeds
            if request_data.unit_embedding_spans or int(prompt.shape[0]) != len(
                adapter_request.origin_input_ids
            ):
                raise ValueError(
                    "a projected prompt is the unit's one span and covers all of its ids"
                )
            else:
                request_data.unit_embedding_spans = [
                    EmbeddingSpan(
                        start=0, end=int(prompt.shape[0]), input_embeds=prompt
                    )
                ]
                request_data.prefill_input_embeds = None
        else:
            pass
        session_id = unit.session_identity.id
        native_session = self.bridge_scheduler.session_controller.get(session_id)
        session = self.sessions[session_id]
        history_capacity = self.max_input_tokens_for_request(
            int(adapter_request.sampling_params.max_new_tokens or 0)
        ) - len(adapter_request.origin_input_ids)
        pending_replacement = (
            None
            if unit.is_draft
            else getattr(session, "pending_prefix_replacement", None)
        )
        rebuilt_history_ids: list[int] | None = None
        rebuilt_history_spans: list[EmbeddingSpan] = []
        rebuilt_history_mrope_positions: torch.Tensor | None = None
        needs_native_reset = False
        deferred_history_ids = (
            None if unit.is_draft else getattr(session, "deferred_history_ids", None)
        )
        if pending_replacement is not None:
            session.pending_prefix_replacement = None
            candidate_ids, candidate_spans, candidate_mrope_positions = (
                self.build_rebuilt_history(session_id, pending_replacement)
            )
            replacement_needs_reset = deferred_history_ids is None
            if not self.adapter.can_fit_prefix_replacement(
                unit.session_identity,
                request_data,
                pending_replacement,
                len(candidate_ids),
                history_capacity,
            ):
                self.adapter.on_prefix_replacement_rejected(
                    unit.session_identity,
                    request_data,
                    pending_replacement,
                    len(candidate_ids),
                    history_capacity,
                )
                logger.warning(
                    f"Session {session_id}: rejecting prefix replacement ({len(candidate_ids)} rebuilt tokens cannot fit capacity {history_capacity}); keeping existing instructions and KV"
                )
            else:
                kv_error = self.can_fit_prefix_replacement_kv(
                    unit,
                    adapter_request,
                    min(len(candidate_ids), history_capacity),
                    needs_native_reset=replacement_needs_reset,
                )
                if kv_error is not None:
                    self.adapter.on_prefix_replacement_rejected(
                        unit.session_identity,
                        request_data,
                        pending_replacement,
                        len(candidate_ids),
                        history_capacity,
                        reason=kv_error,
                    )
                    logger.warning(
                        f"Session {session_id}: rejecting prefix replacement ({kv_error}); keeping existing instructions and KV"
                    )
                else:
                    self.adapter.on_prefix_replacement_committed(
                        unit.session_identity, pending_replacement
                    )
                    rebuilt_history_ids = candidate_ids
                    rebuilt_history_spans = candidate_spans
                    rebuilt_history_mrope_positions = candidate_mrope_positions
                    needs_native_reset = replacement_needs_reset
        else:
            pass
        if rebuilt_history_ids is None and deferred_history_ids is not None:
            rebuilt_history_ids = list(deferred_history_ids)
            rebuilt_history_spans = list(session.embedding_spans)
            rebuilt_history_mrope_positions = getattr(session, "mrope_positions", None)
        else:
            pass
        if rebuilt_history_ids is not None:
            history_length = len(rebuilt_history_ids)
        else:
            history_length = retained_history_length(native_session)
        if unit.is_draft:
            history_cut = None
        else:
            history_cut = self.adapter.plan_history_cut(
                unit.session_identity, request_data, history_length, history_capacity
            )
        if history_cut is not None:
            if rebuilt_history_ids is not None:
                if rebuilt_history_mrope_positions is not None:
                    rebuilt_history_mrope_positions, _ = cut_session_positions(
                        rebuilt_history_mrope_positions,
                        history_cut,
                        len(rebuilt_history_ids),
                    )
                else:
                    pass
                for start, end in reversed(history_cut.ranges):
                    del rebuilt_history_ids[start:end]
                rebuilt_history_spans = [
                    EmbeddingSpan(
                        start=history_cut.new_position(span.start),
                        end=history_cut.new_position(span.end),
                        input_embeds=span.input_embeds,
                    )
                    for span in rebuilt_history_spans
                    if not history_cut.drops(span.start, span.end)
                ]
            else:
                self.drop_history(session, native_session, history_cut)
            self.adapter.on_history_cut(unit.session_identity, history_cut)
            history_length -= history_cut.length
        else:
            pass
        if rebuilt_history_ids is not None:
            if needs_native_reset:
                self.release_streaming_session(session_id)
                if not self.open_streaming_session(session_id):
                    raise RuntimeError("native session reset failed")
                else:
                    pass
                native_session = self.bridge_scheduler.session_controller.get(
                    session_id
                )
            else:
                pass
            # Retain the rebuilt history on the session so a cancelled or rejected rebuild unit never drops prior tokens or spans.
            session.deferred_history_ids = list(rebuilt_history_ids)
            session.embedding_spans = list(rebuilt_history_spans)
            session.mrope_positions = rebuilt_history_mrope_positions
            request_input_ids = array(
                "q", [*rebuilt_history_ids, *adapter_request.origin_input_ids]
            )
        else:
            request_input_ids = array("q", adapter_request.origin_input_ids)
        tokenized_input = TokenizedGenerateReqInput(
            rid=adapter_request.rid,
            input_text=None,
            input_ids=request_input_ids,
            input_embeds=None,
            mm_inputs=None,
            token_type_ids=None,
            sampling_params=adapter_request.sampling_params,
            logprob_start_len=adapter_request.logprob_start_len,
            session_params=SessionParams(id=native_session.session_id),
            stream=adapter_request.stream,
            return_logprob=adapter_request.return_logprob,
            return_sampling_mask=adapter_request.return_sampling_mask,
            lora_id=adapter_request.lora_id,
            custom_logit_processor=adapter_request.custom_logit_processor,
            require_reasoning=adapter_request.require_reasoning,
            return_hidden_states=adapter_request.return_hidden_states,
            return_routed_experts=adapter_request.return_routed_experts,
            routed_experts_start_len=adapter_request.routed_experts_start_len,
            priority=adapter_request.priority,
            routing_key=adapter_request.routing_key,
            extra_key=adapter_request.extra_key,
            cache_salt=adapter_request.cache_salt,
            http_worker_ipc=adapter_request.http_worker_ipc,
            top_logprobs_num=adapter_request.logprob.top_logprobs_num,
            token_ids_logprob=adapter_request.logprob.token_ids_logprob,
        )
        session_request = native_session.create_req(
            tokenized_input,
            adapter_request.tokenizer,
            self.bridge_scheduler.model_config.vocab_size,
            eos_token_ids=adapter_request.eos_token_ids,
        )
        if session_request.to_finish is not None:
            raise ValueError("native session rejected append")
        else:
            pass
        unit.session_request = session_request
        # note (Junnan Li): Native requests prepend retained turns to this unit's ids.
        offset = len(session_request.origin_input_ids) - len(
            adapter_request.origin_input_ids
        )
        # note (0xtoward): A cut edits SGLang's session in place, so SGLang must put exactly the kept history ahead of the unit.
        assert (
            history_cut is None or offset == history_length
        ), f"SGLang put {offset} history tokens ahead of the unit after a cut, not {history_length}"
        unit.native_offset = offset
        unit.prompt_length = len(adapter_request.origin_input_ids)
        request_data.session_history_length = offset
        positioned = request_positions(
            getattr(session, "mrope_positions", None),
            offset,
            unit.prompt_length,
            request_data.unit_mrope_positions,
        )
        if positioned is not None:
            full_positions, delta = positioned
            assert full_positions.shape[1] == offset + unit.prompt_length
            multimodal_inputs = MultimodalInputs(mm_items=[])
            multimodal_inputs.mrope_positions = full_positions
            multimodal_inputs.mrope_position_delta = torch.tensor(
                delta, dtype=torch.long
            )
            session_request.multimodal_inputs = multimodal_inputs
            unit.mrope_positions = full_positions
        else:
            pass
        unit.embedding_spans = [
            EmbeddingSpan(
                start=span.start + offset,
                end=span.end + offset,
                input_embeds=span.input_embeds,
            )
            for span in request_data.unit_embedding_spans
        ]
        if any(span.start < 0 for span in unit.embedding_spans):
            raise ValueError("embedding span precedes the native sequence")
        else:
            pass
        request_data.session_embedding_spans = [
            *session.embedding_spans,
            *unit.embedding_spans,
        ]
        # note (Junnan Li): Placeholder ids under embedding spans do not identify their rows, so such a unit stays out of the radix tree.
        session_request.skip_radix_cache_insert = bool(
            request_data.session_embedding_spans
            if rebuilt_history_ids is not None
            else unit.embedding_spans
        )
        session_request.logprob_start_len = adapter_request.logprob_start_len
        session_request._omni_prompt_cache_key = getattr(
            adapter_request, "_omni_prompt_cache_key", None
        )  # noqa: leading-underscore
        request_data.req = session_request
        if request_data.stage_payload is None:
            request_data.stage_payload = payload
        else:
            # Note (Junnan Li): An adapter that rewrote the unit's request keeps its payload; the stream builder reads the params from it.
            pass
        self.adapter.bind_request(unit.session_identity, request_data, unit)

    def drop_history(
        self, session: BridgeSession, native_session: Session, cut: HistoryCut
    ) -> None:
        """Drop the cut from an idle session's ids, KV and embedding spans; later positions move down."""
        record = self.bridge_scheduler.tree_cache.session_records().get(
            native_session.session_id
        )
        mrope_distances: torch.Tensor | None = None
        mrope_positions = getattr(session, "mrope_positions", None)
        if mrope_positions is None:
            pass
        else:
            total_length = (
                record.kv_committed_len
                if record is not None
                else mrope_positions.shape[1]
            )
            session.mrope_positions, mrope_distances = cut_session_positions(
                mrope_positions, cut, total_length
            )
        cut_token_ids(native_session, cut)
        # note (0xtoward): After an abort the session holds no KV, and the next unit re-prefills the shortened ids.
        hybrid = isinstance(
            self.bridge_scheduler.req_to_token_pool, HybridReqToTokenPool
        )
        if hybrid and not self.adapter.cuts_hybrid_history_in_place():
            # note (MayDomine): A replay hybrid cut invalidates every later recurrent state, so the session releases both its attention KV and linear-attention state and the next unit re-prefills the retained tokens.
            self.bridge_scheduler.tree_cache.release_session(native_session.session_id)
        elif record is not None and record.holds_kv:
            # note (MayDomine): An in-place hybrid cut moves only the full-attention KV rows and their positions; the linear-attention state stays as the checkpoint's window cut leaves it.
            cut_retained_kv(
                self.bridge_scheduler.tree_cache,
                self.bridge_scheduler.token_to_kv_pool_allocator.get_kvcache(),
                record,
                cut,
                self.adapter.shift_key_positions,
                draft_kv=self.draft_kv,
                position_distances=mrope_distances,
            )
        elif hybrid:
            # A hybrid slot without a KV row still holds a state slot; release it so the next unit starts clean.
            self.bridge_scheduler.tree_cache.release_session(native_session.session_id)
        else:
            pass
        session.embedding_spans = [
            EmbeddingSpan(
                start=cut.new_position(span.start),
                end=cut.new_position(span.end),
                input_embeds=span.input_embeds,
            )
            for span in session.embedding_spans
            if not cut.drops(span.start, span.end)
        ]
        logger.info(
            "Session %s: dropped %d history tokens in %d ranges, %d kept",
            native_session.session_id,
            cut.length,
            len(cut.ranges),
            native_session.committed_origin_len,
        )

    def release_append_unit(self, request_id: str) -> None:
        unit = self.units_by_request_id.pop(request_id, None)
        if unit is not None:
            self.adapter.on_abort(unit.session_identity, unit)
            streaming_session = self.bridge_scheduler.session_controller.get(
                unit.session_identity.id
            )
            if streaming_session is not None and unit.session_request is not None:
                if unit.is_draft:
                    self.adapter.keep_draft(
                        unit.session_identity, unit.session_request.output_ids
                    )
                    if streaming_session.turns.get(request_id) is unit.session_request:
                        # note (bianyutong): Retraction commits the unfinished draft to native history before putting it back in the queue.
                        self.rewind_streaming_session(
                            unit.session_identity.id, unit.native_offset
                        )
                    else:
                        pass
                    if (
                        unit.session_identity.id
                        in self.bridge_scheduler.tree_cache.session_records()
                    ):
                        self.trim_draft_kv(unit)
                    else:
                        pass
                else:
                    pass
                streaming_session.abort_req()
            else:
                pass
            session = self.sessions[unit.session_identity.id]
            session.unit = None
            waiting_request_id = self.take_waiting_request_id(unit)
            if waiting_request_id is not None:
                self.bridge_scheduler.abort(waiting_request_id)
            else:
                pass
            if unit.is_opening:
                self.close_session(session)
            else:
                pass
        else:
            pass

    def cancel(self, request_id: str) -> None:
        unit = self.units_by_request_id[request_id]
        if unit.is_draft:
            # note (bianyutong): Resolve the last forward before detaching its borrowed KV; the drain may finish the draft itself.
            self.drain()
            unit = self.units_by_request_id.get(request_id)
            if unit is None:
                return
            else:
                pass
        else:
            pass
        session_request = unit.session_request
        previous_cancelling_request_id = self.cancelling_request_id
        self.cancelling_request_id = request_id
        try:
            if not unit.is_enqueued:
                # note (Junnan Li): Before enqueue, release_append_unit must preserve the prior unit's KV.
                self.bridge_scheduler.abort(request_id)
                self.release_append_unit(request_id)
            else:
                assert (
                    session_request is not None
                ), f"enqueued session request {request_id} has no Req"
                # note (bianyutong): handle_batch_failure marks a failed forward's request to finish before aborting it; a failed draft's slot may hold unwritten KV, so it takes the ordinary release, which drops the whole session slot.
                is_failed = session_request.to_finish is not None
                draft_keeps_session_kv = (
                    unit.is_draft
                    and not is_failed
                    and session_request.kv
                    is self.bridge_scheduler.tree_cache.session_records().get(
                        unit.session_identity.id
                    )
                )
                is_queued = any(
                    queued_request is session_request
                    for queued_request in self.bridge_scheduler.waiting_queue
                )
                if is_queued:
                    # note (Junnan Li): Failed prefill admission may have restored the prior slot.
                    session_request.detach_kv()
                    session_request.session = None
                    self.bridge_scheduler.abort(request_id)
                    self.drain()
                    session_request.finish_outside_step(FINISH_ABORT())
                else:
                    if draft_keeps_session_kv:
                        session_request.detach_kv()
                    else:
                        pass
                    self.bridge_scheduler.abort(request_id)
                    self.drain()
                    session_request.finish_outside_step(FINISH_ABORT())
                    if not draft_keeps_session_kv:
                        self.bridge_scheduler.release_request_kv_cache(session_request)
                    else:
                        pass
                    if session_request.omni_data is not None:
                        self.bridge_scheduler.run_abort_callback(request_id)
                        session_request.omni_data = None
                    else:
                        pass
                self.release_append_unit(request_id)
        finally:
            self.cancelling_request_id = previous_cancelling_request_id

    def trim_draft_kv(self, unit: SessionUnit) -> None:
        """Release only the KV after the real history a draft borrowed."""
        tree_cache = self.bridge_scheduler.tree_cache
        record = tree_cache.session_records()[unit.session_identity.id]
        kept_token_count = min(unit.native_offset, record.kv_allocated_len)
        truncate_kv_row(tree_cache, record, kept_token_count)

    def result(
        self, unit: SessionUnit, request_data: SGLangARRequestData
    ) -> StagePayload | None:
        """The payload a finished unit sends on, None for a draft unit, whose output the adapter keeps; any other unit lets its session run a draft next."""
        if unit.is_draft:
            self.adapter.keep_draft(unit.session_identity, request_data.output_ids)
            return None
        else:
            self.sessions[unit.session_identity.id].draft_source_unit = unit
            return self.adapter.result(unit.session_identity, request_data)

    def start_drafts(self) -> list[tuple[StagePayload, SGLangARRequestData]]:
        """Open the draft unit of every session whose last unit finished and that has no input since, as payloads and requests to enqueue; none while any session's unit runs."""
        drafts: list[tuple[StagePayload, SGLangARRequestData]] = []
        if any(
            session.unit is not None and not session.unit.is_draft
            for session in self.sessions.values()
        ):
            return drafts
        else:
            pass
        for session in self.sessions.values():
            draft_source_unit = session.draft_source_unit
            session.draft_source_unit = None
            if draft_source_unit is None:
                continue
            else:
                pass
            payload = StagePayload(
                f"{draft_source_unit.request_id}-draft", OmniRequest(None), None
            )
            request_data = self.adapter.build_draft(
                session.session_identity, payload, draft_source_unit.chunk
            )
            if request_data is None:
                continue
            else:
                pass
            session.unit = SessionUnit(
                request_id=payload.request_id,
                session_identity=session.session_identity,
                stages=draft_source_unit.stages,
                chunk=draft_source_unit.chunk,
                is_prepared=True,
                is_draft=True,
            )
            self.units_by_request_id[payload.request_id] = session.unit
            drafts.append((payload, request_data))
        return drafts

    def check_session_capacity(
        self, request_id: str, request_data: SGLangARRequestData | None = None
    ) -> str | None:
        unit = self.units_by_request_id[request_id]
        session_request = unit.session_request
        assert (
            session_request is not None
        ), f"session capacity check {request_id} requires a session request"
        cache = self.bridge_scheduler.tree_cache
        records = cache.session_records()
        record = records.get(unit.session_identity.id)
        retained_kv_tokens = record.kv_allocated_len if record is not None else 0
        free_request_slots = self.bridge_scheduler.req_to_token_pool.free_slots
        unallocated_request_count = sum(
            active_append_unit is not unit
            and active_append_unit.session_request is not None
            and not active_append_unit.session_request.kv.holds_kv
            and active_append_unit.session_identity.id not in records
            for active_append_unit in self.units_by_request_id.values()
        )
        if (
            not retained_kv_tokens
            and len(free_request_slots)
            <= unallocated_request_count
            + REQUEST_TO_TOKEN_SLOTS_RESERVED_FOR_RETAINED_KV
        ):
            capacity_message = (
                "session request-to-token slots exhausted "
                "(one slot kept for a session that already holds KV)"
            )
        else:
            allocator = self.bridge_scheduler.token_to_kv_pool_allocator
            output_token_budget = int(
                session_request.sampling_params.max_new_tokens or 0
            )
            required_kv_slots = additional_kv_slots(
                len(session_request.origin_input_ids)
                + output_token_budget
                + self.speculative_reserve_tokens,
                retained_kv_tokens,
                allocator.page_size,
            )
            reserved_kv_slots = 0
            for active_append_unit in self.units_by_request_id.values():
                if (
                    active_append_unit is unit
                    or active_append_unit.session_request is None
                ):
                    continue
                else:
                    active_session_request = active_append_unit.session_request
                    active_record = records.get(active_append_unit.session_identity.id)
                    # note (0xtoward): Pending units have not taken their slot's KV yet.
                    allocated_kv_tokens = active_session_request.kv.kv_allocated_len + (
                        active_record.kv_allocated_len
                        if active_record is not None
                        and not active_session_request.kv.holds_kv
                        else 0
                    )
                    reserved_kv_slots += additional_kv_slots(
                        len(active_session_request.origin_input_ids)
                        + int(
                            active_session_request.sampling_params.max_new_tokens or 0
                        )
                        + self.speculative_reserve_tokens,
                        allocated_kv_tokens,
                        allocator.page_size,
                    )
            available_kv_slots = allocator.available_size() + cache.evictable_size()
            if (
                required_kv_slots + reserved_kv_slots > available_kv_slots
                and request_data is not None
                and not unit.is_draft
            ):
                # note (bianyutong): The draft goes before the input is refused; a check without the request data judges the input as it is.
                unit.prompt_length -= self.adapter.drop_draft(request_data)
                required_kv_slots = additional_kv_slots(
                    len(session_request.origin_input_ids)
                    + output_token_budget
                    + self.speculative_reserve_tokens,
                    retained_kv_tokens,
                    allocator.page_size,
                )
            else:
                pass
            if required_kv_slots + reserved_kv_slots > available_kv_slots:
                capacity_message = "session KV capacity exhausted"
            else:
                capacity_message = None
        return capacity_message

    def count_row_reusing_requests(
        self, waiting_queue: IndexedReqList, free_request_rows: int
    ) -> int:
        """Count queued units that reuse their slot's row, up to the first request no free row is left for."""
        records = self.bridge_scheduler.tree_cache.session_records()
        fresh_request_count = 0
        row_reusing_request_count = 0
        for queued_request in waiting_queue:
            session = queued_request.session
            if session is not None and session.streaming:
                record = records.get(session.session_id)
            else:
                record = None
            # note (Junnan Li): An aborted unit does not take its slot's row.
            if (
                record is not None
                and record.holds_kv
                and queued_request.to_finish is None
            ):
                row_reusing_request_count += 1
            elif fresh_request_count < free_request_rows:
                fresh_request_count += 1
            else:
                break
        return row_reusing_request_count

    def stream_messages(
        self,
        request_id: str,
        request_data: SGLangARRequestData,
        output: RequestOutput | None = None,
        *,
        should_flush: bool = False,
    ) -> Iterable[OutgoingMessage]:
        unit = self.units_by_request_id[request_id]
        if unit.is_draft:
            return
        else:
            pass
        if should_flush:
            chunks = self.adapter.flush(unit.session_identity, request_data)
        else:
            assert (
                output is not None
            ), f"session stream {request_id} requires request output"
            chunks = self.adapter.stream(unit.session_identity, request_data, output)
        for chunk in chunks:
            yield OutgoingMessage(
                request_id=request_id,
                type="stream",
                data=chunk.to_dict(),
                metadata={"modality": chunk.modality},
            )

    def complete(
        self, request_id: str, request_data: SGLangARRequestData | None = None
    ) -> None:
        unit = self.units_by_request_id.pop(request_id, None)
        if unit is not None:
            recorder = get_recorder()
            if recorder.is_active():
                record = self.bridge_scheduler.tree_cache.session_records().get(
                    unit.session_identity.id
                )
                allocator = self.bridge_scheduler.token_to_kv_pool_allocator
                available_kv_positions = int(allocator.available_size())
                kv_pool_capacity_positions = int(allocator.size)
                session_logical_length = (
                    0 if record is None else int(record.kv_allocated_len)
                )
                session_swa_evicted_length = (
                    0
                    if record is None
                    else int(record.get_evicted_seqlen(window_sub_pool_of(allocator)))
                )
                recorder.emit(
                    request_id=request_id,
                    stage=None,
                    event_name="session_kv_snapshot",
                    metadata={
                        "session_id": unit.session_identity.id,
                        "session_open_index": unit.session_identity.open_index,
                        "input_seq": unit.chunk.seq,
                        "cache_type": type(self.bridge_scheduler.tree_cache).__name__,
                        "kv_allocator_type": type(
                            self.bridge_scheduler.token_to_kv_pool_allocator
                        ).__name__,
                        "session_logical_length": session_logical_length,
                        "session_swa_evicted_length": session_swa_evicted_length,
                        "session_window_kv_positions": (
                            session_logical_length - session_swa_evicted_length
                        ),
                        "kv_pool_capacity_positions": kv_pool_capacity_positions,
                        "kv_pool_allocated_positions": (
                            kv_pool_capacity_positions - available_kv_positions
                        ),
                        "available_kv_positions": available_kv_positions,
                        "evictable_kv_positions": int(
                            self.bridge_scheduler.tree_cache.evictable_size()
                        ),
                    },
                )
            else:
                pass
            session = self.sessions[unit.session_identity.id]
            if unit.is_draft and unit.session_request is not None:
                # note (bianyutong): Native completion committed the draft to the session history; the rewind takes it back out.
                self.rewind_streaming_session(
                    unit.session_identity.id, unit.native_offset
                )
                self.trim_draft_kv(unit)
            elif not unit.is_draft:
                session.deferred_history_ids = None
                session.embedding_spans.extend(unit.embedding_spans)
                unit_mrope_positions = getattr(unit, "mrope_positions", None)
                if unit_mrope_positions is not None:
                    session.mrope_positions = unit_mrope_positions
                else:
                    pass
            else:
                pass
            session.unit = None
            waiting_request_id = self.take_waiting_request_id(unit)
            if waiting_request_id is not None:
                self.bridge_scheduler.dirty_deferred_request_ids.add(waiting_request_id)
            else:
                pass
            request = unit.session_request
            if self.draft_kv is not None and request is not None and request.output_ids:
                record = self.bridge_scheduler.tree_cache.session_records().get(
                    unit.session_identity.id
                )
                if record is not None:
                    # note (ruiling): A verify can cache the final output token; plain decode recomputes it next turn, after any history cut, so both must retain the same prefix.
                    record.truncate_committed(
                        len(request.origin_input_ids) + len(request.output_ids) - 1
                    )
                else:
                    pass
            else:
                pass
            if (
                not unit.is_draft
                and request_data is not None
                and request_data.input_embeds_are_projected
                and request_data.decode_input_embeds
            ):
                # Note (Junnan Li): A projected talker feeds each generated token back as a computed row, so a KV rebuild needs those rows, not the token embeddings.
                start = unit.native_offset + unit.prompt_length
                session.embedding_spans.append(
                    EmbeddingSpan(
                        start=start,
                        end=start + len(request_data.decode_input_embeds),
                        input_embeds=torch.stack(request_data.decode_input_embeds),
                    )
                )
            else:
                pass
        else:
            pass

    def close_streaming_session(self, session: BridgeSession) -> None:
        if session.unit is not None:
            # note (bianyutong): An interrupted opening must not recursively close the session.
            session.unit.is_opening = False
            self.bridge_scheduler.abort(session.unit.request_id)
        else:
            pass
        self.release_streaming_session(session.session_identity.id)

    def close_session(self, session: BridgeSession) -> list[StagePayload]:
        """Release the session; returns its read, answered."""
        self.close_streaming_session(session)
        self.adapter.close(session.session_identity)
        self.sessions.pop(session.session_identity.id)
        if session.output_read is None:
            return []
        else:
            session.output_read.data = {"closed": True}
            return [session.output_read]

    def close_open_sessions(self) -> None:
        adapter_failures: dict[str, Exception] = {}
        for session in list(self.sessions.values()):
            self.close_streaming_session(session)
            session_id = session.session_identity.id
            try:
                self.adapter.close(session.session_identity)
            except Exception as adapter_error:
                adapter_failures[session_id] = adapter_error
            else:
                self.sessions.pop(session_id)
        if not adapter_failures:
            return
        else:
            failure_text = "; ".join(
                f"{session_id}: {adapter_error}"
                for session_id, adapter_error in adapter_failures.items()
            )
            raise RuntimeError(
                f"AR session adapter cleanup failed for {failure_text}"
            ) from next(iter(adapter_failures.values()))
