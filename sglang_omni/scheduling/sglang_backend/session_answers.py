# SPDX-License-Identifier: Apache-2.0
"""Answers that an AR session writes in the background while it takes the next input."""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping
from dataclasses import replace

from sglang.srt.managers.schedule_batch import Req

from sglang_omni.admission import QueueFullError
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import SessionIdentity, SessionOperation, TimedChunk
from sglang_omni.scheduling.message import OutgoingMessage, put_messages
from sglang_omni.scheduling.sglang_backend.ar_session import (
    AnswerEndReason,
    ARSessionAdapter,
    ARSessionBridge,
    BridgeScheduler,
    BridgeSession,
    SessionAnswer,
    SessionKV,
    SessionUnit,
)
from sglang_omni.scheduling.sglang_backend.request_data import (
    FINISH_LENGTH_KIND,
    SGLangARRequestData,
)
from sglang_omni.scheduling.sglang_backend.shared_session_history import (
    SharedSessionHistory,
)
from sglang_omni.scheduling.types import RequestOutput

logger = logging.getLogger(__name__)


class AnsweringSessionBridge(ARSessionBridge):
    """The bridge of an adapter whose sessions answer; one without answers runs on the plain bridge and pays nothing for this."""

    def __init__(
        self, bridge_scheduler: BridgeScheduler, adapter: ARSessionAdapter
    ) -> None:
        super().__init__(bridge_scheduler, adapter)
        # note (Yanchuan): Oldest first, the order in which a session over its limit gives answers up.
        self.answers_by_request_id: dict[str, SessionAnswer] = {}
        # note (Yanchuan): The units that finished since the last start of answers.
        self.unanswered_units: list[SessionUnit] = []
        # note (Yanchuan): A unit can sample its tokens and still end in an error, and then nothing answers it.
        self.failed_unit_ids: set[str] = set()
        streaming_sessions = bridge_scheduler.tree_cache.session
        # note (Yanchuan): None unless the engine was built to lend a session's history to its answers.
        self.shared_history: SharedSessionHistory | None = (
            streaming_sessions
            if isinstance(streaming_sessions, SharedSessionHistory)
            else None
        )

    def is_borrowing(self, request_id: str) -> bool:
        """Whether the request is an answer that reads its session's history in place."""
        return self.shared_history is not None and self.shared_history.is_borrowing(
            request_id
        )

    def apply_operation(
        self, payload: StagePayload, operation: SessionOperation
    ) -> list[StagePayload]:
        session = self.sessions.get(operation.session_identity.id)
        max_open_sessions = self.adapter.max_open_sessions
        if (
            operation.operation == "open"
            and session is None
            and max_open_sessions is not None
            and len(self.sessions) >= max_open_sessions
        ):
            raise QueueFullError(
                f"{QueueFullError.MESSAGE} This server has at most {max_open_sessions} sessions open at once."
            )
        elif (
            operation.operation == "control"
            and session is not None
            and session.session_identity == operation.session_identity
        ):
            assert operation.chunk is not None, "control operation carries no event"
            answer_request_id = self.adapter.answer_to_cancel(
                session.session_identity, operation.chunk
            )
            if answer_request_id is not None:
                self.cancel_answer(answer_request_id, "cancelled")
                # note (Yanchuan): Cancelling an answer leaves the session's unit running, even for a control sent to preempt.
                operation = replace(operation, should_preempt=False)
            else:
                pass
        else:
            pass
        return super().apply_operation(payload, operation)

    def prepare_unit(self, unit: SessionUnit, payload: StagePayload) -> bool:
        session_id = unit.session_identity.id
        if (
            unit.is_prepared
            or session_id in self.bridge_scheduler.tree_cache.session_records()
        ):
            pass
        else:
            # note (Yanchuan): After a failed unit the session has let go of its history. This one starts another, so the answers on the old one end here.
            self.end_answers_on_archived_history(session_id)
        return super().prepare_unit(unit, payload)

    def release_streaming_session(self, session_id: str) -> None:
        # note (Yanchuan): The engine has room for two histories of a session, the one released here and the next one.
        self.end_answers_on_archived_history(session_id)
        super().release_streaming_session(session_id)

    def end_answers_on_archived_history(self, session_id: str) -> None:
        """End the answers that read a history the session has let go of before."""
        if self.shared_history is None:
            pass
        else:
            for request_id in self.shared_history.borrowers_of_archived_history(
                session_id
            ):
                self.cancel_answer(request_id, "capacity")

    def start_answers(self) -> list[tuple[StagePayload, SGLangARRequestData]]:
        """Open the answers to the units that finished since the last call, as payloads and requests to enqueue; a session at its limit first gives up its oldest answer. A lent history is already held by the answers returned."""
        answers: list[tuple[StagePayload, SGLangARRequestData]] = []
        unanswered_units, self.unanswered_units = self.unanswered_units, []
        for unit in unanswered_units:
            session = self.sessions.get(unit.session_identity.id)
            if (
                session is None
                or session.session_identity != unit.session_identity
                or session.continuation_failure is not None
                or session.has_dropped_read
            ):
                continue
            else:
                pass
            try:
                request_data = self.adapter.build_answer(
                    session.session_identity, unit, session.embedding_spans
                )
            except Exception as error:
                self.fail_session_output(session, error)
                continue
            if request_data is None:
                continue
            else:
                pass
            request_id = f"{unit.request_id}-answer"
            assert (
                request_data.req.rid == request_id
            ), f"session adapter named an answer {request_data.req.rid}, expected {request_id}"
            request_data.is_session_answer = True
            if session.embedding_spans:
                # note (Yanchuan): As for a unit, placeholder ids under embedding spans do not identify their rows, so the answer stays out of the radix tree.
                request_data.req.skip_radix_cache_insert = True
            else:
                pass
            running_request_ids = self.running_answer_ids(session.session_identity)
            if len(running_request_ids) >= self.adapter.max_answers_per_session:
                self.cancel_answer(running_request_ids[0], "evicted")
            else:
                pass
            if session.continuation_failure is not None:
                # note (Yanchuan): The adapter broke on the evicted answer, which failed the session, and a failed session starts no further answers.
                continue
            else:
                pass
            self.answers_by_request_id[request_id] = SessionAnswer(
                request_id=request_id,
                session_identity=session.session_identity,
                stages=unit.stages,
                request_data=request_data,
            )
            if self.shared_history is not None:
                # note (Yanchuan): Only here is the session's state still the one its unit left, because the next unit rewrites it in place. The evicted answer went first, because the engine has a row and a state slot for the running answers only.
                try:
                    request_data.is_sharing_history = self.shared_history.lend(
                        session.session_identity.id, request_data.req
                    )
                except Exception as error:
                    self.fail_answer(request_id, error)
                    continue
                if not request_data.is_sharing_history:
                    self.cancel_answer(request_id, "capacity")
                    continue
                else:
                    pass
            else:
                pass
            answers.append(
                (StagePayload(request_id, OmniRequest(None), None), request_data)
            )
        return answers

    def running_answer_ids(self, session_identity: SessionIdentity) -> list[str]:
        """The requests of a session's answers, oldest first."""
        return [
            answer.request_id
            for answer in self.answers_by_request_id.values()
            if answer.session_identity == session_identity
        ]

    def stream_answer(
        self, request_id: str, output: RequestOutput
    ) -> list[OutgoingMessage]:
        """The messages one more output of an answer sends."""
        answer = self.answers_by_request_id[request_id]
        return self.read_messages(answer, self.adapter.stream_answer(answer, output))

    def answer_result(self, request_data: SGLangARRequestData) -> None:
        """An answer sends no result: its last chunks go out when it completes, once no error can follow them."""

    def complete(
        self, request_id: str, request_data: SGLangARRequestData | None = None
    ) -> None:
        unit = self.units_by_request_id.get(request_id)
        super().complete(request_id, request_data)
        if request_id in self.answers_by_request_id:
            assert request_data is not None, f"answer {request_id} ended without data"
            is_cut_off = request_data.finish_reason == FINISH_LENGTH_KIND
            try:
                self.finish_answer(request_id, "length" if is_cut_off else "finished")
            except Exception as error:
                self.fail_answer(request_id, error)
        elif request_id in self.failed_unit_ids:
            self.failed_unit_ids.discard(request_id)
        elif unit is None or unit.is_draft or unit.session_request is None:
            pass
        else:
            self.unanswered_units.append(unit)

    def release_append_unit(self, request_id: str) -> None:
        self.failed_unit_ids.discard(request_id)
        super().release_append_unit(request_id)

    def finish_answer(self, request_id: str, end_reason: AnswerEndReason) -> None:
        """Send an answer's last chunks and forget it; the session's last one lets a waiting end of input through."""
        answer = self.answers_by_request_id[request_id]
        put_messages(
            self.bridge_scheduler.outbox,
            self.read_messages(answer, self.adapter.finish_answer(answer, end_reason)),
        )
        # note (Yanchuan): Until here an error in the adapter still finds the answer, and through it the session to fail.
        self.answers_by_request_id.pop(request_id)
        session = self.sessions[answer.session_identity.id]
        if (
            session.waiting_end_of_input_id
            in self.bridge_scheduler.deferred_request_payloads
            and not self.running_answer_ids(answer.session_identity)
        ):
            # note (Yanchuan): The next pass routes it again. The session keeps the id, so a scheduler that stops before that pass still answers it.
            self.bridge_scheduler.dirty_deferred_request_ids.add(
                session.waiting_end_of_input_id
            )
        else:
            pass

    def cancel_answer(self, request_id: str, end_reason: AnswerEndReason) -> None:
        """End a running answer early and free what it holds; an answer that already ended is left alone."""
        # note (Yanchuan): A launched forward still writes the answer's KV, and resolving it may end the answer by itself.
        self.drain()
        if request_id not in self.answers_by_request_id:
            return
        else:
            pass
        try:
            self.finish_answer(request_id, end_reason)
        except Exception as error:
            self.fail_answer(request_id, error)
        # note (Yanchuan): The answer is forgotten by now, so its abort sends nothing.
        self.bridge_scheduler.abort(request_id, defer_running_cleanup=False)

    def end_answer_out_of_room(self, request_id: str) -> None:
        """End an answer that lost its KV. One the bridge already forgot has sent its error, and only gives back what it still holds."""
        if request_id in self.answers_by_request_id:
            self.cancel_answer(request_id, "capacity")
        else:
            # note (Yanchuan): A running answer that goes over its time limit is forgotten at once, but its cleanup waits for its next decode.
            self.bridge_scheduler.abort(request_id, defer_running_cleanup=False)

    def handle_abort(self, request_id: str) -> None:
        """React to an abort that no unit answers for: of an answer, or of the read of a session."""
        if request_id in self.answers_by_request_id:
            # note (Yanchuan): An answer never outlives its request. The bridge forgets the answers it ends itself first, so this one was dropped by something else, such as the abort that tells a follower rank of its leader's timeout.
            self.fail_answer(request_id, RuntimeError("answer was aborted"))
        else:
            for session in self.sessions.values():
                if (
                    session.output_read is not None
                    and session.output_read.request_id == request_id
                ):
                    # note (Yanchuan): The client left. An end of input that waits for the answers would keep its session from being cleaned up.
                    session.has_dropped_read = True
                    for answer_request_id in self.running_answer_ids(
                        session.session_identity
                    ):
                        self.cancel_answer(answer_request_id, "cancelled")
                    self.release_failed_answers(session)
                else:
                    pass

    def handle_error(self, request_id: str, error: Exception) -> bool:
        """Take the error of an answer to its session; returns whether it was one."""
        if request_id in self.answers_by_request_id:
            self.fail_answer(request_id, error)
            return True
        elif request_id in self.units_by_request_id:
            self.failed_unit_ids.add(request_id)
            return False
        else:
            return False

    def fail_answer(self, request_id: str, error: Exception) -> None:
        """Forget a broken answer and fail its session."""
        answer = self.answers_by_request_id.pop(request_id)
        session = self.sessions[answer.session_identity.id]
        session.failed_answer_ids.append(request_id)
        self.fail_session_output(session, error)

    def release_failed_answers(self, session: BridgeSession) -> None:
        """Give back at once what the failed answers of a session still hold."""
        if session.failed_answer_ids:
            self.drain()
        else:
            pass
        for request_id in session.failed_answer_ids:
            self.bridge_scheduler.abort(request_id, defer_running_cleanup=False)

    def fail_session_output(self, session: BridgeSession, error: Exception) -> None:
        """Fail the session's read and the end of input that waits for its answers; every later append is refused with the error."""
        logger.error(
            f"Session {session.session_identity.id} failed on an answer: {error}",
            exc_info=error,
        )
        if session.continuation_failure is not None:
            # note (Yanchuan): An earlier answer failed the read already, and nothing waits behind a failed session.
            return
        else:
            pass
        session.continuation_failure = str(error)
        end_of_input = self.take_end_of_input(session)
        # note (Yanchuan): A follower's stage takes any error for a crash, so only the entry rank reports it.
        if self.bridge_scheduler.is_entry_rank:
            for payload in (session.output_read, end_of_input):
                if payload is not None:
                    self.bridge_scheduler.outbox.put(
                        OutgoingMessage(
                            request_id=payload.request_id, type="error", data=error
                        )
                    )
                else:
                    pass
        else:
            pass

    def read_messages(
        self, answer: SessionAnswer, chunks: Iterable[TimedChunk]
    ) -> list[OutgoingMessage]:
        """Address an answer's chunks to its session's read, the one request the stage knows for output outside an append."""
        output_read = self.sessions[answer.session_identity.id].output_read
        if output_read is None:
            raise RuntimeError("session has no output reader")
        else:
            messages = [
                OutgoingMessage(
                    request_id=output_read.request_id,
                    type="stream",
                    data=chunk.to_dict(),
                    metadata={"modality": chunk.modality},
                )
                for chunk in chunks
            ]
        # note (Yanchuan): Every rank runs the adapter, whose state shapes later units; only the entry rank sends.
        return messages if self.bridge_scheduler.is_entry_rank else []

    def defer_end_of_input(
        self, payload: StagePayload, operation: SessionOperation
    ) -> bool:
        """Hold an empty end-of-input append back while answers of its session run; returns whether it waits."""
        chunk = operation.chunk
        session = self.sessions.get(operation.session_identity.id)
        if (
            chunk is None
            or not chunk.eos
            or chunk.duration_ms != 0
            or not isinstance(chunk.payload, bytes)
            or chunk.payload
            or session is None
            or session.continuation_failure is not None
            or not self.running_answer_ids(operation.session_identity)
        ):
            return False
        elif (
            session.waiting_end_of_input_id
            in self.bridge_scheduler.deferred_request_payloads
        ):
            raise ValueError("session already has a pending append")
        else:
            session.waiting_end_of_input_id = payload.request_id
            self.bridge_scheduler.deferred_request_payloads[payload.request_id] = (
                payload
            )
            return True

    def take_end_of_input(self, session: BridgeSession) -> StagePayload | None:
        """Stop holding the session's end of input back; None when none waits or its request was aborted."""
        request_id = session.waiting_end_of_input_id
        session.waiting_end_of_input_id = None
        if request_id is None:
            return None
        else:
            self.bridge_scheduler.dirty_deferred_request_ids.discard(request_id)
            return self.bridge_scheduler.deferred_request_payloads.pop(request_id, None)

    def reuses_row(self, queued_request: Req, records: Mapping[str, SessionKV]) -> bool:
        """An answer that reads its session's history in place got a row with it."""
        return self.is_borrowing(queued_request.rid) or super().reuses_row(
            queued_request, records
        )

    def close_streaming_session(self, session: BridgeSession) -> None:
        end_of_input = self.take_end_of_input(session)
        for request_id in self.running_answer_ids(session.session_identity):
            self.cancel_answer(request_id, "cancelled")
        self.release_failed_answers(session)
        if end_of_input is not None:
            end_of_input.data = {"closed": True}
            self.bridge_scheduler.outbox.put(
                OutgoingMessage(
                    request_id=end_of_input.request_id, type="result", data=end_of_input
                )
            )
        else:
            pass
        super().close_streaming_session(session)
