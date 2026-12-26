# SPDX-License-Identifier: Apache-2.0
"""An AR session adapter that answers its steps, the operations that drive it through the scheduler's event loop, and readers of what comes out."""

from collections.abc import Iterable, Sequence

from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import (
    SESSION_METADATA_KEY,
    SessionIdentity,
    SessionOperation,
    SessionOperationKind,
    TimedChunk,
)
from sglang_omni.scheduling.message import OutgoingMessage
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from sglang_omni.scheduling.sglang_backend.ar_session import (
    AnswerEndReason,
    ARSessionPreparation,
    SessionAnswer,
    SessionUnit,
)
from sglang_omni.scheduling.sglang_backend.request_data import (
    EmbeddingSpan,
    SGLangARRequestData,
)
from sglang_omni.scheduling.types import RequestOutput
from tests.unit_test.fixtures.pipeline_fakes import drain_queue
from tests.unit_test.fixtures.session_scheduler import run_pass
from tests.unit_test.fixtures.tiny_speculative_session import (
    TinyTextAdapter,
    plain_payload,
    session_payload,
)

STAGE = "tiny"
SILENCE, RESPONSE, TEXT = 20, 21, 22
ANSWER_LENGTH = 6


class AnsweringAdapter(TinyTextAdapter):
    """Answers a step that sampled the response token; session-2 is answered in turn 2."""

    max_answers_per_session = 3

    def finish_input(
        self, session_identity: SessionIdentity, payload: StagePayload
    ) -> StagePayload:
        return payload

    def build_answer(
        self,
        session_identity: SessionIdentity,
        unit: SessionUnit,
        history_spans: Sequence[EmbeddingSpan],
    ) -> SGLangARRequestData | None:
        if unit.session_request.output_ids[-1] == SILENCE:
            return None
        else:
            prompt = [*unit.session_request.origin_input_ids, RESPONSE]
            payload = plain_payload(f"{unit.request_id}-answer", prompt, ANSWER_LENGTH)
            return self.build(session_identity, unit.chunk, payload)

    def chunk(self, answer: SessionAnswer, event: str) -> TimedChunk:
        turn = int(answer.request_id.split("-")[1])
        return TimedChunk("text", 0, 0, 0, {"event": event}, turn=turn)

    def stream_answer(
        self, answer: SessionAnswer, output: RequestOutput
    ) -> Iterable[TimedChunk]:
        return [self.chunk(answer, "text")]

    def finish_answer(
        self, answer: SessionAnswer, end_reason: AnswerEndReason
    ) -> Iterable[TimedChunk]:
        return [self.chunk(answer, end_reason)]

    def answer_to_cancel(
        self, session_identity: SessionIdentity, event: TimedChunk
    ) -> str | None:
        return event.payload.get("cancelled_answer")


def operation_payload(
    request_id: str,
    operation: SessionOperationKind,
    session_id: str = "session",
    *,
    chunk: TimedChunk | None = None,
    should_preempt: bool = False,
    data: dict[str, list[int] | int] | None = None,
) -> StagePayload:
    session_operation = SessionOperation(
        operation, SessionIdentity(session_id), (STAGE,), chunk, should_preempt
    )
    metadata = {SESSION_METADATA_KEY: session_operation.to_dict()}
    return StagePayload(request_id, OmniRequest(None, metadata=metadata), data)


def step(
    scheduler: OmniScheduler,
    request_id: str,
    *,
    is_answered: bool = False,
    token_ids: Sequence[int] = (1, 2),
    sampled_count: int = 1,
    is_rebuilt: bool = False,
) -> StagePayload:
    """The append session-1 of the session named session, with the scripts of what it and its answer sample; a rebuilt one, which has to run in the next pass, starts the history over."""
    scripts = scheduler.model_runner.token_ids_by_request_id
    scripts[request_id] = [RESPONSE if is_answered else SILENCE] * sampled_count
    scripts[f"{request_id}-answer"] = [TEXT] * ANSWER_LENGTH
    preparation = ARSessionPreparation(reset_history=is_rebuilt)
    scheduler.session_bridge.adapter.next_preparation = preparation
    session_id = request_id.split("-")[0]
    return session_payload(session_id, request_id, list(token_ids), sampled_count)


def end_of_input() -> StagePayload:
    chunk = TimedChunk("video", 0, 0, 0, b"", eos=True)
    return operation_payload("end", "append", chunk=chunk)


def open_session(scheduler: OmniScheduler, session_id: str = "session") -> None:
    run_pass(
        scheduler,
        operation_payload(f"open-{session_id}", "open", session_id),
        operation_payload(f"read-{session_id}", "read", session_id),
    )
    assert [message.type for message in take_messages(scheduler)] == ["result"]


def run_until_idle(scheduler: OmniScheduler) -> None:
    for _ in range(16):
        run_pass(scheduler)
    assert not scheduler.active_request_ids()


def take_messages(scheduler: OmniScheduler) -> list[OutgoingMessage]:
    messages = drain_queue(scheduler.outbox)
    assert not any(
        message.request_id.endswith("-answer") for message in messages
    ), "the stage does not know an answer's request"
    return messages


def answer_ends(
    messages: Iterable[OutgoingMessage], session_id: str = "session"
) -> list[tuple[int, str]]:
    """The turn of each answer that ended on the session's read, and why."""
    chunks = [
        message.data
        for message in messages
        if message.type == "stream" and message.request_id == f"read-{session_id}"
    ]
    ends = [(chunk["turn"], chunk["payload"]["event"]) for chunk in chunks]
    return [end for end in ends if end[1] != "text"]


def results(messages: Iterable[OutgoingMessage]) -> list[str]:
    """The requests that were answered, in order."""
    return [message.request_id for message in messages if message.type == "result"]


def errors(messages: Iterable[OutgoingMessage]) -> dict[str, str]:
    failed = [message for message in messages if message.type == "error"]
    errors_by_request_id = {message.request_id: str(message.data) for message in failed}
    assert len(errors_by_request_id) == len(failed), "a request fails once"
    return errors_by_request_id


def running_answers(scheduler: OmniScheduler) -> list[str]:
    return list(scheduler.session_bridge.answers_by_request_id)
