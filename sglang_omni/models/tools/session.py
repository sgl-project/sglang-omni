# SPDX-License-Identifier: Apache-2.0
"""Adapt Python tool functions to a CPU Session stage."""

import asyncio
import contextvars
import logging
import threading
from concurrent.futures import Future, wait

from sglang_omni.models.tools.runner import ToolRunner
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import SessionIdentity, TimedChunk
from sglang_omni.proto.streams import TOOL_CALL
from sglang_omni.proto.tools import (
    ToolCall,
    ToolResponse,
    tool_calls_of,
    tool_response_chunk,
)
from sglang_omni.scheduling.session import (
    DEFAULT_MAX_CONCURRENCY,
    DEFAULT_MAX_OPEN_SESSIONS,
    SessionContext,
    SessionHooks,
    SessionScheduler,
)

logger = logging.getLogger(__name__)

CANCEL_POLL_SECONDS = 0.01


class ToolHooks(SessionHooks):
    """The tools as a stage: one node of a Session graph, answering inside the append that carried the call."""

    def __init__(self, runner: ToolRunner) -> None:
        self.runner = runner
        self.slots = threading.BoundedSemaphore(DEFAULT_MAX_CONCURRENCY)

    def open(self, session_identity: SessionIdentity, request: OmniRequest) -> None:
        pass

    def close(self, session_identity: SessionIdentity) -> None:
        pass

    def run_calls(
        self, calls: list[ToolCall], cancelled: threading.Event
    ) -> list[ToolResponse]:
        if cancelled.is_set():
            return []
        elif not self.slots.acquire(blocking=False):
            return [
                ToolResponse(
                    id=call.id, name=call.name, response={"error": "tool stage busy"}
                )
                for call in calls
            ]
        else:
            result: Future[list[ToolResponse]] = Future()
            batch_context = contextvars.copy_context()

        async def respond_async(call: ToolCall) -> ToolResponse:
            task = asyncio.create_task(self.runner.respond(call), context=batch_context)
            while not task.done():
                if cancelled.is_set():
                    task.cancel()
                    break
                else:
                    await asyncio.wait([task], timeout=CANCEL_POLL_SECONDS)
            return await task

        def execute() -> None:
            try:
                responses: list[ToolResponse] = []
                with asyncio.Runner() as loop:
                    for call in calls:
                        if cancelled.is_set():
                            break
                        elif self.runner.is_async(call):
                            responses.append(loop.run(respond_async(call)))
                        else:
                            responses.append(
                                batch_context.copy().run(self.runner.respond_sync, call)
                            )
            except BaseException as error:
                self.slots.release()
                result.set_exception(error)
            else:
                self.slots.release()
                result.set_result(responses)

        # note (sena1818): A cancelled append must release its session lock even if the tool never returns.
        try:
            threading.Thread(target=execute, daemon=True).start()
        except RuntimeError:
            self.slots.release()
            raise
        while not cancelled.is_set() and not result.done():
            wait([result], timeout=CANCEL_POLL_SECONDS)
        return [] if cancelled.is_set() else result.result()

    def append(
        self, chunk: TimedChunk, payload: StagePayload, context: SessionContext
    ) -> StagePayload:
        if chunk.format == TOOL_CALL:
            calls = tool_calls_of(chunk)
            responses = self.run_calls(calls, context.cancelled)
            if context.cancelled.is_set():
                payload.data = {}
                return payload
            else:
                pass
            for call, answered in zip(calls, responses):
                logger.info(
                    "tool %s %s(%s) -> %s turn=%s",
                    call.id,
                    call.name,
                    call.arguments,
                    answered.response,
                    chunk.turn,
                )
            response = tool_response_chunk(responses, chunk.turn)
            context.emit(
                TimedChunk(
                    response.modality,
                    chunk.t_start_ms,
                    0,
                    chunk.seq,
                    response.payload,
                    format=response.format,
                    turn=response.turn,
                )
            )
        else:
            raise ValueError("the tool stage takes tool_call chunks")
        payload.data = {}
        return payload


def create_tool_scheduler(
    tools: dict[str, str], *, max_open_sessions: int = DEFAULT_MAX_OPEN_SESSIONS
) -> SessionScheduler:
    return SessionScheduler(
        ToolHooks(ToolRunner.from_paths(tools)), max_open_sessions=max_open_sessions
    )
