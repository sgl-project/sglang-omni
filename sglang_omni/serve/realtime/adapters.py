"""Interaction bridges. No transport parsing or model-name dispatch."""

from __future__ import annotations

import asyncio
import logging
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from typing import Protocol

from sglang_omni.admission import ContextExhaustedError, SessionCapacityExhaustedError
from sglang_omni.client.client import Client
from sglang_omni.proto.request import OmniRequest
from sglang_omni.proto.session import (
    DEFAULT_IDLE_TIMEOUT_S,
    LM_STEP_MS_KEY,
    OutputChunk,
    SessionIdentity,
    SessionLimits,
    TimedChunk,
)
from sglang_omni.proto.streams import PluginPort
from sglang_omni.serve.realtime.constants import CLOSE_REASON_INTERNAL
from sglang_omni.serve.realtime.output import OutputEvent, PluginChunk, TurnFailure
from sglang_omni.serve.realtime.schema import SessionConfiguration
from sglang_omni.serve.realtime.task_cleanup import cancel_local_tasks
from sglang_omni.serve.realtime.types import (
    InteractionAdapter,
    OutputBudgetError,
    OutputSink,
    RuntimeLimits,
    Unit,
    failure_code,
    samples_to_ms,
)

logger = logging.getLogger(__name__)
RUNTIME_IDLE_TIMEOUT_PERIODS = 2


def pipeline_limits_with_idle_backup(
    pipeline_limits: SessionLimits, runtime_limits: RuntimeLimits
) -> SessionLimits:
    # note (Haiyang Luo): Leave time for runtime idle checks and native cleanup.
    pipeline_idle_timeout_seconds = max(
        DEFAULT_IDLE_TIMEOUT_S,
        pipeline_limits.idle_timeout_s,
        RUNTIME_IDLE_TIMEOUT_PERIODS * runtime_limits.idle_timeout_s
        + runtime_limits.cleanup_timeout_s
        + pipeline_limits.operation_timeout_s,
    )
    return replace(pipeline_limits, idle_timeout_s=pipeline_idle_timeout_seconds)


class RequestBuilder(Protocol):
    def __call__(self, config: SessionConfiguration, /) -> OmniRequest: ...


class OutputConverter(Protocol):
    def __call__(self, output: OutputChunk, /) -> Iterable[OutputEvent]: ...


@dataclass(eq=False)
class QueuedUnit:
    unit: Unit
    completion: asyncio.Future[int]
    output_events: list[OutputEvent] = field(default_factory=list)
    output_bytes: int = 0


class CoordinatorAdapter(InteractionAdapter):
    """Publish output after unit success."""

    def __init__(
        self,
        client: Client,
        *,
        request_builder: RequestBuilder,
        output_converter: OutputConverter,
        input_sample_rate_hz: int | None = None,
        atomic_consumption: bool = False,
        limits: SessionLimits | None = None,
        plugin_output_ports: tuple[PluginPort, ...] = (),
    ) -> None:
        if not atomic_consumption:
            raise ValueError("a producer atomic-consumption contract is required")
        else:
            pass
        self.client = client
        self.request_builder = request_builder
        self.output_converter = output_converter
        self.plugin_outputs = {
            (port.modality, port.format) for port in plugin_output_ports
        }
        self.input_sample_rate_hz = input_sample_rate_hz
        self.limits = limits or SessionLimits()
        self.cleanup_timeout_s = self.limits.operation_timeout_s
        self.session_identity: SessionIdentity | None = None
        self.output_reader_task: asyncio.Task[None] | None = None
        self.active_unit: Unit | None = None
        self.unit_completion: asyncio.Future[int] | None = None
        self.unit_output_events: list[OutputEvent] = []
        self.unit_output_bytes = 0
        # Note (Junnan Li): Units sent while an earlier one is in flight; each buffers
        # its outputs until the units before it are done.
        self.queued_units: deque[QueuedUnit] = deque()
        self.output_sink: OutputSink | None = None
        self.reader_error: Exception | None = None
        self.is_closing = False

    def set_limits(self, runtime_limits: RuntimeLimits) -> None:
        self.cleanup_timeout_s = runtime_limits.cleanup_timeout_s
        self.limits = pipeline_limits_with_idle_backup(self.limits, runtime_limits)

    async def open(
        self, session_id: str, config: SessionConfiguration, emit: OutputSink
    ) -> None:
        negotiated_sample_rate_hz = config["audio"]["input"]["format"]["rate"]
        if (
            self.input_sample_rate_hz is not None
            and self.input_sample_rate_hz != negotiated_sample_rate_hz
        ):
            raise ValueError(
                f"adapter input sample rate {self.input_sample_rate_hz} differs from "
                f"negotiated rate {negotiated_sample_rate_hz}"
            )
        else:
            self.input_sample_rate_hz = negotiated_sample_rate_hz
        self.output_sink = emit
        self.session_identity = await self.client.open_session(
            self.request_builder(config),
            limits=self.limits,
            session_id=session_id,
        )
        self.output_reader_task = asyncio.create_task(self.read_session_outputs())

    def reset_unit_outputs(self) -> None:
        self.unit_output_events.clear()
        self.unit_output_bytes = 0

    def activate_next_unit(self) -> None:
        if self.queued_units:
            queued_unit = self.queued_units.popleft()
            self.active_unit = queued_unit.unit
            self.unit_completion = queued_unit.completion
            self.unit_output_events = queued_unit.output_events
            self.unit_output_bytes = queued_unit.output_bytes
        else:
            self.active_unit = None
            self.unit_completion = None
            self.reset_unit_outputs()

    def buffer_unit_output(
        self, output_events: list[OutputEvent], output_bytes: int, event: OutputEvent
    ) -> int:
        """Returns the unit's buffered bytes with the event."""
        event_size_bytes = len(repr(event).encode())
        if (
            len(output_events) >= self.limits.max_output_chunks
            or output_bytes + event_size_bytes > self.limits.max_output_bytes
        ):
            raise OutputBudgetError("native unit output budget exhausted")
        else:
            pass
        output_events.append(event)
        return output_bytes + event_size_bytes

    async def read_session_outputs(self) -> None:
        assert self.session_identity is not None and self.output_sink is not None
        try:
            async for output in self.client.session_outputs(self.session_identity):
                queued_unit = next(
                    (
                        queued_unit
                        for queued_unit in self.queued_units
                        if queued_unit.unit.pipeline_sequence == output.input_seq
                    ),
                    None,
                )
                if (
                    output.kind == "data"
                    and (output.modality, output.format) in self.plugin_outputs
                ):
                    # Note (Junnan Li): A node downstream of the input node publishes after the unit's input_done under a later seq, so its chunks bypass the reply. An empty eos chunk only ends its stream, which sglang.output_chunk cannot carry.
                    if output.payload or not output.eos:
                        await self.output_sink(PluginChunk.from_output(output, None))
                    else:
                        pass
                elif queued_unit is not None:
                    # Note (Junnan Li): The coordinator reports units done in input
                    # order, so a queued unit only receives data.
                    for event in self.output_converter(output):
                        queued_unit.output_bytes = self.buffer_unit_output(
                            queued_unit.output_events, queued_unit.output_bytes, event
                        )
                elif (
                    self.active_unit is None
                    or output.input_seq != self.active_unit.pipeline_sequence
                ):
                    continue
                elif output.kind == "input_done":
                    if (
                        isinstance(output.payload, dict)
                        and LM_STEP_MS_KEY in output.payload
                    ):
                        self.model_step_ms = output.payload[LM_STEP_MS_KEY]
                    else:
                        pass
                    for event in self.unit_output_events:
                        await self.output_sink(event, self.active_unit)
                    self.reset_unit_outputs()
                    if (
                        self.unit_completion is not None
                        and not self.unit_completion.done()
                    ):
                        self.unit_completion.set_result(self.active_unit.real_samples)
                    else:
                        pass
                    self.activate_next_unit()
                else:
                    for event in self.output_converter(output):
                        self.unit_output_bytes = self.buffer_unit_output(
                            self.unit_output_events, self.unit_output_bytes, event
                        )
            if not self.is_closing:
                raise RuntimeError("session output stream closed")
            else:
                pass
        except Exception as exc:
            if ContextExhaustedError.matches(exc):
                code = ContextExhaustedError.CODE
            elif SessionCapacityExhaustedError.matches(exc):
                code = SessionCapacityExhaustedError.CODE
            else:
                code = failure_code(exc)
            if code == CLOSE_REASON_INTERNAL:
                logger.exception("Realtime session output reader failed")
            else:
                pass
            self.reader_error = exc
            for queued_unit in self.queued_units:
                if not queued_unit.completion.done():
                    queued_unit.completion.set_exception(exc)
                else:
                    pass
            if self.unit_completion is not None and not self.unit_completion.done():
                self.unit_completion.set_exception(exc)
            else:
                await self.output_sink(TurnFailure("server_error", code, str(exc)))

    async def process(self, unit: Unit) -> int:
        assert (
            self.session_identity is not None and self.input_sample_rate_hz is not None
        )
        if self.reader_error is not None:
            raise self.reader_error
        else:
            pass
        completion: asyncio.Future[int] = asyncio.get_running_loop().create_future()
        if self.active_unit is None:
            queued_unit = None
            self.active_unit = unit
            self.unit_completion = completion
        else:
            queued_unit = QueuedUnit(unit, completion)
            self.queued_units.append(queued_unit)
        start_ms = samples_to_ms(unit.start_sample, self.input_sample_rate_hz)
        end_ms = samples_to_ms(
            unit.start_sample + unit.real_samples, self.input_sample_rate_hz
        )
        timed_chunk = TimedChunk(
            "audio",
            start_ms,
            end_ms - start_ms,
            unit.pipeline_sequence,
            (
                unit.pcm
                if not unit.images
                else {"pcm": unit.pcm, "images": list(unit.images)}
            ),
            format="pcm16",
            eos=unit.eos,
        )
        tick_kwargs = {} if unit.tick is None else {"tick": unit.tick}
        try:
            ready_observation = unit.ready_observation
            await self.client.append_session(
                self.session_identity,
                timed_chunk,
                ready_timestamp_ns=(
                    ready_observation.timestamp_ns
                    if ready_observation is not None
                    else None
                ),
                ready_run_id=(
                    ready_observation.run_id if ready_observation is not None else None
                ),
                **tick_kwargs,
            )
            return await completion
        finally:
            if self.active_unit is unit:
                self.activate_next_unit()
            elif queued_unit in self.queued_units:
                self.queued_units.remove(queued_unit)
            else:
                pass

    async def close(self) -> None:
        self.is_closing = True
        try:
            if self.session_identity is not None:
                await self.client.close_session(self.session_identity)
            else:
                pass
        finally:
            await cancel_local_tasks([self.output_reader_task], self.cleanup_timeout_s)
