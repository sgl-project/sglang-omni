"""Interaction bridges. No transport parsing or model-name dispatch."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Iterable
from dataclasses import replace
from typing import Protocol

from sglang_omni.admission import ContextExhaustedError, SessionCapacityExhaustedError
from sglang_omni.client.client import Client
from sglang_omni.proto.request import OmniRequest
from sglang_omni.proto.session import (
    DEFAULT_IDLE_TIMEOUT_S,
    OutputChunk,
    SessionIdentity,
    SessionLimits,
    TimedChunk,
)
from sglang_omni.proto.streams import PCM16_STEREO, PluginPort
from sglang_omni.serve.realtime.constants import CLOSE_REASON_INTERNAL
from sglang_omni.serve.realtime.output import (
    AudioDelta,
    OutputEvent,
    PluginChunk,
    TurnFailure,
)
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


class CoordinatorAdapter(InteractionAdapter):
    """Publish unit output after success, or stream audio/EOS outputs as they arrive when enabled."""

    def __init__(
        self,
        client: Client,
        *,
        request_builder: RequestBuilder,
        output_converter: OutputConverter,
        input_sample_rate_hz: int | None = None,
        atomic_consumption: bool = False,
        stream_eos_outputs: bool = False,
        deliver_partial_audio: bool = False,
        defer_output_conversion: bool = False,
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
        self.input_channels = 1
        self.limits = limits or SessionLimits()
        self.cleanup_timeout_s = self.limits.operation_timeout_s
        self.session_identity: SessionIdentity | None = None
        self.output_reader_task: asyncio.Task[None] | None = None
        self.active_unit: Unit | None = None
        self.active_input_sequence: int | None = None
        self.unit_completion: asyncio.Future[None] | None = None
        self.unit_output_events: list[OutputEvent] = []
        self.unit_output_bytes = 0
        self.unit_output_count = 0
        self.stream_eos_outputs: bool = stream_eos_outputs
        self.deliver_partial_audio = deliver_partial_audio
        self.defer_output_conversion = defer_output_conversion
        self.deferred_outputs: list[OutputChunk] = []
        self.deferred_output_bytes = 0
        self.output_sink: OutputSink | None = None
        self.reader_error: Exception | None = None
        self.is_closing = False

    def set_limits(self, runtime_limits: RuntimeLimits) -> None:
        self.cleanup_timeout_s = runtime_limits.cleanup_timeout_s
        self.limits = pipeline_limits_with_idle_backup(self.limits, runtime_limits)

    async def build_open_request(self, config: SessionConfiguration) -> OmniRequest:
        return self.request_builder(config)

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
        self.input_channels = config["audio"]["input"]["format"].get("channels", 1)
        self.output_sink = emit
        self.session_identity = await self.client.open_session(
            await self.build_open_request(config),
            limits=self.limits,
            session_id=session_id,
        )
        self.output_reader_task = asyncio.create_task(self.read_session_outputs())

    def reset_unit_outputs(self) -> None:
        self.unit_output_events.clear()
        self.unit_output_bytes = 0
        self.unit_output_count = 0
        self.deferred_outputs.clear()
        self.deferred_output_bytes = 0

    def queue_output_events(self, output: OutputChunk) -> int:
        audio_prefix_count = 0
        for event in self.output_converter(output):
            event_size_bytes = len(repr(event).encode())
            if (
                self.unit_output_count >= self.limits.max_output_chunks
                or self.unit_output_bytes + event_size_bytes
                > self.limits.max_output_bytes
            ):
                raise OutputBudgetError("native unit output budget exhausted")
            else:
                pass
            self.unit_output_events.append(event)
            self.unit_output_bytes += event_size_bytes
            self.unit_output_count += 1
            if self.deliver_partial_audio and isinstance(event, AudioDelta):
                audio_prefix_count = len(self.unit_output_events)
            else:
                pass
        return audio_prefix_count

    async def read_session_outputs(self) -> None:
        assert self.session_identity is not None and self.output_sink is not None
        try:
            async for output in self.client.session_outputs(self.session_identity):
                if (
                    output.kind == "data"
                    and (output.modality, output.format) in self.plugin_outputs
                ):
                    # Note (Junnan Li): A node downstream of the input node publishes after the unit's input_done under a later seq, so its chunks bypass the reply. An empty eos chunk only ends its stream, which sglang.output_chunk cannot carry.
                    if output.payload or not output.eos:
                        await self.output_sink(PluginChunk.from_output(output, None))
                    else:
                        pass
                elif output.input_seq != self.active_input_sequence:
                    continue
                elif output.kind == "input_done":
                    for deferred_output in self.deferred_outputs:
                        self.queue_output_events(deferred_output)
                    for event in self.unit_output_events:
                        await self.output_sink(event, self.active_unit)
                    self.reset_unit_outputs()
                    if (
                        self.unit_completion is not None
                        and not self.unit_completion.done()
                    ):
                        self.unit_completion.set_result(None)
                    else:
                        pass
                elif self.defer_output_conversion:
                    # note (GitWJW): A buffered chunked unit is not committed to the reply until input_done.
                    output_size_bytes = len(repr(output.payload).encode())
                    if (
                        len(self.deferred_outputs) >= self.limits.max_output_chunks
                        or self.deferred_output_bytes + output_size_bytes
                        > self.limits.max_output_bytes
                    ):
                        raise OutputBudgetError("native unit output budget exhausted")
                    else:
                        pass
                    self.deferred_outputs.append(output)
                    self.deferred_output_bytes += output_size_bytes
                else:
                    audio_prefix_count = self.queue_output_events(output)
                    if (
                        self.stream_eos_outputs
                        and self.active_unit is not None
                        and self.active_unit.eos
                    ):
                        eos_events = list(self.unit_output_events)
                        self.unit_output_events.clear()
                        for event in eos_events:
                            await self.output_sink(event, self.active_unit)
                    elif audio_prefix_count:
                        audio_prefix = self.unit_output_events[:audio_prefix_count]
                        del self.unit_output_events[:audio_prefix_count]
                        for event in audio_prefix:
                            await self.output_sink(event, self.active_unit)
                    else:
                        pass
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
            if self.unit_completion is not None and not self.unit_completion.done():
                self.unit_completion.set_exception(exc)
            else:
                await self.output_sink(TurnFailure("server_error", code, str(exc)))

    async def process(self, unit: Unit) -> int:
        assert self.input_sample_rate_hz is not None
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
            format="pcm16" if self.input_channels == 1 else PCM16_STEREO,
            eos=unit.eos,
        )
        await self.process_chunk(timed_chunk, unit)
        return unit.real_samples

    async def process_chunk(
        self, timed_chunk: TimedChunk, unit: Unit | None = None
    ) -> None:
        """Wait for input_done even when publishing EOS audio incrementally."""
        assert self.session_identity is not None
        if self.reader_error is not None:
            raise self.reader_error
        else:
            pass
        self.active_input_sequence = timed_chunk.seq
        self.active_unit = unit
        self.unit_completion = asyncio.get_running_loop().create_future()
        try:
            ready_observation = unit.ready_observation if unit is not None else None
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
            )
            await self.unit_completion
        finally:
            self.active_input_sequence = None
            self.active_unit = None
            self.unit_completion = None
            self.reset_unit_outputs()

    async def close(self) -> None:
        self.is_closing = True
        if self.unit_completion is not None:
            self.unit_completion.cancel()
        else:
            pass
        try:
            if self.session_identity is not None:
                await self.client.close_session(self.session_identity)
            else:
                pass
        finally:
            await cancel_local_tasks([self.output_reader_task], self.cleanup_timeout_s)
