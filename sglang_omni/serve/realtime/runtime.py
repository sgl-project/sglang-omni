"""Bounded, transport independent realtime session ownership and media clocks."""

from __future__ import annotations

import asyncio
import copy
import logging
import math
import time
import uuid
from collections import deque
from collections.abc import AsyncIterator
from contextvars import ContextVar
from dataclasses import dataclass, replace
from typing import Literal

from sglang_omni.admission import (
    ContextExhaustedError,
    QueueFullError,
    SessionCapacityExhaustedError,
)
from sglang_omni.profiler.duplex_events import (
    SessionUnitReadyObservation,
    capture_session_unit_ready,
)
from sglang_omni.serve.realtime.constants import (
    CLOSE_REASON_CLEANUP_TIMEOUT,
    CLOSE_REASON_CLIENT_CLOSED,
    CLOSE_REASON_DISCONNECT,
    CLOSE_REASON_IDLE_TIMEOUT,
    CLOSE_REASON_INTERNAL,
    CLOSE_REASON_OUTPUT_BUDGET_EXHAUSTED,
    CLOSE_REASON_SESSION_UPDATE_TIMEOUT,
)
from sglang_omni.serve.realtime.control import (
    Accepted,
    Cleared,
    Closed,
    ControlEvent,
    Created,
    Drained,
    Ended,
    Failure,
    ImageAccepted,
    UnitCompleted,
    Updated,
)
from sglang_omni.serve.realtime.host_load import report_host_load
from sglang_omni.serve.realtime.lateness import UnitLatenessMonitor
from sglang_omni.serve.realtime.negotiation import SessionNegotiation
from sglang_omni.serve.realtime.output import (
    OutputEvent,
    PlaybackControl,
    ResponseStatus,
    TurnFailure,
)
from sglang_omni.serve.realtime.output_buffer import OutputBuffer
from sglang_omni.serve.realtime.schema import (
    DEFAULT_MAX_TAIL_UNITS,
    GrantedCapabilities,
    SessionConfiguration,
    SessionState,
)
from sglang_omni.serve.realtime.task_cleanup import cancel_local_tasks
from sglang_omni.serve.realtime.types import (
    PCM16_BYTES_PER_SAMPLE,
    AdapterFactory,
    Capabilities,
    Envelope,
    InteractionAdapter,
    OutputBudgetError,
    ProtocolError,
    RuntimeLimits,
    SessionOpenTimeoutError,
    Unit,
    failure_code,
)

logger = logging.getLogger(__name__)

MAX_FRAME_LOOKAHEAD_UNITS = 2
MAX_FAILURE_MESSAGE_CHARS = 512
MAX_INJECTED_TEXT_CHARS = 3000
MAX_PENDING_TEXT_INJECTIONS = 64
MAX_PENDING_COMMANDS = 64
MEDIA_TIME_TOLERANCE_MS = 1e-7


@dataclass(kw_only=True)
class PendingCallOutput:
    before_unit_index: int
    call_id: str
    output: str
    completion: asyncio.Future[None]

    def is_cancelled(self) -> bool:
        return self.completion.cancelled()

    def finish(self, error: ProtocolError | None = None) -> None:
        if self.completion.cancelled():
            return
        elif error is not None:
            self.completion.set_exception(error)
        else:
            self.completion.set_result(None)


@dataclass(kw_only=True)
class PendingTextInjection:
    before_unit_index: int
    role: Literal["user", "system"]
    text: str
    event_id: str | None = None
    completion: asyncio.Future[None] | None = None

    def is_cancelled(self) -> bool:
        return self.completion is not None and self.completion.cancelled()

    def finish(self, error: ProtocolError | None = None) -> None:
        if self.completion is None or self.completion.cancelled():
            return
        elif error is not None:
            self.completion.set_exception(error)
        else:
            self.completion.set_result(None)


@dataclass(kw_only=True)
class PendingCommand:
    """A commit, or an update of a turn-based session with the settings that it changes."""

    before_unit_index: int
    changes: dict[str, object] | None = None

    def is_cancelled(self) -> bool:
        return False

    def finish(self, error: ProtocolError | None = None) -> None:
        """Nobody waits for a command."""


PendingInput = PendingCallOutput | PendingTextInjection | PendingCommand


class SessionRuntime:
    def __init__(
        self,
        model: str,
        capabilities: Capabilities,
        adapter_factory: AdapterFactory,
        limits: RuntimeLimits,
    ) -> None:
        self.session_id = "sess_" + uuid.uuid4().hex
        self.model = model
        self.capabilities = capabilities
        self.adapter_factory = adapter_factory
        self.limits = limits
        self.negotiation = SessionNegotiation(
            model=model, capabilities=capabilities, limits=limits
        )
        self.adapter: InteractionAdapter | None = None
        self.state: SessionState = "CREATED"
        self.config: SessionConfiguration = {}
        self.granted: GrantedCapabilities = {}
        self.next_append_sequence = 0
        self.accepted_samples = 0
        self.consumed_samples = 0
        self.discarded_samples = 0
        self.padding_samples = 0
        # Note (Junnan Li): One sample of every input channel; the session's sample counts and units are in these.
        self.bytes_per_sample = PCM16_BYTES_PER_SAMPLE
        self.unit_bytes = capabilities.native_unit_bytes
        self.pending_pcm = bytearray()
        self.pending_ordered_inputs: deque[PendingInput] = deque()
        self.pending_frames: dict[int, list[tuple[float, bytes]]] = {}
        self.ready_observations: dict[int, SessionUnitReadyObservation] | None = None
        self.next_unit_index = 0
        self.next_frame_sequence = 0
        # note (wenyao): A turn-based session ends turns with its own VAD, so holding audio until a unit fills would end turns up to a unit late.
        self.forwards_partial_units = capabilities.interaction == "turn_based"
        self.open_unit_samples = 0
        self.open_unit_padding_samples = 0
        self.open_unit_start_sample = 0
        self.cleared_unit_receipt: Unit | None = None
        self.is_input_ended = False
        self.end_event_id: str | None = None
        self.command_lock = asyncio.Lock()
        self.input_ready = asyncio.Event()
        self.last_activity_seconds: float = time.monotonic()
        self.admission_deadline_seconds: float | None = None
        self.is_admitting: bool = False
        self.is_unit_in_flight: bool = False
        self.output_buffer = OutputBuffer(limits)
        self.lateness = (
            UnitLatenessMonitor(
                self.session_id,
                unit_ms=capabilities.native_unit_ms,
                sample_rate_hz=capabilities.input_sample_rate_hz,
            )
            if capabilities.reports_unit_lateness
            else None
        )
        self.host_load_task: asyncio.Task[None] | None = None
        self.pump_task: asyncio.Task[None] | None = None
        self.watchdog_task: asyncio.Task[None] | None = None
        self.close_task: asyncio.Task[None] | None = None
        self.closed_event: asyncio.Event = asyncio.Event()
        self.close_reason: str | None = None
        self.processing_unit: ContextVar[Unit | None] = ContextVar(
            "realtime_unit", default=None
        )

    @property
    def pending_samples(self) -> int:
        return len(self.pending_pcm) // self.bytes_per_sample

    @property
    def uncut_unit_bytes(self) -> int:
        """Bytes from the start of the next unit to cut, including its audio already handed to the adapter."""
        return self.open_unit_samples * self.bytes_per_sample + len(self.pending_pcm)

    def audio_boundary(self, *, include_queued: bool) -> int:
        """Monotonic counter of audio units, frames, or samples already cut or ready to cut."""
        frame_samples = self.capabilities.native_input_frame_samples
        if self.forwards_partial_units:
            if include_queued:
                return self.accepted_samples
            else:
                return self.accepted_samples - self.pending_samples
        elif frame_samples is not None:
            queued = (
                len(self.pending_pcm) // (frame_samples * self.bytes_per_sample)
                if include_queued
                else 0
            )
            return self.next_frame_sequence + queued
        else:
            queued = self.uncut_unit_bytes // self.unit_bytes if include_queued else 0
            return self.next_unit_index + queued

    def mark_ready_units(
        self, first_ready_unit_index: int, ready_unit_count: int
    ) -> None:
        """Retain the first profiler observation for each runnable Unit."""
        ready_observation = capture_session_unit_ready()
        if ready_observation is None:
            return
        else:
            pass
        if self.ready_observations is None:
            self.ready_observations = {}
        else:
            pass
        for unit_index in range(
            first_ready_unit_index, first_ready_unit_index + ready_unit_count
        ):
            if unit_index not in self.ready_observations:
                self.ready_observations[unit_index] = ready_observation
            else:
                pass

    def notify(self, event: ControlEvent) -> None:
        self.output_buffer.enqueue(Envelope(event=event, is_control=True))

    def mark_activity(self) -> None:
        """Restart the idle timeout."""
        self.last_activity_seconds = time.monotonic()

    def start(self) -> None:
        self.admission_deadline_seconds = (
            time.monotonic() + self.limits.session_update_timeout_s
        )
        self.notify(
            Created(
                self.session_id,
                self.model,
                "realtime",
                self.capabilities.supports_priority_output_control,
                self.capabilities.supports_tentative_barge_in,
            )
        )
        self.watchdog_task = asyncio.create_task(self.watch_activity())

    def expire_admission_if_due(self) -> bool:
        """Reject a new admission after the admission deadline."""
        if (
            self.state == "CREATED"
            and self.admission_deadline_seconds is not None
            and time.monotonic() >= self.admission_deadline_seconds
        ):
            self.state = "CLOSING"
            self.fail(
                f"no session.update within {self.limits.session_update_timeout_s}s",
                CLOSE_REASON_SESSION_UPDATE_TIMEOUT,
            )
            return True
        else:
            return False

    async def outputs(self) -> AsyncIterator[Envelope]:
        while True:
            while (envelope := self.output_buffer.dequeue()) is not None:
                yield envelope
            if self.state == "CLOSED":
                return
            else:
                self.output_buffer.output_ready.clear()
                await self.output_buffer.output_ready.wait()

    async def emit(self, event: OutputEvent, unit: Unit | None = None) -> None:
        if self.state != "OPEN":
            return
        elif isinstance(event, TurnFailure):
            self.fail(event.message, event.code)
        else:
            producing_unit = unit or self.processing_unit.get()
            modalities = (
                producing_unit.output_modalities if producing_unit is not None else None
            ) or tuple(
                self.granted.get(
                    "output_modalities", self.capabilities.output_modalities
                )
            )
            # note (shichangs): A slow sender only needs the unit's timing and identity.
            output_unit = (
                replace(producing_unit, pcm=b"", images=())
                if producing_unit is not None
                else None
            )
            self.output_buffer.emit(event, output_unit, modalities)
            self.mark_activity()

    def enqueue_playback_control(self, event: PlaybackControl) -> None:
        if self.state != "OPEN" or self.close_task is not None:
            return
        else:
            pass
        try:
            enqueued = self.output_buffer.enqueue_playback_control(event)
        except OutputBudgetError as exc:
            self.fail(str(exc), CLOSE_REASON_OUTPUT_BUDGET_EXHAUSTED)
            return
        else:
            pass
        if enqueued:
            self.mark_activity()
        else:
            pass

    def require_open(self) -> None:
        if self.state != "OPEN":
            raise ProtocolError("invalid_state", "session is not OPEN")
        else:
            pass

    async def update(self, patch: object, event_id: str) -> None:
        async with self.command_lock:
            if self.expire_admission_if_due():
                return
            else:
                pass
            if self.state not in ("CREATED", "OPEN"):
                raise ProtocolError("invalid_state", "session is closing")
            else:
                pass
            # note (ratish): The check decodes an avatar picture of up to 50 megapixels, which on the event loop would hold every Session of the server.
            candidate, granted = await asyncio.to_thread(
                self.negotiation.negotiate, self.config, self.state, patch
            )
            is_opening = self.state == "CREATED"
            if is_opening:
                input_channels = candidate["audio"]["input"]["format"].get(
                    "channels", 1
                )
                self.bytes_per_sample = PCM16_BYTES_PER_SAMPLE * input_channels
                self.unit_bytes = self.capabilities.native_unit_bytes * input_channels
                adapter = self.adapter_factory()
                adapter.set_limits(self.limits)
                self.is_admitting = True
                try:
                    is_open = await self.open_adapter(adapter, candidate, event_id)
                except asyncio.CancelledError:
                    self.abandon_admission(
                        adapter, "session admission cancelled", event_id
                    )
                    raise
                finally:
                    self.is_admitting = False
                if not is_open:
                    return
                else:
                    pass
                self.adapter = adapter
                if self.lateness is not None:
                    self.lateness.max_unanswered_units = adapter.max_unanswered_units
                    if adapter.max_unanswered_units > 1:
                        adapter.unit_answered = self.note_unit_answered
                    else:
                        pass
                else:
                    pass
                if self.close_task is not None:
                    # Note (Junnan Li): Admission cleanup belongs to the closing owner; do not publish OPEN here.
                    return
                else:
                    pass
                self.state = "OPEN"
                self.mark_activity()
                self.pump_task = asyncio.create_task(self.pump())
                effective_tentative_barge_in = adapter.tentative_barge_in_enabled
                if "tentative_barge_in" in candidate.get("sglang", {}):
                    candidate["sglang"][
                        "tentative_barge_in"
                    ] = effective_tentative_barge_in
                else:
                    pass
                granted["tentative_barge_in"] = effective_tentative_barge_in
            else:
                assert self.adapter is not None
                if self.forwards_partial_units:
                    # note (Yanchuan): Answered before it applies, because a cancel behind it must not wait for the audio before it.
                    changes = self.adapter.changed_settings(self.config, candidate)
                    if changes:
                        self.queue_command(changes)
                    else:
                        pass
                else:
                    await self.adapter.update_at_input(candidate, self.accepted_samples)
                granted["tentative_barge_in"] = self.granted.get(
                    "tentative_barge_in", False
                )
                self.mark_activity()
            self.config, self.granted = candidate, granted
            public_config = {
                **candidate,
                "sglang": {
                    key: value
                    for key, value in candidate.get("sglang", {}).items()
                    if key not in ("reference_audio", "tts_reference_audio")
                },
            }
            if "avatar" in public_config["sglang"]:
                public_config["sglang"]["avatar"] = {
                    key: value
                    for key, value in public_config["sglang"]["avatar"].items()
                    if key != "image"
                }
            else:
                pass
            self.notify(
                Updated(
                    self.session_id,
                    self.model,
                    candidate["type"],
                    granted,
                    event_id,
                    copy.deepcopy(public_config),
                )
            )
            if is_opening:
                for event in self.adapter.startup_output():
                    await self.emit(event)
            else:
                pass

    async def open_adapter(
        self,
        adapter: InteractionAdapter,
        candidate: SessionConfiguration,
        event_id: str,
    ) -> bool:
        """Open the adapter and clean up if admission fails."""
        try:
            if candidate.get("sglang", {}).get("priority_output_control", False):
                adapter.set_playback_control_sink(self.enqueue_playback_control)
            else:
                pass
            await asyncio.wait_for(
                adapter.open(self.session_id, candidate, self.emit),
                self.limits.cleanup_timeout_s,
            )
            return True
        except Exception as exc:
            try:
                await asyncio.wait_for(adapter.close(), self.limits.cleanup_timeout_s)
            except Exception as cleanup_error:
                self.abandon_admission(adapter, "admission cleanup failed", event_id)
                raise RuntimeError("admission cleanup failed") from cleanup_error
            if QueueFullError.matches(exc):
                if self.expire_admission_if_due():
                    return False
                else:
                    raise ProtocolError("admission_rejected", str(exc)) from exc
            elif ContextExhaustedError.matches(exc):
                raise ProtocolError("invalid_request", str(exc)) from exc
            elif isinstance(exc, TimeoutError):
                message = str(exc) or "session open timed out"
                raise SessionOpenTimeoutError(message) from exc
            else:
                raise

    def abandon_admission(
        self, adapter: InteractionAdapter, message: str, event_id: str
    ) -> None:
        """Hand a half-opened adapter to the close task, which releases it."""
        self.adapter = adapter
        self.state = "CLOSING"
        self.fail(message, event_id=event_id)

    async def append(
        self, pcm: bytes, sequence: int, t_start_ms: float | None, event_id: str
    ) -> None:
        async with self.command_lock:
            self.require_open()
            buffered_samples = (
                self.accepted_samples - self.consumed_samples - self.discarded_samples
            )
            if self.is_input_ended:
                raise ProtocolError("invalid_state", "audio input has ended")
            elif sequence != self.next_append_sequence:
                raise ProtocolError("invalid_state", "audio seq must be contiguous")
            elif not pcm or len(pcm) % self.bytes_per_sample:
                raise ProtocolError(
                    "invalid_request", "audio must contain whole PCM16 samples"
                )
            elif t_start_ms is not None and not math.isclose(
                t_start_ms,
                self.capabilities.input_duration_ms(self.accepted_samples),
                rel_tol=0,
                abs_tol=MEDIA_TIME_TOLERANCE_MS,
            ):
                raise ProtocolError(
                    "invalid_state", "input media time must be sample-contiguous"
                )
            elif (
                buffered_samples * self.bytes_per_sample + len(pcm)
                > self.limits.max_input_bytes
            ):
                raise ProtocolError(
                    "buffer_overflow", "input budget exhausted; retry this seq"
                )
            else:
                pass
            frame_samples = self.capabilities.native_input_frame_samples
            if frame_samples is not None:
                ready_bytes = frame_samples * self.bytes_per_sample
                next_ready_index = self.next_frame_sequence
                pending_bytes_before = len(self.pending_pcm)
            else:
                ready_bytes = self.unit_bytes
                next_ready_index = self.next_unit_index
                pending_bytes_before = self.uncut_unit_bytes
            self.pending_pcm.extend(pcm)
            self.accepted_samples += len(pcm) // self.bytes_per_sample
            self.next_append_sequence += 1
            if self.lateness is not None:
                self.lateness.input_accepted(self.accepted_samples, time.monotonic())
            else:
                pass
            pending_unit_count_before = pending_bytes_before // ready_bytes
            newly_ready_unit_count = (
                pending_bytes_before + len(pcm)
            ) // ready_bytes - pending_unit_count_before
            if newly_ready_unit_count:
                self.mark_ready_units(
                    next_ready_index + pending_unit_count_before,
                    newly_ready_unit_count,
                )
            else:
                pass
            self.notify(
                Accepted(
                    sequence,
                    self.capabilities.input_duration_ms(self.accepted_samples),
                    event_id,
                )
            )
            self.mark_activity()
            self.input_ready.set()

    def unit_index_at(self, t_ms: float) -> int:
        """The unit that t_ms falls into. Units have one length, but a waiting commit ends its unit."""
        t_ms += MEDIA_TIME_TOLERANCE_MS
        unit_index = self.next_unit_index
        start_sample = (
            self.accepted_samples - self.pending_samples - self.open_unit_samples
        )
        unit_samples = self.unit_bytes // self.bytes_per_sample
        for pending_input in self.pending_ordered_inputs:
            end_sample = pending_input.before_unit_index
            if (
                self.is_unit_end(pending_input)
                and self.capabilities.input_duration_ms(end_sample) <= t_ms
            ):
                unit_index += math.ceil((end_sample - start_sample) / unit_samples)
                start_sample = end_sample
            else:
                pass
        start_ms = self.capabilities.input_duration_ms(start_sample)
        return unit_index + math.floor(
            (t_ms - start_ms) / self.capabilities.native_unit_ms
        )

    async def append_image(self, image: bytes, t_ms: float, event_id: str) -> None:
        async with self.command_lock:
            self.require_open()
            pending_start_ms = self.capabilities.input_duration_ms(
                self.accepted_samples - self.pending_samples - self.open_unit_samples
            )
            pending_unit_offset = math.floor(
                (t_ms - pending_start_ms) / self.capabilities.native_unit_ms
            )
            unit_index = self.unit_index_at(t_ms)
            pending_units = math.ceil(self.uncut_unit_bytes / self.unit_bytes)
            if "image" not in self.capabilities.input_modalities:
                raise ProtocolError("not_supported", "image input is not granted")
            elif self.is_input_ended:
                raise ProtocolError("invalid_state", "input has ended")
            elif len(image) > self.capabilities.max_image_bytes:
                raise ProtocolError(
                    "buffer_overflow", "image exceeds input budget", "image"
                )
            elif not image.startswith((b"\xff\xd8", b"\x89PNG")):
                raise ProtocolError(
                    "invalid_request", "image must be JPEG or PNG", "image"
                )
            elif unit_index < self.next_unit_index:
                raise ProtocolError("invalid_state", "frame unit already cut")
            elif (
                len(self.pending_frames.get(unit_index, ()))
                >= self.granted["input_image_format"]["max_frames_per_unit"]
            ):
                raise ProtocolError("buffer_overflow", "unit frame count exceeds limit")
            elif pending_unit_offset > pending_units + MAX_FRAME_LOOKAHEAD_UNITS:
                raise ProtocolError("buffer_overflow", "frame exceeds lookahead budget")
            else:
                self.pending_frames.setdefault(unit_index, []).append((t_ms, image))
                self.notify(ImageAccepted(f"unit_{unit_index}", event_id))
                self.mark_activity()

    async def clear(self, event_id: str) -> None:
        async with self.command_lock:
            self.require_open()
            assert self.adapter is not None
            cleared_samples = self.pending_samples + await self.adapter.clear()
            self.pending_pcm.clear()
            self.pending_frames.clear()
            if self.open_unit_samples:
                receipt = Unit(
                    self.next_unit_index,
                    self.open_unit_start_sample,
                    b"",
                    self.open_unit_samples,
                )
                self.next_unit_index += 1
                self.open_unit_samples = 0
                self.open_unit_padding_samples = 0
                if self.is_unit_in_flight:
                    self.cleared_unit_receipt = receipt
                else:
                    self.output_buffer.enqueue(
                        Envelope(event=UnitCompleted(receipt.unit_id), unit=receipt)
                    )
            else:
                pass
            boundary = self.audio_boundary(include_queued=False)
            for pending_input in self.pending_ordered_inputs:
                pending_input.before_unit_index = boundary
            self.ready_observations = None
            self.discarded_samples += cleared_samples
            self.notify(
                Cleared(self.capabilities.input_duration_ms(cleared_samples), event_id)
            )
            self.mark_activity()

    async def cancel(self) -> None:
        """Stop the reply in progress; the session answers with its own cancelled response.done."""
        async with self.command_lock:
            self.require_open()
            assert self.adapter is not None
            kept_inputs: deque[PendingInput] = deque()
            for pending_input in self.pending_ordered_inputs:
                if isinstance(pending_input, PendingTextInjection):
                    pending_input.finish()
                else:
                    kept_inputs.append(pending_input)
            self.pending_ordered_inputs = kept_inputs
            await self.adapter.cancel_at_input(self.accepted_samples)
            self.mark_activity()

    async def truncate(self, item_id: str, audio_end_ms: float) -> None:
        """Tell the session how much of the reply item the listener heard."""
        async with self.command_lock:
            self.require_open()
            assert self.adapter is not None
            await self.adapter.truncate(item_id, audio_end_ms)
            self.mark_activity()

    async def answer_call(self, call_id: str, output: str) -> None:
        """Hand the session the result of a function call it asked the client to run."""
        async with self.command_lock:
            self.require_open()
            assert self.adapter is not None
            if not self.capabilities.ordered_tool_inputs:
                await self.adapter.answer_call(call_id, output)
                self.mark_activity()
                return
            elif self.is_input_ended:
                raise ProtocolError("invalid_state", "audio input has ended")
            else:
                pending_output = PendingCallOutput(
                    before_unit_index=self.audio_boundary(include_queued=True),
                    call_id=call_id,
                    output=output,
                    completion=asyncio.get_running_loop().create_future(),
                )
                self.pending_ordered_inputs.append(pending_output)
                self.input_ready.set()
        await pending_output.completion

    async def create_item(
        self,
        role: Literal["user", "system"],
        text: str,
        *,
        wait: bool = True,
        event_id: str | None = None,
    ) -> None:
        """Inject a text message into the open session at the current audio boundary."""
        async with self.command_lock:
            self.require_open()
            assert self.adapter is not None
            if not self.capabilities.supports_text_injection:
                raise ProtocolError("not_supported", "text injection is not supported")
            elif self.is_input_ended:
                raise ProtocolError("invalid_state", "audio input has ended")
            elif not text.strip():
                raise ProtocolError(
                    "invalid_request", "injected message text is blank", "item.content"
                )
            elif len(text) > MAX_INJECTED_TEXT_CHARS:
                raise ProtocolError(
                    "invalid_request",
                    f"injected message exceeds {MAX_INJECTED_TEXT_CHARS} characters",
                    "item.content",
                )
            elif (
                sum(
                    1
                    for item in self.pending_ordered_inputs
                    if isinstance(item, PendingTextInjection)
                )
                >= MAX_PENDING_TEXT_INJECTIONS
            ):
                raise ProtocolError(
                    "buffer_overflow", "too many pending injected text messages"
                )
            else:
                completion = (
                    asyncio.get_running_loop().create_future() if wait else None
                )
                pending_injection = PendingTextInjection(
                    before_unit_index=self.audio_boundary(include_queued=True),
                    role=role,
                    text=text,
                    event_id=event_id,
                    completion=completion,
                )
                self.pending_ordered_inputs.append(pending_injection)
                self.input_ready.set()
        if completion is not None:
            await completion
        else:
            pass

    async def say(self, text: str) -> None:
        """Have the session speak the text verbatim."""
        async with self.command_lock:
            self.require_open()
            assert self.adapter is not None
            await self.adapter.say(text)
            self.mark_activity()

    def queue_command(self, changes: dict[str, object] | None = None) -> None:
        """Put a commit, or the changes of an update, behind the audio accepted so far."""
        if self.is_input_ended:
            raise ProtocolError("invalid_state", "audio input has ended")
        elif len(self.pending_ordered_inputs) >= MAX_PENDING_COMMANDS:
            raise ProtocolError(
                "buffer_overflow", "too many commits and updates wait for earlier audio"
            )
        else:
            self.pending_ordered_inputs.append(
                PendingCommand(
                    before_unit_index=self.audio_boundary(include_queued=True),
                    changes=changes,
                )
            )
            self.input_ready.set()

    async def commit(self) -> None:
        """End the user's turn where the client says it ends, after the audio appended before it."""
        async with self.command_lock:
            self.require_open()
            if not self.granted.get("client_commit"):
                raise ProtocolError(
                    "not_applicable", "manual turn commands are not granted"
                )
            else:
                self.queue_command()
                self.mark_activity()

    async def end(self, event_id: str) -> None:
        async with self.command_lock:
            self.require_open()
            if self.is_input_ended:
                raise ProtocolError("invalid_state", "audio input already ended")
            elif self.capabilities.tail_policy == "reject" and (
                self.uncut_unit_bytes % self.unit_bytes
            ):
                raise ProtocolError(
                    "invalid_state", "partial native unit; append more audio before EOS"
                )
            else:
                pass
            self.is_input_ended = True
            frame_samples = self.capabilities.native_input_frame_samples
            if frame_samples is not None:
                next_ready_index = self.next_frame_sequence
                pending_unit_count, partial_samples = divmod(
                    self.pending_samples, frame_samples
                )
                has_partial_unit = bool(partial_samples)
            else:
                next_ready_index = self.next_unit_index
                pending_unit_count, partial_bytes = divmod(
                    self.uncut_unit_bytes, self.unit_bytes
                )
                has_partial_unit = bool(partial_bytes)
            if has_partial_unit:
                self.mark_ready_units(
                    next_ready_index + pending_unit_count,
                    2 if self.capabilities.separate_audio_eos else 1,
                )
            elif not pending_unit_count or self.capabilities.separate_audio_eos:
                self.mark_ready_units(next_ready_index + pending_unit_count, 1)
            else:
                pass
            self.end_event_id = event_id
            self.notify(
                Ended(
                    self.capabilities.input_duration_ms(self.accepted_samples),
                    self.capabilities.tail_policy,
                    event_id,
                )
            )
            self.mark_activity()
            self.input_ready.set()

    def is_unit_end(self, pending_input: PendingInput) -> bool:
        """A commit of a turn-based session ends the unit it falls into."""
        return (
            self.forwards_partial_units
            and isinstance(pending_input, PendingCommand)
            and pending_input.changes is None
        )

    def is_at_commit(self) -> bool:
        """Whether a commit that ends its unit comes next, before any more audio."""
        return (
            bool(self.pending_ordered_inputs)
            and self.is_unit_end(self.pending_ordered_inputs[0])
            and self.pending_ordered_inputs[0].before_unit_index
            == self.audio_boundary(include_queued=False)
        )

    def cut_next_unit(self) -> tuple[Unit, Unit | None]:
        """The next audio for the adapter, and the receipt of its unit when that audio ends the unit.

        A session forwarding partial units cuts the pending audio up to the end of its unit; any other session cuts whole units.
        """
        unit_bytes = self.unit_bytes
        unit_pcm_bytes = min(
            unit_bytes - self.open_unit_samples * self.bytes_per_sample,
            len(self.pending_pcm),
        )
        start_sample = self.accepted_samples - self.pending_samples
        if self.forwards_partial_units and self.pending_ordered_inputs:
            command_sample = self.pending_ordered_inputs[0].before_unit_index
            unit_pcm_bytes = min(
                unit_pcm_bytes, (command_sample - start_sample) * self.bytes_per_sample
            )
        else:
            pass
        pcm = bytes(self.pending_pcm[:unit_pcm_bytes])
        del self.pending_pcm[:unit_pcm_bytes]
        real_samples = len(pcm) // self.bytes_per_sample
        is_eos = (
            self.is_input_ended
            and not self.pending_pcm
            and not self.pending_ordered_inputs
            and not (self.capabilities.separate_audio_eos and real_samples > 0)
        )
        if self.open_unit_samples:
            unit_start_sample = self.open_unit_start_sample
        else:
            unit_start_sample = start_sample
        unit_samples = self.open_unit_samples + real_samples
        ends_unit = (
            not self.forwards_partial_units
            or unit_samples * self.bytes_per_sample == unit_bytes
            or is_eos
            or self.is_at_commit()
        )
        if (
            real_samples
            and unit_pcm_bytes < unit_bytes
            and self.capabilities.tail_policy == "pad"
        ):
            padding_bytes = unit_bytes - unit_pcm_bytes
            self.padding_samples += padding_bytes // self.bytes_per_sample
            pcm += b"\0" * padding_bytes
        else:
            pass
        frames = self.pending_frames.pop(self.next_unit_index, [])
        if self.pending_ordered_inputs and not ends_unit:
            # note (Yanchuan): An update divides this unit. It can begin an utterance, so an image from after it goes with the audio after it.
            end_ms = self.capabilities.input_duration_ms(start_sample + real_samples)
            end_ms -= MEDIA_TIME_TOLERANCE_MS
            self.pending_frames[self.next_unit_index] = [
                frame for frame in frames if frame[0] >= end_ms
            ]
            frames = [frame for frame in frames if frame[0] < end_ms]
        else:
            pass
        if self.ready_observations is None:
            ready_observation = None
        else:
            ready_observation = self.ready_observations.pop(self.next_unit_index, None)
            if not self.ready_observations:
                self.ready_observations = None
            else:
                pass
        unit = Unit(
            self.next_unit_index,
            start_sample,
            pcm,
            real_samples,
            is_eos,
            tuple(self.granted["output_modalities"]),
            images=tuple(
                image for _, image in sorted(frames, key=lambda frame: frame[0])
            ),
            ready_observation=ready_observation,
        )
        if self.capabilities.separate_audio_eos and is_eos:
            receipt = None
        elif ends_unit:
            self.next_unit_index += 1
            self.open_unit_samples = 0
            receipt = replace(
                unit,
                start_sample=unit_start_sample,
                real_samples=unit_samples,
                pcm=b"",
                images=(),
            )
        else:
            self.open_unit_start_sample = unit_start_sample
            self.open_unit_samples = unit_samples
            receipt = None
        return unit, receipt

    def cut_native_input_frame(self, frame_samples: int) -> tuple[Unit, Unit | None]:
        """Dispatch whole model frames and acknowledge one enclosing wire unit."""
        real_samples = min(frame_samples, self.pending_samples)
        start_sample = self.accepted_samples - self.pending_samples
        frame_bytes = real_samples * self.bytes_per_sample
        pcm = bytes(self.pending_pcm[:frame_bytes])
        del self.pending_pcm[:frame_bytes]
        if self.open_unit_samples == 0:
            self.open_unit_start_sample = start_sample
        else:
            pass
        self.open_unit_samples += real_samples
        has_input_ended = self.is_input_ended and not self.pending_pcm
        needs_padding = has_input_ended and self.capabilities.tail_policy == "pad"
        if needs_padding and self.open_unit_samples:
            padding_samples = frame_samples - real_samples
            self.open_unit_padding_samples += padding_samples
            self.padding_samples += padding_samples
            pcm += bytes(padding_samples * self.bytes_per_sample)
        else:
            pass
        has_full_unit = (
            self.open_unit_samples + self.open_unit_padding_samples
        ) * self.bytes_per_sample == self.unit_bytes
        is_eos = (
            has_input_ended
            and not self.pending_ordered_inputs
            and (has_full_unit or not needs_padding or self.open_unit_samples == 0)
        )
        ready_observation = (
            self.ready_observations.pop(self.next_frame_sequence, None)
            if self.ready_observations is not None
            else None
        )
        unit = Unit(
            self.next_unit_index,
            start_sample,
            pcm,
            real_samples,
            is_eos,
            tuple(self.granted["output_modalities"]),
            ready_observation=ready_observation,
            input_sequence=self.next_frame_sequence,
        )
        self.next_frame_sequence += 1
        if (has_full_unit or is_eos) and self.open_unit_samples:
            receipt = replace(
                unit,
                start_sample=self.open_unit_start_sample,
                real_samples=self.open_unit_samples,
                pcm=b"",
            )
            self.next_unit_index += 1
            self.open_unit_samples = 0
            self.open_unit_padding_samples = 0
        else:
            receipt = None
        return unit, receipt

    def publish_receipt(self, receipt: Unit | None) -> None:
        """Tell the client that a unit is done: the one just taken, or one that a clear ended meanwhile."""
        receipt = receipt or self.cleared_unit_receipt
        if self.close_task is None and receipt is not None:
            self.output_buffer.enqueue(
                Envelope(event=UnitCompleted(receipt.unit_id), unit=receipt)
            )
        else:
            pass
        self.cleared_unit_receipt = None

    async def pump(self) -> None:
        assert self.adapter is not None
        frame_samples = self.capabilities.native_input_frame_samples
        ready_bytes = (
            frame_samples * self.bytes_per_sample
            if frame_samples is not None
            else self.unit_bytes
        )
        try:
            while self.state == "OPEN":
                await self.input_ready.wait()
                async with self.command_lock:
                    self.input_ready.clear()
                    pending_input: PendingInput | None = None
                    while (
                        self.pending_ordered_inputs
                        and self.pending_ordered_inputs[0].is_cancelled()
                    ):
                        self.pending_ordered_inputs.popleft()
                    if self.state != "OPEN":
                        return
                    elif (
                        self.pending_ordered_inputs
                        and self.pending_ordered_inputs[0].before_unit_index
                        <= self.audio_boundary(include_queued=False)
                        and not (self.open_unit_samples and self.is_at_commit())
                    ):
                        pending_input = self.pending_ordered_inputs.popleft()
                        unit = None
                    elif not self.is_input_ended and (
                        not self.pending_pcm and not self.pending_ordered_inputs
                        if self.forwards_partial_units
                        else len(self.pending_pcm) < ready_bytes
                    ):
                        continue
                    elif frame_samples is not None:
                        unit, receipt = self.cut_native_input_frame(frame_samples)
                    else:
                        unit, receipt = self.cut_next_unit()
                    self.is_unit_in_flight = True
                if unit is None:
                    assert pending_input is not None
                    try:
                        if isinstance(pending_input, PendingCommand):
                            if pending_input.changes is None:
                                await self.adapter.commit()
                            else:
                                await self.adapter.configure(pending_input.changes)
                        else:
                            self.processing_unit.set(None)
                            try:
                                if isinstance(pending_input, PendingCallOutput):
                                    await self.adapter.answer_call(
                                        pending_input.call_id, pending_input.output
                                    )
                                else:
                                    await self.adapter.create_item(
                                        pending_input.role, pending_input.text
                                    )
                            except ProtocolError as exc:
                                if pending_input.completion is None:
                                    self.notify(
                                        Failure(
                                            exc.code,
                                            str(exc),
                                            False,
                                            pending_input.event_id,
                                            exc.param,
                                        )
                                    )
                                else:
                                    pending_input.finish(exc)
                            except BaseException:
                                pending_input.finish(
                                    ProtocolError("invalid_state", "session is closing")
                                )
                                raise
                            else:
                                pending_input.finish()
                    finally:
                        self.is_unit_in_flight = False
                    self.publish_receipt(None)
                    self.mark_activity()
                    self.input_ready.set()
                    continue
                else:
                    pass
                is_input_terminal = unit.eos
                is_natural_finish = is_input_terminal and (
                    self.config.get("sglang", {}).get("finish_mode") == "natural"
                )
                input_unit = unit
                if is_natural_finish and unit.real_samples:
                    unit = replace(unit, eos=False)
                else:
                    pass
                self.processing_unit.set(unit)
                if self.lateness is not None:
                    self.lateness.unit_started(
                        unit.start_sample + unit.real_samples, time.monotonic()
                    )
                else:
                    pass
                try:
                    consumption = (
                        0
                        if is_natural_finish and not unit.real_samples
                        else await self.adapter.process(unit)
                    )
                finally:
                    self.is_unit_in_flight = False
                self.mark_activity()
                if self.adapter.max_unanswered_units == 1:
                    self.note_unit_answered()
                else:
                    pass
                if isinstance(consumption, tuple):
                    consumed_samples, discarded_samples = consumption
                else:
                    consumed_samples = consumption
                    discarded_samples = unit.real_samples - consumption
                if (
                    any(
                        type(sample_count) is not int or sample_count < 0
                        for sample_count in (consumed_samples, discarded_samples)
                    )
                    or self.consumed_samples
                    + self.discarded_samples
                    + consumed_samples
                    + discarded_samples
                    > self.accepted_samples
                ):
                    raise RuntimeError(
                        "adapter did not provide valid media consumption"
                    )
                else:
                    pass
                self.consumed_samples += consumed_samples
                self.discarded_samples += discarded_samples
                self.publish_receipt(receipt)
                if not is_input_terminal:
                    self.input_ready.set()
                elif self.close_task is not None:
                    return
                else:
                    assert self.end_event_id is not None
                    self.notify(
                        Drained(
                            self.capabilities.input_duration_ms(self.accepted_samples),
                            self.capabilities.input_duration_ms(self.consumed_samples),
                            self.capabilities.input_duration_ms(self.discarded_samples),
                            self.capabilities.input_duration_ms(self.padding_samples),
                            self.end_event_id,
                        )
                    )
                    if is_natural_finish:
                        self.is_unit_in_flight = True
                        try:
                            await self.adapter.finish_tail(
                                input_unit,
                                self.config["sglang"].get(
                                    "max_tail_units", DEFAULT_MAX_TAIL_UNITS
                                ),
                            )
                        finally:
                            self.is_unit_in_flight = False
                    else:
                        pass
                    return
        except asyncio.CancelledError:
            if self.close_task is None:
                logger.error(f"Realtime session {self.session_id} input pump cancelled")
                self.state = "CLOSING"
                self.fail("input processing cancelled")
            else:
                pass
            raise
        except ProtocolError as exc:
            self.fail(str(exc), exc.code)
        except Exception as exc:
            if ContextExhaustedError.matches(exc):
                code = ContextExhaustedError.CODE
            elif SessionCapacityExhaustedError.matches(exc):
                code = SessionCapacityExhaustedError.CODE
            else:
                code = failure_code(exc)
            logger.error(
                f"Realtime session {self.session_id} input pump failed: {exc}",
                exc_info=code == CLOSE_REASON_INTERNAL,
            )
            self.fail(str(exc), code)
        finally:
            while self.pending_ordered_inputs:
                self.pending_ordered_inputs.popleft().finish(
                    ProtocolError("invalid_state", "session is closing")
                )

    async def watch_activity(self) -> None:
        # note (Haiyang Luo): OPEN has no wake-up event; cap waits at the idle timeout.
        maximum_wait_seconds = self.limits.idle_timeout_s
        while self.state in ("CREATED", "OPEN"):
            # note (Haiyang Luo): No await between the idle check and CLOSING avoids command races.
            if self.state == "CREATED":
                timeout_seconds = self.limits.session_update_timeout_s
                is_busy = self.is_admitting
                assert self.admission_deadline_seconds is not None
                remaining_seconds = self.admission_deadline_seconds - time.monotonic()
            else:
                timeout_seconds = self.limits.idle_timeout_s
                is_busy = self.is_unit_in_flight or self.command_lock.locked()
                remaining_seconds = (
                    self.last_activity_seconds + timeout_seconds - time.monotonic()
                )
            if is_busy:
                await asyncio.sleep(min(timeout_seconds, maximum_wait_seconds))
            elif remaining_seconds > 0:
                await asyncio.sleep(min(remaining_seconds, maximum_wait_seconds))
            elif self.state == "CREATED":
                # note (shichangs): A timely update can still be negotiating its configuration in a worker.
                async with self.command_lock:
                    self.expire_admission_if_due()
            else:
                self.state = "CLOSING"
                self.fail(
                    f"no input or output within {timeout_seconds}s",
                    CLOSE_REASON_IDLE_TIMEOUT,
                )
                return

    def fail(
        self,
        message: str,
        code: str = CLOSE_REASON_INTERNAL,
        event_id: str | None = None,
    ) -> None:
        if self.close_task is None:
            self.output_buffer.enqueue_terminal(
                Failure(code, message[:MAX_FAILURE_MESSAGE_CHARS], True, event_id)
            )
            self.close_task = asyncio.create_task(self.run_close(code))
        else:
            pass

    async def close(self, reason: str, event_id: str | None = None) -> None:
        if self.close_task is None:
            self.close_task = asyncio.create_task(self.run_close(reason, event_id))
        else:
            pass
        await asyncio.shield(self.close_task)

    def note_unit_answered(self) -> None:
        if self.lateness is None or self.close_task is not None:
            return
        else:
            self.lateness.unit_answered(
                time.monotonic(), queued_output_bytes=self.output_buffer.queued_bytes
            )
        if self.lateness.is_behind and (
            self.host_load_task is None or self.host_load_task.done()
        ):
            self.host_load_task = asyncio.create_task(
                report_host_load(self.session_id, lambda: self.lateness.is_behind)
            )
        else:
            pass

    async def run_close(self, reason: str, event_id: str | None = None) -> None:
        self.close_reason = reason
        if self.lateness is not None:
            logger.info(
                f"Realtime session {self.session_id} pace: {self.lateness.summary()}"
            )
            if self.host_load_task is not None:
                self.host_load_task.cancel()
            else:
                pass
        else:
            pass
        # Note (Junnan Li): Set CLOSING under the command lock, then release it: adapter
        # teardown can run a VAD callback that must observe CLOSING.
        async with self.command_lock:
            self.state = "CLOSING"
            self.pending_frames.clear()
        self.discarded_samples += self.pending_samples
        self.pending_pcm.clear()
        self.ready_observations = None
        self.input_ready.set()
        cleanup_error: Exception | None = None
        try:
            if self.adapter is not None:
                await asyncio.wait_for(
                    self.adapter.close(), self.limits.cleanup_timeout_s
                )
            else:
                pass
        except Exception as exc:
            cleanup_error = exc
        finally:
            try:
                await cancel_local_tasks(
                    [self.pump_task, self.watchdog_task], self.limits.cleanup_timeout_s
                )
            except Exception as exc:
                cleanup_error = cleanup_error or exc
        try:
            if cleanup_error is not None:
                self.close_reason = CLOSE_REASON_CLEANUP_TIMEOUT
                self.output_buffer.clear()
                self.output_buffer.enqueue_terminal(
                    Failure(
                        CLOSE_REASON_CLEANUP_TIMEOUT,
                        str(cleanup_error)[:MAX_FAILURE_MESSAGE_CHARS],
                        True,
                        event_id,
                    )
                )
            else:
                status: ResponseStatus = (
                    "cancelled"
                    if reason in (CLOSE_REASON_CLIENT_CLOSED, CLOSE_REASON_DISCONNECT)
                    else "failed"
                )
                self.output_buffer.finish_responses(status, reason)
                self.output_buffer.enqueue_terminal(Closed(reason, event_id))
        finally:
            self.state = "CLOSED"
            self.output_buffer.output_ready.set()
            self.closed_event.set()
