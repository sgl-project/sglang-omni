"""Realtime output delivery and completion state."""

import asyncio
import json
import math
from collections import deque
from dataclasses import dataclass, replace

from sglang_omni.serve.realtime.control import Closed, ControlEvent, Failure
from sglang_omni.serve.realtime.output import (
    AudioDelta,
    AudioFinished,
    FunctionCallFinished,
    InputTranscription,
    OutputEvent,
    PlaybackControl,
    PluginChunk,
    ResponseEvent,
    ResponseFinished,
    ResponseProgress,
    ResponseScreen,
    ResponseStarted,
    ResponseStatus,
    ResponseTrace,
    SpeechStarted,
    SpeechStopped,
    TextDelta,
    TextFinished,
)
from sglang_omni.serve.realtime.types import (
    PCM16_BYTES_PER_SAMPLE,
    ContextLimitError,
    Envelope,
    OutputBudgetError,
    RuntimeLimits,
    Unit,
)

# Note (Junnan Li): The JSON of one server event around its audio or text: type, event and item ids, indexes.
ENVELOPE_BYTES = 256
MAX_PRIORITY_CONTROLS = 16


def envelope_size_bytes(envelope: Envelope) -> int:
    """The bytes the event puts on the websocket: its base64 audio or UTF-8 text plus the envelope."""
    event = envelope.event
    if isinstance(event, AudioDelta):
        return math.ceil(len(event.pcm) / 3) * 4 + ENVELOPE_BYTES
    elif isinstance(
        event,
        (TextDelta, TextFinished, ResponseFinished, ResponseScreen, InputTranscription),
    ):
        return len(event.text.encode()) + ENVELOPE_BYTES
    elif isinstance(event, FunctionCallFinished):
        return len(event.arguments.encode()) + ENVELOPE_BYTES
    elif isinstance(event, PluginChunk) and isinstance(event.payload, bytes):
        return math.ceil(len(event.payload) / 3) * 4 + ENVELOPE_BYTES
    elif isinstance(event, PluginChunk):
        return len(json.dumps(event.payload).encode()) + ENVELOPE_BYTES
    else:
        return ENVELOPE_BYTES


@dataclass(kw_only=True)
class ResponseState:
    output_modalities: tuple[str, ...]
    item_id: str = ""
    text: str = ""
    is_terminal: bool = False
    is_visible: bool = False
    is_terminal_sent: bool = False
    has_close_terminals_queued: bool = False
    is_text_done_sent: bool = False
    is_audio_done_sent: bool = False
    is_audio_visible: bool = False
    is_presentation_interrupted: bool = False


class OutputBuffer:
    def __init__(self, limits: RuntimeLimits) -> None:
        self.limits = limits
        self.queued_envelopes: deque[tuple[Envelope, int]] = deque()
        self.queued_bytes = 0
        self.priority_envelopes: deque[Envelope] = deque()
        self.held_response_id: str | None = None
        self.output_ready = asyncio.Event()
        self.next_chunk_index = 0
        self.responses: dict[str, ResponseState] = {}
        self.completed_response: tuple[str, ResponseState] | None = None

    def append_unbounded(self, envelope: Envelope, size_bytes: int) -> None:
        self.queued_envelopes.append((envelope, size_bytes))
        self.queued_bytes += size_bytes
        self.output_ready.set()

    def enqueue_playback_control(self, event: PlaybackControl) -> bool:
        response_state = self.responses.get(event.response_id)
        if event.command == "yield_output":
            if (
                response_state is None
                or response_state.is_terminal
                or "audio" not in response_state.output_modalities
                or response_state.is_presentation_interrupted
                or self.held_response_id == event.response_id
            ):
                return False
            else:
                self.ensure_priority_capacity()
                self.append_priority(event, response_state.output_modalities)
                self.held_response_id = event.response_id
                return True
        elif event.command == "resume_output":
            if self.held_response_id != event.response_id:
                return False
            else:
                self.ensure_priority_capacity()
                self.append_priority(
                    event,
                    () if response_state is None else response_state.output_modalities,
                )
                self.held_response_id = None
                return True
        elif event.command == "interrupt":
            if (
                response_state is not None
                and response_state.is_presentation_interrupted
            ):
                return False
            else:
                self.ensure_priority_capacity()
            if response_state is None:
                output_modalities = ()
            else:
                self.purge_response_audio(event.response_id)
                response_state.is_presentation_interrupted = True
                output_modalities = response_state.output_modalities
            if self.held_response_id == event.response_id:
                self.held_response_id = None
            else:
                pass
            self.append_priority(
                event,
                output_modalities,
            )
            return True
        else:
            raise ValueError(f"unsupported playback command {event.command!r}")

    def ensure_priority_capacity(self) -> None:
        if len(self.priority_envelopes) >= MAX_PRIORITY_CONTROLS:
            raise OutputBudgetError("priority playback control budget exhausted")
        else:
            pass

    def append_priority(
        self, event: PlaybackControl, output_modalities: tuple[str, ...]
    ) -> None:
        envelope = Envelope(
            event=event,
            is_control=True,
            output_modalities=output_modalities,
        )
        self.priority_envelopes.append(envelope)
        self.output_ready.set()

    def purge_response_audio(self, response_id: str) -> None:
        self.queued_envelopes = deque(
            (envelope, size_bytes)
            for envelope, size_bytes in self.queued_envelopes
            if not (
                isinstance(envelope.event, (AudioDelta, PluginChunk))
                and envelope.event.response_id == response_id
            )
        )
        self.queued_bytes = sum(size_bytes for _, size_bytes in self.queued_envelopes)

    def enqueue(self, envelope: Envelope) -> None:
        size_bytes = envelope_size_bytes(envelope)
        if self.queued_bytes + size_bytes <= self.limits.max_output_bytes:
            self.append_unbounded(envelope, size_bytes)
        elif not isinstance(envelope.event, ResponseTrace):
            raise OutputBudgetError()
        else:
            pass

    def dequeue(self) -> Envelope | None:
        if self.priority_envelopes:
            envelope = self.priority_envelopes[0]
            event = envelope.event
            assert isinstance(event, PlaybackControl)
            response_state = self.responses.get(event.response_id)
            if response_state is None or response_state.is_visible:
                return self.priority_envelopes.popleft()
            else:
                pass
        else:
            pass
        if not self.queued_envelopes:
            return None
        elif self.held_response_id is not None and self.blocks_held_response(
            self.queued_envelopes[0][0].event
        ):
            for index, (envelope, size_bytes) in enumerate(self.queued_envelopes):
                if isinstance(
                    envelope.event, (SpeechStarted, SpeechStopped, InputTranscription)
                ):
                    del self.queued_envelopes[index]
                    self.queued_bytes -= size_bytes
                    return envelope
                else:
                    pass
            return None
        else:
            envelope, size_bytes = self.queued_envelopes.popleft()
            self.queued_bytes -= size_bytes
            return envelope

    def blocks_held_response(self, event: OutputEvent | ControlEvent) -> bool:
        return isinstance(
            event,
            (
                AudioDelta,
                ResponseProgress,
                TextFinished,
                AudioFinished,
                ResponseFinished,
            ),
        ) and (event.response_id == self.held_response_id)

    def clear_priority_controls(self) -> None:
        self.priority_envelopes.clear()
        self.held_response_id = None

    def clear(self) -> None:
        self.queued_envelopes.clear()
        self.queued_bytes = 0
        self.clear_priority_controls()

    def emit(
        self,
        event: OutputEvent,
        unit: Unit | None,
        output_modalities: tuple[str, ...],
    ) -> None:
        response_id = event.response_id if isinstance(event, ResponseEvent) else None
        # Note (Junnan Li): Keep each response's negotiated modalities across hot updates.
        response_state = (
            self.responses.get(response_id) if response_id is not None else None
        )
        # note (Ying Zhou): Alignment and screen generation can finish after the client receives response.done.
        if (
            self.completed_response is not None
            and response_id == self.completed_response[0]
            and (
                isinstance(event, ResponseScreen)
                or (isinstance(event, ResponseProgress) and event.aligned)
            )
        ):
            response_state = self.completed_response[1]
            is_late_report = True
        else:
            is_late_report = False
        if (
            response_state is not None
            and response_state.is_presentation_interrupted
            and isinstance(event, (AudioDelta, ResponseProgress, ResponseScreen))
        ):
            return
        else:
            pass
        modalities = (
            response_state.output_modalities if response_state is not None else None
        ) or output_modalities
        if (
            isinstance(event, (AudioDelta, ResponseProgress, AudioFinished))
            and "audio" not in modalities
        ):
            return
        elif isinstance(event, ResponseFinished) and "audio" not in modalities:
            event = replace(event, has_audio=False)
        else:
            pass
        if isinstance(event, ResponseStarted):
            self.start_response(event.response_id, modalities)
        elif isinstance(
            event,
            (
                TextDelta,
                TextFinished,
                AudioDelta,
                ResponseProgress,
                ResponseScreen,
                AudioFinished,
                ResponseFinished,
                FunctionCallFinished,
            ),
        ):
            if response_state is None:
                raise RuntimeError("response output precedes creation")
            elif response_state.is_terminal and not is_late_report:
                return
            elif isinstance(event, FunctionCallFinished):
                # note (cuzmi): A call is an output item of its own, beside the reply's message.
                pass
            elif response_state.item_id and event.item_id != response_state.item_id:
                raise RuntimeError("only one message item per response is supported")
            else:
                response_state.item_id = event.item_id
            if isinstance(event, (TextDelta, TextFinished)):
                response_text = (
                    response_state.text + event.text
                    if isinstance(event, TextDelta)
                    else event.text
                )
                if len(response_text) > self.limits.max_history_chars:
                    raise ContextLimitError()
                else:
                    pass
                response_state.text = response_text
            elif isinstance(event, AudioDelta) and len(event.pcm) % (
                PCM16_BYTES_PER_SAMPLE
            ):
                raise RuntimeError("producer emitted invalid PCM16")
            elif isinstance(event, ResponseFinished):
                response_state.is_terminal = True
                if event.status == "completed":
                    self.completed_response = (event.response_id, response_state)
                elif event.status == "cancelled":
                    self.purge_response_audio(event.response_id)
                    if self.held_response_id == event.response_id:
                        self.held_response_id = None
                    else:
                        pass
                else:
                    pass
            else:
                pass
        else:
            pass
        self.enqueue(
            Envelope(
                event=event,
                unit=unit,
                chunk_index=self.next_chunk_index,
                output_modalities=tuple(modalities),
            )
        )
        self.next_chunk_index += 1

    def start_response(self, response_id: str, modalities: tuple[str, ...]) -> None:
        if response_id in self.responses:
            raise RuntimeError("duplicate response creation")
        else:
            self.completed_response = None
            self.responses[response_id] = ResponseState(output_modalities=modalities)

    def finish_responses(self, status: ResponseStatus, reason: str) -> None:
        """Queue at most three closing events per visible response."""
        self.held_response_id = None
        for response_id, response_state in list(self.responses.items()):
            if (
                response_state.is_terminal_sent
                or response_state.has_close_terminals_queued
            ):
                continue
            elif not response_state.is_visible:
                self.responses.pop(response_id)
                continue
            else:
                pass
            response_state.is_terminal = True
            response_state.has_close_terminals_queued = True
            item_id = response_state.item_id or "item_" + response_id
            closing_events: list[OutputEvent] = []
            if (
                not response_state.is_text_done_sent
                and response_state.output_modalities
            ):
                closing_events.append(
                    TextFinished(response_id, item_id, response_state.text)
                )
            else:
                pass
            if (
                response_state.is_audio_visible
                and not response_state.is_audio_done_sent
            ):
                closing_events.append(AudioFinished(response_id, item_id))
            else:
                pass
            closing_events.append(
                ResponseFinished(
                    response_id,
                    item_id,
                    response_state.text,
                    response_state.is_audio_visible,
                    status,
                    reason,
                )
            )
            for closing_event in closing_events:
                envelope = Envelope(
                    event=closing_event,
                    is_control=True,
                    output_modalities=tuple(response_state.output_modalities),
                )
                self.append_unbounded(envelope, envelope_size_bytes(envelope))

    def before_send(self, envelope: Envelope) -> None:
        """Close must observe lifecycle visibility before the socket send yields."""
        event = envelope.event
        if isinstance(event, ResponseStarted):
            self.responses[event.response_id].is_visible = True
        elif isinstance(event, ResponseFinished):
            self.responses[event.response_id].is_terminal_sent = True
        elif isinstance(event, TextFinished):
            self.responses[event.response_id].is_text_done_sent = True
        elif isinstance(event, AudioFinished):
            self.responses[event.response_id].is_audio_done_sent = True
        elif isinstance(event, AudioDelta):
            self.responses[event.response_id].is_audio_visible = True
        else:
            pass

    def sent(self, envelope: Envelope) -> None:
        event = envelope.event
        if isinstance(event, ResponseFinished):
            self.responses.pop(event.response_id)
        elif isinstance(event, Closed):
            self.responses.clear()
        else:
            pass

    def enqueue_terminal(self, event: Failure | Closed) -> None:
        # Note (Junnan Li): Terminal notifications must remain deliverable after media overflow.
        self.clear_priority_controls()
        self.queued_envelopes = deque(
            (envelope, size_bytes)
            for envelope, size_bytes in self.queued_envelopes
            if isinstance(envelope.event, Failure)
            or (
                envelope.is_control
                and isinstance(
                    envelope.event, (TextFinished, AudioFinished, ResponseFinished)
                )
            )
        )
        self.queued_bytes = sum(size_bytes for _, size_bytes in self.queued_envelopes)
        envelope = Envelope(event=event, is_control=True)
        self.append_unbounded(envelope, envelope_size_bytes(envelope))
