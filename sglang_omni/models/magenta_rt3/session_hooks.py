# SPDX-License-Identifier: Apache-2.0
"""Magenta RealTime 3 session stages: ingest validates each session's audio and controls, and the generation stage steps every ready session in one batch."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import torch

from sglang_omni.models.magenta_rt3.components.musiccoca import (
    SAMPLE_RATE_HZ as MUSICCOCA_SAMPLE_RATE_HZ,
)
from sglang_omni.models.magenta_rt3.components.spectrostream import (
    AUDIO_CHANNELS,
    SAMPLE_RATE_HZ,
    SAMPLES_PER_FRAME,
)
from sglang_omni.models.magenta_rt3.controls import (
    ControlRequest,
    MagentaRT3Controls,
    StyleResolver,
    parse_controls,
)
from sglang_omni.models.magenta_rt3.engine import (
    MagentaRT3StreamEngine,
    waveform_to_int16,
)
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import SessionIdentity, TimedChunk
from sglang_omni.proto.streams import (
    AUDIO,
    CONFIGURE,
    PCM16,
    PCM16_BYTES_PER_SAMPLE,
    PCM16_STEREO,
)
from sglang_omni.scheduling.session import (
    AppendArrival,
    BatchedSessionHooks,
    SessionAppend,
    SessionContext,
    SessionHooks,
)
from sglang_omni.serve.realtime.types import MS_PER_SECOND, samples_to_ms
from sglang_omni.utils.audio import load_audio

logger = logging.getLogger(__name__)

PCM16_SCALE = 32768.0
PCM16_BYTES_PER_FRAME = SAMPLES_PER_FRAME * PCM16_BYTES_PER_SAMPLE
APPLY_FROM_SAMPLE = "apply_from_sample"
# Note (Yucheng Hu): A session whose next unit is more than half a unit overdue has stopped streaming or will join a later step, so waiting for it only delays the others.
IDLE_AFTER_OVERDUE_UNITS = 0.5
# Note (Yucheng Hu): Two slots hold a normal unit and its eos flush without overwriting an in-flight async copy before the batch syncs at D2H.
PINNED_FRAME_SLOTS = 2


def session_control_request(params: dict[str, object]) -> ControlRequest:
    """The controls a session request or a CONFIGURE carries: sampling and the style text."""
    sampling = params.get("sampling", {})
    assert isinstance(sampling, dict)
    style_text = params.get("instructions")
    assert style_text is None or isinstance(style_text, str)
    return parse_controls(
        sampling, sampling.get("magenta_rt3", {}), style_text=style_text
    )


@dataclass(kw_only=True)
class IngestState:
    controls: MagentaRT3Controls
    audio_style_embedding: torch.Tensor | None
    has_new_controls: bool = True
    # Note (Junnan Li): Resolved updates by the input sample they apply from; one per unit position, so the input budget bounds them.
    pending_controls: list[tuple[int, MagentaRT3Controls]] = field(default_factory=list)


class IngestHooks(SessionHooks):
    """Everything that can fail for one session runs here, where a failure closes only that session.

    Style prompts are encoded here, synchronously, so a new style lands on
    exactly the next unit and delays only its own session.
    """

    def __init__(self, style_resolver: StyleResolver) -> None:
        self.style_resolver = style_resolver
        self.states: dict[SessionIdentity, IngestState] = {}

    def warm_up_serving_thread(self) -> None:
        """Encode a text and an audio prompt on this thread before the first session."""
        self.style_resolver.embed_text("")
        self.style_resolver.embed_audio(torch.zeros(MUSICCOCA_SAMPLE_RATE_HZ))

    def open(self, session_identity: SessionIdentity, request: OmniRequest) -> None:
        style_audio = request.params.get("style_audio")
        audio_style_embedding = (
            None
            if style_audio is None
            else self.style_resolver.embed_audio(
                torch.from_numpy(
                    load_audio(
                        style_audio,
                        source_name="Magenta RT3 style",
                        target_sample_rate=MUSICCOCA_SAMPLE_RATE_HZ,
                    )
                )
            )
        )
        self.states[session_identity] = IngestState(
            controls=self.resolve(request.params, audio_style_embedding),
            audio_style_embedding=audio_style_embedding,
        )

    def resolve(
        self, params: dict[str, object], audio_style_embedding: torch.Tensor | None
    ) -> MagentaRT3Controls:
        control_request = session_control_request(params)
        if audio_style_embedding is not None:
            control_request = control_request.with_audio_prompt(audio_style_embedding)
        else:
            pass
        return control_request.resolve(self.style_resolver)

    def control(self, session_identity: SessionIdentity, event: TimedChunk) -> None:
        payload = event.payload
        assert isinstance(payload, dict)
        if payload.get("type") == CONFIGURE:
            state = self.states[session_identity]
            controls = self.resolve(payload, state.audio_style_embedding)
            apply_from_sample = payload[APPLY_FROM_SAMPLE]
            assert isinstance(apply_from_sample, int)
            if (
                state.pending_controls
                and state.pending_controls[-1][0] == apply_from_sample
            ):
                state.pending_controls[-1] = (apply_from_sample, controls)
            else:
                state.pending_controls.append((apply_from_sample, controls))
        else:
            pass

    def append(
        self, chunk: TimedChunk, payload: StagePayload, context: SessionContext
    ) -> StagePayload:
        pcm = chunk.payload
        if chunk.format not in (PCM16, PCM16_STEREO) or not isinstance(pcm, bytes):
            raise ValueError(
                f"Magenta RT3 sessions take {PCM16} or {PCM16_STEREO} audio units"
            )
        else:
            pass
        # Note (Junnan Li): Mono input is played on both channels, the official app's handling of a mono source.
        input_channels = AUDIO_CHANNELS if chunk.format == PCM16_STEREO else 1
        if len(pcm) % (PCM16_BYTES_PER_FRAME * input_channels) or (
            not pcm and not chunk.eos
        ):
            raise ValueError(
                f"Magenta RT3 session units must hold whole 40 ms frames of "
                f"{SAMPLE_RATE_HZ} Hz audio, got {len(pcm)} bytes"
            )
        else:
            pass
        frame_count = len(pcm) // (PCM16_BYTES_PER_FRAME * input_channels)
        pcm_float = np.frombuffer(pcm, dtype="<i2").astype(np.float32)
        pcm_float *= np.float32(1.0 / PCM16_SCALE)
        samples = torch.from_numpy(pcm_float)
        if input_channels == AUDIO_CHANNELS and frame_count > 0:
            waveform = samples.view(frame_count, SAMPLES_PER_FRAME, AUDIO_CHANNELS)
        else:
            # Note (Junnan Li): Allocated, not expanded, so an empty unit keeps unit strides for the stage transport.
            waveform = torch.empty((frame_count, SAMPLES_PER_FRAME, AUDIO_CHANNELS))
            waveform.copy_(
                samples.view(frame_count, SAMPLES_PER_FRAME, input_channels).expand_as(
                    waveform
                )
            )
        state = self.states[context.session_identity]
        # Note (Junnan Li): A unit's model step answers the frame before it, whose codes the encoder emits one frame late, so an update applies from the unit after its position.
        answered_sample = (
            round(chunk.t_start_ms * SAMPLE_RATE_HZ / MS_PER_SECOND) - SAMPLES_PER_FRAME
        )
        while (
            state.pending_controls and state.pending_controls[0][0] <= answered_sample
        ):
            controls = state.pending_controls.pop(0)[1]
            if controls != state.controls:
                state.controls = controls
                state.has_new_controls = True
            else:
                pass
        payload.data = {
            "waveform": waveform,
            "controls": state.controls.to_dict() if state.has_new_controls else None,
        }
        state.has_new_controls = False
        return payload

    def close(self, session_identity: SessionIdentity) -> None:
        self.states.pop(session_identity)


@dataclass(kw_only=True)
class GenerationState:
    row: int
    output_channels: int
    emitted_samples: int = 0
    frames_stepped: int = 0


class MagentaRT3Hooks(BatchedSessionHooks):
    """Steps one unit of every ready session together, frame by frame, and emits each session's audio.

    A step that raises fails the sessions of its batch, which the scheduler
    closes; the other sessions' rows are never part of the step.
    """

    # Note (Yucheng Hu): The wait set names only streams due within the window; waiting after a busy step too keeps two streams split by one late step from staying split.
    should_gather_when_backlogged: bool = True

    def __init__(
        self, engine: MagentaRT3StreamEngine, *, gather_window_ms: float
    ) -> None:
        self.engine = engine
        self.gather_window_ms = gather_window_ms
        self.states: dict[SessionIdentity, GenerationState] = {}
        is_pinned = engine.device.type != "cpu"
        self.frame_input_slots = torch.empty(
            (PINNED_FRAME_SLOTS, engine.max_rows, SAMPLES_PER_FRAME, AUDIO_CHANNELS),
            pin_memory=is_pinned,
        )
        self.host_output_buffer = torch.empty(
            (
                PINNED_FRAME_SLOTS
                * engine.max_rows
                * SAMPLES_PER_FRAME
                * (AUDIO_CHANNELS + 1),
            ),
            dtype=torch.int16,
            pin_memory=is_pinned,
        )

    @torch.inference_mode()
    def warm_up_serving_thread(self) -> None:
        """Step a throwaway stream through its first and a generating frame on this thread."""
        row = self.engine.open_row(MagentaRT3Controls())
        silence = torch.zeros((1, SAMPLES_PER_FRAME, AUDIO_CHANNELS))
        for _ in range(2):
            self.engine.step([row], silence)
        device_module = torch.get_device_module(self.engine.device)
        device_module.synchronize(self.engine.device)
        self.engine.close_row(row)
        logger.info(
            f"Magenta RT3 streams warmed up: {self.engine.max_rows} rows, peak device "
            f"memory {device_module.max_memory_allocated(self.engine.device) / 2**30:.2f} GiB"
        )

    def sessions_to_wait_for(
        self,
        latest_arrivals: dict[SessionIdentity, AppendArrival | None],
        now_seconds: float,
        deadline_seconds: float,
    ) -> set[SessionIdentity]:
        """Streaming sessions whose next unit is due by the deadline.

        A live stream's units reach this stage one unit duration apart, so its next unit is due one unit after its last. A session without a unit yet, after its last unit, or more than half a unit overdue is not waited for.
        """
        awaited_sessions: set[SessionIdentity] = set()
        for session_identity, latest_arrival in latest_arrivals.items():
            if latest_arrival is None or latest_arrival.eos:
                pass
            else:
                unit_seconds = latest_arrival.duration_ms / MS_PER_SECOND
                due_seconds = latest_arrival.arrival_seconds + unit_seconds
                if (
                    due_seconds <= deadline_seconds
                    and now_seconds
                    <= due_seconds + IDLE_AFTER_OVERDUE_UNITS * unit_seconds
                ):
                    awaited_sessions.add(session_identity)
                else:
                    pass
        return awaited_sessions

    def open(self, session_identity: SessionIdentity, request: OmniRequest) -> None:
        # Note (Junnan Li): The session's controls arrive with its first unit; ingest resolved them.
        self.states[session_identity] = GenerationState(
            row=self.engine.open_row(MagentaRT3Controls()),
            output_channels=request.params["output_channels"],
        )

    @torch.inference_mode()
    def append_batch(self, appends: list[SessionAppend]) -> list[StagePayload]:
        rows = [self.states[append.context.session_identity].row for append in appends]
        # Note (Junnan Li): The end of input steps one frame of silence, so the encoder's one-frame delay is flushed and every input frame gets its answer.
        waveforms: list[torch.Tensor] = [
            (
                torch.cat(
                    (
                        append.payload.data["waveform"],
                        torch.zeros((1, SAMPLES_PER_FRAME, AUDIO_CHANNELS)),
                    )
                )
                if append.chunk.eos
                else append.payload.data["waveform"]
            )
            for append in appends
        ]
        new_controls = {
            row: MagentaRT3Controls.from_dict(append.payload.data["controls"])
            for row, append in zip(rows, appends, strict=True)
            if append.payload.data["controls"] is not None
        }
        if new_controls:
            self.engine.configure(new_controls)
        else:
            pass
        frame_counts = [waveform.shape[0] for waveform in waveforms]
        # Note (Yucheng Hu): Only batches that emit audio synchronize via D2H before returning; priming-only batches allocate a fresh pinned input so the next batch cannot overwrite an in-flight H2D copy.
        will_emit_audio = any(
            frame_count > 0
            and self.states[append.context.session_identity].frames_stepped
            + frame_count
            > 1
            for append, frame_count in zip(appends, frame_counts, strict=True)
        )
        frame_outputs: list[list[torch.Tensor]] = [[] for _ in appends]
        used_shared_input_slot = False
        synced_device = False
        try:
            for frame in range(max(frame_counts)):
                positions = [
                    position
                    for position, frame_count in enumerate(frame_counts)
                    if frame_count > frame
                ]
                if will_emit_audio and frame < self.frame_input_slots.shape[0]:
                    frame_input = self.frame_input_slots[frame, : len(positions)]
                    for index, position in enumerate(positions):
                        frame_input[index].copy_(waveforms[position][frame])
                    used_shared_input_slot = True
                else:
                    frame_input = torch.stack(
                        [waveforms[position][frame] for position in positions]
                    )
                    if self.engine.device.type != "cpu":
                        frame_input = frame_input.pin_memory()
                    else:
                        pass
                output = self.engine.step(
                    [rows[position] for position in positions], frame_input
                )
                for index, position in enumerate(positions):
                    state = self.states[appends[position].context.session_identity]
                    # Note (Junnan Li): A stream's first step only primes the encoder; its silent frame is no answer to any input frame.
                    if state.frames_stepped > 0:
                        frame_outputs[position].append(output[index])
                    else:
                        pass
                    state.frames_stepped += 1
            session_outputs = [
                torch.cat(outputs) for outputs in frame_outputs if outputs
            ]
            if session_outputs:
                stereo = waveform_to_int16(torch.cat(session_outputs))
                total_samples = stereo.shape[0]
                needs_stereo = any(
                    self.states[append.context.session_identity].output_channels
                    == AUDIO_CHANNELS
                    for append, outputs in zip(appends, frame_outputs, strict=True)
                    if outputs
                )
                needs_mono = any(
                    self.states[append.context.session_identity].output_channels
                    != AUDIO_CHANNELS
                    for append, outputs in zip(appends, frame_outputs, strict=True)
                    if outputs
                )
                if needs_mono:
                    mono = torch.div(
                        stereo.sum(dim=-1, dtype=torch.int32),
                        2,
                        rounding_mode="floor",
                    ).to(torch.int16)
                    device_samples = (
                        torch.cat((stereo.view(-1), mono)) if needs_stereo else mono
                    )
                else:
                    device_samples = stereo.view(-1)
                element_count = device_samples.numel()
                if element_count <= self.host_output_buffer.numel():
                    host_tensor = self.host_output_buffer[:element_count]
                    host_tensor.copy_(device_samples)
                    synced_device = True
                    host_samples = host_tensor.numpy()
                else:
                    host_samples = device_samples.cpu().numpy()
                    synced_device = True
                if needs_stereo and needs_mono:
                    stereo_samples = host_samples[: total_samples * AUDIO_CHANNELS]
                    mono_samples = host_samples[total_samples * AUDIO_CHANNELS :]
                elif needs_stereo:
                    stereo_samples = host_samples
                    mono_samples = host_samples[:0]
                else:
                    stereo_samples = host_samples[:0]
                    mono_samples = host_samples
            else:
                stereo_samples = np.empty(0, dtype=np.int16)
                mono_samples = stereo_samples
        finally:
            if (
                used_shared_input_slot
                and not synced_device
                and self.engine.device.type != "cpu"
            ):
                torch.get_device_module(self.engine.device).synchronize(
                    self.engine.device
                )
            else:
                pass
        sample_offset = 0
        for append, outputs in zip(appends, frame_outputs, strict=True):
            state = self.states[append.context.session_identity]
            sample_count = len(outputs) * SAMPLES_PER_FRAME
            start_ms = samples_to_ms(state.emitted_samples, SAMPLE_RATE_HZ)
            duration_ms = samples_to_ms(sample_count, SAMPLE_RATE_HZ)
            if state.output_channels == AUDIO_CHANNELS:
                samples = stereo_samples[
                    sample_offset
                    * AUDIO_CHANNELS : (sample_offset + sample_count)
                    * AUDIO_CHANNELS
                ]
                chunk_format = PCM16_STEREO
            else:
                samples = mono_samples[sample_offset : sample_offset + sample_count]
                chunk_format = PCM16
            append.context.emit(
                TimedChunk(
                    AUDIO,
                    start_ms,
                    duration_ms,
                    append.chunk.seq,
                    samples.astype("<i2", copy=False).tobytes(),
                    format=chunk_format,
                    eos=append.chunk.eos,
                )
            )
            state.emitted_samples += sample_count
            sample_offset += sample_count
            append.payload.data = {}
        return [append.payload for append in appends]

    def close(self, session_identity: SessionIdentity) -> None:
        self.engine.close_row(self.states.pop(session_identity).row)


__all__ = [
    "APPLY_FROM_SAMPLE",
    "IngestHooks",
    "MagentaRT3Hooks",
    "session_control_request",
]
