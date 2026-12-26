# SPDX-License-Identifier: Apache-2.0
"""Session-owned streaming perception and codec for native VoiceChat."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import _foreach_copy_ as copy_state_buffers

from sglang_omni.models.nemotron_voicechat.code2wav_stream import (
    DECODE_WINDOW_FRAMES,
    TAIL_HOLDBACK_SAMPLES,
)
from sglang_omni.models.nemotron_voicechat.codec import RVQVAEDecoder
from sglang_omni.models.nemotron_voicechat.conformer import (
    SAMPLES_PER_FRAME,
    AudioPerception,
    GraphPerception,
    StreamingPerception,
)
from sglang_omni.models.nemotron_voicechat.cuda_graph import (
    GRAPH_DEVICE_TYPES,
    capture_cuda_graph,
)
from sglang_omni.models.nemotron_voicechat.payload_types import (
    OUTPUT_SAMPLE_RATE,
    TOOL_CALLS,
    VOICECHAT_FORMAT,
)
from sglang_omni.platforms.device_graph import ReplayableGraph
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import ResourceUsage, SessionIdentity, TimedChunk
from sglang_omni.proto.streams import (
    INTERRUPT,
    TOOL,
    TOOL_CALL,
    TOOL_RESPONSE,
    control_type,
)
from sglang_omni.scheduling.session import (
    BatchedSessionHooks,
    SessionAppend,
    SessionContext,
    SessionHooks,
)

logger = logging.getLogger(__name__)

PCM16_SAMPLE_BYTES = 2
PCM16_INPUT_SCALE = 32768.0
PCM16_OUTPUT_SCALE = 32767


@dataclass(kw_only=True)
class PerceptionState:
    stream: StreamingPerception
    is_ended: bool = False
    # note (Junnan Li): Tool responses taken as controls, handed to the thinker with the next frame.
    tool_responses: list[TimedChunk] = field(default_factory=list)


class PerceptionHooks(SessionHooks):
    def __init__(self, model: AudioPerception, *, max_open_sessions: int) -> None:
        self.available_streams = [
            GraphPerception(model, batch_size=1) for _ in range(max_open_sessions)
        ]
        self.states: dict[SessionIdentity, PerceptionState] = {}

    def open(self, session_identity: SessionIdentity, request: OmniRequest) -> None:
        stream = self.available_streams.pop()
        stream.reset()
        self.states[session_identity] = PerceptionState(stream=stream)

    def warm_up(self) -> None:
        for stream in self.available_streams:
            stream.push(torch.zeros(1, SAMPLES_PER_FRAME, device=stream.device))
            stream.reset()

    def frame_samples(
        self, state: PerceptionState, chunk: TimedChunk
    ) -> torch.Tensor | None:
        if state.is_ended:
            raise ValueError("VoiceChat input already ended")
        else:
            pass
        if chunk.modality != "audio" or chunk.format != "pcm16":
            raise ValueError("VoiceChat requires mono 16 kHz PCM16")
        else:
            pass
        raw = chunk.payload
        if not isinstance(raw, bytes) or len(raw) % PCM16_SAMPLE_BYTES:
            raise ValueError("VoiceChat requires complete PCM16 samples")
        else:
            pass
        if len(raw) not in (0, SAMPLES_PER_FRAME * PCM16_SAMPLE_BYTES):
            raise ValueError("VoiceChat requires 1280 samples per unit; pad at ingress")
        else:
            pass
        if not raw and not chunk.eos:
            raise ValueError("empty VoiceChat input requires EOS")
        else:
            pass
        if raw:
            waveform = torch.from_numpy(
                np.frombuffer(raw, dtype="<i2").astype(np.float32)
            )
            return waveform[None] / PCM16_INPUT_SCALE
        else:
            return None

    def finish_frame(
        self,
        state: PerceptionState,
        chunk: TimedChunk,
        payload: StagePayload,
        acoustic_features: torch.Tensor | None,
    ) -> StagePayload:
        state.is_ended = chunk.eos
        # The encoder's flush row is not a model frame; EOS must not add one.
        payload.data = {"acoustic": acoustic_features, "eos": chunk.eos}
        if state.tool_responses:
            payload.data[TOOL_RESPONSE] = {
                "responses": [
                    response
                    for tool_response in state.tool_responses
                    for response in tool_response.payload["responses"]
                ]
            }
            state.tool_responses = []
        else:
            pass
        return payload

    @torch.inference_mode()
    def append(
        self, chunk: TimedChunk, payload: StagePayload, context: SessionContext
    ) -> StagePayload:
        state = self.states[context.session_identity]
        samples = self.frame_samples(state, chunk)
        features = state.stream.push(samples).cpu() if samples is not None else None
        return self.finish_frame(state, chunk, payload, features)

    def control(self, session_identity: SessionIdentity, event: TimedChunk) -> None:
        """Hold a tool response for the next frame; one that arrives after the input ended is never consumed."""
        state = self.states[session_identity]
        if event.format == TOOL_RESPONSE and not state.is_ended:
            assert isinstance(event.payload, dict)
            state.tool_responses.append(event)
        elif control_type(event) == INTERRUPT and event.turn is not None:
            state.tool_responses = [
                response
                for response in state.tool_responses
                if response.turn != event.turn
            ]
        else:
            pass

    def close(self, session_identity: SessionIdentity) -> None:
        state = self.states.pop(session_identity, None)
        if state is not None:
            state.stream.reset()
            self.available_streams.append(state.stream)
        else:
            pass

    def usage(self, session_identity: SessionIdentity) -> ResourceUsage:
        state = self.states.get(session_identity)
        if state is None:
            return ResourceUsage()
        else:
            pass
        stream = state.stream
        tensors = [
            stream.sample_buffer,
            stream.preemphasis_carry,
            *stream.sub_caches,
            *stream.key_caches,
            *stream.value_caches,
            *stream.conv_caches,
        ]
        return ResourceUsage(bytes=sum(t.numel() * t.element_size() for t in tensors))


class BatchedPerceptionHooks(PerceptionHooks, BatchedSessionHooks):
    def __init__(self, model: AudioPerception, *, max_open_sessions: int) -> None:
        super().__init__(model, max_open_sessions=max_open_sessions)
        self.pair_stream = GraphPerception(model, batch_size=2)
        self.pair_rows = [
            [buffer[row : row + 1] for buffer in self.pair_stream.state_buffers()]
            for row in range(2)
        ]

    def warm_up(self) -> None:
        super().warm_up()
        self.pair_stream.push(
            torch.zeros(2, SAMPLES_PER_FRAME, device=self.pair_stream.device)
        )

    @torch.inference_mode()
    def append_batch(self, appends: list[SessionAppend]) -> list[StagePayload]:
        ready_frames: list[tuple[SessionAppend, PerceptionState, torch.Tensor]] = []
        for append in appends:
            state = self.states[append.context.session_identity]
            samples = self.frame_samples(state, append.chunk)
            if samples is None:
                self.finish_frame(state, append.chunk, append.payload, None)
            else:
                ready_frames.append((append, state, samples))

        for start in range(0, len(ready_frames), 2):
            frames = ready_frames[start : start + 2]
            if len(frames) == 1:
                append, state, samples = frames[0]
                features = state.stream.push(samples).cpu()
                self.finish_frame(state, append.chunk, append.payload, features)
            else:
                histories = [state.stream.state_buffers() for _, state, _ in frames]
                for row, history in zip(self.pair_rows, histories, strict=True):
                    copy_state_buffers(row, history)
                features = self.pair_stream.push(
                    torch.cat([samples for _, _, samples in frames])
                ).cpu()
                for index, (append, state, _) in enumerate(frames):
                    copy_state_buffers(histories[index], self.pair_rows[index])
                    self.finish_frame(
                        state, append.chunk, append.payload, features[index : index + 1]
                    )
        return [append.payload for append in appends]


@dataclass(kw_only=True)
class CodecState:
    code_frames: list[torch.Tensor] = field(default_factory=list)
    frame_count: int = 0
    emitted_samples: int = 0
    is_ended: bool = False
    tool_call_count: int = 0


class CodecHooks(SessionHooks):
    def __init__(
        self,
        decoder: RVQVAEDecoder,
        device: str | torch.device,
        *,
        capture_graph: bool = True,
    ) -> None:
        self.decoder, self.device = decoder, device
        self.capture_graph = capture_graph
        self.states: dict[SessionIdentity, CodecState] = {}
        self.decode_graph: ReplayableGraph | None = None
        self.decode_input: torch.Tensor | None = None
        self.decode_output: torch.Tensor | None = None

    @torch.inference_mode()
    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        if (
            not self.capture_graph
            or codes.device.type not in GRAPH_DEVICE_TYPES
            or codes.shape[0] != DECODE_WINDOW_FRAMES
        ):
            return self.decoder(codes)
        else:
            pass
        if self.decode_graph is None:
            self.decode_input = codes.clone()
            try:
                self.decode_graph, self.decode_output = capture_cuda_graph(
                    lambda: self.decoder(self.decode_input), codes.device
                )
            except RuntimeError as error:
                logger.warning(
                    f"Nemotron codec decode runs eagerly on {codes.device}: {error}"
                )
                self.capture_graph = False
                return self.decoder(codes)
        else:
            pass
        assert self.decode_input is not None and self.decode_output is not None
        self.decode_input.copy_(codes)
        self.decode_graph.replay()
        return self.decode_output

    def open(self, session_identity: SessionIdentity, request: OmniRequest) -> None:
        self.states[session_identity] = CodecState()

    @torch.inference_mode()
    def append(
        self, chunk: TimedChunk, payload: StagePayload, context: SessionContext
    ) -> StagePayload:
        state = self.states[context.session_identity]
        model_output = payload.data
        if state.is_ended:
            raise ValueError("VoiceChat codec already ended")
        else:
            pass
        codes = model_output.get("codes")
        if codes is not None:
            state.code_frames.append(codes.reshape(-1).to(self.device))
            state.frame_count += 1
            state.code_frames = state.code_frames[-DECODE_WINDOW_FRAMES:]
        else:
            pass
        eos = bool(model_output.get("eos"))
        new_audio = torch.zeros(0)
        if state.code_frames:
            first_frame_index = state.frame_count - len(state.code_frames)
            frame_samples = self.decoder.samples_per_frame
            available_samples = state.frame_count * frame_samples - (
                0 if eos else TAIL_HOLDBACK_SAMPLES
            )
            audio = self.decode(torch.stack(state.code_frames))
            window_start_sample = first_frame_index * frame_samples
            slice_start = state.emitted_samples - window_start_sample
            slice_end = available_samples - window_start_sample
            new_audio = audio[slice_start:slice_end].float().cpu()
            state.emitted_samples = available_samples
        else:
            pass
        pcm = (
            (new_audio.clamp(-1, 1).numpy() * PCM16_OUTPUT_SCALE)
            .astype("<i2")
            .tobytes()
        )
        state.is_ended = eos
        payload.data = {
            "pcm": pcm,
            "text": model_output.get("text", ""),
            "eos": eos,
            "text_token": model_output.get("text_token"),
            "function_token": model_output.get("function_token"),
        }
        context.emit(
            TimedChunk(
                "audio",
                chunk.t_start_ms,
                len(pcm) * 1000 / (PCM16_SAMPLE_BYTES * OUTPUT_SAMPLE_RATE),
                chunk.seq,
                payload.data,
                format=VOICECHAT_FORMAT,
                eos=eos,
                turn=chunk.turn,
            )
        )
        tool_calls = model_output.get(TOOL_CALLS)
        if tool_calls:
            state.tool_call_count += 1
            context.emit(
                TimedChunk(
                    TOOL,
                    chunk.t_start_ms,
                    0,
                    chunk.seq,
                    {
                        "calls": [
                            {"id": f"call_{state.tool_call_count}_{index}", **call}
                            for index, call in enumerate(tool_calls)
                        ]
                    },
                    format=TOOL_CALL,
                    turn=chunk.turn,
                )
            )
        else:
            pass
        return payload

    def close(self, session_identity: SessionIdentity) -> None:
        self.states.pop(session_identity, None)

    def usage(self, session_identity: SessionIdentity) -> ResourceUsage:
        state = self.states.get(session_identity)
        if state is None:
            return ResourceUsage()
        else:
            pass
        return ResourceUsage(
            bytes=sum(t.numel() * t.element_size() for t in state.code_frames)
        )
