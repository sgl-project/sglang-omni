# SPDX-License-Identifier: Apache-2.0
"""Reply-scoped AudioVAE slots and AmphionLive PCM16 session events."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TypedDict

import torch

from sglang_omni.models.amphionlive.frame_payloads import (
    AMPHIONLIVE_OUTPUT_FORMAT,
    FRAME_DURATION_MS,
    PCM16_BYTES_PER_SAMPLE,
    ReplyDoneReason,
    ThinkerFramePayload,
)
from sglang_omni.models.amphionlive.talker_utils import (
    DOTS_SAMPLE_RATE_HZ,
    FRAMES_PER_PATCH,
    LeadSilenceTrimmer,
    resolve_amphionlive_talker_assets,
    waveform_to_pcm16_bytes,
)
from sglang_omni.models.dots_tts.stages import create_vocoder_executor
from sglang_omni.models.dots_tts.vocoder import (
    DotsCoalescedStepPlan,
    DotsStreamState,
    DotsTTSStreamingVocoder,
)
from sglang_omni.proto.request import StagePayload
from sglang_omni.proto.session import (
    SessionIdentity,
    TimedChunk,
    find_session_operation,
)
from sglang_omni.proto.streams import INTERRUPT, control_type
from sglang_omni.scheduling.message import IncomingMessage, OutgoingMessage
from sglang_omni.utils.device import resolve_concrete_device


@dataclass(kw_only=True)
class ReplyAudio(DotsStreamState):
    """The decoder history moves to the next unit until the acoustic reply ends."""

    trimmer: LeadSilenceTrimmer
    reply_id: int | None = None
    text: str = ""
    preroll: bool = False
    reason: ReplyDoneReason | None = None


class SpeechStreamMetadata(TypedDict):
    preroll: bool
    reason: ReplyDoneReason | None


class SpeechVocoder(DotsTTSStreamingVocoder):
    """Publish audio during long drains and finish every input frame exactly once."""

    lead_trim_samples: int
    output_sample_rate_hz: int
    parked: dict[SessionIdentity, ReplyAudio]
    playout: dict[SessionIdentity, int]
    capped_reply_ids: dict[SessionIdentity, int]

    def discard(self, identity: SessionIdentity) -> None:
        self.playout.pop(identity, None)
        state = self.parked.pop(identity, None)
        if state is not None:
            self.release_stream_resources(identity.id, state)
        else:
            pass

    def answer_session_operation(
        self, message: IncomingMessage, data: dict[str, bool]
    ) -> None:
        operation = find_session_operation(message.data.request.metadata)
        identity = operation.session_identity
        state = self.parked.get(identity)
        if operation.operation == "close":
            self.capped_reply_ids.pop(identity, None)
            self.discard(identity)
        elif (
            operation.operation == "control"
            and control_type(operation.chunks[0]) == INTERRUPT
            and state is not None
            and operation.chunks[0].turn in (None, state.reply_id)
        ):
            self.discard(identity)
        else:
            pass
        super().answer_session_operation(message, data)

    def on_serving_stop(self) -> None:
        for identity in list(self.parked):
            self.discard(identity)
        self.playout.clear()
        self.capped_reply_ids.clear()
        super().on_serving_stop()

    def create_stream_state(self, request_id: str) -> ReplyAudio:
        operation = self.session_appends[request_id]
        identity = operation.session_identity
        frame: ThinkerFramePayload = operation.chunks[0].payload
        if frame["reply_started"] or frame["previous_reply_finished"]:
            self.discard(identity)
        else:
            pass
        state = self.parked.pop(identity, None)
        if state is None:
            state = ReplyAudio(
                trimmer=LeadSilenceTrimmer(budget_samples=self.lead_trim_samples)
            )
        else:
            pass
        if frame["reply_id"] is not None:
            state.reply_id = frame["reply_id"]
            state.text = frame["reply_text"] or state.text + frame["reply_text_delta"]
        else:
            pass
        if frame["yield_fired"]:
            self.playout.pop(identity, None)
            state.reason = "yield"
        elif frame["reply_finished"] and not state.text.strip():
            state.reason = frame["reply_done_reason"] or "eos"
        else:
            pass
        return state

    def latch_stream_contract(
        self,
        request_id: str,
        state: ReplyAudio,
        source: StagePayload | SpeechStreamMetadata,
        *,
        origin: str,
    ) -> None:
        if isinstance(source, Mapping):
            state.preroll = source["preroll"]
            state.reason = source["reason"]
        else:
            pass

    def run_step(
        self, participants: list[tuple[str, ReplyAudio]], plan: DotsCoalescedStepPlan
    ) -> dict[str, torch.Tensor]:
        decoded = super().run_step(participants, plan)
        for request_id, state in participants:
            waveform = decoded.pop(request_id, None)
            if waveform is None or state.preroll:
                continue
            else:
                trimmed = state.trimmer.trim(waveform.reshape(-1).float().cpu())
            if trimmed is not None:
                decoded[request_id] = trimmed
            else:
                pass
        return decoded

    def stream_chunk_message(
        self, request_id: str, waveform: torch.Tensor
    ) -> OutgoingMessage:
        pcm = waveform_to_pcm16_bytes(
            waveform,
            source_sample_rate_hz=DOTS_SAMPLE_RATE_HZ,
            target_sample_rate_hz=self.output_sample_rate_hz,
        )
        return self.packet(request_id, pcm)

    def packet(self, request_id: str, pcm: bytes) -> OutgoingMessage:
        operation = self.session_appends[request_id]
        chunk = operation.chunks[0]
        frame = chunk.payload
        state: ReplyAudio = self.stream_states[request_id]
        index = frame["frame_index"]
        identity = operation.session_identity
        capped_reply_id = self.capped_reply_ids.get(identity)
        if frame["reply_started"] and state.reply_id != capped_reply_id:
            self.capped_reply_ids.pop(identity, None)
        elif state.reply_id is not None and state.reply_id == capped_reply_id:
            state.reply_id = None
            state.text = ""
            state.reason = None
            pcm = b""
        else:
            pass
        reason = state.reason
        if reason == "max_patches" and state.reply_id is not None:
            self.capped_reply_ids[identity] = state.reply_id
        else:
            pass
        if pcm:
            self.playout[identity] = (
                max(index, self.playout.get(identity, 0)) + FRAMES_PER_PATCH
            )
        elif chunk.eos and state.reply_id is not None and reason is None:
            reason = "session_end"
        else:
            pass
        eos = chunk.eos and (not pcm or reason is not None)
        speaking = (
            not eos
            and reason != "yield"
            and (
                (state.reply_id is not None and reason is None)
                or (index >= 0 and index < self.playout.get(identity, 0))
            )
        )
        offset = self.session_unit_audio_ms[request_id]
        duration = (
            len(pcm) * 1000 / (PCM16_BYTES_PER_SAMPLE * self.output_sample_rate_hz)
        )
        self.session_unit_audio_ms[request_id] += duration
        packet = dict(
            frame,
            reply_id=state.reply_id,
            reply_text=state.text,
            reply_finished=reason is not None,
            reply_done_reason=reason,
            talker_speaking=speaking,
            pcm_patches=[pcm] if pcm else [],
        )
        if offset or state.reply_id is None:
            packet.update(reply_started=False, reply_text_delta="")
        else:
            pass
        if offset:
            packet.update(previous_reply_finished=False, tool_calls=[])
        else:
            pass
        output = TimedChunk(
            "audio",
            chunk.t_start_ms + offset,
            duration or (0 if eos else FRAME_DURATION_MS),
            chunk.seq,
            packet,
            format=AMPHIONLIVE_OUTPUT_FORMAT,
            eos=eos,
            turn=chunk.turn,
        )
        return OutgoingMessage(
            request_id=request_id,
            type="stream",
            data=output.to_dict(),
            metadata={"modality": "audio"},
        )

    def finish_stream(self, request_id: str) -> list[OutgoingMessage]:
        operation = self.session_appends[request_id]
        state: ReplyAudio = self.stream_states[request_id]
        assert not state.pending
        messages = []
        if not self.stream_has_emitted(request_id):
            messages.append(self.packet(request_id, b""))
        else:
            pass
        if (
            not operation.chunks[0].eos
            and state.reason is None
            and state.reply_id is not None
        ):
            self.parked[operation.session_identity] = self.stream_states.pop(request_id)
        else:
            pass
        self.record_completed_stream_request_id(request_id)
        messages.append(
            OutgoingMessage(
                request_id=request_id,
                type="result",
                data=self.stream_payloads[request_id],
            )
        )
        messages.extend(self.release_session_unit(request_id))
        return messages


def create_speech_vocoder(
    model_path: str,
    *,
    device: str | None = None,
    gpu_id: int | None = None,
    max_open_sessions: int,
    enable_cuda_graph: bool,
    enable_incremental_audio_vae: bool,
    lead_trim_ms: int,
    output_sample_rate_hz: int,
) -> SpeechVocoder:
    """Decode one patch per step, including silent history that is never played."""
    target = resolve_concrete_device(device, gpu_id)
    talker, _, _ = resolve_amphionlive_talker_assets(model_path)
    vocoder = create_vocoder_executor(
        str(talker),
        device=target.type,
        gpu_id=target.index,
        optimize=enable_cuda_graph,
        enable_streaming_audio_vae_cuda_graph=enable_cuda_graph,
        enable_incremental_audio_vae=enable_incremental_audio_vae,
        vocoder_merge_steps=1,
        max_batch_size=max_open_sessions,
        max_batch_wait_ms=0,
        stream_slots=max_open_sessions,
        vocoder_class=SpeechVocoder,
    )
    assert isinstance(vocoder, SpeechVocoder)
    vocoder.lead_trim_samples = round(lead_trim_ms * DOTS_SAMPLE_RATE_HZ / 1000)
    vocoder.output_sample_rate_hz = output_sample_rate_hz
    vocoder.parked = {}
    vocoder.playout = {}
    vocoder.capped_reply_ids = {}
    return vocoder
