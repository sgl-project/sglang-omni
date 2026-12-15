# SPDX-License-Identifier: Apache-2.0
"""Perception chunking and batched audio encoding."""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence

import numpy as np
import torch
from pydantic import BaseModel, StrictStr, ValidationError

from sglang_omni.audio.encoder_state_pool import encode_pooled_encoder_windows
from sglang_omni.models.amphionlive.frame_payloads import (
    AMPHIONLIVE_INSERT_FORMAT,
    FRAME_SAMPLES,
    PCM16_AMPLITUDE_SCALE,
    PCM16_BYTES_PER_SAMPLE,
    InsertPayload,
    InsertRole,
    PerceptionFramePayload,
)
from sglang_omni.models.amphionlive.perception_audio import (
    BlockSpeechActivity,
    PerceptionSessionState,
    StreamingMelExtractor,
)
from sglang_omni.models.amphionlive.perception_encoder import (
    AmphionLiveEncoderStatePool,
    EncoderGraphRunner,
)
from sglang_omni.proto.request import StagePayload
from sglang_omni.proto.session import SessionIdentity
from sglang_omni.scheduling.session import SessionAppend
from sglang_omni.vendor.nemotron3_5_asr.modeling_nemotron_asr_streaming import (
    NemotronAsrStreamingEncoder,
)


class PerceptionBatchMixin:
    """Batch ready audio chunks and emit frame payloads."""

    device: torch.device
    dtype: torch.dtype
    encoder: NemotronAsrStreamingEncoder
    first_mel_frames: int
    graph_runner: EncoderGraphRunner | None
    mel_extractor: StreamingMelExtractor
    num_lookahead_tokens: int
    state_pool: AmphionLiveEncoderStatePool
    states: dict[SessionIdentity, PerceptionSessionState]
    subsequent_mel_frames: int

    @torch.inference_mode()
    def encode_ready_sessions(
        self,
        ready_states: Sequence[PerceptionSessionState],
    ) -> tuple[float, float, set[int]]:
        """Batch-encode every session that has accumulated a complete FastConformer chunk."""
        total_mel_ms = 0.0
        total_conformer_ms = 0.0
        encoded_slot_ids: set[int] = set()
        with torch.autocast(device_type=self.device.type, enabled=False):
            while True:
                first_group: list[
                    tuple[PerceptionSessionState, torch.Tensor, int, int]
                ] = []
                subsequent_group: list[
                    tuple[PerceptionSessionState, torch.Tensor, int, int]
                ] = []
                for state in ready_states:
                    chunk_segment = state.pop_chunk_segment(
                        self.mel_extractor,
                        self.first_mel_frames,
                        self.subsequent_mel_frames,
                    )
                    if chunk_segment is None:
                        continue
                    else:
                        segment, is_first, start_mel, end_mel = chunk_segment
                        encoded_slot_ids.add(state.encoder_slot.slot_id)
                        if is_first:
                            first_group.append((state, segment, start_mel, end_mel))
                        else:
                            subsequent_group.append(
                                (state, segment, start_mel, end_mel)
                            )

                if not first_group and not subsequent_group:
                    break
                else:
                    pass

                for is_first_chunk in (True, False):
                    group = first_group if is_first_chunk else subsequent_group
                    if not group:
                        continue
                    else:
                        pass
                    mel_start_s = time.perf_counter()
                    waveforms = torch.stack(
                        [segment for _, segment, _, _ in group], dim=0
                    )
                    mel = self.mel_extractor.extract_batch(waveforms, center=True)
                    _, _, slice_start_mel_frame, slice_end_mel_frame = group[0]
                    encoder_input_mel = mel[
                        :, slice_start_mel_frame:slice_end_mel_frame, :
                    ].to(dtype=self.dtype)
                    total_mel_ms += (time.perf_counter() - mel_start_s) * 1000.0

                    conformer_start_s = time.perf_counter()
                    slot_ids = torch.tensor(
                        [
                            session_state.encoder_slot.slot_id
                            for session_state, _, _, _ in group
                        ],
                        dtype=torch.long,
                        device=self.device,
                    )
                    encoded_cpu = (
                        self.graph_runner.replay(
                            encoder_input_mel,
                            slot_ids,
                            self.state_pool.scratch_slot_id,
                        )
                        if not is_first_chunk and self.graph_runner is not None
                        else None
                    )
                    if encoded_cpu is None:
                        encoded_cpu = (
                            encode_pooled_encoder_windows(
                                self.encoder,
                                encoder_input_mel,
                                slot_ids,
                                self.state_pool,
                                is_first_chunk=is_first_chunk,
                                num_lookahead_tokens=self.num_lookahead_tokens,
                            )
                            .float()
                            .cpu()
                        )
                    else:
                        pass
                    total_conformer_ms += (
                        time.perf_counter() - conformer_start_s
                    ) * 1000.0
                    for row_index, (state, _, _, _) in enumerate(group):
                        state.encoder_slot.seen_frames += int(encoded_cpu.shape[1])
                        for frame_index in range(encoded_cpu.shape[1]):
                            state.ready_frames.append(
                                encoded_cpu[row_index, frame_index]
                            )
        return total_mel_ms, total_conformer_ms, encoded_slot_ids

    @torch.inference_mode()
    def append_batch(self, appends: list[SessionAppend]) -> list[StagePayload]:
        step_start_s = time.perf_counter()
        audio_entries: list[
            tuple[int, SessionAppend, PerceptionSessionState, BlockSpeechActivity]
        ] = []
        vad_elapsed_ms: dict[int, float] = {}
        results: list[StagePayload | None] = [None] * len(appends)

        for append_index, session_append in enumerate(appends):
            state = self.states[session_append.context.session_identity]
            chunk = session_append.chunk
            payload = session_append.payload

            if chunk.modality == "text" and chunk.format == AMPHIONLIVE_INSERT_FORMAT:
                payload.data = non_audio_frame(
                    step_start_s,
                    eos=chunk.eos,
                    insert=parse_insert_payload(chunk.payload),
                )
                results[append_index] = payload
            elif state.is_ended:
                raise ValueError("AmphionLive perception input already ended")
            elif chunk.modality != "audio" or chunk.format != "pcm16":
                raise ValueError("AmphionLive perception requires mono 16 kHz PCM16")
            else:
                raw_bytes = chunk.payload
                if (
                    not isinstance(raw_bytes, bytes)
                    or len(raw_bytes) % PCM16_BYTES_PER_SAMPLE != 0
                ):
                    raise ValueError(
                        "AmphionLive perception requires complete PCM16 samples"
                    )
                elif len(raw_bytes) == 0:
                    if not chunk.eos:
                        raise ValueError("Empty AmphionLive audio chunk requires EOS")
                    else:
                        state.is_ended = True
                        if state.ready_frames:
                            drained_frame: torch.Tensor | None = (
                                state.ready_frames.popleft()
                            )
                            drained_frame_index = state.emitted_frame_count
                            state.emitted_frame_count += 1
                        else:
                            drained_frame = None
                            drained_frame_index = -1
                        payload.data = non_audio_frame(
                            step_start_s,
                            eos=True,
                            encoder_frame=drained_frame,
                            frame_index=drained_frame_index,
                        )
                        results[append_index] = payload
                elif len(raw_bytes) != FRAME_SAMPLES * PCM16_BYTES_PER_SAMPLE:
                    raise ValueError(
                        f"AmphionLive perception requires {FRAME_SAMPLES} samples "
                        f"({FRAME_SAMPLES * PCM16_BYTES_PER_SAMPLE} bytes) per 80 ms unit"
                    )
                else:
                    pcm_samples = (
                        np.frombuffer(raw_bytes, dtype="<i2").astype(np.float32)
                        / PCM16_AMPLITUDE_SCALE
                    )
                    vad_start_s = time.perf_counter()
                    speech_activity = state.speech_detector.evaluate_block(pcm_samples)
                    vad_elapsed_ms[append_index] = (
                        time.perf_counter() - vad_start_s
                    ) * 1000.0
                    state.audio_buffer = torch.cat(
                        (state.audio_buffer, torch.from_numpy(pcm_samples))
                    )
                    state.is_ended = chunk.eos
                    audio_entries.append(
                        (append_index, session_append, state, speech_activity)
                    )

        if audio_entries:
            mel_ms, conformer_ms, encoded_slot_ids = self.encode_ready_sessions(
                [audio_entry[2] for audio_entry in audio_entries]
            )
            step_elapsed_ms = (time.perf_counter() - step_start_s) * 1000.0
            for append_index, session_append, state, speech_activity in audio_entries:
                if state.ready_frames:
                    encoder_frame: torch.Tensor | None = state.ready_frames.popleft()
                    frame_index = state.emitted_frame_count
                    state.emitted_frame_count += 1
                else:
                    encoder_frame = None
                    frame_index = -1
                did_encode = state.encoder_slot.slot_id in encoded_slot_ids
                session_append.payload.data = {
                    "encoder_frame": encoder_frame,
                    "block_rms": speech_activity.block_rms,
                    "speech_prob": speech_activity.speech_probability,
                    "is_listening_speech": speech_activity.is_listening_speech,
                    "is_talking_over_speech": speech_activity.is_talking_over_speech,
                    "frame_index": frame_index,
                    "insert": None,
                    "eos": session_append.chunk.eos,
                    "micro_timings": {
                        "mel_ms": mel_ms if did_encode else 0.0,
                        "conformer_graph_ms": conformer_ms if did_encode else 0.0,
                        "vad_ms": vad_elapsed_ms[append_index],
                        "perception_step_ms": step_elapsed_ms,
                    },
                }
                results[append_index] = session_append.payload
        else:
            pass

        finalized_payloads: list[StagePayload] = []
        for payload in results:
            assert payload is not None
            finalized_payloads.append(payload)
        return finalized_payloads


class InsertRequest(BaseModel):
    role: InsertRole
    text: StrictStr
    spoken: StrictStr | None = None


def parse_insert_payload(raw_payload: object) -> InsertPayload:
    if not isinstance(raw_payload, Mapping):
        raise ValueError("amphionlive_insert payload must be a mapping")
    else:
        pass
    try:
        request = InsertRequest.model_validate(raw_payload)
    except ValidationError as error:
        field_name = error.errors()[0]["loc"][0]
        if field_name == "role":
            raise ValueError(
                f"amphionlive_insert role must be 'user' or 'tool', got {raw_payload.get('role')!r}"
            ) from error
        elif field_name == "text":
            raise ValueError("amphionlive_insert text must be a string") from error
        else:
            raise ValueError(
                "amphionlive_insert spoken must be a string or None"
            ) from error
    return {"role": request.role, "text": request.text, "spoken": request.spoken}


def non_audio_frame(
    step_start_s: float,
    *,
    eos: bool,
    insert: InsertPayload | None = None,
    encoder_frame: torch.Tensor | None = None,
    frame_index: int = -1,
) -> PerceptionFramePayload:
    return {
        "encoder_frame": encoder_frame,
        "block_rms": 0.0,
        "speech_prob": None,
        "is_listening_speech": False,
        "is_talking_over_speech": False,
        "frame_index": frame_index,
        "insert": insert,
        "eos": eos,
        "micro_timings": {
            "mel_ms": 0.0,
            "conformer_graph_ms": 0.0,
            "vad_ms": 0.0,
            "perception_step_ms": (time.perf_counter() - step_start_s) * 1000.0,
        },
    }
