# SPDX-License-Identifier: Apache-2.0
"""Perception chunking and batched audio encoding."""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence

import numpy as np
import torch

from sglang_omni.audio.encoder_state_pool import encode_pooled_encoder_windows
from sglang_omni.models.amphionlive.frame_payloads import (
    AMPHIONLIVE_INSERT_FORMAT,
    FRAME_SAMPLES,
    PCM16_AMPLITUDE_SCALE,
    PCM16_BYTES_PER_SAMPLE,
)
from sglang_omni.models.amphionlive.perception_audio import (
    MEL_OVERLAP_FRAMES,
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

    def required_chunk_samples(self, state: PerceptionSessionState) -> int:
        chunk_mel_frames = (
            self.first_mel_frames
            if state.mel_used_frames == 0
            else self.subsequent_mel_frames
        )
        mel_end = state.mel_used_frames + chunk_mel_frames
        return (
            (mel_end - 1) * self.mel_extractor.hop_length_samples
            + self.mel_extractor.half_window_samples
        )

    def has_ready_chunk(self, state: PerceptionSessionState) -> bool:
        return state.total_samples >= self.required_chunk_samples(state)

    def pop_chunk_segment(
        self, state: PerceptionSessionState
    ) -> tuple[torch.Tensor, bool, int, int]:
        is_first_chunk = state.mel_used_frames == 0
        chunk_mel_frames = (
            self.first_mel_frames if is_first_chunk else self.subsequent_mel_frames
        )
        mel_end = state.mel_used_frames + chunk_mel_frames
        required_samples = (
            (mel_end - 1) * self.mel_extractor.hop_length_samples
            + self.mel_extractor.half_window_samples
        )
        segment_start_samples = max(
            0,
            (state.mel_used_frames - MEL_OVERLAP_FRAMES)
            * self.mel_extractor.hop_length_samples,
        )
        segment_first_mel = (
            segment_start_samples // self.mel_extractor.hop_length_samples
        )
        slice_start_mel = state.mel_used_frames - segment_first_mel
        slice_end_mel = mel_end - segment_first_mel
        segment = state.audio_buffer[
            segment_start_samples
            - state.audio_base_samples : required_samples
            - state.audio_base_samples
        ]
        state.mel_used_frames = mel_end
        keep_from_samples = max(
            0,
            (state.mel_used_frames - MEL_OVERLAP_FRAMES)
            * self.mel_extractor.hop_length_samples,
        )
        drop_samples = keep_from_samples - state.audio_base_samples
        if drop_samples > 0:
            state.audio_buffer = state.audio_buffer[drop_samples:]
            state.audio_base_samples += drop_samples
        else:
            pass
        return segment, is_first_chunk, slice_start_mel, slice_end_mel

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
                    if not self.has_ready_chunk(state):
                        continue
                    else:
                        segment, is_first, start_mel, end_mel = self.pop_chunk_segment(
                            state
                        )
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
                    _, _, slice_start, slice_end = group[0]
                    features = mel[:, slice_start:slice_end, :].to(dtype=self.dtype)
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
                            features,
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
                                features,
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

        for append_index, append in enumerate(appends):
            state = self.states[append.context.session_identity]
            chunk = append.chunk
            payload = append.payload

            if chunk.modality == "text" and chunk.format == AMPHIONLIVE_INSERT_FORMAT:
                insert_payload = parse_insert_payload(chunk.payload)
                payload.data = {
                    "encoder_frame": None,
                    "block_rms": 0.0,
                    "speech_prob": None,
                    "is_listening_speech": False,
                    "is_talking_over_speech": False,
                    "frame_index": -1,
                    "insert": insert_payload,
                    "eos": chunk.eos,
                    "micro_timings": {
                        "mel_ms": 0.0,
                        "conformer_graph_ms": 0.0,
                        "vad_ms": 0.0,
                        "perception_step_ms": (time.perf_counter() - step_start_s)
                        * 1000.0,
                    },
                }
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
                        payload.data = {
                            "encoder_frame": drained_frame,
                            "block_rms": 0.0,
                            "speech_prob": None,
                            "is_listening_speech": False,
                            "is_talking_over_speech": False,
                            "frame_index": drained_frame_index,
                            "insert": None,
                            "eos": True,
                            "micro_timings": {
                                "mel_ms": 0.0,
                                "conformer_graph_ms": 0.0,
                                "vad_ms": 0.0,
                                "perception_step_ms": (
                                    time.perf_counter() - step_start_s
                                )
                                * 1000.0,
                            },
                        }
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
                    audio_entries.append((append_index, append, state, speech_activity))

        if audio_entries:
            mel_ms, conformer_ms, encoded_slot_ids = self.encode_ready_sessions(
                [entry[2] for entry in audio_entries]
            )
            step_elapsed_ms = (time.perf_counter() - step_start_s) * 1000.0
            for append_index, append, state, speech_activity in audio_entries:
                if state.ready_frames:
                    encoder_frame: torch.Tensor | None = state.ready_frames.popleft()
                    frame_index = state.emitted_frame_count
                    state.emitted_frame_count += 1
                else:
                    encoder_frame = None
                    frame_index = -1
                did_encode = state.encoder_slot.slot_id in encoded_slot_ids
                append.payload.data = {
                    "encoder_frame": encoder_frame,
                    "block_rms": speech_activity.block_rms,
                    "speech_prob": speech_activity.speech_prob,
                    "is_listening_speech": speech_activity.is_listening_speech,
                    "is_talking_over_speech": speech_activity.is_talking_over_speech,
                    "frame_index": frame_index,
                    "insert": None,
                    "eos": append.chunk.eos,
                    "micro_timings": {
                        "mel_ms": mel_ms if did_encode else 0.0,
                        "conformer_graph_ms": conformer_ms if did_encode else 0.0,
                        "vad_ms": vad_elapsed_ms[append_index],
                        "perception_step_ms": step_elapsed_ms,
                    },
                }
                results[append_index] = append.payload
        else:
            pass

        finalized_payloads: list[StagePayload] = []
        for payload in results:
            assert payload is not None
            finalized_payloads.append(payload)
        return finalized_payloads


def parse_insert_payload(raw_payload: object) -> dict[str, str | None]:
    if not isinstance(raw_payload, Mapping):
        raise ValueError("amphionlive_insert payload must be a mapping")
    else:
        pass
    role = raw_payload.get("role")
    text = raw_payload.get("text")
    spoken = raw_payload.get("spoken")
    if not isinstance(role, str) or role not in ("user", "tool"):
        raise ValueError(
            f"amphionlive_insert role must be 'user' or 'tool', got {role!r}"
        )
    elif not isinstance(text, str):
        raise ValueError("amphionlive_insert text must be a string")
    elif spoken is not None and not isinstance(spoken, str):
        raise ValueError("amphionlive_insert spoken must be a string or None")
    else:
        return {"role": role, "text": text, "spoken": spoken}
