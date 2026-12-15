# SPDX-License-Identifier: Apache-2.0
"""Streaming encoder state, silence priming and graph replay."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import torch

from sglang_omni.audio.encoder_state_pool import (
    EncoderGraphCapture,
    EncoderPoolLayout,
    EncoderStatePool,
    EncoderStateSlot,
    encode_pooled_encoder_windows,
)
from sglang_omni.models.amphionlive.frame_payloads import FRAME_SAMPLES
from sglang_omni.models.amphionlive.perception_audio import (
    MEL_OVERLAP_FRAMES,
    StreamingMelExtractor,
)
from sglang_omni.platforms.device_graph import CudaDeviceGraphBackend, ReplayableGraph
from sglang_omni.vendor.nemotron3_5_asr.configuration_nemotron3_5_asr import (
    Nemotron3_5AsrConfig,
)
from sglang_omni.vendor.nemotron3_5_asr.modeling_nemotron3_5_asr import (
    Nemotron3_5AsrForRNNT,
)
from sglang_omni.vendor.nemotron3_5_asr.modeling_nemotron_asr_streaming import (
    NemotronAsrStreamingEncoder,
)

logger = logging.getLogger(__name__)

GRAPH_BATCH_BUCKETS: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 24, 32, 48, 64)


@dataclass(frozen=True, kw_only=True)
class SilencePrimeSnapshot:
    """Read-only encoder and audio-tail state captured once after silence priming."""

    prime_frames: int
    key_states: torch.Tensor
    value_states: torch.Tensor
    convolution_states: dict[str, torch.Tensor]
    seen_frames: int
    audio_tail: torch.Tensor
    audio_base_samples: int
    mel_used_frames: int


class AmphionLiveEncoderStatePool(EncoderStatePool):
    """Fixed GPU pool storing per-session FastConformer attention and conv caches."""

    def __init__(self, layout: EncoderPoolLayout, capacity_slots: int) -> None:
        if capacity_slots < 2:
            raise ValueError(
                "Encoder state pool requires at least 2 slots (1 session + 1 scratch)"
            )
        else:
            pass
        super().__init__(layout, capacity_slots)
        self.scratch_slot_id: int = self.free_slot_ids.pop(0)
        self.zero_slot_id(self.scratch_slot_id)

    @torch.inference_mode()
    def restore_snapshot(
        self,
        slot: EncoderStateSlot,
        snapshot: SilencePrimeSnapshot | None,
    ) -> None:
        if snapshot is None:
            self.zero_slot_id(slot.slot_id)
            slot.seen_frames = 0
        else:
            self.key_states[:, slot.slot_id].copy_(snapshot.key_states)
            self.value_states[:, slot.slot_id].copy_(snapshot.value_states)
            for cache_key, cached_tensor in snapshot.convolution_states.items():
                self.convolution_states[cache_key][slot.slot_id].copy_(cached_tensor)
            self.seen_frames[slot.slot_id].fill_(snapshot.seen_frames)
            slot.seen_frames = snapshot.seen_frames

    @torch.inference_mode()
    def acquire(self, snapshot: SilencePrimeSnapshot | None = None) -> EncoderStateSlot:
        if self.is_closed or not self.free_slot_ids:
            raise RuntimeError("AmphionLive encoder state pool exhausted")
        else:
            pass
        slot_id = self.free_slot_ids.pop()
        slot = EncoderStateSlot(pool=self, slot_id=slot_id)
        self.restore_snapshot(slot, snapshot)
        self.active_slots[slot_id] = slot
        return slot

    def close(self) -> None:
        if self.layout.device.type == "cuda":
            torch.cuda.synchronize(self.layout.device)
        else:
            pass
        super().close()


@dataclass(kw_only=True)
class CapturedEncoderBatch:
    input_features: torch.Tensor
    slot_ids: torch.Tensor
    encoded_frames: torch.Tensor
    graph: ReplayableGraph


def graph_buckets_for_capacity(max_sessions: int) -> tuple[int, ...]:
    buckets = [bucket for bucket in GRAPH_BATCH_BUCKETS if bucket < max_sessions]
    buckets.append(max_sessions)
    return tuple(sorted(set(buckets)))


class EncoderGraphRunner:
    """Pooled CUDA-graph runner for fixed-shape subsequent FastConformer chunks."""

    @torch.inference_mode()
    def __init__(
        self,
        encoder: NemotronAsrStreamingEncoder,
        pool: AmphionLiveEncoderStatePool,
        *,
        subsequent_mel_frames: int,
        num_lookahead_tokens: int,
        max_batch_size: int,
    ) -> None:
        self.device: torch.device = pool.layout.device
        self.subsequent_mel_frames: int = subsequent_mel_frames
        self.num_lookahead_tokens: int = num_lookahead_tokens
        self.max_batch_size: int = min(max_batch_size, pool.capacity_slots - 1)
        self.batch_buckets: tuple[int, ...] = graph_buckets_for_capacity(
            self.max_batch_size
        )
        self.captured_batches: dict[int, CapturedEncoderBatch] = {}
        capture = EncoderGraphCapture(self.device, CudaDeviceGraphBackend())
        with pool.capture_slots(self.max_batch_size) as capture_slots:
            for batch_size in reversed(self.batch_buckets):
                input_features = torch.zeros(
                    batch_size,
                    subsequent_mel_frames,
                    encoder.config.num_mel_bins,
                    device=self.device,
                    dtype=pool.layout.dtype,
                )
                slot_ids = torch.tensor(
                    [slot.slot_id for slot in capture_slots[:batch_size]],
                    dtype=torch.long,
                    device=self.device,
                )
                encoded_frames, graph = capture.capture(
                    partial(
                        encode_pooled_encoder_windows,
                        encoder,
                        input_features,
                        slot_ids,
                        pool,
                        is_first_chunk=False,
                        num_lookahead_tokens=num_lookahead_tokens,
                    )
                )
                self.captured_batches[batch_size] = CapturedEncoderBatch(
                    input_features=input_features,
                    slot_ids=slot_ids,
                    encoded_frames=encoded_frames,
                    graph=graph,
                )
                logger.info(
                    f"Captured AmphionLive perception encoder graph batch_size={batch_size}"
                )

    def bucket_for(self, batch_size: int) -> int | None:
        for bucket in self.batch_buckets:
            if bucket >= batch_size:
                return bucket
            else:
                pass
        return None

    @torch.inference_mode()
    def replay(
        self,
        input_features: torch.Tensor,
        slot_ids: torch.Tensor,
        scratch_slot_id: int,
    ) -> torch.Tensor | None:
        """Copy the graph output to host before the next replay overwrites it."""
        actual_batch_size = input_features.shape[0]
        bucket_size = self.bucket_for(actual_batch_size)
        if bucket_size is None:
            return None
        else:
            captured = self.captured_batches[bucket_size]
        captured.input_features[:actual_batch_size].copy_(input_features)
        captured.slot_ids[:actual_batch_size].copy_(slot_ids)
        if actual_batch_size < bucket_size:
            captured.input_features[actual_batch_size:].zero_()
            captured.slot_ids[actual_batch_size:].fill_(scratch_slot_id)
        else:
            pass
        captured.graph.replay()
        return captured.encoded_frames[:actual_batch_size].to(
            device="cpu", dtype=torch.float32, copy=True
        )

    def close(self) -> None:
        torch.cuda.synchronize(self.device)
        self.captured_batches.clear()


def build_silence_prime_snapshot(
    encoder: NemotronAsrStreamingEncoder,
    mel_extractor: StreamingMelExtractor,
    pool: AmphionLiveEncoderStatePool,
    *,
    prime_frames: int,
    first_mel_frames: int,
    subsequent_mel_frames: int,
    num_lookahead_tokens: int,
) -> SilencePrimeSnapshot | None:
    """Build one read-only encoder state snapshot after priming with silence frames."""
    if prime_frames < 0 or prime_frames % (num_lookahead_tokens + 1) != 0:
        raise ValueError(
            "encoder_prime_frames must be a nonnegative multiple of chunk frames"
        )
    elif prime_frames == 0:
        return None
    else:
        pass

    scratch_slot_id = pool.scratch_slot_id
    pool.zero_slot_id(scratch_slot_id)
    slot_ids = torch.tensor(
        [scratch_slot_id], dtype=torch.long, device=pool.layout.device
    )
    audio_buffer = torch.zeros(prime_frames * FRAME_SAMPLES, dtype=torch.float32)
    audio_base_samples = 0
    mel_used_frames = 0
    produced_frames = 0

    with torch.inference_mode():
        while True:
            is_first_chunk = mel_used_frames == 0
            chunk_mel_frames = (
                first_mel_frames if is_first_chunk else subsequent_mel_frames
            )
            mel_end = mel_used_frames + chunk_mel_frames
            required_samples = (
                mel_end - 1
            ) * mel_extractor.hop_length_samples + mel_extractor.half_window_samples
            if audio_base_samples + int(audio_buffer.numel()) < required_samples:
                break
            else:
                pass
            segment_start_samples = max(
                0,
                (mel_used_frames - MEL_OVERLAP_FRAMES)
                * mel_extractor.hop_length_samples,
            )
            segment_first_mel = (
                segment_start_samples // mel_extractor.hop_length_samples
            )
            segment = audio_buffer[
                segment_start_samples
                - audio_base_samples : required_samples
                - audio_base_samples
            ]
            mel_batch = mel_extractor.extract_batch(segment.unsqueeze(0), center=True)
            mel_slice = mel_batch[
                :,
                mel_used_frames - segment_first_mel : mel_end - segment_first_mel,
                :,
            ].to(dtype=pool.layout.dtype)
            encoded = encode_pooled_encoder_windows(
                encoder,
                mel_slice,
                slot_ids,
                pool,
                is_first_chunk=is_first_chunk,
                num_lookahead_tokens=num_lookahead_tokens,
            )
            produced_frames += int(encoded.shape[1])
            mel_used_frames = mel_end
            keep_from_samples = max(
                0,
                (mel_used_frames - MEL_OVERLAP_FRAMES)
                * mel_extractor.hop_length_samples,
            )
            drop_samples = keep_from_samples - audio_base_samples
            if drop_samples > 0:
                audio_buffer = audio_buffer[drop_samples:]
                audio_base_samples += drop_samples
            else:
                pass

    if produced_frames != prime_frames:
        raise ValueError(
            f"Encoder silence prime requested {prime_frames} frames, produced {produced_frames}"
        )
    else:
        pass

    snapshot = SilencePrimeSnapshot(
        prime_frames=prime_frames,
        key_states=pool.key_states[:, scratch_slot_id].clone(),
        value_states=pool.value_states[:, scratch_slot_id].clone(),
        convolution_states={
            cache_key: tensor[scratch_slot_id].clone()
            for cache_key, tensor in pool.convolution_states.items()
        },
        seen_frames=int(pool.seen_frames[scratch_slot_id].item()),
        audio_tail=audio_buffer.clone(),
        audio_base_samples=audio_base_samples,
        mel_used_frames=mel_used_frames,
    )
    pool.zero_slot_id(scratch_slot_id)
    return snapshot


def load_nemotron_encoder(
    encoder_dir: str | Path,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> NemotronAsrStreamingEncoder:
    """Load the exported RNNT model and retain its FastConformer encoder."""
    resolved_dir = str(Path(encoder_dir).resolve())
    config = Nemotron3_5AsrConfig.from_pretrained(resolved_dir, local_files_only=True)
    full_model = Nemotron3_5AsrForRNNT.from_pretrained(
        resolved_dir,
        config=config,
        dtype=dtype,
        local_files_only=True,
    )
    encoder = full_model.encoder.to(device=device, dtype=dtype).eval()
    encoder.requires_grad_(False)
    return encoder
