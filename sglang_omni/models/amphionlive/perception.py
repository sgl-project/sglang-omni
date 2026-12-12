# SPDX-License-Identifier: Apache-2.0
"""Stage 0 streaming perception with pure-PyTorch Nemotron-3.5-ASR-Streaming-0.6B."""

from __future__ import annotations

import copy
import logging
import math
import time
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np
import torch
from numpy.typing import NDArray
from silero_vad import load_silero_vad
from torch.nn import functional as F

from sglang_omni.models.amphionlive.spec import (
    AMPHIONLIVE_INSERT_FORMAT,
    FRAME_SAMPLES,
    INPUT_SAMPLE_RATE_HZ,
    PCM16_AMPLITUDE_SCALE,
    PCM16_BYTES_PER_SAMPLE,
    AmphionLiveSpec,
)
from sglang_omni.models.weight_loader import resolve_dtype
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import ResourceUsage, SessionIdentity, TimedChunk
from sglang_omni.proto.streams import control_type
from sglang_omni.scheduling.session import (
    BatchedSessionHooks,
    SessionAppend,
    SessionContext,
    SessionScheduler,
)
from sglang_omni.utils.device import resolve_concrete_device
from sglang_omni.vendor.nemotron3_5_asr.configuration_nemotron3_5_asr import (
    Nemotron3_5AsrConfig,
)
from sglang_omni.vendor.nemotron3_5_asr.feature_extraction_nemotron_asr_streaming import (
    NemotronAsrStreamingFeatureExtractor,
)
from sglang_omni.vendor.nemotron3_5_asr.modeling_nemotron3_5_asr import (
    Nemotron3_5AsrForRNNT,
)
from sglang_omni.vendor.nemotron3_5_asr.modeling_nemotron_asr_streaming import (
    NemotronAsrStreamingEncoder,
    NemotronAsrStreamingEncoderCausalConv1d,
    NemotronAsrStreamingEncoderCausalConv2D,
)

logger = logging.getLogger(__name__)

MEL_OVERLAP_FRAMES = 4
LOG_ZERO_GUARD_VALUE = 2.0**-24
CAPTURE_WARMUP_STEPS = 3
SILERO_WINDOW_SAMPLES = 512
SPEECH_PROBABILITY_THRESHOLD = 0.5
LISTENING_RMS_THRESHOLD = 0.01
TALKING_OVER_RMS_THRESHOLD = 0.02
GRAPH_BATCH_BUCKETS: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 24, 32, 48, 64)
ACOUSTIC_CACHE_RESET_CONTROL = "reset_acoustic_cache"


class SileroVadModel(Protocol):
    def __call__(
        self, audio_window: torch.Tensor, sample_rate: int
    ) -> torch.Tensor: ...

    def reset_states(self, batch_size: int = 1) -> None: ...


class StreamingMelExtractor:
    """GPU log-mel extractor matching NemotronAsrStreamingFeatureExtractor."""

    def __init__(
        self,
        encoder_dir: str | Path,
        *,
        device: torch.device,
    ) -> None:
        feature_extractor = NemotronAsrStreamingFeatureExtractor.from_pretrained(
            str(encoder_dir),
            local_files_only=True,
        )
        self.device: torch.device = device
        self.sample_rate_hz: int = int(feature_extractor.sampling_rate)
        self.hop_length_samples: int = int(feature_extractor.hop_length)
        self.n_fft: int = int(feature_extractor.n_fft)
        self.half_window_samples: int = self.n_fft // 2
        self.win_length_samples: int = int(feature_extractor.win_length)
        self.preemphasis: float = (
            float(feature_extractor.preemphasis)
            if feature_extractor.preemphasis is not None
            else 0.0
        )
        self.num_mel_bins: int = int(feature_extractor.feature_size)
        self.mel_filters: torch.Tensor = feature_extractor.mel_filters.to(
            device=device, dtype=torch.float32
        )
        self.hann_window: torch.Tensor = torch.hann_window(
            self.win_length_samples,
            periodic=False,
            device=device,
            dtype=torch.float32,
        )

    @torch.inference_mode()
    def extract_batch(
        self,
        waveforms: torch.Tensor,
        *,
        center: bool = True,
    ) -> torch.Tensor:
        """Convert [batch_size, num_samples] float32 audio into [batch_size, frames, bins]."""
        batch_waveforms = waveforms.to(device=self.device, dtype=torch.float32)
        if self.preemphasis != 0.0:
            batch_waveforms = torch.cat(
                (
                    batch_waveforms[:, :1],
                    batch_waveforms[:, 1:] - self.preemphasis * batch_waveforms[:, :-1],
                ),
                dim=1,
            )
        else:
            pass
        stft = torch.stft(
            batch_waveforms,
            self.n_fft,
            hop_length=self.hop_length_samples,
            win_length=self.win_length_samples,
            window=self.hann_window,
            return_complex=True,
            pad_mode="constant",
            center=center,
        )
        magnitudes = torch.view_as_real(stft)
        magnitudes = torch.sqrt(magnitudes.pow(2).sum(-1)).pow(2)
        mel_spectrogram = torch.matmul(self.mel_filters, magnitudes)
        mel_spectrogram = torch.log(mel_spectrogram + LOG_ZERO_GUARD_VALUE)
        return mel_spectrogram.permute(0, 2, 1)


@dataclass(frozen=True, kw_only=True)
class EncoderPoolLayout:
    """Per-slot attention (layers, heads, history frames, head dim) and conv cache shapes."""

    attention_shape: tuple[int, int, int, int]
    convolution_shapes: dict[str, tuple[int, ...]]
    dtype: torch.dtype
    device: torch.device

    @classmethod
    def from_encoder(cls, encoder: NemotronAsrStreamingEncoder) -> EncoderPoolLayout:
        encoder_config = encoder.config
        model_parameter = next(encoder.parameters())
        history_frames = encoder_config.sliding_window - 1
        assert history_frames > 0
        frequency_bins = encoder_config.num_mel_bins
        convolution_shapes: dict[str, tuple[int, ...]] = {}
        for module in encoder.modules():
            if isinstance(module, NemotronAsrStreamingEncoderCausalConv2D):
                padded_frequency_bins = frequency_bins + sum(module.freq_pad)
                convolution_shapes[module.cache_key] = (
                    module.in_channels,
                    module.left_pad,
                    padded_frequency_bins,
                )
                frequency_bins = (
                    padded_frequency_bins - module.kernel_size[1]
                ) // module.stride[1] + 1
            elif isinstance(module, NemotronAsrStreamingEncoderCausalConv1d):
                convolution_shapes[module.cache_key] = (
                    module.in_channels,
                    module.left_pad,
                )
            else:
                pass
        return cls(
            attention_shape=(
                encoder_config.num_hidden_layers,
                encoder_config.num_attention_heads,
                history_frames,
                encoder_config.hidden_size // encoder_config.num_attention_heads,
            ),
            convolution_shapes=convolution_shapes,
            dtype=model_parameter.dtype,
            device=model_parameter.device,
        )

    @property
    def slot_bytes(self) -> int:
        tensor_elements = 2 * math.prod(self.attention_shape) + sum(
            math.prod(shape) for shape in self.convolution_shapes.values()
        )
        return tensor_elements * self.dtype.itemsize + torch.int64.itemsize


@dataclass(kw_only=True, eq=False)
class EncoderStateSlot:
    """Mutable lease on one pooled streaming attention and convolution cache slot."""

    pool: AmphionLiveEncoderStatePool
    slot_id: int
    seen_frames: int = 0
    is_released: bool = False

    @property
    def nbytes(self) -> int:
        return 0 if self.is_released else self.pool.layout.slot_bytes

    def release(self) -> None:
        if self.is_released:
            return
        else:
            self.pool.active_slots.pop(self.slot_id)
            self.pool.free_slot_ids.append(self.slot_id)
            self.is_released = True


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


class AmphionLiveEncoderStatePool:
    """Fixed GPU pool storing per-session FastConformer attention and conv caches."""

    def __init__(self, layout: EncoderPoolLayout, capacity_slots: int) -> None:
        if capacity_slots < 2:
            raise ValueError(
                "Encoder state pool requires at least 2 slots (1 session + 1 scratch)"
            )
        else:
            pass
        self.layout: EncoderPoolLayout = layout
        self.capacity_slots: int = capacity_slots
        self.scratch_slot_id: int = capacity_slots - 1
        self.is_closed: bool = False
        self.free_slot_ids: list[int] = list(reversed(range(capacity_slots - 1)))
        self.active_slots: dict[int, EncoderStateSlot] = {}
        layer_count, head_count, history_frames, head_dimension = layout.attention_shape
        self.key_states: torch.Tensor = torch.zeros(
            layer_count,
            capacity_slots,
            head_count,
            history_frames,
            head_dimension,
            dtype=layout.dtype,
            device=layout.device,
        )
        self.value_states: torch.Tensor = torch.zeros_like(self.key_states)
        self.convolution_states: dict[str, torch.Tensor] = {
            cache_key: torch.zeros(
                (capacity_slots, *shape), dtype=layout.dtype, device=layout.device
            )
            for cache_key, shape in layout.convolution_shapes.items()
        }
        self.seen_frames: torch.Tensor = torch.zeros(
            capacity_slots, dtype=torch.long, device=layout.device
        )

    @property
    def nbytes(self) -> int:
        return 0 if self.is_closed else self.capacity_slots * self.layout.slot_bytes

    @torch.inference_mode()
    def zero_slot_id(self, slot_id: int) -> None:
        self.key_states[:, slot_id].zero_()
        self.value_states[:, slot_id].zero_()
        for convolution_state in self.convolution_states.values():
            convolution_state[slot_id].zero_()
        self.seen_frames[slot_id].zero_()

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
        for slot in list(self.active_slots.values()):
            slot.release()
        self.is_closed = True
        self.key_states = torch.empty(0, device=self.layout.device)
        self.value_states = torch.empty(0, device=self.layout.device)
        self.convolution_states.clear()
        self.seen_frames = torch.empty(0, dtype=torch.long, device=self.layout.device)


@dataclass(kw_only=True)
class PooledAttentionCache:
    pool: AmphionLiveEncoderStatePool
    slot_ids: torch.Tensor

    def update(
        self, keys: torch.Tensor, values: torch.Tensor, layer_index: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        history_frames = self.pool.layout.attention_shape[2]
        key_history = self.pool.key_states[layer_index].index_select(0, self.slot_ids)
        value_history = self.pool.value_states[layer_index].index_select(
            0, self.slot_ids
        )
        keys = torch.cat((key_history, keys), dim=2)
        values = torch.cat((value_history, values), dim=2)
        self.pool.key_states[layer_index].index_copy_(
            0, self.slot_ids, keys[:, :, -history_frames:]
        )
        self.pool.value_states[layer_index].index_copy_(
            0, self.slot_ids, values[:, :, -history_frames:]
        )
        return keys, values

    def create_mask(self, chunk_frames: int, num_lookahead_tokens: int) -> torch.Tensor:
        history_frames = self.pool.layout.attention_shape[2]
        seen_frames = self.pool.seen_frames.index_select(0, self.slot_ids)
        key_columns = torch.arange(
            history_frames + chunk_frames, device=self.slot_ids.device
        )
        key_positions = seen_frames[:, None] - history_frames + key_columns
        query_positions = seen_frames[:, None] + key_columns[:chunk_frames]
        attention_chunk_frames = num_lookahead_tokens + 1
        chunk_difference = (
            torch.div(query_positions, attention_chunk_frames, rounding_mode="trunc")[
                :, :, None
            ]
            - torch.div(key_positions, attention_chunk_frames, rounding_mode="trunc")[
                :, None, :
            ]
        )
        return (
            (key_positions >= 0)[:, None, :]
            & (chunk_difference >= 0)
            & (chunk_difference <= history_frames // attention_chunk_frames)
        )[:, None]


@dataclass(kw_only=True)
class PooledPaddingCache:
    pool: AmphionLiveEncoderStatePool
    slot_ids: torch.Tensor
    is_first_chunk: bool

    def update(
        self,
        hidden_states: torch.Tensor,
        cache_key: str,
        convolution_module: (
            NemotronAsrStreamingEncoderCausalConv1d
            | NemotronAsrStreamingEncoderCausalConv2D
        ),
    ) -> torch.Tensor:
        convolution_states = self.pool.convolution_states[cache_key]
        previous_context = convolution_states.index_select(0, self.slot_ids)
        padded_hidden_states = torch.cat((previous_context, hidden_states), dim=2)
        padding_frames = convolution_module.left_pad
        if padding_frames > 0:
            convolution_states.index_copy_(
                0, self.slot_ids, padded_hidden_states[:, :, -padding_frames:]
            )
        else:
            pass
        if self.is_first_chunk and isinstance(
            convolution_module, NemotronAsrStreamingEncoderCausalConv2D
        ):
            return F.pad(
                padded_hidden_states,
                (0, 0, convolution_module.left_pad_init - padding_frames, 0),
            )
        else:
            return padded_hidden_states


def encode_pooled_encoder_windows(
    encoder: NemotronAsrStreamingEncoder,
    input_features: torch.Tensor,
    slot_ids: torch.Tensor,
    pool: AmphionLiveEncoderStatePool,
    *,
    is_first_chunk: bool,
    num_lookahead_tokens: int,
) -> torch.Tensor:
    """Run raw 1024-dim FastConformer encoding for equal-shaped pooled streaming windows."""
    padding_cache = PooledPaddingCache(
        pool=pool, slot_ids=slot_ids, is_first_chunk=is_first_chunk
    )
    hidden_states = encoder.subsampling(
        input_features, attention_mask=None, padding_cache=padding_cache
    )
    hidden_states = hidden_states * encoder.input_scale
    attention_cache = PooledAttentionCache(pool=pool, slot_ids=slot_ids)
    chunk_frames = hidden_states.shape[1]
    attention_mask = attention_cache.create_mask(chunk_frames, num_lookahead_tokens)
    position_embeddings = encoder.encode_positions(
        hidden_states,
        cached_frames=attention_mask.shape[-1] - chunk_frames,
    )
    all_masked_rows = torch.all(~attention_mask, dim=-1)
    for encoder_layer in encoder.layers:
        hidden_states = encoder_layer(
            hidden_states,
            attention_mask=attention_mask,
            all_masked_rows=all_masked_rows,
            position_embeddings=position_embeddings,
            past_key_values=attention_cache,
            padding_cache=padding_cache,
            use_cache=True,
        )
    pool.seen_frames.index_add_(0, slot_ids, torch.full_like(slot_ids, chunk_frames))
    return hidden_states


@dataclass(kw_only=True)
class CapturedEncoderBatch:
    input_features: torch.Tensor
    slot_ids: torch.Tensor
    encoded_frames: torch.Tensor
    graph: torch.cuda.CUDAGraph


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
        # Enable TF32 Tensor Core matmuls for fp32 Conformer projections.
        torch.backends.cuda.matmul.allow_tf32 = True
        graph_pool = torch.cuda.graph_pool_handle()
        capture_stream = torch.cuda.Stream(device=self.device)
        capture_slots = [pool.acquire() for _ in range(self.max_batch_size)]
        try:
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
                current_stream = torch.cuda.current_stream(self.device)
                capture_stream.wait_stream(current_stream)
                with torch.cuda.stream(capture_stream):
                    for _ in range(CAPTURE_WARMUP_STEPS):
                        encode_pooled_encoder_windows(
                            encoder,
                            input_features,
                            slot_ids,
                            pool,
                            is_first_chunk=False,
                            num_lookahead_tokens=num_lookahead_tokens,
                        )
                current_stream.wait_stream(capture_stream)
                torch.cuda.synchronize(self.device)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(
                    graph,
                    pool=graph_pool,
                    stream=capture_stream,
                    capture_error_mode="thread_local",
                ):
                    encoded_frames = encode_pooled_encoder_windows(
                        encoder,
                        input_features,
                        slot_ids,
                        pool,
                        is_first_chunk=False,
                        num_lookahead_tokens=num_lookahead_tokens,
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
        finally:
            torch.cuda.synchronize(self.device)
            for slot in capture_slots:
                slot.release()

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
    ) -> torch.Tensor:
        actual_batch_size = input_features.shape[0]
        bucket_size = self.bucket_for(actual_batch_size)
        assert bucket_size is not None
        captured = self.captured_batches[bucket_size]
        captured.input_features[:actual_batch_size].copy_(input_features)
        captured.slot_ids[:actual_batch_size].copy_(slot_ids)
        if actual_batch_size < bucket_size:
            captured.input_features[actual_batch_size:].zero_()
            captured.slot_ids[actual_batch_size:].fill_(scratch_slot_id)
        else:
            pass
        captured.graph.replay()
        return captured.encoded_frames[:actual_batch_size].clone()

    def close(self) -> None:
        torch.cuda.synchronize(self.device)
        self.captured_batches.clear()


@dataclass(frozen=True, kw_only=True)
class BlockSpeechActivity:
    """Speech activity decision for one 80 ms microphone block."""

    block_rms: float
    speech_prob: float | None
    is_listening_speech: bool
    is_talking_over_speech: bool


class SpeechActivityDetector:
    """Per-session streaming 80 ms block RMS and optional Silero VAD detector."""

    def __init__(self, shared_silero_model: SileroVadModel | None) -> None:
        if shared_silero_model is not None:
            session_model = copy.copy(shared_silero_model)
            session_model.reset_states()
            self.silero_model: SileroVadModel | None = session_model
        else:
            self.silero_model = None
        self.window_buffer: NDArray[np.float32] = np.zeros(0, dtype=np.float32)

    def reset(self) -> None:
        if self.silero_model is not None:
            self.silero_model.reset_states()
        else:
            pass
        self.window_buffer = np.zeros(0, dtype=np.float32)

    @torch.inference_mode()
    def evaluate_block(self, block_samples: NDArray[np.float32]) -> BlockSpeechActivity:
        block_rms = float(np.sqrt(np.mean(block_samples * block_samples)))
        if self.silero_model is None:
            return BlockSpeechActivity(
                block_rms=block_rms,
                speech_prob=None,
                is_listening_speech=block_rms >= LISTENING_RMS_THRESHOLD,
                is_talking_over_speech=block_rms >= TALKING_OVER_RMS_THRESHOLD,
            )
        else:
            self.window_buffer = np.concatenate((self.window_buffer, block_samples))
            max_probability = 0.0
            while len(self.window_buffer) >= SILERO_WINDOW_SAMPLES:
                window_slice = self.window_buffer[:SILERO_WINDOW_SAMPLES].copy()
                window_probability = float(
                    self.silero_model(
                        torch.from_numpy(window_slice), INPUT_SAMPLE_RATE_HZ
                    )
                )
                if window_probability > max_probability:
                    max_probability = window_probability
                else:
                    pass
                self.window_buffer = self.window_buffer[SILERO_WINDOW_SAMPLES:]
            return BlockSpeechActivity(
                block_rms=block_rms,
                speech_prob=max_probability,
                is_listening_speech=(
                    max_probability >= SPEECH_PROBABILITY_THRESHOLD
                    and block_rms >= LISTENING_RMS_THRESHOLD
                ),
                is_talking_over_speech=(
                    max_probability >= SPEECH_PROBABILITY_THRESHOLD
                    and block_rms >= TALKING_OVER_RMS_THRESHOLD
                ),
            )


@dataclass(kw_only=True)
class PerceptionSessionState:
    """Mutable streaming audio buffer, encoder slot, and VAD state for one session."""

    encoder_slot: EncoderStateSlot
    speech_detector: SpeechActivityDetector
    audio_buffer: torch.Tensor
    audio_base_samples: int
    mel_used_frames: int
    ready_frames: deque[torch.Tensor] = field(default_factory=deque)
    emitted_frame_count: int = 0
    is_ended: bool = False

    @property
    def total_samples(self) -> int:
        return self.audio_base_samples + int(self.audio_buffer.numel())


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
    """Load only the pure-PyTorch FastConformer encoder from an exported encoder directory."""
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


class PerceptionHooks(BatchedSessionHooks):
    """Native SGLang-Omni Stage 0 perception hooks for AmphionLive-1.0."""

    def __init__(
        self,
        encoder: NemotronAsrStreamingEncoder,
        mel_extractor: StreamingMelExtractor,
        *,
        max_open_sessions: int,
        encoder_prime_frames: int,
        user_frame_lag: int,
        num_lookahead_tokens: int,
        idle_pause: bool,
        enable_cuda_graph: bool,
        use_silero_vad: bool,
    ) -> None:
        """Accept the pipeline idle_pause setting; the Thinker owns pause decisions."""
        self.encoder: NemotronAsrStreamingEncoder = encoder.eval()
        self.mel_extractor: StreamingMelExtractor = mel_extractor
        self.device: torch.device = next(encoder.parameters()).device
        self.dtype: torch.dtype = next(encoder.parameters()).dtype
        self.subsampling_factor: int = int(encoder.config.subsampling_factor)
        self.num_lookahead_tokens: int = int(num_lookahead_tokens)
        self.chunk_encoder_frames: int = self.num_lookahead_tokens + 1
        self.first_mel_frames: int = (
            1 + self.subsampling_factor * self.num_lookahead_tokens
        )
        self.subsequent_mel_frames: int = (
            self.subsampling_factor * self.chunk_encoder_frames
        )
        self.user_frame_lag: int = int(user_frame_lag)
        self.max_open_sessions: int = int(max_open_sessions)

        self.pool_layout: EncoderPoolLayout = EncoderPoolLayout.from_encoder(encoder)
        self.state_pool: AmphionLiveEncoderStatePool = AmphionLiveEncoderStatePool(
            self.pool_layout, capacity_slots=self.max_open_sessions + 1
        )
        self.silence_prime: SilencePrimeSnapshot | None = build_silence_prime_snapshot(
            self.encoder,
            self.mel_extractor,
            self.state_pool,
            prime_frames=encoder_prime_frames,
            first_mel_frames=self.first_mel_frames,
            subsequent_mel_frames=self.subsequent_mel_frames,
            num_lookahead_tokens=self.num_lookahead_tokens,
        )
        if enable_cuda_graph and self.device.type == "cuda":
            self.graph_runner: EncoderGraphRunner | None = EncoderGraphRunner(
                self.encoder,
                self.state_pool,
                subsequent_mel_frames=self.subsequent_mel_frames,
                num_lookahead_tokens=self.num_lookahead_tokens,
                max_batch_size=self.max_open_sessions,
            )
        else:
            self.graph_runner = None

        if use_silero_vad:
            self.shared_silero_model: SileroVadModel | None = load_silero_vad(onnx=True)
        else:
            self.shared_silero_model = None

        self.states: dict[SessionIdentity, PerceptionSessionState] = {}

    @torch.inference_mode()
    def warm_up_serving_thread(self) -> None:
        identity = SessionIdentity(id="perception-warmup")
        self.open(identity, OmniRequest(inputs=None))
        try:
            state = self.states[identity]
            state.speech_detector.evaluate_block(
                np.zeros(FRAME_SAMPLES, dtype=np.float32)
            )
            silence = torch.zeros(
                max(
                    FRAME_SAMPLES,
                    self.required_chunk_samples(state) - state.total_samples,
                ),
                dtype=torch.float32,
            )
            state.audio_buffer = torch.cat((state.audio_buffer, silence))
            self.encode_ready_sessions([state])
        finally:
            self.close(identity)

    def open(self, session_identity: SessionIdentity, request: OmniRequest) -> None:
        if session_identity in self.states:
            raise ValueError(f"Perception session already open: {session_identity}")
        else:
            pass
        lag_silence = torch.zeros(
            self.user_frame_lag * FRAME_SAMPLES, dtype=torch.float32
        )
        if self.silence_prime is not None:
            audio_buffer = torch.cat(
                (self.silence_prime.audio_tail.clone(), lag_silence)
            )
            audio_base_samples = self.silence_prime.audio_base_samples
            mel_used_frames = self.silence_prime.mel_used_frames
        else:
            audio_buffer = lag_silence
            audio_base_samples = 0
            mel_used_frames = 0

        encoder_slot = self.state_pool.acquire(self.silence_prime)
        self.states[session_identity] = PerceptionSessionState(
            encoder_slot=encoder_slot,
            speech_detector=SpeechActivityDetector(self.shared_silero_model),
            audio_buffer=audio_buffer,
            audio_base_samples=audio_base_samples,
            mel_used_frames=mel_used_frames,
        )

    def reset_acoustic_cache(self, session_identity: SessionIdentity) -> None:
        """Reset streaming attention and conv caches after an idle pause without moving the frame clock."""
        state = self.states[session_identity]
        self.state_pool.restore_snapshot(state.encoder_slot, self.silence_prime)
        state.speech_detector.reset()

    def control(self, session_identity: SessionIdentity, event: TimedChunk) -> None:
        if session_identity not in self.states:
            return
        elif (
            event.format == ACOUSTIC_CACHE_RESET_CONTROL
            or control_type(event) == ACOUSTIC_CACHE_RESET_CONTROL
        ):
            self.reset_acoustic_cache(session_identity)
        else:
            pass

    def close(self, session_identity: SessionIdentity) -> None:
        state = self.states.pop(session_identity, None)
        if state is not None:
            state.encoder_slot.release()
        else:
            pass

    def shutdown(self) -> None:
        for session_identity in list(self.states.keys()):
            self.close(session_identity)
        if self.graph_runner is not None:
            self.graph_runner.close()
        else:
            pass
        self.state_pool.close()

    def usage(self, session_identity: SessionIdentity) -> ResourceUsage:
        state = self.states.get(session_identity)
        if state is None:
            return ResourceUsage()
        else:
            audio_bytes = state.audio_buffer.numel() * state.audio_buffer.element_size()
            ready_bytes = sum(
                frame.numel() * frame.element_size() for frame in state.ready_frames
            )
            return ResourceUsage(
                kv_tokens=state.encoder_slot.seen_frames,
                bytes=state.encoder_slot.nbytes + audio_bytes + ready_bytes,
            )

    def append(
        self,
        chunk: TimedChunk,
        payload: StagePayload,
        context: SessionContext,
    ) -> StagePayload:
        return self.append_batch(
            [SessionAppend(chunk=chunk, payload=payload, context=context)]
        )[0]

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

                if first_group:
                    mel_start_s = time.perf_counter()
                    first_waveforms = torch.stack(
                        [item[1] for item in first_group], dim=0
                    )
                    first_mel = self.mel_extractor.extract_batch(
                        first_waveforms, center=True
                    )
                    first_slice_start = first_group[0][2]
                    first_slice_end = first_group[0][3]
                    first_features = first_mel[
                        :, first_slice_start:first_slice_end, :
                    ].to(dtype=self.dtype)
                    total_mel_ms += (time.perf_counter() - mel_start_s) * 1000.0

                    conformer_start_s = time.perf_counter()
                    first_slot_ids = torch.tensor(
                        [item[0].encoder_slot.slot_id for item in first_group],
                        dtype=torch.long,
                        device=self.device,
                    )
                    encoded_first = encode_pooled_encoder_windows(
                        self.encoder,
                        first_features,
                        first_slot_ids,
                        self.state_pool,
                        is_first_chunk=True,
                        num_lookahead_tokens=self.num_lookahead_tokens,
                    )
                    encoded_first_cpu = encoded_first.float().cpu()
                    total_conformer_ms += (
                        time.perf_counter() - conformer_start_s
                    ) * 1000.0
                    for row_index, (state, _, _, _) in enumerate(first_group):
                        state.encoder_slot.seen_frames += int(
                            encoded_first_cpu.shape[1]
                        )
                        for frame_index in range(encoded_first_cpu.shape[1]):
                            state.ready_frames.append(
                                encoded_first_cpu[row_index, frame_index]
                            )
                else:
                    pass

                if subsequent_group:
                    mel_start_s = time.perf_counter()
                    subsequent_waveforms = torch.stack(
                        [item[1] for item in subsequent_group], dim=0
                    )
                    subsequent_mel = self.mel_extractor.extract_batch(
                        subsequent_waveforms, center=True
                    )
                    sub_slice_start = subsequent_group[0][2]
                    sub_slice_end = subsequent_group[0][3]
                    subsequent_features = subsequent_mel[
                        :, sub_slice_start:sub_slice_end, :
                    ].to(dtype=self.dtype)
                    total_mel_ms += (time.perf_counter() - mel_start_s) * 1000.0

                    conformer_start_s = time.perf_counter()
                    subsequent_slot_ids = torch.tensor(
                        [item[0].encoder_slot.slot_id for item in subsequent_group],
                        dtype=torch.long,
                        device=self.device,
                    )
                    if (
                        self.graph_runner is not None
                        and self.graph_runner.bucket_for(len(subsequent_group))
                        is not None
                    ):
                        encoded_subsequent = self.graph_runner.replay(
                            subsequent_features,
                            subsequent_slot_ids,
                            self.state_pool.scratch_slot_id,
                        )
                    else:
                        encoded_subsequent = encode_pooled_encoder_windows(
                            self.encoder,
                            subsequent_features,
                            subsequent_slot_ids,
                            self.state_pool,
                            is_first_chunk=False,
                            num_lookahead_tokens=self.num_lookahead_tokens,
                        )
                    encoded_subsequent_cpu = encoded_subsequent.float().cpu()
                    total_conformer_ms += (
                        time.perf_counter() - conformer_start_s
                    ) * 1000.0
                    for row_index, (state, _, _, _) in enumerate(subsequent_group):
                        state.encoder_slot.seen_frames += int(
                            encoded_subsequent_cpu.shape[1]
                        )
                        for frame_index in range(encoded_subsequent_cpu.shape[1]):
                            state.ready_frames.append(
                                encoded_subsequent_cpu[row_index, frame_index]
                            )
                else:
                    pass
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


def create_perception_scheduler(
    model_path: str,
    *,
    dtype: str = "float32",
    device: str | None = None,
    gpu_id: int | None = None,
    max_open_sessions: int = 8,
    idle_pause: bool = False,
    enable_cuda_graph: bool = True,
    use_silero_vad: bool = True,
) -> SessionScheduler:
    """Create the native Stage 0 Perception SessionScheduler for AmphionLive-1.0."""
    concrete_device = torch.device(resolve_concrete_device(device, gpu_id))
    spec = AmphionLiveSpec.from_model_dir(model_path)
    resolved_dtype = resolve_dtype(dtype)
    if resolved_dtype is None:
        raise ValueError(f"Unsupported perception dtype: {dtype!r}")
    else:
        pass
    if resolved_dtype != torch.float32:
        logger.warning(
            f"Perception dtype={resolved_dtype} requested; Nemotron FastConformer drifts in reduced precision"
        )
    else:
        pass

    encoder = load_nemotron_encoder(
        spec.encoder_dir,
        device=concrete_device,
        dtype=resolved_dtype,
    )
    mel_extractor = StreamingMelExtractor(spec.encoder_dir, device=concrete_device)
    hooks = PerceptionHooks(
        encoder,
        mel_extractor,
        max_open_sessions=max_open_sessions,
        encoder_prime_frames=spec.encoder_prime_frames,
        user_frame_lag=spec.user_frame_lag,
        num_lookahead_tokens=spec.num_lookahead_tokens,
        idle_pause=idle_pause,
        enable_cuda_graph=enable_cuda_graph,
        use_silero_vad=use_silero_vad,
    )
    return SessionScheduler(
        hooks,
        max_open_sessions=max_open_sessions,
        max_concurrency=1,
    )
