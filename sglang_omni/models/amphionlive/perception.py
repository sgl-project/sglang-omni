# SPDX-License-Identifier: Apache-2.0
"""Stage 0 streaming perception with pure-PyTorch Nemotron-3.5-ASR-Streaming-0.6B."""

from __future__ import annotations

import logging

import numpy as np
import torch

from sglang_omni.audio.encoder_state_pool import EncoderPoolLayout
from sglang_omni.models.amphionlive.frame_payloads import FRAME_SAMPLES
from sglang_omni.models.amphionlive.perception_audio import (
    PerceptionSessionState,
    SpeechActivityDetector,
    StreamingMelExtractor,
)
from sglang_omni.models.amphionlive.perception_batch import PerceptionBatchMixin
from sglang_omni.models.amphionlive.perception_encoder import (
    GRAPH_CAPTURE_DEVICE_TYPES,
    AmphionLiveEncoderStatePool,
    EncoderGraphRunner,
    SilencePrimeSnapshot,
    build_silence_prime_snapshot,
    load_nemotron_encoder,
)
from sglang_omni.models.amphionlive.spec import AmphionLiveSpec
from sglang_omni.models.weight_loader import resolve_dtype
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import ResourceUsage, SessionIdentity, TimedChunk
from sglang_omni.scheduling.session import (
    BatchedSessionHooks,
    SessionAppend,
    SessionContext,
    SessionScheduler,
)
from sglang_omni.utils.device import resolve_concrete_device
from sglang_omni.vendor.nemotron3_5_asr.modeling_nemotron_asr_streaming import (
    NemotronAsrStreamingEncoder,
)

logger = logging.getLogger(__name__)


class PerceptionHooks(PerceptionBatchMixin, BatchedSessionHooks):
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
        enable_cuda_graph: bool,
        use_silero_vad: bool,
    ) -> None:
        self.encoder: NemotronAsrStreamingEncoder = encoder.eval()
        self.mel_extractor: StreamingMelExtractor = mel_extractor
        self.device: torch.device = next(encoder.parameters()).device
        self.dtype: torch.dtype = next(encoder.parameters()).dtype
        self.subsampling_factor: int = int(encoder.config.subsampling_factor)
        self.num_lookahead_tokens: int = num_lookahead_tokens
        self.chunk_encoder_frames: int = self.num_lookahead_tokens + 1
        self.first_mel_frames: int = (
            1 + self.subsampling_factor * self.num_lookahead_tokens
        )
        self.subsequent_mel_frames: int = (
            self.subsampling_factor * self.chunk_encoder_frames
        )
        self.user_frame_lag: int = user_frame_lag
        self.max_open_sessions: int = max_open_sessions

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
        if enable_cuda_graph and self.device.type in GRAPH_CAPTURE_DEVICE_TYPES:
            self.graph_runner: EncoderGraphRunner | None = EncoderGraphRunner(
                self.encoder,
                self.state_pool,
                subsequent_mel_frames=self.subsequent_mel_frames,
                num_lookahead_tokens=self.num_lookahead_tokens,
                max_batch_size=self.max_open_sessions,
            )
        else:
            self.graph_runner = None

        self.use_silero_vad: bool = use_silero_vad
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
            next_chunk_frames = (
                self.first_mel_frames
                if state.mel_used_frames == 0
                else self.subsequent_mel_frames
            )
            silence = torch.zeros(
                max(
                    FRAME_SAMPLES,
                    self.mel_extractor.required_chunk_samples(
                        state.mel_used_frames + next_chunk_frames
                    )
                    - state.total_samples,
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

        speech_detector = SpeechActivityDetector(use_silero_vad=self.use_silero_vad)
        encoder_slot = self.state_pool.acquire(self.silence_prime)
        self.states[session_identity] = PerceptionSessionState(
            encoder_slot=encoder_slot,
            speech_detector=speech_detector,
            audio_buffer=audio_buffer,
            audio_base_samples=audio_base_samples,
            mel_used_frames=mel_used_frames,
        )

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


def create_perception_scheduler(
    model_path: str,
    *,
    dtype: str,
    device: str | None = None,
    gpu_id: int | None = None,
    max_open_sessions: int,
    enable_cuda_graph: bool,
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
        enable_cuda_graph=enable_cuda_graph,
        use_silero_vad=use_silero_vad,
    )
    return SessionScheduler(
        hooks,
        max_open_sessions=max_open_sessions,
        max_concurrency=1,
    )
