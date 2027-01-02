# SPDX-License-Identifier: Apache-2.0 AND LicenseRef-SentiPulse-NC-1.0
# Inference recipe adapted from SentiAvatar/SentiAvatar (SentiPulse Non-Commercial Source License v1.0, see LICENSE).
"""SentiAvatar as a chunk renderer of the speech video session: each chunk plans, infills and decodes a window of the agent's speech."""

from __future__ import annotations

import logging
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import torch

from sglang_omni.models.sentiavatar.assets import checkpoint_dir, load_release_meta
from sglang_omni.models.sentiavatar.audio import SAMPLE_RATE_HZ, SpeechEncoder
from sglang_omni.models.sentiavatar.codecs import load_body_codec, load_face_codec
from sglang_omni.models.sentiavatar.formats import (
    BVH_MOTION,
    FEATURES_PER_FRAME,
    JOINTS,
    MOTION,
    QUATERNION_FEATURES,
    ROOT_FEATURES,
)
from sglang_omni.models.sentiavatar.infill import (
    AudioMotionTransformer,
    load_infill_model,
)
from sglang_omni.models.sentiavatar.motion import MotionDecoder
from sglang_omni.models.sentiavatar.node import (
    AVATAR_SETTINGS,
    CHUNK_FRAMES,
    CHUNK_MS,
    DEFAULT_LOOKAHEAD_MS,
    FPS,
    render_lead_or_chunk_ms,
)
from sglang_omni.models.sentiavatar.planner import MotionPlanner, PlannerSampling
from sglang_omni.models.speech_video_common.session import (
    ChunkGeometry,
    ChunkRenderer,
    RendererState,
    SessionSettings,
    SpeechVideoHooks,
)
from sglang_omni.sampling.seed import derive_sampling_seed
from sglang_omni.scheduling.session import DEFAULT_MAX_CONCURRENCY, SessionScheduler
from sglang_omni.utils.device import device_guard, resolve_concrete_device

logger = logging.getLogger(__name__)

# Note (Junnan Li): The release samples its plans without a seed, so this one is the stage's own.
SEED = 42
SEED_NAMESPACE = "sentiavatar"
# Note (Junnan Li): The release's single-case action label and sampling.
DEFAULT_ACTION_TEXT = "动作：说话"
DEFAULT_TEMPERATURE = 0.2
DEFAULT_TOP_P = 0.2
# Note (Junnan Li): The motion codec's receptive field reaches 29.5 codes (2.95 s) to each side; whole keyframe intervals past it keep a chunk's frames off the window's left edge.
CONTEXT_MS = 3200
# Note (Junnan Li): The release's infill steps per keyframe window.
INFILL_STEPS = 6
HORIZONTAL_AXES = [0, 2]
ROTATIONS = slice(ROOT_FEATURES, ROOT_FEATURES + QUATERNION_FEATURES * len(JOINTS))


@dataclass(frozen=True, kw_only=True)
class SentiAvatarState(RendererState):
    seed: int
    chunk_index: int
    # Note (Junnan Li): The pose the Session shows, which the next chunk's horizontal root goes on from.
    last_frame: torch.Tensor
    # Note (Junnan Li): What the previous window predicted for the next chunk's first frames.
    overlap: torch.Tensor


def slerp(
    start: torch.Tensor, end: torch.Tensor, weights: torch.Tensor
) -> torch.Tensor:
    """Per-frame slerp of unit quaternions [frames, joints, 4] by weights [frames]."""
    dot = (start * end).sum(-1, keepdim=True)
    end = torch.where(dot < 0, -end, end)
    angle = torch.arccos(dot.abs().clamp(max=1.0))
    sine = torch.sin(angle)
    is_small = sine < 1e-6
    weights = weights.view(-1, 1, 1)
    safe_sine = torch.where(is_small, torch.ones_like(sine), sine)
    start_weight = torch.where(
        is_small, 1 - weights, torch.sin((1 - weights) * angle) / safe_sine
    )
    end_weight = torch.where(is_small, weights, torch.sin(weights * angle) / safe_sine)
    blended = start_weight * start + end_weight * end
    return blended / blended.norm(dim=-1, keepdim=True)


def join_chunk(overlap: torch.Tensor, chunk: torch.Tensor) -> torch.Tensor:
    """The chunk's frames [frames, 307], the first ones going from the previous window's prediction of them over to this window's."""
    blended = overlap.shape[0]
    weights = torch.arange(1, blended + 1, device=chunk.device) / blended
    head = torch.lerp(overlap, chunk[:blended], weights[:, None])
    quaternions = (blended, len(JOINTS), QUATERNION_FEATURES)
    head[:, ROTATIONS] = slerp(
        overlap[:, ROTATIONS].view(quaternions),
        chunk[:blended, ROTATIONS].view(quaternions),
        weights,
    ).flatten(1)
    return torch.cat([head, chunk[blended:]])


class SentiAvatarRenderer(ChunkRenderer):
    modality = MOTION
    frame_format = BVH_MOTION
    avatar_settings = AVATAR_SETTINGS

    def __init__(
        self,
        *,
        planner: MotionPlanner,
        encoder: SpeechEncoder,
        decoder: MotionDecoder,
        infill_model: AudioMotionTransformer,
        geometry: ChunkGeometry,
        action_text: str,
        device: torch.device,
    ) -> None:
        self.planner = planner
        self.encoder = encoder
        self.decoder = decoder
        self.infill_model = infill_model
        self.geometry = geometry
        self.action_text = action_text
        self.device = device
        self.context_frames = geometry.context_samples // geometry.frame_samples
        self.overlap_frames = min(
            geometry.lookahead_samples // geometry.frame_samples, geometry.chunk_frames
        )
        # Note (Junnan Li): Every chunk runs on the thread the warm-up ran on, which also keeps the planner's requests off the main thread.
        self.device_thread = ThreadPoolExecutor(max_workers=1)
        self.idle_picture = b""
        self.idle_frame = torch.zeros(FEATURES_PER_FRAME, device=device)

    def warm_up(self) -> None:
        # Note (Junnan Li): A silent window warms the kernels every chunk uses and gives the pose a Session shows before its first reply.
        state, frames = self.render(
            SentiAvatarState(
                seed=SEED,
                chunk_index=0,
                last_frame=self.idle_frame,
                overlap=self.idle_frame.expand(self.overlap_frames, -1),
            ),
            np.zeros(self.geometry.window_samples, dtype=np.float32),
        )
        if not frames[-1]:
            raise RuntimeError("the SentiAvatar warm-up chunk planned no motion")
        else:
            self.idle_picture = frames[-1]
            self.idle_frame = state.last_frame

    def prepare_state(self, settings: SessionSettings) -> Future[RendererState]:
        prepared: Future[RendererState] = Future()
        prepared.set_result(
            SentiAvatarState(
                seed=SEED if settings.seed is None else settings.seed,
                chunk_index=0,
                last_frame=self.idle_frame,
                overlap=self.idle_frame.expand(self.overlap_frames, -1),
            )
        )
        return prepared

    def render_chunk(
        self, state: SentiAvatarState, speech: np.ndarray
    ) -> tuple[SentiAvatarState, list[bytes]]:
        with device_guard(self.device):
            features = self.encoder.encode(speech)
            keyframes = self.planner.plan(
                self.action_text,
                features.audio_tokens.tolist(),
                derive_sampling_seed(
                    SEED_NAMESPACE, state.seed, str(state.chunk_index)
                ),
            )
            if len(keyframes) < 2:
                # Note (Junnan Li): The release gives up on a plan of fewer than two keyframes; the chunk keeps the last pose instead of failing the Session.
                logger.warning("the motion planner returned fewer than two keyframes")
                return (
                    SentiAvatarState(
                        seed=state.seed,
                        chunk_index=state.chunk_index + 1,
                        last_frame=state.last_frame,
                        overlap=state.last_frame.expand(self.overlap_frames, -1),
                    ),
                    [b""] * self.geometry.chunk_frames,
                )
            else:
                pass
            dense_codes = self.infill_model.infill(
                torch.tensor(keyframes, device=self.device),
                features.body_features,
                INFILL_STEPS,
            )
            # Note (Junnan Li): The release cuts the dense codes to the audio's length or repeats the last one up to it.
            audio_frames = features.body_features.shape[0]
            dense_codes = torch.cat(
                [
                    dense_codes[:audio_frames],
                    dense_codes[-1:].expand(
                        max(0, audio_frames - len(dense_codes)), -1
                    ),
                ]
            )
            root, rotations, face = self.decoder.decode(
                dense_codes, features.face_features
            )
            window = torch.cat([root, rotations.flatten(1), face], dim=1).float()
            start = self.context_frames
            end = start + self.geometry.chunk_frames
            # Note (Junnan Li): The release integrates the root from a fixed standing place for every utterance: a window's height is its own, and its horizontal motion goes on from the last pose.
            window[:, HORIZONTAL_AXES] += (
                state.last_frame[HORIZONTAL_AXES] - window[start - 1, HORIZONTAL_AXES]
            )
            frames = join_chunk(state.overlap, window[start:end])
            next_state = SentiAvatarState(
                seed=state.seed,
                chunk_index=state.chunk_index + 1,
                last_frame=frames[-1],
                overlap=window[end : end + self.overlap_frames],
            )
            rows = frames.cpu().numpy().astype("<f4")
        return next_state, [row.tobytes() for row in rows]

    def render(
        self, state: RendererState, speech: np.ndarray
    ) -> tuple[SentiAvatarState, list[bytes]]:
        assert isinstance(state, SentiAvatarState)
        return self.device_thread.submit(self.render_chunk, state, speech).result()

    def close(self) -> None:
        # Note (Junnan Li): The planner closes on the device thread, so a chunk being rendered gets its plan first.
        self.device_thread.submit(self.planner.close).result()
        self.device_thread.shutdown()


def create_scheduler(
    *,
    speech_sample_rate_hz: int,
    max_output_lead_ms: float,
    action_text: str = DEFAULT_ACTION_TEXT,
    temperature: float = DEFAULT_TEMPERATURE,
    top_p: float = DEFAULT_TOP_P,
    lookahead_ms: int = DEFAULT_LOOKAHEAD_MS,
    gpu_id: int | None = None,
    render_lead_ms: float | None = None,
    tail_ms: float = 0.0,
    max_open_sessions: int = 1,
    meta_dir: str | None = None,
    server_args_overrides: dict[str, object] | None = None,
    total_gpu_memory_fraction: float | None = None,
) -> SessionScheduler:
    device = resolve_concrete_device(None, gpu_id)
    if device.index is None:
        raise ValueError("the sentiavatar stage requires an indexed accelerator")
    else:
        pass
    geometry = ChunkGeometry(
        fps=FPS,
        chunk_frames=CHUNK_FRAMES,
        context_samples=CONTEXT_MS * SAMPLE_RATE_HZ // 1000,
        lookahead_samples=lookahead_ms * SAMPLE_RATE_HZ // 1000,
    )
    meta = load_release_meta(meta_dir)
    checkpoint = checkpoint_dir()
    # Note (Junnan Li): The engine measures the free memory before this process holds any, so it starts first.
    planner = MotionPlanner(
        checkpoint / "llm",
        gpu_id=device.index,
        sampling=PlannerSampling(temperature=temperature, top_p=top_p),
        server_args_overrides=server_args_overrides,
        total_gpu_memory_fraction=total_gpu_memory_fraction,
    )
    try:
        renderer = SentiAvatarRenderer(
            planner=planner,
            encoder=SpeechEncoder(checkpoint, device),
            decoder=MotionDecoder(
                load_body_codec(checkpoint, device),
                load_face_codec(checkpoint, device),
                meta,
                geometry.window_samples // geometry.frame_samples,
                device,
            ),
            infill_model=load_infill_model(checkpoint, device),
            geometry=geometry,
            action_text=action_text,
            device=device,
        )
        start = time.perf_counter()
        renderer.warm_up()
        logger.info(
            f"sentiavatar warm-up chunk: {(time.perf_counter() - start) * 1000:.1f} ms"
        )
    except BaseException:
        planner.close()
        raise
    render_lead_ms = render_lead_or_chunk_ms(render_lead_ms)
    scheduler = SessionScheduler(
        SpeechVideoHooks(
            renderer,
            speech_sample_rate_hz,
            render_lead_ms=render_lead_ms,
            # Note (Junnan Li): A chunk's frames are due from its first, so it starts rendering its render lead before that one.
            max_output_lead_ms=max(max_output_lead_ms, CHUNK_MS + render_lead_ms),
            tail_ms=tail_ms,
            # Note (Junnan Li): The release plans a keyframe at an utterance's first sample, and the same reply then falls into the same windows whenever it starts.
            should_start_chunk_at_reply=True,
        ),
        max_open_sessions=max_open_sessions,
        max_concurrency=DEFAULT_MAX_CONCURRENCY,
    )

    def shutdown() -> None:
        try:
            scheduler.release_sessions_on_scheduler_stop()
        finally:
            renderer.close()

    scheduler.shutdown_callback = shutdown
    return scheduler


__all__ = ["SentiAvatarRenderer", "SentiAvatarState", "create_scheduler", "slerp"]
