# SPDX-License-Identifier: Apache-2.0
# Inference recipe adapted from Xiangyue-Zhang/StreamTalk (MIT).

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import torch
from transformers import Wav2Vec2FeatureExtractor, WavLMModel

from sglang_omni.models.streamtalk.formats import (
    FPS,
    RELEASE_BLOCK_FRAMES,
    WINDOW_FRAMES,
    lookahead_frames,
)
from sglang_omni.models.streamtalk.model import (
    KEY_POSE_FRAMES,
    MOTION_FEATURES,
    POSE_6D_FEATURES,
    REFINE_FROM_STEP,
    ExpressionModel,
    MotionGenerator,
)
from sglang_omni.models.streamtalk.rotation import (
    SMPLX_NUM_JOINTS,
    global_to_local,
    matrix_to_axis_angle,
    matrix_to_rotation_6d,
    normalize_rotation_6d,
    posed_joints,
    rotation_6d_to_matrix,
)
from sglang_omni.utils.device import device_guard

WINDOW_SAMPLE_RATE_HZ = 16000
WINDOW_SAMPLES = WINDOW_FRAMES * WINDOW_SAMPLE_RATE_HZ // FPS
# Note (Junnan Li): The release retrieves a key pose once per window, every 52 frames; smaller blocks keep that pace.
KEY_POSE_EVERY_FRAMES = RELEASE_BLOCK_FRAMES


def frame_sample(frame: int) -> int:
    return frame * WINDOW_SAMPLE_RATE_HZ // FPS


@dataclass(frozen=True, kw_only=True)
class MotionState:
    pose_prompt: torch.Tensor
    translation_prompt: torch.Tensor
    generator_state: torch.Tensor
    frames_since_key_pose: int
    # Note (Junnan Li): The window's last frames at the release's stride, which the next block averages with its first frames.
    held_features: torch.Tensor
    last_translation: torch.Tensor


@dataclass(kw_only=True)
class StreamTalkRuntime:
    generator: MotionGenerator
    expression_model: ExpressionModel
    audio_encoder: WavLMModel
    feature_extractor: Wav2Vec2FeatureExtractor
    key_pose_joints: torch.Tensor
    key_poses: torch.Tensor
    rest_joints: torch.Tensor
    speaker: torch.Tensor
    first_state: MotionState
    cfg_scale: float
    block_frames: int
    device: torch.device

    @property
    def lookahead_frames(self) -> int:
        return lookahead_frames(self.block_frames)

    @property
    def seed_frames(self) -> int:
        return WINDOW_FRAMES - self.block_frames

    def create_state(self, seed: int | None) -> MotionState:
        """The state a Session's first block starts from; without a seed of its own it takes the stage's."""
        if seed is None:
            return self.first_state
        else:
            return replace(
                self.first_state,
                generator_state=torch.Generator(device=self.device)
                .manual_seed(seed)
                .get_state(),
            )

    def autocast(self) -> torch.autocast:
        return torch.autocast(
            self.device.type, dtype=torch.float16, enabled=self.device.type == "cuda"
        )

    def audio_features(self, speech: np.ndarray) -> torch.Tensor:
        """[1, 60, 1024] WavLM features of a 2 s window of 16 kHz speech, one per frame."""
        input_values = self.feature_extractor(
            speech, return_tensors="pt", sampling_rate=WINDOW_SAMPLE_RATE_HZ
        ).input_values.to(self.device)
        with self.autocast():
            hidden_states = self.audio_encoder(input_values).last_hidden_state
            return torch.nn.functional.interpolate(
                hidden_states.permute(0, 2, 1),
                WINDOW_FRAMES,
                mode="linear",
                align_corners=True,
            ).permute(0, 2, 1)

    def local_axis_angle(self, motion: torch.Tensor) -> torch.Tensor:
        world = rotation_6d_to_matrix(
            motion[:, :POSE_6D_FEATURES].reshape(-1, SMPLX_NUM_JOINTS, 6)
        )
        return matrix_to_axis_angle(global_to_local(world)).reshape(
            -1, 3 * SMPLX_NUM_JOINTS
        )

    @torch.inference_mode()
    def generate_block(
        self, state: MotionState, speech: np.ndarray
    ) -> tuple[MotionState, np.ndarray]:
        """A block's [block_frames, 271] smplx_motion rows from the window of speech ending its look-ahead past the block, and the state of the next block."""
        with device_guard(self.device):
            generator = torch.Generator(device=self.device)
            generator.set_state(state.generator_state)
            noise = torch.randn(
                (1, WINDOW_FRAMES, MOTION_FEATURES),
                generator=generator,
                device=self.device,
            )
            audio_features = self.audio_features(speech)
            expressions = self.expression_model(audio_features, self.speaker)
            frame_index = torch.arange(WINDOW_FRAMES, device=self.device)
            hidden_frames = (frame_index >= self.seed_frames).unsqueeze(0)
            conditions = {
                "speaker": self.speaker,
                "pose_prompt": state.pose_prompt,
                "prompt_mask": hidden_frames,
                "translation_prompt": state.translation_prompt,
                "translation_mask": hidden_frames,
                "audio_features": audio_features,
                "expressions": expressions,
                "expressions_uncond": self.expression_model(
                    audio_features, torch.zeros_like(self.speaker)
                ),
            }
            with self.autocast():
                states = self.generator.flow(
                    noise, noise, 0, self.cfg_scale, conditions
                )
            pose_prompt = state.pose_prompt
            is_retrieving = (
                state.frames_since_key_pose + self.block_frames >= KEY_POSE_EVERY_FRAMES
            )
            if is_retrieving:
                motion = states[-1][0]
                motion = torch.cat(
                    [
                        normalize_rotation_6d(motion[:, :POSE_6D_FEATURES]),
                        motion[:, POSE_6D_FEATURES:],
                    ],
                    dim=-1,
                )
                joints = posed_joints(self.rest_joints, self.local_axis_angle(motion))
                query = joints[-KEY_POSE_FRAMES:].reshape(KEY_POSE_FRAMES, 1, -1).half()
                distances, nearest = (
                    (self.key_pose_joints - query).abs().sum(-1).min(-1)
                )
                best = distances.argmin()
                anchor = WINDOW_FRAMES - KEY_POSE_FRAMES + best
                key_pose = rotation_6d_to_matrix(
                    self.key_poses.index_select(
                        0, nearest.gather(0, best.view(1))
                    ).reshape(1, SMPLX_NUM_JOINTS, 6)
                )
                root = rotation_6d_to_matrix(
                    motion.index_select(0, anchor.view(1))[:, :6]
                )
                key_pose = matrix_to_rotation_6d(
                    torch.einsum("bij,bnjk->bnik", root, key_pose)
                ).reshape(1, 1, POSE_6D_FEATURES)
                is_anchor = (frame_index == anchor).unsqueeze(0)
                pose_prompt = torch.where(
                    is_anchor.unsqueeze(-1), key_pose, pose_prompt
                )
                with self.autocast():
                    final = self.generator.flow(
                        noise,
                        states[REFINE_FROM_STEP],
                        REFINE_FROM_STEP,
                        self.cfg_scale,
                        {
                            **conditions,
                            "pose_prompt": pose_prompt,
                            "prompt_mask": hidden_frames & ~is_anchor,
                        },
                    )[-1]
            else:
                anchor = None
                final = states[-1]
            final = final.float()
            final = torch.cat(
                [
                    normalize_rotation_6d(final[..., :POSE_6D_FEATURES]),
                    final[..., POSE_6D_FEATURES:],
                ],
                dim=-1,
            )
            seed = self.seed_frames
            features = torch.cat([final, expressions], dim=-1)[0]
            lookahead = self.lookahead_frames
            emitted = features[
                WINDOW_FRAMES
                - lookahead
                - self.block_frames : WINDOW_FRAMES
                - lookahead
            ]
            held = state.held_features.shape[0]
            emitted = torch.cat(
                [(state.held_features + emitted[:held]) / 2.0, emitted[held:]]
            )
            translation = emitted[:, POSE_6D_FEATURES:MOTION_FEATURES]
            velocity = (
                torch.diff(torch.cat([state.last_translation, translation]), dim=0)
                * FPS
            )
            rows = torch.cat(
                [
                    self.local_axis_angle(emitted),
                    emitted[:, MOTION_FEATURES:],
                    translation,
                    velocity,
                ],
                dim=1,
            )
            rows = rows.cpu().numpy().astype("<f4")
            frames_since_key_pose = (
                state.frames_since_key_pose + self.block_frames
                if anchor is None
                else WINDOW_FRAMES - 1 - int(anchor)
            )
            return (
                MotionState(
                    pose_prompt=torch.cat(
                        [final[:, -seed:, :POSE_6D_FEATURES], pose_prompt[:, seed:]],
                        dim=1,
                    ),
                    translation_prompt=torch.cat(
                        [
                            final[:, -seed:, POSE_6D_FEATURES:],
                            state.translation_prompt[:, seed:],
                        ],
                        dim=1,
                    ),
                    generator_state=generator.get_state(),
                    frames_since_key_pose=frames_since_key_pose,
                    held_features=features[WINDOW_FRAMES - lookahead :],
                    last_translation=translation[-1:],
                ),
                rows,
            )


__all__ = [
    "KEY_POSE_EVERY_FRAMES",
    "MotionState",
    "StreamTalkRuntime",
    "WINDOW_SAMPLES",
    "frame_sample",
]
