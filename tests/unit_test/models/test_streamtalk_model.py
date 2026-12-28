# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from transformers import Wav2Vec2FeatureExtractor

from sglang_omni.models.streamtalk.formats import (
    FEATURES_PER_FRAME,
    RELEASE_BLOCK_FRAMES,
    lookahead_frames,
)
from sglang_omni.models.streamtalk.model import ExpressionModel, MotionGenerator
from sglang_omni.models.streamtalk.rotation import (
    axis_angle_to_matrix,
    global_to_local,
    local_to_global_axis_angle,
    matrix_to_axis_angle,
    matrix_to_rotation_6d,
)
from sglang_omni.models.streamtalk.runtime import (
    KEY_POSE_EVERY_FRAMES,
    WINDOW_SAMPLES,
    MotionState,
    StreamTalkRuntime,
)


def test_a_pose_made_global_and_back_is_the_local_pose():
    poses = 0.3 * np.random.default_rng(0).standard_normal((4, 165))
    world = axis_angle_to_matrix(
        torch.from_numpy(local_to_global_axis_angle(poses)).reshape(4, 55, 3)
    )
    local = matrix_to_axis_angle(global_to_local(world)).reshape(4, 165)
    assert np.allclose(local.numpy(), poses, atol=1e-6)


def tiny_runtime(block_frames: int, seed: int) -> StreamTalkRuntime:
    torch.manual_seed(0)
    lookahead = lookahead_frames(block_frames)
    first_emitted = max(60 - lookahead - block_frames - 1, 0)
    pose_prompt = matrix_to_rotation_6d(
        axis_angle_to_matrix(0.1 * torch.randn(60 * 55, 3))
    ).reshape(1, 60, 330)
    translation_prompt = 0.1 * torch.randn(1, 60, 3)

    class AudioEncoder(torch.nn.Module):
        def forward(self, input_values: torch.Tensor) -> SimpleNamespace:
            hidden_states = input_values[:, :99, None].expand(-1, -1, 1024)
            return SimpleNamespace(last_hidden_state=hidden_states)

    return StreamTalkRuntime(
        generator=MotionGenerator(hidden_size=128, num_layers=2).eval(),
        expression_model=ExpressionModel(feature_dim=64, num_layers=1).eval(),
        audio_encoder=AudioEncoder(),
        feature_extractor=Wav2Vec2FeatureExtractor(),
        key_pose_joints=torch.randn(64, 165).half(),
        key_poses=torch.randn(64, 330),
        rest_joints=0.1 * torch.randn(55, 3),
        speaker=torch.tensor([2]),
        first_state=MotionState(
            pose_prompt=pose_prompt,
            translation_prompt=translation_prompt,
            generator_state=torch.Generator().manual_seed(seed).get_state(),
            frames_since_key_pose=KEY_POSE_EVERY_FRAMES,
            held_features=torch.zeros(0, 433),
            last_translation=translation_prompt[0, first_emitted : first_emitted + 1],
        ),
        cfg_scale=3.0,
        block_frames=block_frames,
        device=torch.device("cpu"),
    )


@pytest.mark.parametrize("block_frames", [1, 15, 31, 51, RELEASE_BLOCK_FRAMES])
def test_every_block_size_runs_on_from_its_first_block_and_repeats_with_its_seed(
    block_frames: int,
):
    """Blocks of 31 to 52 frames failed on the first block when the seed of the next window, 60 minus the block frames, was shorter than the block."""
    speech = np.random.default_rng(0).standard_normal(WINDOW_SAMPLES).astype(np.float32)
    runs = []
    for _ in range(2):
        runtime = tiny_runtime(block_frames, seed=0)
        state, blocks = runtime.create_state(None), []
        for _ in range(3):
            state, rows = runtime.generate_block(state, speech)
            blocks.append(rows)
        runs.append(blocks)
    assert all(rows.shape == (block_frames, FEATURES_PER_FRAME) for rows in runs[0])
    assert all(np.isfinite(rows).all() for rows in runs[0])
    assert all(np.array_equal(a, b) for a, b in zip(*runs))


def test_a_session_seed_gives_the_motion_of_a_stage_with_that_seed():
    speech = np.zeros(WINDOW_SAMPLES, dtype=np.float32)
    stage, seeded_stage = tiny_runtime(15, seed=0), tiny_runtime(15, seed=1)
    _, stage_rows = stage.generate_block(stage.create_state(None), speech)
    _, session_rows = stage.generate_block(stage.create_state(1), speech)
    _, seeded_rows = seeded_stage.generate_block(
        seeded_stage.create_state(None), speech
    )
    assert np.array_equal(session_rows, seeded_rows)
    assert not np.array_equal(session_rows, stage_rows)
