# SPDX-License-Identifier: Apache-2.0
# Inference recipe adapted from Xiangyue-Zhang/StreamTalk (MIT).

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download, snapshot_download
from scipy.io import loadmat
from scipy.spatial.transform import Rotation
from transformers import Wav2Vec2FeatureExtractor, WavLMModel

from sglang_omni.models.streamtalk.formats import WINDOW_FRAMES, lookahead_frames
from sglang_omni.models.streamtalk.model import (
    EXPRESSION_FEATURES,
    MOTION_FEATURES,
    POSE_6D_FEATURES,
    ExpressionModel,
    MotionGenerator,
    load_release_weights,
)
from sglang_omni.models.streamtalk.rotation import (
    axis_angle_to_matrix,
    local_to_global_axis_angle,
    matrix_to_rotation_6d,
    posed_joints,
)
from sglang_omni.models.streamtalk.runtime import (
    KEY_POSE_EVERY_FRAMES,
    MotionState,
    StreamTalkRuntime,
)
from sglang_omni.utils.device import device_guard

CHECKPOINT_REPO = "X-Zhang/StreamTalk"
CHECKPOINT_REVISION = "f2e79718230c2e0fbc62ab44c978ce2c27769ee3"
WAVLM_REPO = "patrickvonplaten/wavlm-libri-clean-100h-large"
WAVLM_REVISION = "e70e3a062ec399c46008ee55d1fb52c7ba338d5c"
BEAT2_REVISION = "8689ecb43513ba31964fd60e0ca69be02d3b0872"
BEAT2_ENGLISH = "beat_english_v2.0.0"
# Note (Junnan Li): The release builds a speaker's key-pose library from at most its first 200 training clips.
MAX_KEY_POSE_CLIPS = 200
# Note (Junnan Li): The expression model, the bundled prompt clip and the per-speaker SMPL-X rest joints ship only in the release's Git repository.
RELEASE_FILES_URL = "https://raw.githubusercontent.com/Xiangyue-Zhang/StreamTalk/eab85b9defa3dd18697de76198c996c7ac0f4d45"
EXPRESSION_MODEL_FILE = (
    "Scripts/FM/ckpt/split/SimpleSpeechModel/best.pt",
    "187df39de64c7a20983904cfca3145e44bee1630fdbad6da018d23b1e0fedaf9",
)
PROMPT_MOTION_FILE = (
    "Data/Test/2_scott_0_1_1.npz",
    "37b112fd59fcabb09270d6ca3c74e7459cc5b9729564bcacf1f75609f3999592",
)
REST_JOINTS_FILE = (
    "Scripts/Common/rest_joint_position.mat",
    "385494c5f50143e45c3658100e949c17a4bbbb429513738ad610e85412395e7e",
)


def release_file(name_and_digest: tuple[str, str]) -> Path:
    name, digest = name_and_digest
    path = Path(torch.hub.get_dir()) / "streamtalk" / name
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(
            f"{RELEASE_FILES_URL}/{name}", str(path), hash_prefix=digest
        )
    else:
        pass
    return path


def key_pose_library(
    location: str, speaker: str, rest_joints: torch.Tensor, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """The joints ([N, 165], float16) and global 6D poses ([N, 330]) of every frame of a speaker's BEAT2 training clips, with the root unrotated."""
    directory = Path(location)
    if not directory.is_dir():
        directory = Path(
            snapshot_download(
                location,
                repo_type="dataset",
                revision=BEAT2_REVISION,
                allow_patterns=[
                    f"{BEAT2_ENGLISH}/train_test_split.csv",
                    f"{BEAT2_ENGLISH}/smplxflame_30/{speaker}*.npz",
                ],
            )
        )
    else:
        pass
    with open(directory / BEAT2_ENGLISH / "train_test_split.csv", newline="") as table:
        clips = [
            row["id"]
            for row in csv.DictReader(table)
            if row["type"] == "train" and row["id"].startswith(speaker)
        ][:MAX_KEY_POSE_CLIPS]
    if not clips:
        raise ValueError(f"BEAT2 has no training clips of speaker {speaker}")
    else:
        pass
    joints, poses = [], []
    for clip in clips:
        with np.load(
            directory / BEAT2_ENGLISH / "smplxflame_30" / f"{clip}.npz"
        ) as data:
            clip_poses = data["poses"].astype(np.float32)
        joints.append(
            posed_joints(rest_joints, torch.from_numpy(clip_poses).to(device)).reshape(
                len(clip_poses), -1
            )
        )
        clip_poses[:, :3] = 0
        poses.append(
            matrix_to_rotation_6d(
                axis_angle_to_matrix(
                    torch.from_numpy(local_to_global_axis_angle(clip_poses))
                    .float()
                    .reshape(-1, 3)
                )
            ).reshape(len(clip_poses), POSE_6D_FEATURES)
        )
    return torch.cat(joints).half(), torch.cat(poses).to(device)


def load_runtime(
    *,
    checkpoint: str,
    speaker: str,
    prompt_motion: str | None,
    retrieval_data: str,
    cfg_scale: float,
    seed: int,
    block_frames: int,
    device: torch.device,
) -> StreamTalkRuntime:
    speaker_id = int(speaker.split("_")[0])
    with device_guard(device):
        generator = MotionGenerator()
        load_release_weights(
            generator,
            torch.load(
                hf_hub_download(
                    CHECKPOINT_REPO, checkpoint, revision=CHECKPOINT_REVISION
                ),
                map_location="cpu",
                weights_only=True,
            ),
        )
        expression_model = ExpressionModel()
        load_release_weights(
            expression_model,
            torch.load(
                release_file(EXPRESSION_MODEL_FILE),
                map_location="cpu",
                weights_only=True,
            ),
        )
        # Note (Junnan Li): The release poses SMPL-X with the speaker's shape; its table holds each BEAT2 speaker's rest joints, so the node needs no SMPL-X model.
        rest_joint_table = loadmat(release_file(REST_JOINTS_FILE))
        if str(speaker_id) not in rest_joint_table:
            raise ValueError(
                f"speaker {speaker} is not one of the BEAT2 English speakers"
            )
        else:
            rest_joints = (
                torch.from_numpy(rest_joint_table[str(speaker_id)]).float().to(device)
            )
        key_pose_joints, key_poses = key_pose_library(
            retrieval_data, speaker, rest_joints, device
        )
        with np.load(prompt_motion or release_file(PROMPT_MOTION_FILE)) as prompt:
            prompt_poses = prompt["poses"].astype(np.float32)[:WINDOW_FRAMES]
            prompt_translation = prompt["trans"].astype(np.float32)[:WINDOW_FRAMES]
        prompt_rotations = Rotation.from_rotvec(
            local_to_global_axis_angle(prompt_poses).reshape(-1, 3)
        ).as_matrix()
        pose_prompt = torch.from_numpy(
            prompt_rotations[:, :2, :].reshape(1, WINDOW_FRAMES, POSE_6D_FEATURES)
        )
        lookahead = lookahead_frames(block_frames)
        first_emitted = max(WINDOW_FRAMES - lookahead - block_frames - 1, 0)
        first_state = MotionState(
            pose_prompt=pose_prompt.float().to(device),
            translation_prompt=torch.from_numpy(prompt_translation)[None].to(device),
            generator_state=torch.Generator(device=device)
            .manual_seed(seed)
            .get_state(),
            frames_since_key_pose=KEY_POSE_EVERY_FRAMES,
            held_features=torch.zeros(
                (0, MOTION_FEATURES + EXPRESSION_FEATURES), device=device
            ),
            last_translation=torch.from_numpy(
                prompt_translation[first_emitted : first_emitted + 1]
            ).to(device),
        )
        return StreamTalkRuntime(
            generator=generator.to(device).requires_grad_(False).eval(),
            expression_model=expression_model.to(device).requires_grad_(False).eval(),
            audio_encoder=WavLMModel.from_pretrained(
                WAVLM_REPO, revision=WAVLM_REVISION
            )
            .to(device)
            .requires_grad_(False)
            .eval(),
            feature_extractor=Wav2Vec2FeatureExtractor.from_pretrained(
                WAVLM_REPO, revision=WAVLM_REVISION
            ),
            key_pose_joints=key_pose_joints,
            key_poses=key_poses,
            rest_joints=rest_joints,
            speaker=torch.tensor([speaker_id], device=device),
            first_state=first_state,
            cfg_scale=cfg_scale,
            block_frames=block_frames,
            device=device,
        )


__all__ = ["load_runtime"]
