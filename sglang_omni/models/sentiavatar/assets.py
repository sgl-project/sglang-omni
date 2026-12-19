# SPDX-License-Identifier: Apache-2.0
"""The released checkpoints and the release's motion statistics, read at pinned revisions."""

from __future__ import annotations

import hashlib
import io
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from huggingface_hub import snapshot_download

CHECKPOINT_REPO = "Chuhaojin/SentiAvatar"
CHECKPOINT_REVISION = "242b2031a913dd1b25f43fe1f3e112611864c9cc"
CHECKPOINT_FILES = [
    "llm/*",
    "mask_transformer/config.json",
    "mask_transformer/model.safetensors",
    "rvqvae/model/epoch_30.pth",
    "face_vqvae/pytorch_model_face_fad2cl_260116_codesize2048_codelength512.bin",
    "chinese-hubert-base/*",
    "hubert_kmeans/model.mdl",
]
# Note (Junnan Li): The normalization, the hand clip and the neutral face ship only in the release's source tree, not with the checkpoints.
META_REVISION = "71c61b05a0609a41c17aa146c9f4ee7778ebc649"
META_URL = f"https://raw.githubusercontent.com/SentiAvatar/SentiAvatar/{META_REVISION}/motion_generation/meta"
META_CACHE_DIR = Path.home() / ".cache" / "sglang-omni" / "sentiavatar" / META_REVISION
DOWNLOAD_TIMEOUT_S = 60.0
MEAN_FILE = "mta_gen_demo/mean.npy"
STD_FILE = "mta_gen_demo/std.npy"
HAND_CLIP_FILE = "xiu_joint_quat_vecs/Daiji_A_001_V001.npy"
NEUTRAL_FACE_FILE = "face_anim/20260120_1632_Exp_Basic_Neutral_M_A_3_iphone_cal.npy"
META_SHA256 = {
    MEAN_FILE: "bac1f4145838a403a6c612ab72f2305c376ed98e412309f708d2e80aa198f893",
    STD_FILE: "31fd72beeed6ebac5f5a3c30ab362fdb1da8d27087757140edb6957c8272a2f6",
    HAND_CLIP_FILE: "a9af9015fcfada4548df7f8f52d136733e44ab2388f46ae16d63910c444c682e",
    NEUTRAL_FACE_FILE: "208fa37de19eba737694597b17f863c0d785406f3af22470529cccadeeaf004f",
}


@dataclass(frozen=True, kw_only=True)
class ReleaseMeta:
    mean: np.ndarray
    std: np.ndarray
    left_hand_clip: np.ndarray
    right_hand_clip: np.ndarray
    neutral_face: np.ndarray


def checkpoint_dir() -> Path:
    return Path(
        snapshot_download(
            CHECKPOINT_REPO,
            revision=CHECKPOINT_REVISION,
            allow_patterns=CHECKPOINT_FILES,
        )
    )


def release_file(name: str, meta_dir: str | None) -> io.BytesIO:
    """A file of the release's meta directory, from meta_dir, the cache or the release, refused unless it is the pinned one."""
    path = (META_CACHE_DIR if meta_dir is None else Path(meta_dir)) / name
    is_download = meta_dir is None and not path.is_file()
    if is_download:
        source = f"{META_URL}/{name}"
        with urllib.request.urlopen(source, timeout=DOWNLOAD_TIMEOUT_S) as response:
            content = response.read()
    else:
        source = str(path)
        content = path.read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    if digest != META_SHA256[name]:
        raise ValueError(
            f"{source} is not the SentiAvatar release's file: expected sha256 {META_SHA256[name]}, got {digest}"
        )
    elif is_download:
        path.parent.mkdir(parents=True, exist_ok=True)
        # Note (Junnan Li): Two stages starting at once each rename a whole file into place.
        partial = path.with_suffix(f".{os.getpid()}.part")
        partial.write_bytes(content)
        partial.replace(path)
    else:
        pass
    return io.BytesIO(content)


def load_release_meta(meta_dir: str | None) -> ReleaseMeta:
    # Note (Junnan Li): The release stores the hand clip as a pickled dict of arrays, so it is unpickled only once its checksum matched.
    hand_clip = np.load(
        release_file(HAND_CLIP_FILE, meta_dir), allow_pickle=True
    ).item()
    return ReleaseMeta(
        mean=np.load(release_file(MEAN_FILE, meta_dir)).astype(np.float32),
        std=np.load(release_file(STD_FILE, meta_dir)).astype(np.float32),
        left_hand_clip=np.asarray(hand_clip["left"], dtype=np.float32),
        right_hand_clip=np.asarray(hand_clip["right"], dtype=np.float32),
        neutral_face=np.load(release_file(NEUTRAL_FACE_FILE, meta_dir)),
    )


__all__ = ["CHECKPOINT_REPO", "ReleaseMeta", "checkpoint_dir", "load_release_meta"]
