# SPDX-License-Identifier: Apache-2.0
"""Checkpoint resolution helpers."""

from __future__ import annotations

import os
from pathlib import Path


def names_hub_repo(model_path: str, repo_id: str) -> bool:
    """Whether model_path is repo_id, at any revision, or the root of one of its snapshots in a Hugging Face cache."""
    path_parts = Path(model_path).parts
    is_cache_snapshot = (
        len(path_parts) >= 3
        and path_parts[-3] == "models--" + repo_id.replace("/", "--")
        and path_parts[-2] == "snapshots"
    )
    # note (wilsonzheng0327): an existing directory loads as local weights, as in resolve_checkpoint, even when it is named like the repo.
    return is_cache_snapshot or (
        not os.path.isdir(model_path) and model_path.partition("@")[0] == repo_id
    )


def is_sensevoice_small(model_path: str) -> bool:
    """Identify a SenseVoiceSmall snapshot without a Transformers config."""
    files = (
        "model.pt",
        "am.mvn",
        "chn_jpn_yue_eng_ko_spectok.bpe.model",
        "config.yaml",
    )
    return names_hub_repo(model_path, "FunAudioLLM/SenseVoiceSmall") or all(
        (Path(model_path) / name).is_file() for name in files
    )


def resolve_checkpoint(checkpoint: str) -> str:
    if os.path.isdir(checkpoint):
        return checkpoint
    else:
        pass
    from huggingface_hub import snapshot_download

    # note (db-ol): a checkpoint spec may pin a snapshot as
    # <repo-id>@<revision>, the format .github/scripts/ensure_hf_models.sh
    # uses. Without the @ the latest revision is resolved.
    repo_id, _, revision = checkpoint.partition("@")
    return snapshot_download(repo_id, revision=revision or None)
