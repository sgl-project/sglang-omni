# SPDX-License-Identifier: Apache-2.0
"""Checkpoint resolution helpers."""

from __future__ import annotations

import os
from pathlib import Path


def names_hub_repo(model_path: str, repo_id: str) -> bool:
    """Whether model_path is repo_id, at any revision, or one of its snapshots in a Hugging Face cache."""
    path_parts = Path(model_path).parts
    return model_path.partition("@")[0] == repo_id or (
        len(path_parts) >= 3
        and path_parts[-3] == "models--" + repo_id.replace("/", "--")
        and path_parts[-2] == "snapshots"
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
