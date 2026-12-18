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


def split_checkpoint_revision(model_path: str) -> tuple[str, str | None]:
    """Read the same pin for architecture discovery and native model loading."""
    if "@" not in model_path or os.path.isdir(model_path):
        return model_path, None
    else:
        repo_id, _, revision = model_path.partition("@")
    if not revision.strip():
        raise ValueError("Checkpoint revision after @ must not be empty")
    else:
        return repo_id, revision


def resolve_native_checkpoint(model_path: str, server_args: dict[str, object]) -> str:
    """Resolve pinned weights before native metadata lookup, keeping the public name."""
    repo_id, pinned = split_checkpoint_revision(model_path)
    revision = server_args.get("revision")
    if revision is not None and (not isinstance(revision, str) or not revision.strip()):
        raise ValueError("Checkpoint revision must be a nonempty string")
    elif pinned is not None and revision is not None and revision != pinned:
        raise ValueError("model_path and revision pin different checkpoint revisions")
    elif pinned is None and (revision is None or os.path.isdir(model_path)):
        return model_path
    else:
        server_args["revision"] = pinned or revision
        server_args.setdefault("served_model_name", repo_id)
        return resolve_checkpoint(f"{repo_id}@{pinned or revision}")


def resolve_checkpoint(checkpoint: str) -> str:
    if os.path.isdir(checkpoint):
        return checkpoint
    else:
        pass
    from huggingface_hub import snapshot_download

    # note (db-ol): a checkpoint spec may pin a snapshot as
    # <repo-id>@<revision>, the format .github/scripts/ensure_hf_models.sh
    # uses. Without the @ the latest revision is resolved.
    repo_id, revision = split_checkpoint_revision(checkpoint)
    return snapshot_download(repo_id, revision=revision)
