# SPDX-License-Identifier: Apache-2.0
"""Checkpoint resolution helpers."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import huggingface_hub


@dataclass(frozen=True)
class ResolvedNativeCheckpoint:
    model_path: str
    revision: str | None = None
    served_model_name: str | None = None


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


def resolve_native_checkpoint(
    model_path: str, revision_override: object = None
) -> ResolvedNativeCheckpoint:
    """Resolve pinned weights before native metadata lookup, keeping the public name."""
    repo_id, pinned = split_checkpoint_revision(model_path)
    if revision_override is not None and (
        not isinstance(revision_override, str) or not revision_override.strip()
    ):
        raise ValueError("Checkpoint revision must be a nonempty string")
    else:
        override = revision_override
    if pinned is not None and override is not None and override != pinned:
        raise ValueError("model_path and revision pin different checkpoint revisions")
    else:
        resolved_revision = pinned if pinned is not None else override
    if pinned is None and (resolved_revision is None or os.path.isdir(model_path)):
        return ResolvedNativeCheckpoint(model_path)
    else:
        return ResolvedNativeCheckpoint(
            huggingface_hub.snapshot_download(repo_id, revision=resolved_revision),
            revision=resolved_revision,
            served_model_name=repo_id,
        )


def resolve_checkpoint(checkpoint: str) -> str:
    if os.path.isdir(checkpoint):
        return checkpoint
    else:
        pass
    # note (db-ol): a checkpoint spec may pin a snapshot as
    # <repo-id>@<revision>, the format .github/scripts/ensure_hf_models.sh
    # uses. Without the @ the latest revision is resolved.
    repo_id, revision = split_checkpoint_revision(checkpoint)
    return huggingface_hub.snapshot_download(repo_id, revision=revision)
