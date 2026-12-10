# SPDX-License-Identifier: Apache-2.0
"""Stage verified scorer checkpoints from the shared Hugging Face cache."""

import hashlib
import json
import shutil
from pathlib import Path
from stat import S_ISREG
from tempfile import TemporaryDirectory

from huggingface_hub import hf_hub_download


def _checkpoint_sha256(checkpoint_path: Path) -> str:
    with checkpoint_path.open("rb") as checkpoint_file:
        return hashlib.file_digest(checkpoint_file, "sha256").hexdigest()


def _private_checkpoint_size(checkpoint_path: Path) -> int | None:
    try:
        checkpoint_stat = checkpoint_path.lstat()
    except FileNotFoundError:
        return None
    if S_ISREG(checkpoint_stat.st_mode) and checkpoint_stat.st_nlink == 1:
        return checkpoint_stat.st_size
    else:
        return None


def stage_checkpoint(
    checkpoint_path: Path, *, repo_id: str, revision: str, expected_sha256: str
) -> None:
    """Place a verified, independent copy in the scorer's local directory."""
    if (
        _private_checkpoint_size(checkpoint_path) is not None
        and _checkpoint_sha256(checkpoint_path) == expected_sha256
    ):
        return
    else:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(dir=checkpoint_path.parent) as staging_directory:
        staged_checkpoint = Path(staging_directory) / checkpoint_path.name
        for force_download in (False, True):
            cached_checkpoint = hf_hub_download(
                repo_id=repo_id,
                filename=checkpoint_path.name,
                revision=revision,
                token=False,
                force_download=force_download,
            )
            # note (Ratish): Check the copy because other jobs can write to the Hub cache.
            shutil.copyfile(cached_checkpoint, staged_checkpoint)
            if _checkpoint_sha256(staged_checkpoint) == expected_sha256:
                staged_checkpoint.replace(checkpoint_path)
                return
            else:
                pass

    raise ValueError(f"SHA-256 mismatch for {repo_id}/{checkpoint_path.name}")


def checkpoint_matches_marker(
    checkpoint_path: Path, record: object, *, repo_id: str, expected_sha256: str
) -> bool:
    """Check a private file against its previously verified cache entry."""
    return (
        isinstance(record, dict)
        and record.get("repo_id") == repo_id
        and record.get("sha256") == expected_sha256
        and isinstance(record.get("size"), int)
        and _private_checkpoint_size(checkpoint_path) == record.get("size")
    )


def read_checkpoint_marker(marker_path: Path, schema_version: int) -> dict[str, object]:
    """Read the file records for the current marker format."""
    try:
        marker = json.loads(marker_path.read_text())
    except (OSError, UnicodeError, json.JSONDecodeError):
        return {}

    if isinstance(marker, dict) and marker.get("schema_version") == schema_version:
        files = marker.get("files")
        return files if isinstance(files, dict) else {}
    else:
        return {}


def write_checkpoint_marker(
    marker_path: Path, schema_version: int, files: dict[str, dict[str, int | str]]
) -> None:
    """Publish verified local checkpoint metadata atomically."""
    with TemporaryDirectory(dir=marker_path.parent) as staging_directory:
        staged_marker = Path(staging_directory) / marker_path.name
        staged_marker.write_text(
            json.dumps(
                {"schema_version": schema_version, "files": files},
                indent=2,
                sort_keys=True,
            )
        )
        staged_marker.replace(marker_path)
