# SPDX-License-Identifier: Apache-2.0
"""SeedTTS speaker-similarity asset bootstrapper.

Single source of truth for the two HuggingFace files that
:class:`benchmarks.metrics.speaker_similarity.WavLMSpeakerSimilarity` needs:

- ``wavlm_large_finetune.pth`` — fine-tuned WavLM SV head
  (``popsoda2002/seedtts-wavlm-sim``)
- ``wavlm_large.pt`` — WavLM base weights
  (``s3prl/converted_ckpts``)

The s3prl Python package itself is consumed as a regular PyPI dependency
(``s3prl>=0.4.18`` in ``pyproject.toml``).  Earlier versions of this PR
also git-cloned the s3prl repository to read ``s3prl.upstream.wavlm.hubconf``
off-tree; the pip-installed package ships the identical module, so the
clone has been removed (per @zhaochenyang20's PR #469 review).

SeedTTS and Full-Duplex-Bench share this checkpoint preparation.

Usage from CI / scripts:

    python -m benchmarks.metrics.speaker_similarity_assets --warm-cache

Usage from Python:

    assets = ensure_speaker_similarity_assets()
    scorer = WavLMSpeakerSimilarity(
        finetune_checkpoint=assets.finetune_checkpoint,
        wavlm_base=assets.wavlm_base,
        device="cuda:0",
    )
"""

from __future__ import annotations

import argparse
import logging
import os
import shutil
from dataclasses import dataclass
from pathlib import Path

from benchmarks.metrics.checkpoint_cache import (
    checkpoint_matches_marker,
    read_checkpoint_marker,
    stage_checkpoint,
    write_checkpoint_marker,
)
from sglang_omni.utils.logging import configure_dependency_loggers

logger = logging.getLogger(__name__)

# HuggingFace sources — kept here so anyone changing the asset provenance
# touches one constant rather than chasing strings through CI yaml.
_FINETUNE_REPO_ID = "popsoda2002/seedtts-wavlm-sim"
_FINETUNE_FILENAME = "wavlm_large_finetune.pth"
_WAVLM_BASE_REPO_ID = "s3prl/converted_ckpts"
_WAVLM_BASE_FILENAME = "wavlm_large.pt"

_CHECKPOINTS = {
    _WAVLM_BASE_FILENAME: (
        _WAVLM_BASE_REPO_ID,
        "8cad0b370e7e35f8d56951d95d2be036ea85510c",
        "6fb4b3c3e6aa567f0a997b30855859cb81528ee8078802af439f7b2da0bf100f",
    ),
    _FINETUNE_FILENAME: (
        _FINETUNE_REPO_ID,
        "508f5410742122c7fb0d94e288152debd92cf629",
        "51f07e3b94d9e0262a6a675ef5a087be3dd09e8c62e9d886827f44f82fe7f94b",
    ),
}

_MIN_ASSET_SIZE_BYTES = 100 * 1024 * 1024  # 100 MiB
_MARKER_FILENAME = ".complete"
_MARKER_SCHEMA_VERSION = 3

_CACHE_DIR_ENV = "SEEDTTS_SIM_CACHE_DIR"


@dataclass(frozen=True)
class SpeakerSimilarityAssets:
    """Resolved on-disk paths for the SeedTTS speaker-similarity scorer."""

    finetune_checkpoint: Path
    wavlm_base: Path


def _resolve_cache_dir(cache_dir: Path | None) -> Path:
    """Pick the cache directory in priority order: arg → env → user cache."""
    if cache_dir is not None:
        return Path(cache_dir).expanduser().resolve()
    env_value = os.environ.get(_CACHE_DIR_ENV)
    if env_value:
        return Path(env_value).expanduser().resolve()
    return Path("~/.cache/sglang-omni/speaker_sim").expanduser().resolve()


def _migrate_legacy_layout(cache_dir: Path) -> None:
    """One-time migration of pre-flat layouts into the current flat cache.

    PR #469's earlier CI shell block put ``wavlm_large.pt`` under
    ``cache_dir/s3prl/`` so it could sit next to a git-cloned ``s3prl``
    source tree. The bootstrapper now expects a flat layout — both HF
    files sit directly in ``cache_dir``. On first run after this change
    against an existing CI cache, move the legacy file into place so the
    ~1.2 GB asset is *not* re-downloaded over a flaky proxy. No-op when
    no legacy layout is present.
    """
    legacy = cache_dir / "s3prl" / _WAVLM_BASE_FILENAME
    flat = cache_dir / _WAVLM_BASE_FILENAME
    if not legacy.is_file() or flat.exists():
        return
    if legacy.stat().st_size < _MIN_ASSET_SIZE_BYTES:
        return
    logger.info("[sim-assets] migrating legacy %s -> %s", legacy, flat)
    try:
        legacy.rename(flat)
    except OSError:
        # Cross-filesystem rename — fall back to copy + unlink.
        shutil.move(str(legacy), str(flat))


def ensure_speaker_similarity_assets(
    cache_dir: Path | None = None,
    finetune_checkpoint_override: Path | None = None,
) -> SpeakerSimilarityAssets:
    """Make sure the WavLM SV scorer's two asset files are on disk.

    Resolution rules:

    - ``cache_dir`` is resolved in priority order:
      explicit arg → ``SEEDTTS_SIM_CACHE_DIR`` env → ``~/.cache/sglang-omni/speaker_sim``.
    - If ``finetune_checkpoint_override`` is provided (typically the user
      passing ``--similarity-checkpoint``), it is used as-is for the fine-tune
      head and is **not** re-downloaded.  The WavLM base file is still
      ensured under ``cache_dir``.
    - Checkpoint copies are verified against their pinned SHA-256 before use.
      The marker allows later calls to reuse the verified local copies.

    Idempotent: a second call after a successful first call is a no-op
    aside from a "cache HIT" log line and a few file ``stat`` calls.
    """
    cache_dir = _resolve_cache_dir(cache_dir)
    _migrate_legacy_layout(cache_dir)
    marker = cache_dir / _MARKER_FILENAME

    expected_checkpoints = {_WAVLM_BASE_FILENAME: _CHECKPOINTS[_WAVLM_BASE_FILENAME]}
    if finetune_checkpoint_override is None:
        expected_checkpoints[_FINETUNE_FILENAME] = _CHECKPOINTS[_FINETUNE_FILENAME]
        finetune_checkpoint = cache_dir / _FINETUNE_FILENAME
    else:
        finetune_checkpoint = Path(finetune_checkpoint_override).expanduser().resolve()
        if not finetune_checkpoint.is_file():
            raise FileNotFoundError(
                f"--similarity-checkpoint override not found: {finetune_checkpoint}"
            )
        else:
            pass

    wavlm_base = cache_dir / _WAVLM_BASE_FILENAME

    recorded = read_checkpoint_marker(marker, _MARKER_SCHEMA_VERSION)
    if all(
        checkpoint_matches_marker(
            cache_dir / filename,
            recorded.get(filename),
            repo_id=repo_id,
            expected_sha256=expected_sha256,
        )
        for filename, (repo_id, _, expected_sha256) in expected_checkpoints.items()
    ):
        logger.info(f"[sim-assets] cache HIT at {cache_dir}")
    else:
        logger.info(f"[sim-assets] cache MISS at {cache_dir} — staging")
        files_info: dict[str, dict[str, int | str]] = {}
        for filename, (
            repo_id,
            revision,
            expected_sha256,
        ) in expected_checkpoints.items():
            checkpoint_path = cache_dir / filename
            stage_checkpoint(
                checkpoint_path,
                repo_id=repo_id,
                revision=revision,
                expected_sha256=expected_sha256,
            )
            files_info[filename] = {
                "repo_id": repo_id,
                "sha256": expected_sha256,
                "size": checkpoint_path.stat().st_size,
            }
        write_checkpoint_marker(marker, _MARKER_SCHEMA_VERSION, files_info)
        logger.info(f"[sim-assets] cached to {cache_dir}")

    return SpeakerSimilarityAssets(
        finetune_checkpoint=finetune_checkpoint,
        wavlm_base=wavlm_base,
    )


def _main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    configure_dependency_loggers()
    parser = argparse.ArgumentParser(
        description=(
            "Pre-download SeedTTS speaker-similarity assets into the cache "
            f"directory (override via {_CACHE_DIR_ENV})."
        ),
    )
    parser.add_argument(
        "--warm-cache",
        action="store_true",
        help="Resolve and download all asset files into the cache directory.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the resolved cache directory and intended downloads, "
        "without downloading anything.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help=f"Override cache directory (else uses {_CACHE_DIR_ENV} or "
        "~/.cache/sglang-omni/speaker_sim).",
    )
    args = parser.parse_args()

    cache_dir = _resolve_cache_dir(args.cache_dir)
    if args.dry_run:
        logger.info(f"[sim-assets] cache dir would be: {cache_dir}")
        logger.info(
            f"[sim-assets] would fetch {_FINETUNE_REPO_ID}/{_FINETUNE_FILENAME}"
        )
        logger.info(
            f"[sim-assets] would fetch {_WAVLM_BASE_REPO_ID}/{_WAVLM_BASE_FILENAME}"
        )
        return

    if not args.warm_cache:
        parser.error("pass --warm-cache to actually download, or --dry-run")

    assets = ensure_speaker_similarity_assets(cache_dir=args.cache_dir)
    logger.info(f"[sim-assets] finetune_checkpoint = {assets.finetune_checkpoint}")
    logger.info(f"[sim-assets] wavlm_base          = {assets.wavlm_base}")


if __name__ == "__main__":
    _main()
