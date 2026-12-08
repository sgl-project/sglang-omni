# SPDX-License-Identifier: Apache-2.0
"""UTMOS MOS predictor for TTS quality evaluation."""

from __future__ import annotations

import logging
import os
from pathlib import Path

import soundfile as sf
import torch
import torchaudio
from filelock import FileLock

from benchmarks.metrics.checkpoint_cache import (
    checkpoint_matches_marker,
    read_checkpoint_marker,
    stage_checkpoint,
    write_checkpoint_marker,
)
from sglang_omni.utils.logging import configure_dependency_loggers

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000
_HF_REPO_ID = "balacoon/utmos"
_HF_FILENAME = "utmos.jit"
_HF_REVISION = "b44d848644aa5d89a6e4f180ea50452d8c162db2"
_HF_SHA256 = "3080923f49ee69eb81ad875491eef94e533bf329d70e0cc37fa23745c464669d"
_CACHE_DIR_ENV = "UTMOS_CACHE_DIR"

_MARKER_FILENAME = ".utmos_cache.json"
_LOCK_FILENAME = ".utmos.lock"
_MARKER_SCHEMA_VERSION = 2


def _resolve_utmos_cache_dir(cache_dir: str | Path | None = None) -> Path:
    """Resolve cache dir: explicit arg → env var → default."""
    if cache_dir is not None:
        return Path(cache_dir).expanduser().resolve()
    env_val = os.environ.get(_CACHE_DIR_ENV)
    if env_val:
        return Path(env_val).expanduser().resolve()
    return Path("~/.cache/sglang-omni/utmos").expanduser().resolve()


def _cache_matches(model_path: Path, marker_path: Path) -> bool:
    records = read_checkpoint_marker(marker_path, _MARKER_SCHEMA_VERSION)
    return checkpoint_matches_marker(
        model_path,
        records.get(_HF_FILENAME),
        repo_id=_HF_REPO_ID,
        expected_sha256=_HF_SHA256,
    )


def ensure_utmos_assets(cache_dir: str | Path | None = None) -> Path:
    """Download the UTMOS model weights to the cache directory if not present.

    Resolution order: explicit arg → ``UTMOS_CACHE_DIR`` env →
    ``~/.cache/sglang-omni/utmos``.

    The local checkpoint is SHA-256 verified before publishing its cache marker.
    Later calls in the same directory reuse the verified copy.

    Returns the path to the validated model file.
    """
    resolved = _resolve_utmos_cache_dir(cache_dir)
    resolved.mkdir(parents=True, exist_ok=True)
    logger.info(f"[utmos-assets] cache dir: {resolved}")

    model_path = resolved / _HF_FILENAME
    marker = resolved / _MARKER_FILENAME

    if _cache_matches(model_path, marker):
        logger.info(f"[utmos-assets] cache HIT at {resolved}")
        return model_path

    with FileLock(str(resolved / _LOCK_FILENAME)):
        if _cache_matches(model_path, marker):
            logger.info(f"[utmos-assets] cache HIT at {resolved} (post-lock)")
            return model_path

        logger.info(f"[utmos-assets] cache MISS at {resolved} — staging")
        stage_checkpoint(
            model_path,
            repo_id=_HF_REPO_ID,
            revision=_HF_REVISION,
            expected_sha256=_HF_SHA256,
        )
        write_checkpoint_marker(
            marker,
            _MARKER_SCHEMA_VERSION,
            {
                _HF_FILENAME: {
                    "repo_id": _HF_REPO_ID,
                    "sha256": _HF_SHA256,
                    "size": model_path.stat().st_size,
                },
            },
        )
        logger.info(f"[utmos-assets] model weights ready: {model_path}")
        return model_path


class UTMOSScorer:
    """UTMOS MOS predictor backed by balacoon/utmos.

    Scores are in [1, 5].

    Args:
        device: CUDA device string (e.g. "cuda:0") or "cpu".
        cache_dir: Optional directory for the model cache.
            Defaults to ``UTMOS_CACHE_DIR`` env var or
            ``~/.cache/sglang-omni/utmos``.
    """

    def __init__(self, device: str, cache_dir: str | Path | None = None):
        model_path = ensure_utmos_assets(cache_dir)
        logger.info(f"Loading UTMOS from {model_path} ...")
        self.predictor = torch.jit.load(str(model_path), map_location=device)
        # map_location moves tensors, but the traced artifact also embeds CUDA devices.
        if torch.device(device).type == "cpu":
            for module in self.predictor.modules():
                for method_name in module._c._method_names():
                    graph = module._c._get_method(method_name).graph
                    for node in graph.findAllNodes("prim::Constant"):
                        if str(node.output().type()) == "Device" and node.s(
                            "value"
                        ).startswith("cuda"):
                            node.s_("value", "cpu")
                        else:
                            pass
        else:
            pass
        self.predictor.eval()
        self.device = device
        logger.info(f"UTMOS loaded on {device}")

    def score_batch(self, wav_paths: list[str]) -> list[float]:
        """Score a batch of wav files.

        Each file is loaded, resampled to 16 kHz if needed, converted to
        int16, and scored independently. Returns a list of float MOS scores
        in [1, 5].
        """
        scores: list[float] = []
        for path in wav_paths:
            audio, sr = sf.read(path, dtype="float32", always_2d=True)
            wave = torch.from_numpy(audio.T.copy())
            if wave.shape[0] > 1:
                wave = wave.mean(dim=0, keepdim=True)
            if sr != SAMPLE_RATE:
                wave = torchaudio.functional.resample(wave, sr, SAMPLE_RATE)
            wave_int16 = (wave * 32767).clamp(-32768, 32767).to(torch.int16)
            wave_int16 = wave_int16.to(self.device)
            with torch.no_grad():
                score = self.predictor(wave_int16)
            scores.append(float(score.mean().item()))
        return scores


if __name__ == "__main__":
    import argparse

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    configure_dependency_loggers()
    parser = argparse.ArgumentParser(
        description=(
            "Pre-download UTMOS model weights into the cache directory "
            f"(override via {_CACHE_DIR_ENV})."
        )
    )
    parser.add_argument("--warm-cache", action="store_true")
    args = parser.parse_args()
    if args.warm_cache:
        ensure_utmos_assets()
