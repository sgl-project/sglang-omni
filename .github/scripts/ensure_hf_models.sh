#!/usr/bin/env bash
# Ensure CI model weights, datasets, and scoring checkpoints are cached.
#
# Per model repo id or dataset:<repo>@<revision>:<allow-patterns> spec:
#   1. If the native HF cache already has complete files -> OK.
#   2. Otherwise download directly from huggingface.co into the native HF cache.
#   3. Validate the resulting snapshot; fail setup if required files are incomplete.
# A scoring:<cache-root> spec prepares WavLM and UTMOS for readers on the same runner host.
set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/pin_to_ci_cpuset.sh"

if [ "$#" -lt 2 ]; then
  echo "usage: $0 [--python <interpreter> | <venv-name>] <hf-repo-id> [<hf-repo-id> ...]" >&2
  exit 1
fi

if [ "$1" = "--python" ]; then
  if [ "$#" -lt 3 ]; then
    echo "usage: $0 --python <interpreter> <hf-repo-id> [<hf-repo-id> ...]" >&2
    exit 1
  fi
  PYTHON_INTERPRETER="$2"
  shift 2
  if [[ "${PYTHON_INTERPRETER}" != /* ]]; then
    echo "Trusted prefetch interpreter must be an absolute path: ${PYTHON_INTERPRETER}" >&2
    exit 1
  fi
  if [ ! -x "${PYTHON_INTERPRETER}" ]; then
    echo "Trusted prefetch interpreter is missing or not executable: ${PYTHON_INTERPRETER}" >&2
    exit 1
  fi
  # note (0xtoward): check both the interpreter directory (for venv pyvenv.cfg) and symlink target so prefetch never runs a PR-controlled interpreter.
  INTERPRETER_PARENT="$(cd "$(dirname "${PYTHON_INTERPRETER}")" && pwd -P)"
  INTERPRETER_PATHS=("${INTERPRETER_PARENT}/$(basename "${PYTHON_INTERPRETER}")")
  if command -v realpath >/dev/null 2>&1; then
    INTERPRETER_PATHS+=("$(realpath "${PYTHON_INTERPRETER}")")
  fi
  UNTRUSTED_ROOTS=("$(pwd -P)" "/data/omni-ci")
  if [ -n "${GITHUB_WORKSPACE:-}" ] && [ -d "${GITHUB_WORKSPACE}" ]; then
    UNTRUSTED_ROOTS+=("$(cd "${GITHUB_WORKSPACE}" && pwd -P)")
  fi
  for CANDIDATE_PATH in "${INTERPRETER_PATHS[@]}"; do
    for UNTRUSTED_ROOT in "${UNTRUSTED_ROOTS[@]}"; do
      if [[ "${CANDIDATE_PATH}" == "${UNTRUSTED_ROOT}"/* ]]; then
        echo "Trusted prefetch interpreter must live outside untrusted directory ${UNTRUSTED_ROOT}: ${PYTHON_INTERPRETER}" >&2
        exit 1
      fi
    done
  done
  # note (0xtoward): -I isolates the prefetch interpreter from CWD, user site, and PYTHON* env vars.
  PYTHON_CMD=("${PYTHON_INTERPRETER}" -I)
else
  VENV_NAME="$1"
  shift
  source "${VENV_NAME}/bin/activate"
  PYTHON_CMD=(python)
fi

export HOME="${HOME:-/github/home}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-/github/home/.cache}"
export HF_HOME="${HF_HOME:-/github/home/.cache/huggingface}"
export HF_ENDPOINT="https://huggingface.co"
export HF_HUB_DISABLE_XET=0
unset HF_HUB_ENABLE_HF_TRANSFER

"${PYTHON_CMD[@]}" - "$@" <<'PY'
import fcntl
import hashlib
import json
import os
import sys
from pathlib import Path
from time import monotonic

import huggingface_hub


# note (Ratish): the marker formats let approved PR heads use their existing scoring loaders.
SCORING_CHECKPOINTS = (
    (
        ".complete",
        2,
        (
            (
                "s3prl/converted_ckpts",
                "8cad0b370e7e35f8d56951d95d2be036ea85510c",
                "wavlm_large.pt",
                "6fb4b3c3e6aa567f0a997b30855859cb81528ee8078802af439f7b2da0bf100f",
            ),
            (
                "popsoda2002/seedtts-wavlm-sim",
                "508f5410742122c7fb0d94e288152debd92cf629",
                "wavlm_large_finetune.pth",
                "51f07e3b94d9e0262a6a675ef5a087be3dd09e8c62e9d886827f44f82fe7f94b",
            ),
        ),
    ),
    (
        ".utmos_cache.json",
        1,
        (
            (
                "balacoon/utmos",
                "b44d848644aa5d89a6e4f180ea50452d8c162db2",
                "utmos.jit",
                "3080923f49ee69eb81ad875491eef94e533bf329d70e0cc37fa23745c464669d",
            ),
        ),
    ),
)


def matches_checksum(checkpoint_path: Path, expected_sha256: str) -> bool:
    if checkpoint_path.is_symlink() or not checkpoint_path.is_file():
        return False
    else:
        with checkpoint_path.open("rb") as checkpoint_file:
            checksum = hashlib.file_digest(checkpoint_file, "sha256").hexdigest()
            return checksum == expected_sha256


def ensure_scoring_checkpoints(cache_root: Path) -> Path:
    cache_version = hashlib.sha256(json.dumps(SCORING_CHECKPOINTS).encode()).hexdigest()
    cache_directory = cache_root / cache_version
    staging_directory = cache_directory / ".downloads"
    if cache_directory.is_symlink() or staging_directory.is_symlink():
        raise ValueError(f"Unexpected symlink in scoring checkpoint cache: {cache_directory}")
    else:
        staging_directory.mkdir(parents=True, exist_ok=True)

    with (cache_directory / ".provision.lock").open("a") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        for marker_name, schema_version, checkpoints in SCORING_CHECKPOINTS:
            files = {}
            for repo_id, revision, filename, expected_sha256 in checkpoints:
                checkpoint_path = cache_directory / filename
                started_at = monotonic()
                if matches_checksum(checkpoint_path, expected_sha256):
                    print(
                        f"OK scoring cache: {filename} ({monotonic() - started_at:.1f}s)",
                        flush=True,
                    )
                else:
                    print(f"Downloading scoring checkpoint: {repo_id}/{filename}", flush=True)
                    downloaded_path = Path(
                        huggingface_hub.hf_hub_download(
                            repo_id,
                            filename,
                            revision=revision,
                            local_dir=staging_directory,
                            token=False,
                        )
                    )
                    download_seconds = monotonic() - started_at
                    if not matches_checksum(downloaded_path, expected_sha256):
                        downloaded_path.unlink()
                        raise ValueError(f"SHA-256 mismatch for {repo_id}/{filename}")
                    else:
                        downloaded_path.replace(checkpoint_path)
                    print(
                        f"Cached scoring checkpoint: {filename} ({download_seconds:.1f}s download)",
                        flush=True,
                    )
                files[filename] = {"repo_id": repo_id, "size": checkpoint_path.stat().st_size}
            staged_marker = staging_directory / marker_name
            staged_marker.write_text(
                json.dumps({"schema_version": schema_version, "files": files})
            )
            staged_marker.replace(cache_directory / marker_name)

    with Path(os.environ["GITHUB_OUTPUT"]).open("a") as github_output:
        github_output.write(f"cache_path={cache_directory}\n")
    return cache_directory


def weights_ready(model_dir: Path) -> bool:
    if not (model_dir / "config.json").is_file():
        return False

    indexes = [
        path
        for path in model_dir.rglob("*.index.json")
        if path.name.endswith((".safetensors.index.json", ".bin.index.json"))
    ]
    if indexes:
        for index_path in indexes:
            try:
                weight_map = json.loads(index_path.read_text()).get("weight_map", {})
            except (OSError, json.JSONDecodeError):
                return False
            shard_names = set(weight_map.values())
            if not shard_names or any(
                not (index_path.parent / shard_name).is_file()
                for shard_name in shard_names
            ):
                return False
        return True

    return any(
        path.is_file() and path.suffix in (".safetensors", ".bin")
        for path in model_dir.rglob("*")
    )


def hf_cache_snapshot(repo_id: str, revision: str | None) -> Path | None:
    try:
        snapshot = Path(
            huggingface_hub.snapshot_download(
                repo_id,
                repo_type="model",
                revision=revision,
                local_files_only=True,
            )
        )
    except Exception:
        return None
    if not weights_ready(snapshot):
        return None
    return snapshot


def download_via_hf_hub(repo_id: str, revision: str | None) -> Path:
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    endpoint = os.environ["HF_ENDPOINT"]
    print(f"Downloading model weights via Hugging Face Hub ({endpoint}): {repo_id}")
    snapshot = Path(
        huggingface_hub.snapshot_download(
            repo_id,
            repo_type="model",
            revision=revision,
            token=token,
            endpoint=endpoint,
        )
    )
    if not weights_ready(snapshot):
        raise SystemExit(
            f"Hugging Face download for {repo_id} finished but weights are "
            f"incomplete under {snapshot}"
        )
    print(f"Hugging Face download complete: {repo_id} -> {snapshot}")
    return snapshot


CANDOR_SUBSET_REQUIREMENTS = {
    "candor_pause_handling": (216, ("input.wav", "pause.json")),
    "candor_turn_taking": (119, ("input.wav", "turn_taking.json")),
}


def sample_dir_ready(sample_dir: Path, required_files: tuple[str, ...]) -> bool:
    for filename in required_files:
        file_path = sample_dir / filename
        if not file_path.is_file() or file_path.stat().st_size <= 0:
            return False
    return True


def dataset_ready(dataset_dir: Path, allow_patterns: list[str] | None) -> bool:
    if allow_patterns:
        for pattern in allow_patterns:
            prefix = pattern.split("/", 1)[0]
            subset_dir = dataset_dir / prefix
            if not subset_dir.is_dir():
                return False
            requirement = CANDOR_SUBSET_REQUIREMENTS.get(prefix)
            if requirement is not None:
                expected_count, required_files = requirement
                valid_samples = sum(
                    1
                    for entry in subset_dir.iterdir()
                    if entry.is_dir() and sample_dir_ready(entry, required_files)
                )
                if valid_samples < expected_count:
                    return False
            elif not any(
                path.is_file() and path.stat().st_size > 0
                for path in subset_dir.rglob("*")
            ):
                return False
        return True
    return any(
        path.is_file() and path.stat().st_size > 0 for path in dataset_dir.rglob("*")
    )


def ensure_dataset(spec: str) -> Path:
    body = spec.removeprefix("dataset:")
    repo_and_rev, _, pattern_text = body.partition(":")
    repo_id, _, revision = repo_and_rev.partition("@")
    allow_patterns = [p for p in pattern_text.split(",") if p] or None
    revision_or_none = revision or None
    try:
        cached = Path(
            huggingface_hub.snapshot_download(
                repo_id,
                repo_type="dataset",
                revision=revision_or_none,
                allow_patterns=allow_patterns,
                local_files_only=True,
            )
        )
        if dataset_ready(cached, allow_patterns):
            print(f"OK HF dataset cache: {spec} -> {cached}")
            return cached
    except Exception:
        pass

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    endpoint = os.environ["HF_ENDPOINT"]
    print(f"Downloading dataset via Hugging Face Hub ({endpoint}): {spec}")
    snapshot = Path(
        huggingface_hub.snapshot_download(
            repo_id,
            repo_type="dataset",
            revision=revision_or_none,
            allow_patterns=allow_patterns,
            token=token,
            endpoint=endpoint,
        )
    )
    if not dataset_ready(snapshot, allow_patterns):
        raise SystemExit(
            f"Hugging Face dataset download for {spec} finished but files are "
            f"missing under {snapshot}"
        )
    print(f"Hugging Face dataset download complete: {spec} -> {snapshot}")
    return snapshot


def ensure_model(spec: str) -> Path:
    if spec.startswith("scoring:"):
        return ensure_scoring_checkpoints(Path(spec.removeprefix("scoring:")))
    elif spec.startswith("dataset:"):
        return ensure_dataset(spec)
    else:
        pass

    local_path = Path(spec)
    if local_path.is_dir():
        if not weights_ready(local_path):
            raise SystemExit(
                f"Local model path {spec} is missing weight files"
            )
        print(f"OK local path: {spec}")
        return local_path

    # A spec may pin a revision as <repo-id>@<revision>; no @ means latest.
    repo_id, _, revision = spec.partition("@")
    cached = hf_cache_snapshot(repo_id, revision or None)
    if cached is not None:
        print(f"OK HF cache: {spec} -> {cached}")
        return cached

    return download_via_hf_hub(repo_id, revision or None)


for model_id in sys.argv[1:]:
    ensure_model(model_id)
PY

echo "All model weights verified"
