# SPDX-License-Identifier: Apache-2.0
"""Provision, verify, or diagnose the checkpoints used to score SeedTTS in CI."""

import argparse
import json
import logging
import os
import shutil
import subprocess
from dataclasses import asdict, dataclass
from hashlib import file_digest, sha256
from pathlib import Path
from time import monotonic
from urllib.parse import urlsplit

from filelock import FileLock
from huggingface_hub import hf_hub_download, hf_hub_url, try_to_load_from_cache

logger = logging.getLogger(__name__)


@dataclass(frozen=True, kw_only=True)
class ScoringCheckpoint:
    repo_id: str
    revision: str
    filename: str
    sha256_digest: str
    size_bytes: int


SCORING_CHECKPOINTS = (
    ScoringCheckpoint(
        repo_id="s3prl/converted_ckpts",
        revision="8cad0b370e7e35f8d56951d95d2be036ea85510c",
        filename="wavlm_large.pt",
        sha256_digest="6fb4b3c3e6aa567f0a997b30855859cb81528ee8078802af439f7b2da0bf100f",
        size_bytes=1261965425,
    ),
    ScoringCheckpoint(
        repo_id="popsoda2002/seedtts-wavlm-sim",
        revision="508f5410742122c7fb0d94e288152debd92cf629",
        filename="wavlm_large_finetune.pth",
        sha256_digest="51f07e3b94d9e0262a6a675ef5a087be3dd09e8c62e9d886827f44f82fe7f94b",
        size_bytes=1301926579,
    ),
    ScoringCheckpoint(
        repo_id="balacoon/utmos",
        revision="b44d848644aa5d89a6e4f180ea50452d8c162db2",
        filename="utmos.jit",
        sha256_digest="3080923f49ee69eb81ad875491eef94e533bf329d70e0cc37fa23745c464669d",
        size_bytes=413019495,
    ),
)

# note (Ratish): the benchmark may check out an older PR head whose scorers still use these marker schemas.
MARKER_SCHEMAS = {
    ".complete": (2, ("wavlm_large.pt", "wavlm_large_finetune.pth")),
    ".utmos_cache.json": (1, ("utmos.jit",)),
}
CACHE_VERSION = sha256(
    json.dumps(
        ([asdict(checkpoint) for checkpoint in SCORING_CHECKPOINTS], MARKER_SCHEMAS),
        sort_keys=True,
    ).encode()
).hexdigest()
PROBE_BYTES = 1024 * 1024
PROBE_TIMEOUT_SECONDS = 10


def scoring_markers() -> dict[str, str]:
    """Build the markers understood by the normal WavLM and UTMOS cache loaders."""
    files = {
        checkpoint.filename: {
            "repo_id": checkpoint.repo_id,
            "size": checkpoint.size_bytes,
        }
        for checkpoint in SCORING_CHECKPOINTS
    }
    return {
        marker: json.dumps(
            {
                "schema_version": schema_version,
                "files": {filename: files[filename] for filename in filenames},
            },
            sort_keys=True,
        )
        for marker, (schema_version, filenames) in MARKER_SCHEMAS.items()
    }


def verify_checkpoint(path: Path, checkpoint: ScoringCheckpoint) -> None:
    """Check the contents of one local checkpoint without contacting the Hub."""
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError(f"Missing regular scoring checkpoint: {path}")
    elif path.stat().st_size != checkpoint.size_bytes:
        raise ValueError(
            f"Size mismatch for scoring checkpoint {path}: expected {checkpoint.size_bytes} bytes"
        )
    else:
        with path.open("rb") as checkpoint_file:
            actual_sha256 = file_digest(checkpoint_file, "sha256").hexdigest()

    if actual_sha256 != checkpoint.sha256_digest:
        raise ValueError(
            f"SHA-256 mismatch for scoring checkpoint {path}: "
            f"expected {checkpoint.sha256_digest}, got {actual_sha256}"
        )
    else:
        pass


def prepare_checkpoints(cache_directory: Path) -> None:
    """Fetch missing or invalid checkpoints and publish each after verification."""
    if cache_directory.is_symlink():
        raise ValueError(
            f"Scoring cache directory must not be a symlink: {cache_directory}"
        )
    else:
        pass
    cache_directory.mkdir(parents=True, exist_ok=True)
    staging_directory = cache_directory / ".downloads"
    lock_started_at = monotonic()
    # note (Ratish): the workflow timeout also bounds waiting for another cold-cache provisioner.
    with FileLock(str(cache_directory / ".provision.lock")):
        logger.info(
            f"Acquired scoring cache lock in {monotonic() - lock_started_at:.1f}s."
        )
        if staging_directory.is_symlink():
            raise ValueError(
                f"Scoring staging directory must not be a symlink: {staging_directory}"
            )
        else:
            pass
        for checkpoint in SCORING_CHECKPOINTS:
            started_at = monotonic()
            checkpoint_path = cache_directory / checkpoint.filename
            try:
                verify_checkpoint(checkpoint_path, checkpoint)
            except (FileNotFoundError, ValueError) as error:
                logger.info(
                    f"{error}. Fetching {checkpoint.repo_id}@{checkpoint.revision}."
                )
                download_started_at = monotonic()
                downloaded_path = Path(
                    hf_hub_download(
                        repo_id=checkpoint.repo_id,
                        filename=checkpoint.filename,
                        revision=checkpoint.revision,
                        local_dir=staging_directory,
                        token=False,
                    )
                )
                download_seconds = monotonic() - download_started_at
                verification_started_at = monotonic()
                try:
                    verify_checkpoint(downloaded_path, checkpoint)
                except ValueError:
                    downloaded_path.unlink()
                    raise
                else:
                    downloaded_path.replace(checkpoint_path)
                logger.info(
                    f"Published {checkpoint.filename}: download {download_seconds:.1f}s, "
                    f"verify and publish {monotonic() - verification_started_at:.1f}s."
                )
            else:
                logger.info(
                    f"Cache hit for {checkpoint.filename} in {monotonic() - started_at:.1f}s."
                )

        staging_directory.mkdir(exist_ok=True)
        for marker, contents in scoring_markers().items():
            ready_marker = cache_directory / marker
            if (
                not ready_marker.is_symlink()
                and ready_marker.is_file()
                and ready_marker.read_text() == contents
            ):
                continue
            else:
                staged_marker = staging_directory / marker
                staged_marker.write_text(contents)
                staged_marker.replace(ready_marker)
        shutil.rmtree(staging_directory)


def verify_checkpoints(cache_directory: Path) -> None:
    """Require complete, validated inputs before the benchmark uses this cache."""
    if cache_directory.is_symlink():
        raise ValueError(
            f"Scoring cache directory must not be a symlink: {cache_directory}"
        )
    else:
        pass
    for checkpoint in SCORING_CHECKPOINTS:
        started_at = monotonic()
        verify_checkpoint(cache_directory / checkpoint.filename, checkpoint)
        logger.info(
            f"Verified local {checkpoint.filename} in {monotonic() - started_at:.1f}s."
        )
    for marker, contents in scoring_markers().items():
        ready_marker = cache_directory / marker
        if (
            ready_marker.is_symlink()
            or not ready_marker.is_file()
            or ready_marker.read_text() != contents
        ):
            raise ValueError(f"Missing or invalid scoring cache marker: {ready_marker}")
        else:
            pass


def probe_http_url(filename: str, url: str, *, byte_range: bool) -> None:
    """Report bounded anonymous HTTP timings without logging signed URLs."""
    if byte_range:
        phase = "CDN range"
        request_options = [
            "--location",
            "--max-redirs",
            "4",
            "--range",
            f"0-{PROBE_BYTES - 1}",
            "--max-filesize",
            str(PROBE_BYTES),
        ]
    else:
        phase = "Hub resolver"
        request_options = ["--head"]

    probe = subprocess.run(
        [
            "curl",
            "--disable",
            "--silent",
            "--max-time",
            str(PROBE_TIMEOUT_SECONDS),
            "--proto",
            "=http,https",
            "--proto-redir",
            "=https",
            "--dump-header",
            "-",
            "--output",
            os.devnull,
            "--write-out",
            "%{json}",
            *request_options,
            "--",
            url,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    header_lines, _, timing_line = probe.stdout.rpartition("\n")
    try:
        timings = json.loads(timing_line)
    except ValueError:
        logger.warning(f"{filename} {phase}: curl exit {probe.returncode}, no timings.")
    else:
        headers = {
            name.lower(): value.strip()
            for line in header_lines.splitlines()
            for name, separator, value in (line.partition(":"),)
            if separator
        }
        hostname = urlsplit(timings["url_effective"]).hostname
        logger.info(
            f"{filename} {phase}: HTTP {timings['response_code']}, "
            f"curl exit {probe.returncode}, endpoint {hostname}, "
            f"DNS {timings['time_namelookup']:.3f}s, connect {timings['time_connect']:.3f}s, "
            f"first byte {timings['time_starttransfer']:.3f}s, "
            f"total {timings['time_total']:.3f}s, {timings['size_download']} bytes, "
            f"rate-limit {headers.get('ratelimit', '-')}, "
            f"retry-after {headers.get('retry-after', '-')}, "
            f"request id {headers.get('x-request-id', '-')}."
        )


def diagnose_checkpoints(cache_root: Path, *, probe_hub: bool) -> None:
    """Inspect the two cache paths and optionally sample public HTTP transfers."""
    cache_directory = cache_root / CACHE_VERSION
    if cache_root.is_dir():
        filesystem = os.statvfs(cache_root)
        logger.info(
            f"Scoring cache {cache_root}: read-only={bool(filesystem.f_flag & os.ST_RDONLY)}, "
            f"free bytes={filesystem.f_bavail * filesystem.f_frsize}."
        )
    else:
        logger.info(f"Scoring cache root is absent: {cache_root}.")

    for checkpoint in SCORING_CHECKPOINTS:
        started_at = monotonic()
        try:
            verify_checkpoint(cache_directory / checkpoint.filename, checkpoint)
        except (FileNotFoundError, ValueError) as error:
            logger.info(f"Scoring cache miss: {error}.")
        else:
            logger.info(
                f"Scoring cache hit: {checkpoint.filename} verified in {monotonic() - started_at:.2f}s."
            )
        native_file = try_to_load_from_cache(
            checkpoint.repo_id, checkpoint.filename, revision=checkpoint.revision
        )
        logger.info(
            f"{checkpoint.filename} native Hub cache: {'present' if isinstance(native_file, str) else 'absent'}."
        )
        if probe_hub:
            url = hf_hub_url(
                checkpoint.repo_id, checkpoint.filename, revision=checkpoint.revision
            )
            probe_http_url(checkpoint.filename, url, byte_range=False)
            probe_http_url(checkpoint.filename, url, byte_range=True)
        else:
            pass


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "verify", "diagnose"])
    parser.add_argument("cache_root", type=Path)
    parser.add_argument(
        "--probe-hub",
        action="store_true",
        help="Sample public HTTP transfers in diagnose mode.",
    )
    options = parser.parse_args()
    cache_directory = options.cache_root / CACHE_VERSION

    if options.mode == "prepare":
        prepare_checkpoints(cache_directory)
    elif options.mode == "diagnose":
        diagnose_checkpoints(options.cache_root, probe_hub=options.probe_hub)
    else:
        if not (os.statvfs(options.cache_root).f_flag & os.ST_RDONLY):
            raise RuntimeError(
                f"Expected read-only scoring cache mount: {options.cache_root}"
            )
        else:
            pass
        verify_checkpoints(cache_directory)
        with Path(os.environ["GITHUB_ENV"]).open("a") as github_environment:
            github_environment.write(
                f"SEEDTTS_SIM_CACHE_DIR={cache_directory}\nUTMOS_CACHE_DIR={cache_directory}\n"
            )


if __name__ == "__main__":
    main()
