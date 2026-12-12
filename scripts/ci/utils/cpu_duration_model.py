# SPDX-License-Identifier: Apache-2.0
"""Validation, artifact download, and GitHub token helpers for CPU durations."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import time
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path

DEFAULT_REPO = "sgl-project/sglang-omni"
DEFAULT_WORKFLOW = "omni-ci.yaml"
DEFAULT_LOOKBACK_DAYS = 14
DEFAULT_MAX_RUNS = 10
DEFAULT_MIN_RUNS = 3
DEFAULT_MIN_FILE_SAMPLES = 3
DEFAULT_EXPECTED_PARTITIONS = 8
DEFAULT_ITEM_SPLIT_THRESHOLD_SECONDS = 90.0
DEFAULT_TRUSTED_SOURCES = "main_and_merged_pr"
DEFAULT_FALLBACK_MODEL = Path(".github/unit_test_durations.json")
DEFAULT_MIN_VALID_FILES = 100
DEFAULT_MAX_MODEL_BYTES = 524288
DEFAULT_MAX_DURATION_SECONDS = 3600.0
CPU_ARTIFACT_NAME_PATTERN = re.compile(r"^cpu-partition-(\d+)-attempt-(\d+)$")
RETRYABLE_HTTP_STATUS_CODES = frozenset({429, 500, 502, 503, 504})


class NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Stop urllib from automatically following cross-origin redirects with auth headers."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: object,
        code: int,
        msg: str,
        headers: object,
        newurl: str,
    ) -> None:
        del req, fp, code, msg, headers, newurl
        return None


def resolve_github_token(explicit_token: str | None = None) -> str:
    """Resolve a GitHub token from CLI args, environment, or local gh CLI."""
    if explicit_token:
        return explicit_token.strip()
    else:
        pass
    for env_name in ("GITHUB_TOKEN", "GH_TOKEN"):
        token = os.environ.get(env_name, "").strip()
        if token:
            return token
        else:
            pass
    try:
        completed = subprocess.run(
            ["gh", "auth", "token"],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
        return completed.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def parse_iso_timestamp(raw_timestamp: str) -> datetime:
    """Parse an ISO-8601 UTC timestamp string into an aware datetime."""
    normalized = raw_timestamp.strip()
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"
    else:
        pass
    return datetime.fromisoformat(normalized)


def http_request_bytes(
    url: str,
    headers: dict[str, str],
    follow_redirects: bool = True,
    max_attempts: int = 4,
    timeout_seconds: float = 30.0,
) -> bytes:
    """Fetch raw bytes from an HTTP endpoint with bounded retries on transient faults."""
    opener = (
        urllib.request.build_opener()
        if follow_redirects
        else urllib.request.build_opener(NoRedirectHandler())
    )
    last_error: Exception | None = None
    for attempt in range(max_attempts):
        request = urllib.request.Request(url, headers=headers, method="GET")
        try:
            with opener.open(request, timeout=timeout_seconds) as response:
                return response.read()
        except urllib.error.HTTPError as exc:
            if not follow_redirects and exc.code in (301, 302, 303, 307, 308):
                raise
            elif exc.code in RETRYABLE_HTTP_STATUS_CODES and attempt + 1 < max_attempts:
                last_error = exc
            else:
                raise
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_error = exc
            if attempt + 1 >= max_attempts:
                raise
            else:
                pass
        time.sleep(min(4.0, 0.8 * (attempt + 1)))
    if last_error is not None:
        raise last_error
    else:
        raise RuntimeError(f"Failed to fetch bytes from {url}.")


def download_artifact_zip_bytes(repo: str, artifact_id: int, token: str) -> bytes:
    """Download a workflow artifact zip, stripping Authorization across redirects."""
    api_url = f"https://api.github.com/repos/{repo}/actions/artifacts/{artifact_id}/zip"
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "sglang-omni-refresh-durations",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    else:
        pass
    opener = urllib.request.build_opener(NoRedirectHandler())
    location: str | None = None
    for attempt in range(4):
        request = urllib.request.Request(api_url, headers=headers, method="GET")
        try:
            with opener.open(request, timeout=20.0) as response:
                return response.read()
        except urllib.error.HTTPError as exc:
            if exc.code in (301, 302, 303, 307, 308):
                location = exc.headers.get("Location")
                break
            elif exc.code in RETRYABLE_HTTP_STATUS_CODES and attempt + 1 < 4:
                time.sleep(1.0 * (attempt + 1))
            else:
                raise
    if not location:
        raise RuntimeError(
            f"Missing redirect location for artifact {artifact_id} in {repo}."
        )
    else:
        pass
    return http_request_bytes(
        location,
        headers={"User-Agent": "sglang-omni-refresh-durations"},
        follow_redirects=True,
        max_attempts=4,
        timeout_seconds=30.0,
    )


def select_latest_partition_artifacts(
    artifacts: Sequence[Mapping[str, object]], expected_partitions: int
) -> dict[int, tuple[int, int]] | None:
    """Map partition index -> (attempt, artifact_id) when all partitions are present."""
    by_partition: dict[int, tuple[int, int]] = {}
    for artifact in artifacts:
        if artifact.get("expired"):
            continue
        else:
            pass
        match = CPU_ARTIFACT_NAME_PATTERN.match(str(artifact.get("name") or ""))
        if match is None:
            continue
        else:
            pass
        raw_id = artifact.get("id")
        if not isinstance(raw_id, int):
            continue
        else:
            pass
        partition_id = int(match.group(1))
        attempt = int(match.group(2))
        if partition_id not in by_partition or attempt > by_partition[partition_id][0]:
            by_partition[partition_id] = (attempt, raw_id)
        else:
            pass
    if set(by_partition) != set(range(expected_partitions)):
        return None
    else:
        return by_partition


def reject_duplicate_keys_object_pairs(
    pairs: list[tuple[str, object]],
) -> dict[str, object]:
    """Decode JSON object pairs while rejecting duplicate keys."""
    decoded: dict[str, object] = {}
    for key, value in pairs:
        if key in decoded:
            raise ValueError(f"Duplicate JSON key: {key!r}")
        else:
            decoded[key] = value
    return decoded


def is_valid_duration_key(key: str) -> bool:
    """Validate that a duration entry key targets a repo-relative tests/ Python file."""
    file_part = key.split("::", 1)[0]
    if not file_part.startswith("tests/") or not file_part.endswith(".py"):
        return False
    elif "\\" in key:
        return False
    else:
        pass
    path_segments = file_part.split("/")
    if any(segment in ("", ".", "..") for segment in path_segments):
        return False
    elif "::" in key and not key.split("::", 1)[1]:
        return False
    else:
        return True


def validate_duration_model(
    model_path: Path,
    min_files: int = DEFAULT_MIN_VALID_FILES,
    max_bytes: int = DEFAULT_MAX_MODEL_BYTES,
    max_duration_seconds: float = DEFAULT_MAX_DURATION_SECONDS,
) -> dict[str, float]:
    """Validate duration JSON schema and bounds, raising ValueError on violations."""
    if not model_path.is_file():
        raise ValueError(f"Duration model file does not exist: {model_path}")
    else:
        pass
    raw_bytes = model_path.read_bytes()
    if len(raw_bytes) > max_bytes:
        raise ValueError(
            f"Duration model exceeds max size ({len(raw_bytes)} > {max_bytes} bytes)."
        )
    else:
        pass
    try:
        parsed: object = json.loads(
            raw_bytes.decode("utf-8"),
            object_pairs_hook=reject_duplicate_keys_object_pairs,
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid UTF-8 JSON in duration model: {exc}") from exc

    if not isinstance(parsed, dict):
        raise ValueError("Duration model top-level value must be a JSON object.")
    else:
        pass

    validated: dict[str, float] = {}
    file_key_count = 0
    for key, value in parsed.items():
        if not isinstance(key, str) or not is_valid_duration_key(key):
            raise ValueError(f"Invalid duration model key: {key!r}")
        elif isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"Invalid non-numeric duration for {key!r}: {value!r}")
        else:
            pass
        float_value = float(value)
        if not math.isfinite(float_value) or not (
            0.0 < float_value <= max_duration_seconds
        ):
            raise ValueError(
                f"Out-of-range duration for {key!r}: {float_value!r} "
                f"(must be in (0, {max_duration_seconds}])."
            )
        else:
            pass
        if "::" not in key:
            file_key_count += 1
        else:
            pass
        validated[key] = float_value

    if file_key_count < min_files:
        raise ValueError(
            f"Duration model contains too few file entries: {file_key_count} < {min_files}."
        )
    else:
        return validated


def compute_file_sha256(file_path: Path) -> str:
    """Return the lowercase hexadecimal SHA-256 digest of file_path."""
    return hashlib.sha256(file_path.read_bytes()).hexdigest()


def build_argument_parser(description: str | None) -> argparse.ArgumentParser:
    """Build CLI argument parser for refresh and validate subcommands."""
    parser = argparse.ArgumentParser(description=description)
    subparsers = parser.add_subparsers(dest="command", required=True)
    refresh_parser = subparsers.add_parser(
        "refresh", help="Aggregate recent green CI JUnit XMLs into a duration model."
    )
    refresh_parser.add_argument("--repo", default=DEFAULT_REPO)
    refresh_parser.add_argument("--workflow", default=DEFAULT_WORKFLOW)
    refresh_parser.add_argument("--repo-root", type=Path, default=Path("."))
    refresh_parser.add_argument(
        "--lookback-days", type=int, default=DEFAULT_LOOKBACK_DAYS
    )
    refresh_parser.add_argument("--max-runs", type=int, default=DEFAULT_MAX_RUNS)
    refresh_parser.add_argument("--min-runs", type=int, default=DEFAULT_MIN_RUNS)
    refresh_parser.add_argument(
        "--min-file-samples", type=int, default=DEFAULT_MIN_FILE_SAMPLES
    )
    refresh_parser.add_argument(
        "--expected-partitions", type=int, default=DEFAULT_EXPECTED_PARTITIONS
    )
    refresh_parser.add_argument(
        "--item-split-threshold-seconds",
        type=float,
        default=DEFAULT_ITEM_SPLIT_THRESHOLD_SECONDS,
    )
    refresh_parser.add_argument(
        "--trusted-sources",
        choices=("main_only", "main_and_merged_pr", "all"),
        default=DEFAULT_TRUSTED_SOURCES,
    )
    refresh_parser.add_argument(
        "--fallback-model", type=Path, default=DEFAULT_FALLBACK_MODEL
    )
    refresh_parser.add_argument("--output", type=Path, required=True)
    refresh_parser.add_argument("--summary-output", type=Path, default=None)
    refresh_parser.add_argument("--token", default=None)
    validate_parser = subparsers.add_parser(
        "validate", help="Strictly validate a duration model JSON file."
    )
    validate_parser.add_argument("--model-file", type=Path, required=True)
    validate_parser.add_argument(
        "--min-files", type=int, default=DEFAULT_MIN_VALID_FILES
    )
    validate_parser.add_argument(
        "--max-bytes", type=int, default=DEFAULT_MAX_MODEL_BYTES
    )
    validate_parser.add_argument(
        "--max-duration-seconds", type=float, default=DEFAULT_MAX_DURATION_SECONDS
    )
    validate_parser.add_argument("--print-sha256", action="store_true")
    return parser
