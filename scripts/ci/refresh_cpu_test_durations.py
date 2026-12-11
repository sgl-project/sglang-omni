#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Aggregate and validate CPU unit-test duration models from CI JUnit XML artifacts."""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

if __package__:
    from scripts.ci.utils import cpu_duration_aggregation as aggregation
    from scripts.ci.utils import cpu_duration_model as duration_model
else:
    from utils import cpu_duration_aggregation as aggregation
    from utils import cpu_duration_model as duration_model

PR_DISPLAY_TITLE_PATTERN = re.compile(r"PR\s+#(\d+)\s+@\s+([0-9a-fA-F]{7,40})")

RefreshReport = aggregation.RefreshReport
ShardSample = aggregation.ShardSample
aggregate_duration_samples = aggregation.aggregate_duration_samples
parse_partition_artifact_zip = aggregation.parse_partition_artifact_zip
resolve_testcase_node = aggregation.resolve_testcase_node
simulate_lpt_makespan = aggregation.simulate_lpt_makespan

compute_file_sha256 = duration_model.compute_file_sha256
download_artifact_zip_bytes = duration_model.download_artifact_zip_bytes
resolve_github_token = duration_model.resolve_github_token
select_latest_partition_artifacts = duration_model.select_latest_partition_artifacts
validate_duration_model = duration_model.validate_duration_model


def build_argument_parser() -> object:
    return duration_model.build_argument_parser(__doc__)


def github_api_get_json(api_path: str, token: str) -> dict[str, object]:
    """Perform a GET request against the GitHub REST API and decode JSON objects."""
    url = (
        api_path
        if api_path.startswith("https://")
        else f"https://api.github.com/{api_path.lstrip('/')}"
    )
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "sglang-omni-refresh-durations",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    else:
        pass
    payload = duration_model.http_request_bytes(
        url, headers=headers, follow_redirects=True
    )
    decoded: object = json.loads(payload.decode("utf-8"))
    if isinstance(decoded, dict):
        return decoded
    else:
        raise RuntimeError(f"Expected JSON object from GitHub API endpoint {api_path}.")


def extract_pr_ref_from_run(run: Mapping[str, object]) -> tuple[int, str] | None:
    """Extract (pr_number, expected_head_sha) from a workflow run payload."""
    pull_requests = run.get("pull_requests")
    if isinstance(pull_requests, list) and pull_requests:
        first_pr = pull_requests[0]
        if isinstance(first_pr, dict):
            pr_number = first_pr.get("number")
            head = first_pr.get("head")
            head_sha = head.get("sha") if isinstance(head, dict) else None
            if (
                isinstance(pr_number, int)
                and not isinstance(pr_number, bool)
                and isinstance(head_sha, str)
                and head_sha
            ):
                return pr_number, head_sha
            else:
                pass
        else:
            pass
    else:
        pass
    title = str(run.get("display_title") or "")
    match = PR_DISPLAY_TITLE_PATTERN.search(title)
    if match is not None:
        return int(match.group(1)), match.group(2)
    else:
        return None


def is_trusted_run(
    run: Mapping[str, object],
    repo: str,
    token: str,
    trusted_sources: str,
    pr_cache: dict[int, tuple[bool, str]],
) -> bool:
    """Return whether a green workflow run matches the configured trust policy."""
    if run.get("status") != "completed" or run.get("conclusion") != "success":
        return False
    else:
        pass
    if trusted_sources == "all":
        return True
    else:
        pass
    if run.get("head_branch") == "main" and run.get("event") in {
        "workflow_dispatch",
        "schedule",
        "push",
    }:
        return True
    else:
        pass
    if (
        trusted_sources != "main_and_merged_pr"
        or run.get("event") != "pull_request_target"
    ):
        return False
    else:
        pass

    pr_ref = extract_pr_ref_from_run(run)
    if pr_ref is None:
        return False
    else:
        pass
    pr_number, expected_sha = pr_ref
    if pr_number not in pr_cache:
        pr_data = github_api_get_json(f"repos/{repo}/pulls/{pr_number}", token)
        merged = bool(pr_data.get("merged"))
        head = pr_data.get("head")
        head_sha = str(head.get("sha") if isinstance(head, dict) else "")
        pr_cache[pr_number] = (merged, head_sha)
    else:
        pass
    merged, head_sha = pr_cache[pr_number]
    return merged and head_sha.startswith(expected_sha)


def collect_run_shard_samples(
    repo: str,
    partition_artifacts: dict[int, tuple[int, int]],
    expected_partitions: int,
    resolved_repo_root: Path,
    token: str,
) -> list[ShardSample] | None:
    """Download and parse all CPU partition artifacts for one workflow run."""
    shards_by_partition: dict[int, ShardSample] = {}
    valid_run = True

    def fetch_and_parse(partition_id: int) -> tuple[int, ShardSample | None]:
        attempt, artifact_id = partition_artifacts[partition_id]
        raw_zip = download_artifact_zip_bytes(repo, artifact_id, token)
        return (
            partition_id,
            parse_partition_artifact_zip(
                raw_zip, partition_id, attempt, resolved_repo_root
            ),
        )

    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = [
            executor.submit(fetch_and_parse, partition_id)
            for partition_id in range(expected_partitions)
        ]
        for future in futures:
            try:
                partition_id, parsed = future.result()
            except Exception:
                valid_run = False
                continue
            if parsed is None:
                valid_run = False
            else:
                shards_by_partition[partition_id] = parsed
    if valid_run and len(shards_by_partition) == expected_partitions:
        return [
            shards_by_partition[partition_id]
            for partition_id in range(expected_partitions)
        ]
    else:
        return None


def collect_and_refresh(
    repo: str,
    workflow: str,
    repo_root: Path,
    lookback_days: int,
    max_runs: int,
    min_runs: int,
    min_file_samples: int,
    expected_partitions: int,
    item_split_threshold_seconds: float,
    trusted_sources: str,
    fallback_model_path: Path,
    token: str,
) -> RefreshReport:
    """Fetch eligible CI runs from GitHub and build the updated duration model."""
    resolved_repo_root = repo_root.resolve()
    cutoff = datetime.now(timezone.utc) - timedelta(days=lookback_days)
    pr_cache: dict[int, tuple[bool, str]] = {}
    collected_runs: list[tuple[int, list[ShardSample]]] = []

    for page in range(1, 6):
        if len(collected_runs) >= max_runs:
            break
        else:
            pass
        payload = github_api_get_json(
            f"repos/{repo}/actions/workflows/{workflow}/runs?status=success&per_page=100&page={page}",
            token,
        )
        raw_runs = payload.get("workflow_runs")
        workflow_runs = raw_runs if isinstance(raw_runs, list) else []
        if not workflow_runs:
            break
        else:
            pass
        reached_cutoff = False
        for run in workflow_runs:
            if len(collected_runs) >= max_runs:
                break
            elif not isinstance(run, dict):
                continue
            else:
                pass
            created_at = duration_model.parse_iso_timestamp(str(run["created_at"]))
            if created_at < cutoff:
                reached_cutoff = True
                break
            else:
                pass
            if not is_trusted_run(run, repo, token, trusted_sources, pr_cache):
                continue
            else:
                pass
            raw_run_id = run.get("id")
            if not isinstance(raw_run_id, int):
                continue
            else:
                run_id = raw_run_id
            artifacts_payload = github_api_get_json(
                f"repos/{repo}/actions/runs/{run_id}/artifacts?per_page=100",
                token,
            )
            raw_artifacts = artifacts_payload.get("artifacts")
            artifact_list = (
                [item for item in raw_artifacts if isinstance(item, dict)]
                if isinstance(raw_artifacts, list)
                else []
            )
            partition_artifacts = select_latest_partition_artifacts(
                artifact_list, expected_partitions
            )
            if partition_artifacts is None:
                continue
            else:
                pass
            shards = collect_run_shard_samples(
                repo,
                partition_artifacts,
                expected_partitions,
                resolved_repo_root,
                token,
            )
            if shards is not None:
                collected_runs.append((run_id, shards))
            else:
                pass
        if reached_cutoff:
            break
        else:
            pass

    if len(collected_runs) < min_runs:
        raise RuntimeError(
            f"Found only {len(collected_runs)} complete trusted runs in the last "
            f"{lookback_days} days; require at least {min_runs}."
        )
    else:
        pass

    fallback_model: dict[str, float] = {}
    if fallback_model_path.is_file():
        fallback_model = validate_duration_model(
            fallback_model_path,
            min_files=0,
            max_bytes=duration_model.DEFAULT_MAX_MODEL_BYTES * 4,
            max_duration_seconds=duration_model.DEFAULT_MAX_DURATION_SECONDS,
        )
    else:
        pass

    return aggregation.aggregate_duration_samples(
        collected_runs,
        repo_root=resolved_repo_root,
        fallback_model=fallback_model,
        min_file_samples=min_file_samples,
        item_split_threshold_seconds=item_split_threshold_seconds,
        expected_partitions=expected_partitions,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = duration_model.build_argument_parser(__doc__)
    arguments = parser.parse_args(argv)
    if arguments.command == "refresh":
        token = resolve_github_token(arguments.token)
        report = collect_and_refresh(
            repo=arguments.repo,
            workflow=arguments.workflow,
            repo_root=arguments.repo_root,
            lookback_days=arguments.lookback_days,
            max_runs=arguments.max_runs,
            min_runs=arguments.min_runs,
            min_file_samples=arguments.min_file_samples,
            expected_partitions=arguments.expected_partitions,
            item_split_threshold_seconds=arguments.item_split_threshold_seconds,
            trusted_sources=arguments.trusted_sources,
            fallback_model_path=arguments.fallback_model,
            token=token,
        )
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(
            json.dumps(report.model, indent=2) + "\n", encoding="utf-8"
        )
        if arguments.summary_output is not None:
            arguments.summary_output.parent.mkdir(parents=True, exist_ok=True)
            arguments.summary_output.write_text(
                report.summary_markdown, encoding="utf-8"
            )
        else:
            pass
        print(report.summary_markdown, end="")
        return 0
    elif arguments.command == "validate":
        try:
            validate_duration_model(
                arguments.model_file,
                min_files=arguments.min_files,
                max_bytes=arguments.max_bytes,
                max_duration_seconds=arguments.max_duration_seconds,
            )
        except ValueError as exc:
            print(f"Validation failed: {exc}", file=sys.stderr)
            return 1
        if arguments.print_sha256:
            print(compute_file_sha256(arguments.model_file))
        else:
            pass
        return 0
    else:
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
