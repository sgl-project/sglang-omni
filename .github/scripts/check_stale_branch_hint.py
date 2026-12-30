# SPDX-License-Identifier: Apache-2.0
"""Warn on pull_request_target test failures whose test files changed on the base branch."""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping
from pathlib import Path
from typing import Protocol

API_BASE_URL = "https://api.github.com"
HTTP_TIMEOUT_SECONDS = 15
MAX_FAILED_JOBS = 12
MAX_FAILED_FILES = 10
SKIPPED_JOB_PREFIXES = (
    "secbot-gate",
    "omni-ci-gate",
    "prefetch - ",
    "setup - ",
    "cleanup - ",
    "Stale branch rebase hint",
)
ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
TIMESTAMP_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z\s+")
ATTEMPT_GROUP_START_RE = re.compile(
    r"^(?:##\[group\]|::group::)(.+?)\s+attempt\s+(\d+)/(\d+)$"
)
GROUP_START_RE = re.compile(r"^(?:##\[group\]|::group::)")
GROUP_END_RE = re.compile(r"^(?:##\[endgroup\]|::endgroup::)$")
EXPLICIT_PREFIX_FAILURE_RE = re.compile(
    r"^(?:\[gw\d+\]\s*(?:\[\s*\d+%\]\s*)?)?(?:FAILED|ERROR)\s+(?:\./)?(tests/[^\s:]+\.py)(?:::|\s|$)"
)
EXPLICIT_VERBOSE_FAILURE_RE = re.compile(
    r"^(?:\[gw\d+\]\s*)?(?:\./)?(tests/[^\s:]+\.py)::[^\s]+\s+(?:FAILED|ERROR)(?:\s|$)"
)
TRACEBACK_PATH_RE = re.compile(r"^(?:\./)?(tests/[^\s:]+\.py):\d+:\s*(.*)$")
WARNING_MESSAGE_RE = re.compile(r"\b[A-Za-z_]*Warning\b")
WARNINGS_SUMMARY_HEADER_RE = re.compile(r"^=+\s*warnings summary\s*=+$", re.IGNORECASE)
SECTION_HEADER_RE = re.compile(r"^=+\s*.+?\s*=+$")


class GitHubClient(Protocol):
    def get_text(self, path: str) -> str: ...

    def get_json(self, path: str) -> object: ...


class ClientFactory(Protocol):
    def __call__(self, token: str) -> GitHubClient: ...


class LineWriter(Protocol):
    def __call__(self, line: str) -> None: ...


class CrossHostAuthStrippingRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Drop Authorization when GitHub redirects log downloads to blob storage."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: object,
        code: int,
        msg: str,
        headers: Mapping[str, str],
        newurl: str,
    ) -> urllib.request.Request | None:
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        if redirected is None:
            return None
        else:
            source_host = (urllib.parse.urlsplit(req.full_url).hostname or "").lower()
            target_host = (urllib.parse.urlsplit(newurl).hostname or "").lower()
            if source_host != target_host:
                redirected.remove_header("Authorization")
                redirected.remove_header("authorization")
            else:
                pass
            return redirected


class GitHubApiClient:
    """Minimal read-only GitHub REST client."""

    def __init__(self, token: str, api_base_url: str = API_BASE_URL) -> None:
        self.api_base_url = api_base_url.rstrip("/")
        self.headers = {
            "Accept": "application/vnd.github+json",
            "User-Agent": "sglang-omni-stale-branch-hint",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        if token.strip():
            self.headers["Authorization"] = f"Bearer {token.strip()}"
        else:
            pass
        self.opener = urllib.request.build_opener(
            CrossHostAuthStrippingRedirectHandler()
        )

    def get_text(self, path: str) -> str:
        url = f"{self.api_base_url}/{path.lstrip('/')}"
        req = urllib.request.Request(url, headers=self.headers)
        with self.opener.open(req, timeout=HTTP_TIMEOUT_SECONDS) as resp:
            return resp.read().decode("utf-8", errors="replace")

    def get_json(self, path: str) -> object:
        return json.loads(self.get_text(path))


def clean_log_line(raw_line: str) -> str:
    return TIMESTAMP_RE.sub("", ANSI_ESCAPE_RE.sub("", raw_line)).strip()


def retain_final_retry_attempts(lines: list[str]) -> list[str]:
    """Keep only the final retry attempt per stage when run_flaky_pytest.sh groups exist."""
    stage_order: list[str] = []
    stage_attempts: dict[str, dict[int, list[str]]] = {}
    outside_lines: list[str] = []
    active_stage: str | None = None
    active_attempt = 0
    nested_depth = 0

    for line in lines:
        attempt_match = ATTEMPT_GROUP_START_RE.match(line)
        if attempt_match is not None:
            active_stage = attempt_match.group(1)
            active_attempt = int(attempt_match.group(2))
            nested_depth = 0
            if active_stage not in stage_attempts:
                stage_order.append(active_stage)
                stage_attempts[active_stage] = {}
            else:
                pass
            stage_attempts[active_stage][active_attempt] = []
        elif active_stage is not None:
            if GROUP_START_RE.match(line) is not None:
                nested_depth += 1
                stage_attempts[active_stage][active_attempt].append(line)
            elif GROUP_END_RE.match(line) is not None:
                if nested_depth > 0:
                    nested_depth -= 1
                    stage_attempts[active_stage][active_attempt].append(line)
                else:
                    active_stage = None
            else:
                stage_attempts[active_stage][active_attempt].append(line)
        else:
            outside_lines.append(line)

    if not stage_order:
        return lines
    else:
        kept: list[str] = []
        for stage in stage_order:
            final_attempt = max(stage_attempts[stage])
            kept.extend(stage_attempts[stage][final_attempt])
        kept.extend(outside_lines)
        return kept


def deduplicate_paths(paths: list[str]) -> list[str]:
    unique: list[str] = []
    seen: set[str] = set()
    for path in paths:
        if path not in seen:
            seen.add(path)
            unique.append(path)
        else:
            pass
    return unique


def extract_failed_test_paths(log_text: str) -> list[str]:
    """Extract failing pytest test files, prioritizing explicit FAILED/ERROR entries."""
    cleaned_lines = [clean_log_line(raw) for raw in log_text.splitlines()]
    scoped_lines = retain_final_retry_attempts(cleaned_lines)

    explicit_paths: list[str] = []
    for line in scoped_lines:
        prefix_match = EXPLICIT_PREFIX_FAILURE_RE.match(line)
        if prefix_match is not None:
            explicit_paths.append(prefix_match.group(1))
        else:
            verbose_match = EXPLICIT_VERBOSE_FAILURE_RE.match(line)
            if verbose_match is not None:
                explicit_paths.append(verbose_match.group(1))
            else:
                pass

    if explicit_paths:
        return deduplicate_paths(explicit_paths)
    else:
        pass

    fallback_test_files: list[str] = []
    fallback_other_files: list[str] = []
    in_warnings_summary = False
    for line in scoped_lines:
        if WARNINGS_SUMMARY_HEADER_RE.match(line) is not None:
            in_warnings_summary = True
            continue
        elif in_warnings_summary and SECTION_HEADER_RE.match(line) is not None:
            in_warnings_summary = False
        else:
            pass

        if in_warnings_summary:
            continue
        else:
            pass

        traceback_match = TRACEBACK_PATH_RE.match(line)
        if traceback_match is None:
            continue
        else:
            path = traceback_match.group(1)
            tail = traceback_match.group(2)
            if WARNING_MESSAGE_RE.search(tail) is not None:
                continue
            elif Path(path).name.startswith("test_"):
                fallback_test_files.append(path)
            else:
                fallback_other_files.append(path)

    if fallback_test_files:
        return deduplicate_paths(fallback_test_files)
    else:
        return deduplicate_paths(fallback_other_files)


def fetch_latest_commit(
    client: GitHubClient, repo: str, ref: str, path: str
) -> tuple[str, str] | None:
    query = urllib.parse.urlencode({"sha": ref, "path": path, "per_page": "1"})
    payload = client.get_json(f"repos/{repo}/commits?{query}")
    if (
        not isinstance(payload, list)
        or not payload
        or not isinstance(payload[0], Mapping)
    ):
        return None
    else:
        sha = str(payload[0].get("sha") or "")
        commit = payload[0].get("commit")
        message = (
            str(commit.get("message") or "") if isinstance(commit, Mapping) else ""
        )
        headline = message.splitlines()[0].strip() if message else ""
        return (sha, headline) if sha else None


def fetch_failed_jobs(
    client: GitHubClient, repo: str, run_id: str, attempt: str
) -> list[tuple[int, str]]:
    failed: list[tuple[int, str]] = []
    page = 1
    while len(failed) < MAX_FAILED_JOBS:
        payload = client.get_json(
            f"repos/{repo}/actions/runs/{run_id}/attempts/{attempt}/jobs"
            f"?per_page=100&page={page}"
        )
        raw_jobs = payload.get("jobs") if isinstance(payload, Mapping) else None
        if not isinstance(raw_jobs, list) or not raw_jobs:
            break
        else:
            pass
        for job in raw_jobs:
            if not isinstance(job, Mapping):
                continue
            else:
                job_id = job.get("id")
                name = str(job.get("name") or "")
                if (
                    job.get("conclusion") == "failure"
                    and isinstance(job_id, int)
                    and not name.startswith(SKIPPED_JOB_PREFIXES)
                ):
                    failed.append((job_id, name))
                    if len(failed) >= MAX_FAILED_JOBS:
                        break
                    else:
                        pass
                else:
                    pass
        if len(raw_jobs) < 100:
            break
        else:
            page += 1
    return failed


def sanitize_cell(text: str) -> str:
    return (
        " ".join(text.splitlines())
        .strip()
        .replace("\\", "\\\\")
        .replace("|", "\\|")
        .replace("`", "'")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def escape_command(text: str, *, is_property: bool = False) -> str:
    escaped = text.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
    return escaped.replace(":", "%3A").replace(",", "%2C") if is_property else escaped


def run_from_env(
    environ: Mapping[str, str],
    *,
    client_factory: ClientFactory = GitHubApiClient,
    stdout_writer: LineWriter = print,
) -> int:
    repo = environ.get("GITHUB_REPOSITORY", "").strip()
    run_id = environ.get("GITHUB_RUN_ID", "").strip()
    attempt = environ.get("GITHUB_RUN_ATTEMPT", "1").strip() or "1"
    base_ref = environ.get("BASE_REF", "").strip() or "main"
    head_sha = environ.get("HEAD_SHA", "").strip()
    summary_path = environ.get("GITHUB_STEP_SUMMARY", "").strip()
    if not repo or not run_id or not head_sha:
        stdout_writer(
            "Skipping stale-branch hint: missing repository, run id, or head sha."
        )
        return 0
    else:
        pass

    client = client_factory(environ.get("GITHUB_TOKEN", ""))
    try:
        compare = client.get_json(
            f"repos/{repo}/compare/{urllib.parse.quote(base_ref, safe='')}..."
            f"{urllib.parse.quote(head_sha, safe='')}"
        )
        behind_by = compare.get("behind_by") if isinstance(compare, Mapping) else None
        merge_base_obj = (
            compare.get("merge_base_commit") if isinstance(compare, Mapping) else None
        )
        merge_base = (
            str(merge_base_obj.get("sha") or "")
            if isinstance(merge_base_obj, Mapping)
            else ""
        )
        if not isinstance(behind_by, int) or not merge_base:
            stdout_writer(
                "Skipping stale-branch hint: could not compare PR head against base."
            )
            return 0
        elif behind_by <= 0:
            stdout_writer(f"Branch is up to date with {base_ref} (0 commits behind).")
            return 0
        else:
            pass

        jobs_by_path: dict[str, list[str]] = {}
        for job_id, job_name in fetch_failed_jobs(client, repo, run_id, attempt):
            try:
                log_text = client.get_text(f"repos/{repo}/actions/jobs/{job_id}/logs")
            except (urllib.error.URLError, OSError):
                continue
            for path in extract_failed_test_paths(log_text):
                if path not in jobs_by_path and len(jobs_by_path) >= MAX_FAILED_FILES:
                    break
                else:
                    job_list = jobs_by_path.setdefault(path, [])
                    if job_name not in job_list:
                        job_list.append(job_name)
                    else:
                        pass

        matches: list[tuple[str, list[str], str, str]] = []
        for path in sorted(jobs_by_path):
            latest_base = fetch_latest_commit(client, repo, base_ref, path)
            if latest_base is None:
                continue
            else:
                latest_fork = fetch_latest_commit(client, repo, merge_base, path)
                fork_sha = latest_fork[0] if latest_fork is not None else ""
                if latest_base[0] != fork_sha:
                    matches.append(
                        (path, jobs_by_path[path], latest_base[0], latest_base[1])
                    )
                else:
                    pass
    except (urllib.error.URLError, OSError, ValueError) as exc:
        stdout_writer(f"Skipping stale-branch hint due to GitHub API error: {exc}")
        return 0

    if not matches:
        stdout_writer(
            f"Branch is {behind_by} commit(s) behind {base_ref}, but none of the "
            f"{len(jobs_by_path)} failed test file(s) changed on {base_ref} "
            f"since {merge_base[:8]}."
        )
        return 0
    else:
        pass

    rows = [
        "### Stale branch rebase hint",
        "",
        (
            f"This PR branch is **{behind_by}** commit(s) behind "
            f"`{sanitize_cell(base_ref)}` (merge-base `{merge_base[:8]}`), and the "
            "following failed test file(s) changed on the base branch since then. "
            "Rebase onto the base branch before debugging further:"
        ),
        "",
        "| Failed test file | Failed job(s) | Latest commit on base |",
        "| --- | --- | --- |",
    ]
    for path, jobs, sha, headline in matches:
        note = f"{sha[:8]}: {headline}" if headline else sha[:8]
        msg = (
            f"Branch is {behind_by} commit(s) behind {base_ref}, and failed test file "
            f"{path} was updated on {base_ref} ({note}). "
            f"Rebase onto {base_ref} and rerun CI."
        )
        stdout_writer(
            f"::warning file={escape_command(path, is_property=True)}::"
            f"{escape_command(msg)}"
        )
        jobs_md = ", ".join(f"`{sanitize_cell(job)}`" for job in jobs)
        commit_md = f"`{sha[:8]}` {sanitize_cell(headline)}".strip()
        rows.append(f"| `{sanitize_cell(path)}` | {jobs_md} | {commit_md} |")

    if summary_path:
        with Path(summary_path).open("a", encoding="utf-8") as handle:
            handle.write("\n".join(rows) + "\n")
    else:
        pass
    return 0


def main() -> int:
    return run_from_env(os.environ)


if __name__ == "__main__":
    raise SystemExit(main())
