# SPDX-License-Identifier: Apache-2.0
"""Review recent pull requests with the current and the proposed memory, and compare.

The memory learned only from older pull requests. What maintainers said in the recent ones shows whether the reviewer got worse. This is a check inside the update, not a benchmark: the pull requests change every time, so its numbers cannot be compared between updates.
"""

from __future__ import annotations

import hashlib
import io
import json
import shutil
import subprocess
import sys
import tarfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from typing import Literal

from pydantic import JsonValue

from scripts.docs_review.models import ModelSettings
from scripts.memory_update.collect import is_bot_comment
from scripts.memory_update.models import (
    Finding,
    LabeledComment,
    NewFinding,
    PullRequest,
    ReviewCase,
    RunCount,
    ValidationResult,
)

RUN_COUNT = 3
WORKERS_PER_RUN = 4
RUN_TIMEOUT_SECONDS = 3 * 60 * 60
GIT_TIMEOUT_SECONDS = 300
# mine.py marks a comment on removed lines, whose numbers belong to the old file.
REMOVED_LINES_PREFIX = "[on removed lines] "
# Average over the runs. Repeated runs of one memory differ by about this much.
MAX_LOST_COMMENTS = 1.0
# A finding of the proposed memory is shown to a person when this many of its runs repeat it.
MIN_RUNS_WITH_FINDING = 2
MAX_SHOWN_FINDINGS = 10
MEMORY_FILE = "scripts/docs_review/memory.md"
# Neither changes a finding, and replay does not record the key variable.
NOT_BEHAVIOUR = {"request_timeout_seconds", "api_key_environment_variable"}
# The prompt version that review.py records in every report.
PROMPT_VERSION_CODE = """
import hashlib
from scripts.docs_review.agent import agent_fingerprint, read_tool_prompt
text = read_tool_prompt() + agent_fingerprint()
print(hashlib.sha256(text.encode()).hexdigest())
"""
# The reviewer does not see the comments that the validation looks for.
UNLABELED_FIELDS = (
    "sample_id",
    "pull_request_number",
    "base_commit_sha",
    "head_commit_sha",
    "review_cutoff_time",
    "split",
    "title",
    "materials",
    "include_paths",
)


class ValidationFailed(RuntimeError):
    """The validation could not finish, so the memory must not change."""


@dataclass(frozen=True)
class Validation:
    repository: Path
    """Clone of the reviewed repository. Reviewed commits are fetched into it."""
    remote: str
    output: Path
    """Runs are kept here and reused while the memory, reviewer, model and cases stay the same."""
    model_file: Path
    budget_file: Path


def git(repository: Path, *arguments: str) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            ["git", "-C", str(repository), *arguments],
            capture_output=True,
            text=True,
            timeout=GIT_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise ValidationFailed(f"git {arguments[0]} could not run: {error}") from error


def run_python(framework: Path, arguments: list[str]) -> str:
    try:
        result = subprocess.run(
            [sys.executable, "-B", *arguments],
            cwd=framework,
            capture_output=True,
            text=True,
            timeout=RUN_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise ValidationFailed(f"the reviewer could not run: {error}") from error
    if result.returncode != 0:
        raise ValidationFailed(f"the reviewer failed: {result.stderr.strip()[-500:]}")
    else:
        pass
    return result.stdout.strip()


def export_reviewer(root: Path, memory_text: str, target: Path) -> None:
    """Copy the committed reviewer to target with this memory."""
    archive = subprocess.run(
        ["git", "-C", str(root), "archive", "HEAD", "scripts"],
        capture_output=True,
        check=False,
    )
    if archive.returncode != 0:
        raise ValidationFailed("the reviewer could not be exported from git")
    else:
        pass
    with tarfile.open(fileobj=io.BytesIO(archive.stdout)) as files:
        files.extractall(target, filter="data")
    (target / MEMORY_FILE).write_text(memory_text, encoding="utf-8")


def is_target(comment: LabeledComment, maintainers: set[str]) -> bool:
    """mine.py starts each note with the name of who wrote the comment."""
    author, _, text = comment["note"].partition(": ")
    return (
        author in maintainers
        and not text.startswith(REMOVED_LINES_PREFIX)
        and not is_bot_comment(text)
    )


def make_cases(
    validation: Validation,
    root: Path,
    repository: str,
    pull_requests: tuple[PullRequest, ...],
) -> list[ReviewCase]:
    """Each review round as the maintainer saw it, with only maintainers' comments as its target."""
    maintainers = {
        pull_request.number: {comment.author for comment in pull_request.comments}
        for pull_request in pull_requests
    }
    if not maintainers:
        return []
    else:
        pass
    fetched = git(validation.repository, "fetch", "--quiet", validation.remote)
    if fetched.returncode != 0:
        raise ValidationFailed(f"{validation.repository} could not be updated")
    else:
        pass
    with TemporaryDirectory() as directory:
        output = Path(directory) / "cases.json"
        numbers = [
            part for number in maintainers for part in ("--pull-request", str(number))
        ]
        run_python(
            root,
            ["-m", "scripts.review_docs", "mine", "--repo", repository]
            + ["--repository", str(validation.repository)]
            + ["--remote", validation.remote, "--output", str(output), *numbers],
        )
        mined = json.loads(output.read_text(encoding="utf-8"))
    cases = [
        {
            **case,
            "labeled_defects": [
                comment
                for comment in case["labeled_defects"]
                if is_target(comment, maintainers[case["pull_request_number"]])
            ],
        }
        for case in mined
    ]
    return [case for case in cases if case["labeled_defects"]]


def reviewer_files(root: Path) -> str:
    """Hashes of the committed reviewer code. The memory is part of the prompt instead."""
    listed = subprocess.run(
        ["git", "-C", str(root), "ls-tree", "-r", "HEAD", "scripts/docs_review"],
        capture_output=True,
        text=True,
        check=False,
    )
    if listed.returncode != 0 or not listed.stdout:
        raise ValidationFailed("the reviewer files could not be listed from git")
    else:
        pass
    lines = listed.stdout.splitlines()
    return "\n".join(line for line in lines if not line.endswith(MEMORY_FILE))


def run_key(
    root: Path, prompt: str, unlabeled: list[dict[str, JsonValue]], model: ModelSettings
) -> str:
    """Everything that can change a finding, so a finished run is reused only for the same input."""
    parts = [reviewer_files(root), prompt, unlabeled, behaviour(model.model_dump())]
    text = json.dumps(parts, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def behaviour(settings: dict[str, JsonValue]) -> dict[str, JsonValue]:
    return {
        name: value for name, value in settings.items() if name not in NOT_BEHAVIOUR
    }


def check_run(
    run: Path, cases: list[ReviewCase], prompt: str, model: ModelSettings
) -> None:
    """Refuse a run of other cases, another prompt or model, or one with failed reviews."""
    record = json.loads((run / "baseline.json").read_text(encoding="utf-8"))
    entries = json.loads((run / "cases.json").read_text(encoding="utf-8"))
    ran = {entry["sample_id"] for entry in entries}
    if ran != {case["sample_id"] for case in cases}:
        raise ValidationFailed(f"{run} holds other cases")
    else:
        pass
    if record["prompt_versions"] != [prompt]:
        raise ValidationFailed(f"{run} used another prompt")
    else:
        pass
    if behaviour(record["model_settings"]) != behaviour(model.model_dump()):
        raise ValidationFailed(f"{run} used another model or settings")
    else:
        pass
    if record["complete_case_count"] != len(cases):
        raise ValidationFailed(f"{run} has incomplete reviews")
    else:
        pass


def replay(validation: Validation, framework: Path, cases: Path, run: Path) -> None:
    run_python(
        framework,
        ["-m", "scripts.review_docs", "replay"]
        + ["--repository", str(validation.repository), "--cases", str(cases)]
        + ["--remote", validation.remote]
        + ["--ledger", str(run / "ledger"), "--output-directory", str(run)]
        + ["--model-file", str(validation.model_file)]
        + ["--budget-file", str(validation.budget_file)]
        + ["--workers", str(WORKERS_PER_RUN)]
        + ["--precision-minimum", "0", "--recall-minimum", "0"],
    )


def is_finished(
    run: Path, cases: list[ReviewCase], prompt: str, model: ModelSettings
) -> bool:
    try:
        check_run(run, cases, prompt, model)
    except (ValidationFailed, OSError, KeyError, json.JSONDecodeError):
        return False
    return True


def replay_again(
    validation: Validation, framework: Path, cases: Path, run: Path
) -> None:
    """Start clean: the ledger of a failed run also keeps its incomplete reviews."""
    if run.exists():
        shutil.rmtree(run)
    else:
        pass
    replay(validation, framework, cases, run)


def overlaps(one: LabeledComment | Finding, other: Finding) -> bool:
    return (
        one["file_path"] == other["file_path"]
        and one["line_start"] <= other["line_end"]
        and other["line_start"] <= one["line_end"]
    )


def read_findings(run: Path, case: ReviewCase) -> list[Finding]:
    path = run / case["sample_id"] / "report.json"
    findings = json.loads(path.read_text(encoding="utf-8"))["findings"]
    ignored = case.get("ignored_rule_ids", [])
    return [finding for finding in findings if finding["rule_id"] not in ignored]


def count_run(run: Path, cases: list[ReviewCase]) -> RunCount:
    """caught: maintainer comments on lines that the reviewer also reported."""
    pairs = [(case, read_findings(run, case)) for case in cases]
    return {
        "caught": sum(
            any(overlaps(comment, finding) for finding in findings)
            for case, findings in pairs
            for comment in case["labeled_defects"]
        ),
        "findings": sum(len(findings) for _, findings in pairs),
    }


def new_findings(
    before: list[Path], after: list[Path], cases: list[ReviewCase]
) -> list[NewFinding]:
    """Findings that several runs of the proposed memory share and no run of the current one has.

    Nobody has judged them. They may be real problems that no maintainer mentioned.
    """
    shown: list[NewFinding] = []
    for case in cases:
        old = [finding for run in before for finding in read_findings(run, case)]
        runs = [read_findings(run, case) for run in after]
        kept: list[Finding] = []
        for finding in [found for run in runs for found in run]:
            repeated = sum(
                any(overlaps(finding, other) for other in run) for run in runs
            )
            if repeated >= MIN_RUNS_WITH_FINDING and not any(
                overlaps(finding, other) for other in [*old, *kept]
            ):
                kept = [*kept, finding]
            else:
                pass
        shown = [
            *shown,
            *(
                {
                    "pull_request": case["pull_request_number"],
                    "commit": case["head_commit_sha"],
                    "file_path": finding["file_path"],
                    "line_start": finding["line_start"],
                    "quote": finding["quote"],
                    "claim": finding["claim"],
                    "new_rule_id": None,
                }
                for finding in kept
            ),
        ]
    return shown


def review(
    validation: Validation,
    root: Path,
    memory_text: str,
    model: ModelSettings,
    cases: list[ReviewCase],
) -> list[Path]:
    """The finished runs with this memory, running what is not there yet."""
    unlabeled = [
        {field: case[field] for field in UNLABELED_FIELDS if field in case}
        for case in cases
    ]
    with TemporaryDirectory() as directory:
        framework = Path(directory) / "reviewer"
        framework.mkdir()
        export_reviewer(root, memory_text, framework)
        prompt = run_python(framework, ["-c", PROMPT_VERSION_CODE])
        key = run_key(root, prompt, unlabeled, model)
        runs = [
            validation.output / key / f"run{number}"
            for number in range(1, RUN_COUNT + 1)
        ]
        inputs = Path(directory) / "inputs.json"
        inputs.write_text(json.dumps(unlabeled), encoding="utf-8")
        missing = [run for run in runs if not is_finished(run, cases, prompt, model)]
        with ThreadPoolExecutor(RUN_COUNT) as pool:
            list(
                pool.map(
                    lambda run: replay_again(validation, framework, inputs, run),
                    missing,
                )
            )
        for run in runs:
            check_run(run, cases, prompt, model)
    return runs


def average(runs: list[RunCount], name: Literal["caught", "findings"]) -> float:
    return round(mean(run[name] for run in runs), 2)


def compare(
    before: list[Path], after: list[Path], cases: list[ReviewCase]
) -> ValidationResult:
    """Pass unless the proposed memory clearly misses more of what maintainers said."""
    commented = [case for case in cases if case["labeled_defects"]]
    old = [count_run(run, commented) for run in before]
    new = [count_run(run, commented) for run in after]
    lost = average(old, "caught") - average(new, "caught")
    return {
        "passed": lost <= MAX_LOST_COMMENTS,
        "case_count": len(commented),
        "pull_requests": sorted({case["pull_request_number"] for case in commented}),
        "practice_only": sorted(
            case["pull_request_number"] for case in cases if not case["labeled_defects"]
        ),
        "comment_count": sum(len(case["labeled_defects"]) for case in commented),
        "before": old,
        "after": new,
        "new_findings": new_findings(before, after, cases),
    }


def validate(
    validation: Validation,
    root: Path,
    before: str,
    after: str,
    model: ModelSettings,
    cases: list[ReviewCase],
) -> ValidationResult:
    """Without a recent maintainer comment nothing can be checked, so the update does not pass."""
    if not any(case["labeled_defects"] for case in cases):
        return {"passed": False, "case_count": 0}
    else:
        pass
    old = review(validation, root, before, model, cases)
    new = review(validation, root, after, model, cases)
    return compare(old, new, cases)
