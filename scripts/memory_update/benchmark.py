# SPDX-License-Identifier: Apache-2.0
"""Compare the reviewer with the current and the proposed memory on labeled cases.

This only blocks a clear loss. It cannot show that a rule helps, because repeated runs of one
memory already differ.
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

from scripts.docs_review.matching import EVIDENCE_V2, LINES_V1
from scripts.docs_review.models import ModelSettings

RUN_COUNT = 3
WORKERS_PER_RUN = 4
RUN_TIMEOUT_SECONDS = 3 * 60 * 60
# Averages over the runs. Repeated runs of one memory differ by about this much.
MAX_LOST_DEFECTS = 1.0
MAX_ADDED_FALSE_POSITIVES = 2.0
PROTOCOLS = (LINES_V1, EVIDENCE_V2)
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
# The reviewer runs without labels; they are read only to score finished runs.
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


class BenchmarkError(RuntimeError):
    """The benchmark did not finish, so the memory must not change."""


@dataclass(frozen=True)
class Benchmark:
    cases: Path
    """JSON list of labeled development cases."""
    repository: Path
    """Clone that holds the reviewed commits."""
    output: Path
    """Runs are kept here and reused while the memory, reviewer and model stay the same."""
    model_file: Path
    budget_file: Path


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
        raise BenchmarkError(f"the reviewer could not run: {error}") from error
    if result.returncode != 0:
        raise BenchmarkError(f"the reviewer failed: {result.stderr.strip()[-500:]}")
    return result.stdout.strip()


def export_reviewer(root: Path, memory_text: str, target: Path) -> None:
    """Copy the committed reviewer to target with this memory."""
    archive = subprocess.run(
        ["git", "-C", str(root), "archive", "HEAD", "scripts"],
        capture_output=True,
        check=False,
    )
    if archive.returncode != 0:
        raise BenchmarkError("the reviewer could not be exported from git")
    with tarfile.open(fileobj=io.BytesIO(archive.stdout)) as files:
        files.extractall(target, filter="data")
    (target / MEMORY_FILE).write_text(memory_text, encoding="utf-8")


def read_cases(path: Path) -> list[dict]:
    cases = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(cases, list) or not cases:
        raise BenchmarkError(f"{path} is not a JSON list of cases")
    if any(case.get("split") != "calibration" for case in cases):
        raise BenchmarkError("only development cases may be used to choose a memory")
    return cases


def benchmark_pull_requests(benchmark: Benchmark) -> set[int]:
    """The memory must not learn from the pull requests it is tested on."""
    return {case["pull_request_number"] for case in read_cases(benchmark.cases)}


def reviewer_files(root: Path) -> str:
    """Hashes of the committed reviewer code. The memory is part of the prompt instead."""
    listed = subprocess.run(
        ["git", "-C", str(root), "ls-tree", "-r", "HEAD", "scripts/docs_review"],
        capture_output=True,
        text=True,
        check=False,
    )
    if listed.returncode != 0 or not listed.stdout:
        raise BenchmarkError("the reviewer files could not be listed from git")
    lines = listed.stdout.splitlines()
    return "\n".join(line for line in lines if not line.endswith(MEMORY_FILE))


def run_key(
    root: Path, prompt: str, unlabeled: list[dict], model: ModelSettings
) -> str:
    """Everything that can change a finding, so a finished run is reused only for the same input."""
    parts = [reviewer_files(root), prompt, unlabeled, behaviour(model.model_dump())]
    text = json.dumps(parts, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def behaviour(settings: dict) -> dict:
    return {k: v for k, v in settings.items() if k not in NOT_BEHAVIOUR}


def check_run(run: Path, cases: list[dict], prompt: str, model: ModelSettings) -> None:
    """Refuse a run of other cases, another prompt or model, or one with failed reviews."""
    record = json.loads((run / "baseline.json").read_text(encoding="utf-8"))
    entries = json.loads((run / "cases.json").read_text(encoding="utf-8"))
    ran = {entry["sample_id"] for entry in entries}
    if ran != {case["sample_id"] for case in cases}:
        raise BenchmarkError(f"{run} holds other cases")
    if record["prompt_versions"] != [prompt]:
        raise BenchmarkError(f"{run} used another prompt")
    if behaviour(record["model_settings"]) != behaviour(model.model_dump()):
        raise BenchmarkError(f"{run} used another model or settings")
    if record["complete_case_count"] != len(cases):
        raise BenchmarkError(f"{run} has incomplete reviews")


def replay(benchmark: Benchmark, framework: Path, cases: Path, run: Path) -> None:
    run_python(
        framework,
        ["-m", "scripts.review_docs", "replay"]
        + ["--repository", str(benchmark.repository), "--cases", str(cases)]
        + ["--ledger", str(run / "ledger"), "--output-directory", str(run)]
        + ["--model-file", str(benchmark.model_file)]
        + ["--budget-file", str(benchmark.budget_file)]
        + ["--workers", str(WORKERS_PER_RUN)]
        + ["--precision-minimum", "0", "--recall-minimum", "0"],
    )


def is_finished(
    run: Path, cases: list[dict], prompt: str, model: ModelSettings
) -> bool:
    try:
        check_run(run, cases, prompt, model)
    except (BenchmarkError, OSError, KeyError, json.JSONDecodeError):
        return False
    return True


def replay_again(benchmark: Benchmark, framework: Path, cases: Path, run: Path) -> None:
    """Start clean: the ledger of a failed run also keeps its incomplete reviews."""
    if run.exists():
        shutil.rmtree(run)
    replay(benchmark, framework, cases, run)


def score(
    framework: Path, cases: Path, count: int, run: Path, protocol: str, output: Path
) -> dict:
    run_python(
        framework,
        ["-m", "scripts.review_docs", "rescore", "--cases", str(cases)]
        + ["--run", str(run), "--scoring", protocol, "--output-directory", str(output)]
        + ["--precision-minimum", "0", "--recall-minimum", "0"],
    )
    total = json.loads((output / "evaluation.json").read_text(encoding="utf-8"))[
        "total"
    ]
    if total["sample_count"] != count:
        raise BenchmarkError(f"{run} was scored on {total['sample_count']} of {count}")
    return {
        "caught": total["true_positive_count"],
        "false_positives": total["false_positive_count"],
    }


def measure(
    benchmark: Benchmark, root: Path, memory_text: str, model: ModelSettings
) -> dict[str, list[dict]]:
    """Counts of every run under each protocol, running what is not there yet."""
    labeled = read_cases(benchmark.cases)
    unlabeled = [{k: c[k] for k in UNLABELED_FIELDS if k in c} for c in labeled]
    with TemporaryDirectory() as directory:
        framework = Path(directory) / "reviewer"
        framework.mkdir()
        export_reviewer(root, memory_text, framework)
        prompt = run_python(framework, ["-c", PROMPT_VERSION_CODE])
        key = run_key(root, prompt, unlabeled, model)
        runs = [benchmark.output / key / f"run{n}" for n in range(1, RUN_COUNT + 1)]
        inputs = Path(directory) / "inputs.json"
        inputs.write_text(json.dumps(unlabeled), encoding="utf-8")
        missing = [r for r in runs if not is_finished(r, labeled, prompt, model)]
        with ThreadPoolExecutor(RUN_COUNT) as pool:
            list(
                pool.map(
                    lambda r: replay_again(benchmark, framework, inputs, r), missing
                )
            )
        for run in runs:
            check_run(run, labeled, prompt, model)
        return {
            protocol: [
                score(
                    framework,
                    benchmark.cases,
                    len(labeled),
                    run,
                    protocol,
                    Path(directory) / f"{protocol}-{run.name}",
                )
                for run in runs
            ]
            for protocol in PROTOCOLS
        }


def average(runs: list[dict], name: str) -> float:
    return round(mean(run[name] for run in runs), 2)


def compare(before: dict[str, list[dict]], after: dict[str, list[dict]]) -> dict:
    """Pass unless the proposed memory is clearly worse under either protocol."""
    results = {}
    for protocol in PROTOCOLS:
        old, new = before[protocol], after[protocol]
        lost = average(old, "caught") - average(new, "caught")
        added = average(new, "false_positives") - average(old, "false_positives")
        results[protocol] = {
            "before": old,
            "after": new,
            "caught_change": round(-lost, 2),
            "false_positive_change": round(added, 2),
            "passed": lost <= MAX_LOST_DEFECTS and added <= MAX_ADDED_FALSE_POSITIVES,
        }
    return {"passed": all(r["passed"] for r in results.values()), "protocols": results}


def run_benchmark(
    benchmark: Benchmark, root: Path, before: str, after: str, model: ModelSettings
) -> dict:
    return compare(
        measure(benchmark, root, before, model), measure(benchmark, root, after, model)
    )
