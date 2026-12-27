# SPDX-License-Identifier: Apache-2.0
"""Check that the final CPU shard attempts together select and run the unpartitioned collection, including test multiplicities."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, TypedDict, get_args

MANIFEST_FORMAT_VERSION = 2
LISTED_NODE_ID_LIMIT = 50

ManifestRole = Literal["reference", "shard"]
TestOutcome = Literal["passed", "failed", "error", "skipped", "xfailed", "xpassed"]
TEST_OUTCOMES: tuple[TestOutcome, ...] = get_args(TestOutcome)


class CoverageManifest(TypedDict):
    format_version: int
    role: ManifestRole
    partition_id: int | None
    commit: str
    run_attempt: int
    pytest_attempt: int
    finished: bool
    exit_status: int | None
    selected_node_ids: list[str]
    executions_by_node_id: dict[str, list[TestOutcome | Literal["incomplete"]]]


class JobRecord(TypedDict):
    """What the workflow step records after run_flaky_pytest.sh returns, outside pytest."""

    partition_id: int
    run_attempt: int
    pytest_attempts: int
    exit_status: int


@dataclass(kw_only=True)
class CoverageReport:
    errors: list[str] = field(default_factory=list)
    summary_lines: list[str] = field(default_factory=list)


JsonValue = str | int | float | bool | None | list["JsonValue"] | dict[str, "JsonValue"]


def unique_fields(pairs: list[tuple[str, JsonValue]]) -> dict[str, JsonValue]:
    fields: dict[str, JsonValue] = {}
    for name, value in pairs:
        if name in fields:
            raise ValueError(f"duplicate JSON field {name!r}")
        else:
            fields[name] = value
    return fields


def load_manifests(
    manifest_directory: Path,
) -> tuple[list[CoverageManifest], list[str]]:
    loaded: list[CoverageManifest] = []
    errors: list[str] = []
    for manifest_path in sorted(manifest_directory.rglob("*.json")):
        try:
            manifest: CoverageManifest = json.loads(
                manifest_path.read_text(encoding="utf-8"),
                object_pairs_hook=unique_fields,
            )
        except (OSError, ValueError) as error:
            errors.append(f"{manifest_path}: unreadable coverage manifest ({error}).")
            continue
        if not isinstance(manifest, dict):
            errors.append(f"{manifest_path}: coverage manifest is not a JSON object.")
        elif (
            type(manifest.get("format_version")) is not int
            or manifest.get("format_version") != MANIFEST_FORMAT_VERSION
        ):
            errors.append(
                f"{manifest_path}: unsupported coverage manifest format {manifest.get('format_version')!r}."
            )
        elif missing_keys := sorted(
            set(CoverageManifest.__annotations__) - set(manifest)
        ):
            errors.append(
                f"{manifest_path}: coverage manifest has no {', '.join(missing_keys)}."
            )
        elif type(manifest["finished"]) is not bool:
            errors.append(f"{manifest_path}: finished must be a boolean.")
        elif any(
            type(manifest[key]) is not int or manifest[key] < 1
            for key in ("run_attempt", "pytest_attempt")
        ):
            errors.append(
                f"{manifest_path}: workflow and pytest attempts must be positive integers."
            )
        elif type(manifest["exit_status"]) is not int and (
            manifest["finished"] or manifest["exit_status"] is not None
        ):
            errors.append(
                f"{manifest_path}: invalid exit_status for finished={manifest['finished']}."
            )
        elif not (
            (manifest["role"] == "reference" and manifest["partition_id"] is None)
            or (manifest["role"] == "shard" and type(manifest["partition_id"]) is int)
        ):
            errors.append(f"{manifest_path}: invalid role or partition_id.")
        elif not isinstance(manifest["selected_node_ids"], list) or not all(
            isinstance(node_id, str) and node_id.strip()
            for node_id in manifest["selected_node_ids"]
        ):
            errors.append(f"{manifest_path}: invalid selected_node_ids.")
        elif not isinstance(manifest["commit"], str) or not manifest["commit"].strip():
            errors.append(f"{manifest_path}: coverage manifest names no commit.")
        elif not isinstance(manifest["executions_by_node_id"], dict):
            errors.append(f"{manifest_path}: coverage manifest has no execution table.")
        elif invalid_nodes := Counter(
            node_id
            for node_id, executions in manifest["executions_by_node_id"].items()
            if not node_id.strip()
            or not isinstance(executions, list)
            or not executions
            or any(
                outcome != "incomplete" and outcome not in TEST_OUTCOMES
                for outcome in executions
            )
        ):
            errors.append(
                f"{manifest_path}: invalid execution outcomes for "
                + format_node_ids("test(s)", invalid_nodes)
            )
        elif manifest["role"] == "reference" and manifest["executions_by_node_id"]:
            errors.append(
                f"{manifest_path}: collect-only reference records executions."
            )
        elif set(manifest) != set(CoverageManifest.__annotations__):
            errors.append(f"{manifest_path}: unexpected coverage manifest fields.")
        else:
            loaded.append(manifest)
    return loaded, errors


def load_job_records(manifest_directory: Path) -> tuple[list[JobRecord], list[str]]:
    loaded: list[JobRecord] = []
    errors: list[str] = []
    for record_path in sorted(manifest_directory.rglob("*.attempts")):
        try:
            record = json.loads(
                record_path.read_text(encoding="utf-8"), object_pairs_hook=unique_fields
            )
        except (OSError, ValueError) as error:
            errors.append(f"{record_path}: unreadable job record ({error}).")
            continue
        if (
            isinstance(record, dict)
            and all(type(record.get(key)) is int for key in JobRecord.__annotations__)
            and record["run_attempt"] > 0
            and record["pytest_attempts"] > 0
        ):
            loaded.append(record)
        else:
            errors.append(f"{record_path}: malformed job record.")
    return loaded, errors


def latest_attempt(candidates: Sequence[CoverageManifest]) -> CoverageManifest:
    return max(
        candidates,
        key=lambda candidate: (candidate["run_attempt"], candidate["pytest_attempt"]),
    )


def format_node_ids(label: str, node_ids: Counter[str]) -> str:
    listed = sorted(node_ids.elements())
    shown = ", ".join(listed[:LISTED_NODE_ID_LIMIT])
    hidden_count = len(listed) - LISTED_NODE_ID_LIMIT
    suffix = f", and {hidden_count} more" if hidden_count > 0 else ""
    return f"{len(listed)} {label}: {shown}{suffix}."


def verify_coverage(
    loaded: Sequence[CoverageManifest], partition_count: int
) -> CoverageReport:
    """Compare the shards' selections with the reference collection of the same commit."""
    report = CoverageReport()
    references = [candidate for candidate in loaded if candidate["role"] == "reference"]
    shards_by_partition_id: dict[int, list[CoverageManifest]] = {}
    first_report_by_attempt: dict[
        tuple[ManifestRole, int | None, int, int], CoverageManifest
    ] = {}
    conflicting_attempts: list[tuple[ManifestRole, int | None, int, int]] = []
    for candidate in loaded:
        partition_id = candidate["partition_id"]
        attempt = (
            candidate["role"],
            partition_id,
            candidate["run_attempt"],
            candidate["pytest_attempt"],
        )
        # note (onedaydayy): an identical copy of a report is the same report, but two different reports of one attempt leave no single latest report to check.
        if first_report_by_attempt.setdefault(attempt, candidate) == candidate:
            pass
        elif attempt not in conflicting_attempts:
            conflicting_attempts.append(attempt)
        else:
            pass
        if candidate["role"] != "shard":
            pass
        elif partition_id is None or not 0 <= partition_id < partition_count:
            report.errors.append(
                f"A shard report names partition {partition_id!r}, outside 0 to {partition_count - 1}."
            )
        else:
            shards_by_partition_id.setdefault(partition_id, []).append(candidate)
    for role, partition_id, run_attempt, pytest_attempt in conflicting_attempts:
        report.errors.append(
            (
                "The unpartitioned reference collection"
                if role == "reference"
                else f"Shard {partition_id}"
            )
            + f" left different reports for attempt {run_attempt}.{pytest_attempt}, so its latest report is ambiguous."
        )
    if not references:
        report.errors.append("The unpartitioned reference collection left no report.")
        return report
    else:
        reference = latest_attempt(references)
    if not reference["finished"]:
        report.errors.append(
            "The unpartitioned reference collection did not finish, so its test list is incomplete."
        )
        return report
    elif reference["exit_status"] != 0:
        report.errors.append(
            f"The unpartitioned reference collection exited {reference['exit_status']}, so its test list is not trusted."
        )
        return report
    elif not reference["selected_node_ids"]:
        report.errors.append(
            "The unpartitioned reference collection selected no tests."
        )
        return report
    else:
        pass
    missing_partition_ids = sorted(
        set(range(partition_count)) - set(shards_by_partition_id)
    )
    if missing_partition_ids:
        report.errors.append(
            f"No report from shard(s) {missing_partition_ids} of {partition_count}."
        )
    else:
        pass
    final_shards: dict[int, CoverageManifest] = {}
    for partition_id, candidates in sorted(shards_by_partition_id.items()):
        shard = latest_attempt(candidates)
        final_shards[partition_id] = shard
        selected = Counter(shard["selected_node_ids"])
        executions = shard["executions_by_node_id"]
        executed = Counter(
            {node_id: len(results) for node_id, results in executions.items()}
        )
        extra_runs = executed - selected
        if extra_runs:
            report.errors.append(
                f"Shard {partition_id} ran tests more often than it selected them: "
                + format_node_ids("extra run(s)", extra_runs)
            )
        else:
            pass
        if not shard["finished"]:
            report.errors.append(
                f"Shard {partition_id} stopped before pytest finished, so its report is incomplete."
            )
        elif shard["exit_status"] == 0:
            not_run = selected - executed
            failed = Counter(
                node_id
                for node_id, results in executions.items()
                for outcome in results
                if outcome in ("failed", "error")
            )
            no_outcome = Counter(
                node_id
                for node_id, results in executions.items()
                for outcome in results
                if outcome == "incomplete"
            )
            if not_run:
                report.errors.append(
                    f"Shard {partition_id} exited 0 without running "
                    + format_node_ids("selected test(s)", not_run)
                )
            else:
                pass
            if no_outcome:
                report.errors.append(
                    f"Shard {partition_id} exited 0 before "
                    + format_node_ids("started test(s) reported an outcome", no_outcome)
                )
            else:
                pass
            if failed:
                report.errors.append(
                    f"Shard {partition_id} exited 0 although "
                    + format_node_ids("test(s) failed", failed)
                )
            else:
                pass
        else:
            report.errors.append(
                f"Shard {partition_id} exited {shard['exit_status']} on its last attempt, so its tests did not all run and pass."
            )
    commits = {
        reference["commit"],
        *(shard["commit"] for shard in final_shards.values()),
    }
    if len(commits) != 1:
        report.errors.append(f"Reports come from different commits: {sorted(commits)}.")
    else:
        pass
    expected = Counter(reference["selected_node_ids"])
    actual = Counter(
        node_id
        for shard in final_shards.values()
        for node_id in shard["selected_node_ids"]
    )
    missing = expected - actual
    surplus = actual - expected
    duplicated = Counter(
        {node_id: count for node_id, count in surplus.items() if node_id in expected}
    )
    unexpected = Counter(
        {
            node_id: count
            for node_id, count in surplus.items()
            if node_id not in expected
        }
    )
    if missing:
        report.errors.append(
            "Unpartitioned pytest selects tests that no shard selected: "
            + format_node_ids("missing test(s)", missing)
        )
    else:
        pass
    if duplicated:
        report.errors.append(
            "The shards selected tests more often than unpartitioned pytest collected them: "
            + format_node_ids("duplicated test(s)", duplicated)
        )
    else:
        pass
    if unexpected:
        report.errors.append(
            "Shards selected tests that unpartitioned pytest does not: "
            + format_node_ids("unexpected test(s)", unexpected)
        )
    else:
        pass
    report.summary_lines.extend(
        [
            "| Shard | Attempt | Exit | Selected | "
            + " | ".join(name.capitalize() for name in TEST_OUTCOMES)
            + " | Incomplete | Not run |",
            "| --- | ---: | ---: | ---: | "
            + " | ".join("---:" for _ in TEST_OUTCOMES)
            + " | ---: | ---: |",
        ]
    )
    for partition_id, shard in final_shards.items():
        executions = shard["executions_by_node_id"]
        outcome_counts = Counter(
            outcome for results in executions.values() for outcome in results
        )
        not_run_count = sum(
            (
                Counter(shard["selected_node_ids"])
                - Counter(
                    {node_id: len(results) for node_id, results in executions.items()}
                )
            ).values()
        )
        report.summary_lines.append(
            f"| {partition_id} | {shard['run_attempt']}.{shard['pytest_attempt']} | {shard['exit_status']} | "
            f"{len(shard['selected_node_ids'])} | "
            + " | ".join(str(outcome_counts[name]) for name in TEST_OUTCOMES)
            + f" | {outcome_counts['incomplete']} | {not_run_count} |"
        )
    report.summary_lines.append("")
    report.summary_lines.append(
        f"Unpartitioned collection selects {sum(expected.values())} tests; the shards select {sum(actual.values())}."
    )
    return report


def verify_job_records(
    loaded: Sequence[CoverageManifest],
    job_records: Sequence[JobRecord],
    partition_count: int,
) -> list[str]:
    """Check that each shard's latest report comes from the last pytest attempt its job ran, as one job record per workflow attempt names it."""
    errors: list[str] = []
    first_record_by_attempt: dict[tuple[int, int], JobRecord] = {}
    conflicting_attempts: list[tuple[int, int]] = []
    for record in job_records:
        attempt = (record["partition_id"], record["run_attempt"])
        if not 0 <= record["partition_id"] < partition_count:
            errors.append(
                f"A job record names partition {record['partition_id']}, outside 0 to {partition_count - 1}."
            )
        elif first_record_by_attempt.setdefault(attempt, record) == record:
            pass
        elif attempt not in conflicting_attempts:
            conflicting_attempts.append(attempt)
        else:
            pass
    for partition_id, run_attempt in conflicting_attempts:
        errors.append(
            f"Shard {partition_id} left different job records for workflow attempt {run_attempt}, so its last pytest attempt is ambiguous."
        )
    for partition_id in range(partition_count):
        records = [
            record for record in job_records if record["partition_id"] == partition_id
        ]
        reports = [
            candidate
            for candidate in loaded
            if candidate["role"] == "shard"
            and candidate["partition_id"] == partition_id
        ]
        if not records:
            errors.append(
                f"Shard {partition_id} left no job record, so its last pytest attempt is unknown."
            )
        elif reports:
            record = max(records, key=lambda candidate: candidate["run_attempt"])
            report = latest_attempt(reports)
            if (report["run_attempt"], report["pytest_attempt"]) != (
                record["run_attempt"],
                record["pytest_attempts"],
            ):
                errors.append(
                    f"Shard {partition_id} ran {record['pytest_attempts']} pytest attempt(s) in workflow attempt {record['run_attempt']}, "
                    f"but its latest report is from attempt {report['run_attempt']}.{report['pytest_attempt']}."
                )
            elif record["exit_status"] != report["exit_status"]:
                errors.append(
                    f"Shard {partition_id}'s last pytest attempt exited {record['exit_status']} after its report recorded exit status {report['exit_status']}."
                )
            else:
                pass
        else:
            pass
    return errors


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--partitions",
        type=int,
        required=True,
        help="Number of shards that must each have left a report.",
    )
    parser.add_argument(
        "manifest_directory",
        type=Path,
        help="Directory holding the reference and shard manifests, searched recursively.",
    )
    arguments = parser.parse_args(argv)
    loaded, load_errors = load_manifests(arguments.manifest_directory)
    job_records, record_errors = load_job_records(arguments.manifest_directory)
    report = verify_coverage(loaded, arguments.partitions)
    errors = [
        *load_errors,
        *record_errors,
        *report.errors,
        *verify_job_records(loaded, job_records, arguments.partitions),
    ]
    title = "CPU partition coverage: " + (
        "FAILED"
        if errors
        else "the final shard attempts together selected each collected test as often as unpartitioned pytest collected it, and ran all of their selected tests and passed"
    )
    summary = "\n".join(
        [
            f"### {title}",
            "",
            *(f"- {error}" for error in errors),
            "",
            *report.summary_lines,
        ]
    )
    print(summary)
    for error in errors:
        print(f"::error title=CPU partition coverage::{error}")
    step_summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if step_summary_path:
        with open(step_summary_path, "a", encoding="utf-8") as step_summary:
            step_summary.write(summary + "\n")
    else:
        pass
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
