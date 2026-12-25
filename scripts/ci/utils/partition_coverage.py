# SPDX-License-Identifier: Apache-2.0
"""Check that CPU partitions run every test of an unpartitioned collection exactly once."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, TypedDict

MANIFEST_FORMAT_VERSION = 1
LISTED_NODE_ID_LIMIT = 50

ManifestRole = Literal["reference", "shard"]
TestOutcome = Literal["passed", "failed", "error", "skipped", "xfailed", "xpassed"]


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
    outcome_by_node_id: dict[str, TestOutcome]


@dataclass(kw_only=True)
class CoverageReport:
    errors: list[str] = field(default_factory=list)
    summary_lines: list[str] = field(default_factory=list)


def load_manifests(
    manifest_directory: Path,
) -> tuple[list[CoverageManifest], list[str]]:
    loaded: list[CoverageManifest] = []
    errors: list[str] = []
    for manifest_path in sorted(manifest_directory.rglob("*.json")):
        try:
            manifest: CoverageManifest = json.loads(
                manifest_path.read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError) as error:
            errors.append(f"{manifest_path}: unreadable coverage manifest ({error}).")
            continue
        if not isinstance(manifest, dict):
            errors.append(f"{manifest_path}: coverage manifest is not a JSON object.")
        elif manifest.get("format_version") != MANIFEST_FORMAT_VERSION:
            errors.append(
                f"{manifest_path}: unsupported coverage manifest format {manifest.get('format_version')!r}."
            )
        else:
            loaded.append(manifest)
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
    for candidate in loaded:
        partition_id = candidate["partition_id"]
        if candidate["role"] != "shard":
            pass
        elif partition_id is None or not 0 <= partition_id < partition_count:
            report.errors.append(
                f"A shard report names partition {partition_id!r}, outside 0 to {partition_count - 1}."
            )
        else:
            shards_by_partition_id.setdefault(partition_id, []).append(candidate)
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
        ran_unselected = Counter(
            node_id
            for node_id in shard["outcome_by_node_id"]
            if node_id not in shard["selected_node_ids"]
        )
        if ran_unselected:
            report.errors.append(
                f"Shard {partition_id} ran tests it did not select: "
                + format_node_ids("unselected test(s)", ran_unselected)
            )
        else:
            pass
        if not shard["finished"]:
            report.errors.append(
                f"Shard {partition_id} stopped before pytest finished, so its report is incomplete."
            )
        elif shard["exit_status"] == 0:
            unreported = Counter(
                node_id
                for node_id in shard["selected_node_ids"]
                if node_id not in shard["outcome_by_node_id"]
            )
            failed = Counter(
                node_id
                for node_id, outcome in shard["outcome_by_node_id"].items()
                if outcome in ("failed", "error")
            )
            if unreported:
                report.errors.append(
                    f"Shard {partition_id} exited 0 without running "
                    + format_node_ids("selected test(s)", unreported)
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
            "More than one shard selected the same test: "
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
    outcome_names: tuple[TestOutcome, ...] = (
        "passed",
        "failed",
        "error",
        "skipped",
        "xfailed",
        "xpassed",
    )
    report.summary_lines.extend(
        [
            "| Shard | Attempt | Exit | Selected | "
            + " | ".join(name.capitalize() for name in outcome_names)
            + " | Not run |",
            "| --- | ---: | ---: | ---: | "
            + " | ".join("---:" for _ in outcome_names)
            + " | ---: |",
        ]
    )
    for partition_id, shard in final_shards.items():
        outcome_counts = Counter(shard["outcome_by_node_id"].values())
        not_run_count = sum(
            1
            for node_id in shard["selected_node_ids"]
            if node_id not in shard["outcome_by_node_id"]
        )
        report.summary_lines.append(
            f"| {partition_id} | {shard['run_attempt']}.{shard['pytest_attempt']} | {shard['exit_status']} | "
            f"{len(shard['selected_node_ids'])} | "
            + " | ".join(str(outcome_counts[name]) for name in outcome_names)
            + f" | {not_run_count} |"
        )
    report.summary_lines.append("")
    report.summary_lines.append(
        f"Unpartitioned collection selects {sum(expected.values())} tests; the shards select {sum(actual.values())}."
    )
    return report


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
    report = verify_coverage(loaded, arguments.partitions)
    errors = [*load_errors, *report.errors]
    title = "CPU partition coverage: " + (
        "FAILED"
        if errors
        else "each collected test was selected by exactly one shard, and every shard ran all of its tests and passed"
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
