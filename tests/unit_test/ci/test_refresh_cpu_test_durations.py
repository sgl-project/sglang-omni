# SPDX-License-Identifier: Apache-2.0
"""Contracts for JUnit XML CPU duration aggregation and strict model validation."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from scripts.ci.refresh_cpu_test_durations import (
    ShardSample,
    aggregate_duration_samples,
    is_trusted_run,
    parse_partition_artifact_zip,
    resolve_testcase_node,
    validate_duration_model,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


def build_partition_zip(
    testcases: list[tuple[str, str, float]],
    failures: int = 0,
    errors: int = 0,
    log_names: tuple[str, ...] = ("omni-ci-retry/unit-test-cpu-0-attempt-1.log",),
) -> bytes:
    """Create an in-memory CI artifact zip containing unit-test.xml and retry logs."""
    xml_lines = [
        '<?xml version="1.0" encoding="utf-8"?>',
        "<testsuites>",
        f'  <testsuite name="pytest" tests="{len(testcases)}" failures="{failures}" errors="{errors}" time="10.0">',
    ]
    for classname, name, elapsed in testcases:
        xml_lines.append(
            f'    <testcase classname="{classname}" name="{name}" time="{elapsed}" />'
        )
    xml_lines.extend(["  </testsuite>", "</testsuites>"])
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("unit-test.xml", "\n".join(xml_lines))
        for log_name in log_names:
            archive.writestr(log_name, "log\n")
    return buffer.getvalue()


def test_resolve_testcase_node_maps_functions_classes_and_missing_files(
    tmp_path: Path,
) -> None:
    """Classnames map deterministically to repo-relative files and pytest nodeids."""
    repo_root = tmp_path / "repo"
    file_path = repo_root / "tests" / "unit_test" / "qwen3_omni" / "test_talker.py"
    file_path.parent.mkdir(parents=True)
    file_path.write_text("", encoding="utf-8")

    top_level = resolve_testcase_node(
        "tests.unit_test.qwen3_omni.test_talker",
        "test_top_level[0]",
        repo_root,
    )
    class_method = resolve_testcase_node(
        "tests.unit_test.qwen3_omni.test_talker.TestGroup",
        "test_method[param]",
        repo_root,
    )
    unmerged_pr_file = resolve_testcase_node(
        "tests.unit_test.qwen3_omni.test_only_in_pr",
        "test_pr_only",
        repo_root,
    )

    assert top_level == (
        "tests/unit_test/qwen3_omni/test_talker.py",
        "tests/unit_test/qwen3_omni/test_talker.py::test_top_level[0]",
    )
    assert class_method == (
        "tests/unit_test/qwen3_omni/test_talker.py",
        "tests/unit_test/qwen3_omni/test_talker.py::TestGroup::test_method[param]",
    )
    assert unmerged_pr_file is None


def test_parse_partition_artifact_zip_rejects_failures_and_detects_retries(
    tmp_path: Path,
) -> None:
    """Failed JUnit suites are rejected while attempt-2 logs flag retried shards."""
    repo_root = tmp_path / "repo"
    target = repo_root / "tests" / "unit_test" / "test_sample.py"
    target.parent.mkdir(parents=True)
    target.write_text("", encoding="utf-8")

    clean_zip = build_partition_zip([("tests.unit_test.test_sample", "test_one", 12.5)])
    retried_zip = build_partition_zip(
        [("tests.unit_test.test_sample", "test_one", 12.5)],
        log_names=("omni-ci-retry/unit-test-cpu-0-attempt-2.log",),
    )
    failed_zip = build_partition_zip(
        [("tests.unit_test.test_sample", "test_one", 12.5)],
        failures=1,
    )

    clean_sample = parse_partition_artifact_zip(clean_zip, 0, 1, repo_root)
    retried_sample = parse_partition_artifact_zip(retried_zip, 0, 1, repo_root)
    failed_sample = parse_partition_artifact_zip(failed_zip, 0, 1, repo_root)

    assert clean_sample is not None and not clean_sample.retried
    assert clean_sample.file_durations == {"tests/unit_test/test_sample.py": 12.5}
    assert retried_sample is not None and retried_sample.retried
    assert failed_sample is None


def test_aggregate_duration_samples_expands_oversized_nodes_and_filters_deleted_files(
    tmp_path: Path,
) -> None:
    """Aggregation computes clean medians, expands >= threshold files, and drops stale keys."""
    repo_root = tmp_path / "repo"
    giant = repo_root / "tests" / "unit_test" / "test_giant.py"
    small = repo_root / "tests" / "unit_test" / "test_small.py"
    giant.parent.mkdir(parents=True)
    giant.write_text("", encoding="utf-8")
    small.write_text("", encoding="utf-8")

    run_samples: list[tuple[int, list[ShardSample]]] = []
    giant_times = [(60.0, 50.0), (80.0, 60.0), (70.0, 70.0), (200.0, 200.0)]
    for run_index, (t_a, t_b) in enumerate(giant_times, start=1):
        is_retried = run_index == 4
        sample = ShardSample(
            partition_id=0,
            attempt=2 if is_retried else 1,
            retried=is_retried,
            file_durations={
                "tests/unit_test/test_giant.py": t_a + t_b,
                "tests/unit_test/test_small.py": 5.0,
            },
            node_durations={
                "tests/unit_test/test_giant.py::test_a": t_a,
                "tests/unit_test/test_giant.py::test_b": t_b,
                "tests/unit_test/test_small.py::test_fast": 5.0,
            },
        )
        run_samples.append((100 + run_index, [sample]))

    report = aggregate_duration_samples(
        run_samples,
        repo_root=repo_root,
        fallback_model={
            "tests/unit_test/test_deleted.py": 30.0,
            "tests/unit_test/test_small.py": 1.0,
        },
        min_file_samples=3,
        item_split_threshold_seconds=90.0,
        expected_partitions=2,
    )

    assert report.clean_shard_count == 3
    assert report.retried_shard_count == 1
    assert "tests/unit_test/test_deleted.py" not in report.model
    assert report.model["tests/unit_test/test_giant.py"] == 140.0
    assert report.model["tests/unit_test/test_giant.py::test_a"] == 70.0
    assert report.model["tests/unit_test/test_giant.py::test_b"] == 60.0
    assert "tests/unit_test/test_small.py::test_fast" not in report.model


def test_is_trusted_run_accepts_main_and_rejects_unmerged_pr(monkeypatch) -> None:
    """Trust policy accepts main runs and rejects unmerged pull_request_target runs."""
    pr_states = {
        10: {"merged": True, "head": {"sha": "abcdef1234567890"}},
        11: {"merged": False, "head": {"sha": "1111111222222333"}},
    }
    monkeypatch.setattr(
        "scripts.ci.refresh_cpu_test_durations.github_api_get_json",
        lambda path, token: pr_states[int(path.rsplit("/", 1)[1])],
    )

    main_run = {
        "status": "completed",
        "conclusion": "success",
        "head_branch": "main",
        "event": "workflow_dispatch",
    }
    merged_pr_run = {
        "status": "completed",
        "conclusion": "success",
        "head_branch": "main",
        "event": "pull_request_target",
        "display_title": "Omni CI (PR #10 @ abcdef1234567890)",
    }
    unmerged_pr_run = {
        "status": "completed",
        "conclusion": "success",
        "head_branch": "main",
        "event": "pull_request_target",
        "display_title": "Omni CI (PR #11 @ 1111111222222333)",
    }

    cache: dict[int, tuple[bool, str]] = {}
    assert is_trusted_run(main_run, "o/r", "", "main_and_merged_pr", cache)
    assert is_trusted_run(merged_pr_run, "o/r", "", "main_and_merged_pr", cache)
    assert not is_trusted_run(unmerged_pr_run, "o/r", "", "main_and_merged_pr", cache)
    assert not is_trusted_run(merged_pr_run, "o/r", "", "main_only", cache)


@pytest.mark.parametrize(
    ("raw_text", "expected_fragment"),
    [
        ("[]", "JSON object"),
        ('{"tests/a.py": 1.0, "tests/a.py": 2.0}', "Duplicate JSON key"),
        ('{"../evil.py": 1.0}', "Invalid duration model key"),
        ('{"sglang_omni/foo.py": 1.0}', "Invalid duration model key"),
        ('{"tests/a.py": true}', "Invalid non-numeric duration"),
        ('{"tests/a.py": 0.0}', "Out-of-range duration"),
        ('{"tests/a.py": NaN}', "Out-of-range duration"),
    ],
)
def test_validate_duration_model_rejects_malformed_inputs(
    tmp_path: Path, raw_text: str, expected_fragment: str
) -> None:
    """Validation rejects non-objects, duplicate keys, traversal keys, booleans, and bad numbers."""
    bad_file = tmp_path / "bad.json"
    bad_file.write_text(raw_text, encoding="utf-8")

    with pytest.raises(ValueError, match=expected_fragment):
        validate_duration_model(bad_file, min_files=1)


def test_validate_duration_model_accepts_mixed_file_and_nodeid_entries(
    tmp_path: Path,
) -> None:
    """Validation accepts clean file and nodeid mappings and enforces min_files count."""
    good_file = tmp_path / "good.json"
    good_file.write_text(
        json.dumps(
            {
                "tests/unit_test/a/test_one.py": 12.5,
                "tests/unit_test/a/test_one.py::test_case[0]": 5.0,
            }
        ),
        encoding="utf-8",
    )

    loaded = validate_duration_model(good_file, min_files=1)

    assert loaded["tests/unit_test/a/test_one.py"] == 12.5
    with pytest.raises(ValueError, match="too few file entries"):
        validate_duration_model(good_file, min_files=2)


def test_aggregate_duration_samples_sums_split_file_across_shards_per_run(
    tmp_path: Path,
) -> None:
    """Split file durations sum per run before median aggregation and propagate retries."""
    repo_root = tmp_path / "repo"
    big_file = repo_root / "tests" / "unit_test" / "big.py"
    big_file.parent.mkdir(parents=True)
    big_file.write_text("", encoding="utf-8")
    run_samples = [
        (
            201,
            [
                ShardSample(
                    partition_id=0,
                    attempt=1,
                    retried=False,
                    file_durations={"tests/unit_test/big.py": 120.0},
                    node_durations={"tests/unit_test/big.py::test_a": 120.0},
                ),
                ShardSample(
                    partition_id=1,
                    attempt=1,
                    retried=False,
                    file_durations={"tests/unit_test/big.py": 130.0},
                    node_durations={"tests/unit_test/big.py::test_b": 130.0},
                ),
            ],
        ),
        (
            202,
            [
                ShardSample(
                    partition_id=0,
                    attempt=1,
                    retried=False,
                    file_durations={"tests/unit_test/big.py": 110.0},
                    node_durations={"tests/unit_test/big.py::test_a": 110.0},
                ),
                ShardSample(
                    partition_id=1,
                    attempt=1,
                    retried=False,
                    file_durations={"tests/unit_test/big.py": 140.0},
                    node_durations={"tests/unit_test/big.py::test_b": 140.0},
                ),
            ],
        ),
        (
            203,
            [
                ShardSample(
                    partition_id=0,
                    attempt=1,
                    retried=False,
                    file_durations={"tests/unit_test/big.py": 200.0},
                    node_durations={"tests/unit_test/big.py::test_a": 200.0},
                ),
                ShardSample(
                    partition_id=1,
                    attempt=2,
                    retried=True,
                    file_durations={"tests/unit_test/big.py": 400.0},
                    node_durations={"tests/unit_test/big.py::test_b": 400.0},
                ),
            ],
        ),
    ]

    report = aggregate_duration_samples(
        run_samples,
        repo_root=repo_root,
        fallback_model={},
        min_file_samples=2,
        item_split_threshold_seconds=90.0,
        expected_partitions=2,
    )

    assert report.clean_shard_count == 5
    assert report.retried_shard_count == 1
    assert report.model["tests/unit_test/big.py"] == 250.0
    assert report.model["tests/unit_test/big.py::test_b"] == 135.0


def test_validate_cli_runs_standalone_without_pythonpath(tmp_path: Path) -> None:
    """Preflight invokes the CLI script directly without PYTHONPATH set."""
    environment = dict(os.environ)
    environment.pop("PYTHONPATH", None)
    completed = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "ci" / "refresh_cpu_test_durations.py"),
            "validate",
            "--model-file",
            str(REPO_ROOT / ".github" / "unit_test_durations.json"),
            "--print-sha256",
        ],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert len(completed.stdout.strip()) == 64
