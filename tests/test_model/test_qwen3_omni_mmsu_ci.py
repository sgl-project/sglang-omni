# SPDX-License-Identifier: Apache-2.0
"""MMSU accuracy and speed CI for Qwen3-Omni (Text + Audio → Text, Talker OFF).

Usage:
    pytest tests/test_model/test_qwen3_omni_mmsu_ci.py -s -x

Author:
    Yifei Gao https://github.com/PasserBy4
    Huapeng Zhou https://github.com/PopSoda2002
    Chenyang Zhao https://github.com/zhaochenyang20
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from benchmarks.benchmarker.options import RunOptions
from benchmarks.benchmarker.run import run
from benchmarks.dataset.prepare import DATASETS
from benchmarks.metrics._format import format_benchmark_dataset_label
from benchmarks.metrics.mmsu import print_mmsu_summary
from tests.test_model.omni_ci_config import OmniCiModelPreset
from tests.test_model.omni_router_utils import (
    ManagedRouterHandle,
    router_worker_traffic_guard,
)
from tests.utils import MetricCheckCollector, assert_speed_thresholds

CONCURRENCY_BY_MODEL = {"qwen3-omni": 96, "minicpmo": 16, "minicpmo5": 16}


@pytest.mark.benchmark
def test_mmsu_accuracy_and_speed(
    omni_ci_model: OmniCiModelPreset,
    omni_ci_server: ManagedRouterHandle,
    tmp_path: Path,
) -> None:
    """Run MMSU eval and assert accuracy and speed meet thresholds."""
    concurrency = CONCURRENCY_BY_MODEL[omni_ci_model.name]
    options = RunOptions(
        base_url=f"http://localhost:{omni_ci_server.port}",
        model=omni_ci_model.name,
        concurrency=[concurrency],
        repeats=1,
        warmup=0,
        max_tokens=32,
        temperature=0.0,
        timeout_s=300,
        output_dir=tmp_path / "mmsu",
        progress=True,
    )
    with router_worker_traffic_guard(
        omni_ci_server,
        label=f"{omni_ci_model.name} MMSU",
    ) as router_guard:
        results = run("omni/mmsu-ci-2000", options)

    details = results.loads[0].repeats[0].details
    # note (wilsonzheng0327): the file the CI stage prints and uploads, with the keys it had before.
    (tmp_path / "mmsu" / "mmsu_results.json").write_text(
        json.dumps({**details, "per_sample": results.requests}, indent=2)
    )
    summary, speed = details["summary"], details["speed"]
    print_mmsu_summary(
        summary,
        options.model,
        speed_metrics=speed,
        dataset=format_benchmark_dataset_label(
            dataset="mmsu-ci-2000",
            repo_id=DATASETS["mmsu-ci-2000"],
        ),
    )

    failed = summary.get("failed_samples", 0)
    total = summary.get("total_samples", 0)
    thresholds = omni_ci_model.thresholds["mmsu"]
    checks = MetricCheckCollector("MMSU accuracy and speed")
    checks.check_assertion(
        "router traffic",
        router_guard.assert_served,
        min_total_requests=total,
    )
    checks.check(
        failed == 0,
        f"MMSU had {failed}/{total} failed requests (timeouts or empty responses); "
        f"any failure fails the test",
    )

    accuracy = summary.get("overall_accuracy")
    if accuracy is None:
        checks.fail("MMSU overall_accuracy missing from accuracy results")
    elif thresholds.calibrated:
        checks.check(
            accuracy >= thresholds.accuracy,
            f"MMSU accuracy {accuracy:.4f} ({accuracy * 100:.1f}%) < "
            f"threshold {thresholds.accuracy} ({thresholds.accuracy * 100:.0f}%)",
        )

    if thresholds.calibrated:
        assert_speed_thresholds(
            speed,
            thresholds.speed,
            concurrency,
            collector=checks,
        )
    thresholds.require_calibrated(omni_ci_model.name, "mmsu", checks)
    checks.assert_all()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-s", "-x", "-v"]))
