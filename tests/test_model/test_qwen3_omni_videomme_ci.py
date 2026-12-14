# SPDX-License-Identifier: Apache-2.0
"""Video-MME accuracy and speed CI for Qwen3-Omni (Text+Video -> Text, Talker OFF).

Usage:
    pytest tests/test_model/test_qwen3_omni_videomme_ci.py -s -x

Author:
    Qiujiang Chen https://github.com/Jayon02
    Chenyang Zhao https://github.com/zhaochenyang20
    Yifei Gao https://github.com/PasserBy4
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
from benchmarks.metrics.performance import print_speed_summary
from benchmarks.metrics.video import print_videomme_accuracy_summary
from tests.test_model.omni_ci_config import OmniCiModelPreset
from tests.test_model.omni_router_utils import (
    ManagedRouterHandle,
    router_worker_traffic_guard,
)
from tests.utils import MetricCheckCollector, assert_speed_thresholds

CONCURRENCY = 16
MAX_SAMPLES = 50


@pytest.mark.benchmark
def test_videomme_accuracy_and_speed(
    omni_ci_model: OmniCiModelPreset,
    omni_ci_server: ManagedRouterHandle,
    tmp_path: Path,
) -> None:
    """Run videomme-ci-50 at concurrency=16 and report accuracy + speed."""
    options = RunOptions(
        base_url=f"http://localhost:{omni_ci_server.port}",
        model=omni_ci_model.name,
        max_samples=MAX_SAMPLES,
        concurrency=[CONCURRENCY],
        repeats=1,
        max_tokens=256,
        temperature=0.0,
        timeout_s=500,
        output_dir=tmp_path / "videomme",
        progress=True,
    )
    options.omni.video_fps = 2
    options.omni.video_max_frames = 128
    options.omni.video_max_pixels = 401408
    with router_worker_traffic_guard(
        omni_ci_server,
        label=f"{omni_ci_model.name} Video-MME",
    ) as router_guard:
        results = run("omni/videomme-ci-50", options)

    details = results.loads[0].repeats[0].details
    # note (wilsonzheng0327): the file the CI stage prints and uploads, with the keys it had before.
    (tmp_path / "videomme" / "videomme_results.json").write_text(
        json.dumps({**details, "per_sample": results.requests}, indent=2)
    )
    summary, speed = details["summary"], details["speed"]
    dataset_label = format_benchmark_dataset_label(
        dataset="videomme-ci-50",
        repo_id=DATASETS["videomme-ci-50"],
    )
    print_videomme_accuracy_summary(summary, options.model, dataset=dataset_label)
    print_speed_summary(
        speed,
        options.model,
        CONCURRENCY,
        title="Video-MME Speed",
        dataset=dataset_label,
    )
    total = summary.get("total_samples", 0)
    thresholds = omni_ci_model.thresholds["videomme"]
    checks = MetricCheckCollector("Video-MME accuracy and speed")
    checks.check_assertion(
        "router traffic",
        router_guard.assert_served,
        min_total_requests=total,
    )
    if omni_ci_model.name == "minicpmo":
        checks.check(
            summary.get("failed", 0) == 0,
            f"Video-MME had {summary.get('failed', 0)} failed requests",
        )
    accuracy = summary.get("accuracy")
    if accuracy is None:
        checks.fail("Video-MME accuracy missing from summary")
    elif thresholds.calibrated:
        checks.check(
            accuracy >= thresholds.accuracy,
            f"Video-MME accuracy {accuracy:.4f} "
            f"({accuracy * 100:.1f}%) < "
            f"threshold {thresholds.accuracy} ({thresholds.accuracy * 100:.0f}%)",
        )
    if thresholds.calibrated:
        assert_speed_thresholds(speed, thresholds.speed, CONCURRENCY, collector=checks)
    thresholds.require_calibrated(omni_ci_model.name, "videomme", checks)
    checks.assert_all()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-s", "-x", "-v"]))
