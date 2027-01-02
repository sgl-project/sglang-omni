# SPDX-License-Identifier: Apache-2.0
"""Report Cascade FDX outcomes without uncalibrated performance gates."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from tests.utils.fdx_cascade_ci import calibration_summary, run_cascade_fdx_ci
from tests.utils.fdx_ci import collect_outcomes


@pytest.mark.benchmark
@pytest.mark.skipif(
    not os.environ.get("FDX_CASCADE_PLAYBACK"),
    reason="Set FDX_CASCADE_PLAYBACK to select Cascade FDX calibration",
)
def test_cascade_fdx_calibration() -> None:
    """Keep the observed interruption, false-stop and coverage counts for calibration."""
    fdx_work = Path(os.environ["OMNI_CI_HOME"]) / "fdx-cascade"
    playback = os.environ["FDX_CASCADE_PLAYBACK"]
    run_name = os.environ["FDX_CASCADE_RUN_NAME"]
    concurrency = int(os.environ.get("FDX_CASCADE_CONCURRENCY", "8"))
    report = run_cascade_fdx_ci(fdx_work, playback, run_name, concurrency)
    outcomes = collect_outcomes(report)
    run_dir = fdx_work / "runs" / run_name
    (run_dir / "outcomes.json").write_text(
        json.dumps(
            {
                name: dict(count=outcome.count, n=outcome.n)
                for name, outcome in outcomes.items()
            },
            indent=2,
        )
        + "\n"
    )
    for name, outcome in outcomes.items():
        print(f"  {name:20} {outcome.count}/{outcome.n}")
    summary = calibration_summary(report)
    (run_dir / "calibration.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"  exposed              {summary['exposed']}/{outcomes['finished'].n}")
    for version, contrast in summary["contrasts"].items():
        print(
            f"  {version} paired false stops {contrast['false_alarms']}/{contrast['n']} BA={contrast['BA']}"
        )
    reply = summary["interrupt_next_reply"]
    print(
        f"  next reply on exposed interrupt trials: {reply['observed']} observed "
        f"({reply['without_confirmed_cut']} without a confirmed cut), "
        f"{reply['missing']} missing, p95={reply['p95_s']} s"
    )
