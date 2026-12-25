# SPDX-License-Identifier: Apache-2.0
"""fdx CI: closed-loop interjections against MiniCPM-o's native full-duplex sessions.

Usage:
    OMNI_CI_HOME=$HOME/omni-ci pytest tests/test_model/test_fdx_ci.py -s -x
"""

import os
import sys
from pathlib import Path

import pytest

from tests.utils import MetricCheckCollector
from tests.utils.fdx_ci import check_outcomes, collect_outcomes, run_fdx_ci


@pytest.mark.benchmark
def test_fdx_dev_sets() -> None:
    """Every session must finish, and the model must talk, yield to an interruption and not stop on its own."""
    outcomes = collect_outcomes(run_fdx_ci(Path(os.environ["OMNI_CI_HOME"]) / "fdx"))
    for name, outcome in outcomes.items():
        print(f"  {name:20} {outcome.count}/{outcome.n}")
    checks = MetricCheckCollector("fdx")
    check_outcomes(checks, outcomes)
    checks.assert_all()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-s", "-x", "-v"]))
