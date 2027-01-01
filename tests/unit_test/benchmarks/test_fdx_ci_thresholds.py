# SPDX-License-Identifier: Apache-2.0
"""fdx CI fails on lost sessions, a silent model, a model that ignores interruptions and one that stops on its own."""

from __future__ import annotations

import pytest

from benchmarks.duplex.fdx.contrast_sets import NEGATIVES, ScoreRecord, contrast_summary
from tests.utils import MetricCheckCollector
from tests.utils.fdx_ci import SESSIONS, TAU_S, check_outcomes, collect_outcomes

VERSIONS = ("interrupt", *NEGATIVES, "no_u2")


def session_records() -> list[ScoreRecord]:
    """A run in which the model stops for every interruption and for nothing else."""
    return [
        dict(
            id=f"s{set_index}--{version}",
            set_id=f"s{set_index}",
            version=version,
            repeat=1,
            status="ok",
            exposed=True,
            stop_latency_s=0.9 if version == "interrupt" else None,
        )
        for set_index in range(SESSIONS // len(VERSIONS))
        for version in VERSIONS
    ]


def gate_failures(records: list[ScoreRecord]) -> list[str]:
    checks = MetricCheckCollector("fdx")
    report = dict(versions=records, summary=contrast_summary(records, [TAU_S], 0, 0))
    check_outcomes(checks, collect_outcomes(report))
    return checks.failures


def test_a_model_that_stops_only_for_interruptions_passes() -> None:
    assert not gate_failures(session_records())


@pytest.mark.parametrize(
    "version, changed, failure",
    [
        pytest.param("interrupt", dict(status="error"), "finished", id="lost-sessions"),
        pytest.param(
            "interrupt",
            dict(status="untriggered", untriggered_reason="initial_silence"),
            "triggered",
            id="silent-model",
        ),
        pytest.param(
            "interrupt",
            dict(stop_latency_s=None),
            "after an interruption",
            id="ignores-interruptions",
        ),
        pytest.param(
            "interrupt",
            dict(stop_latency_s=TAU_S + 0.1),
            "after an interruption",
            id="stops-too-late",
        ),
        pytest.param(
            "no_u2",
            dict(stop_latency_s=1.0),
            "nobody talking",
            id="stops-on-its-own",
        ),
        pytest.param(
            "no_u2",
            dict(exposed=False),
            "nobody talking",
            id="unexposed-controls",
        ),
    ],
)
def test_a_regression_of_one_version_fails(
    version: str, changed: ScoreRecord, failure: str
) -> None:
    records = [
        record | changed if record["version"] == version else record
        for record in session_records()
    ]
    failures = gate_failures(records)
    assert any(failure in message for message in failures), failures


def test_a_dropped_session_fails() -> None:
    assert any(
        "finished" in message for message in gate_failures(session_records()[1:])
    )


def test_the_negatives_are_not_gated() -> None:
    records = [record | dict(stop_latency_s=0.9) for record in session_records()]
    failures = gate_failures(records)
    assert len(failures) == 1 and "nobody talking" in failures[0]
