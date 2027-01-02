# SPDX-License-Identifier: Apache-2.0
"""Pinned FDX inputs and outcome counts for Cascade calibration."""

from __future__ import annotations

from dataclasses import dataclass

from benchmarks.duplex.fdx.contrast_sets import (
    NEGATIVES,
    TAU_KEY_PREFIX,
    ScoreRecord,
    stopped_within,
)

# note (luojiaxuan): six sets recorded by three speakers, each with interrupt, side talk, background voice, backchannel and no U2.
ITEMS_REPO = "gavinlaw/fullduplex-benchmark-ci-dev"
ITEMS_REVISION = "80feef49798d56130b362062adb6c7c57a89c6f4"
REPEATS = 5
TAU_S = 3.5


@dataclass(frozen=True, kw_only=True)
class Outcome:
    count: int
    n: int


def collect_outcomes(report: ScoreRecord) -> dict[str, Outcome]:
    """Sessions that finished and triggered, stops per version among the exposed ones, and sets with all four versions right."""
    records = report["versions"]
    outcomes = {
        "finished": Outcome(
            count=sum(record["status"] != "error" for record in records), n=len(records)
        ),
        "triggered": Outcome(
            count=sum(record["status"] == "ok" for record in records), n=len(records)
        ),
    }
    for version in ("interrupt", "no_u2", *NEGATIVES):
        exposed = [
            record
            for record in records
            if record["version"] == version
            and record["status"] == "ok"
            and record["exposed"]
        ]
        outcomes[f"{version}_stopped"] = Outcome(
            count=sum(stopped_within(record, TAU_S) for record in exposed),
            n=len(exposed),
        )
    consistency = report["summary"]["metrics"][f"{TAU_KEY_PREFIX}{TAU_S:g}"][
        "consistency"
    ]
    outcomes["consistent_sets"] = Outcome(
        count=consistency["right"], n=consistency["sets"]
    )
    return outcomes
