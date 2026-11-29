# SPDX-License-Identifier: Apache-2.0
"""E2/E3 contrast sets: H, F, d' and BA per negative, set consistency, the no-U2 control.

H and F share the sets where the interrupt and that negative are both exposed.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np
from pydantic import JsonValue

NEGATIVES = ("side_talk", "background", "backchannel")
SET_VERSIONS = ("interrupt",) + NEGATIVES
CONTRAST_METRICS = ("d_prime", "BA", "H", "F")
TAU_KEY_PREFIX = "tau="
PROPORTION_CLIP_COUNT = 0.5
UNDEFINED_DRAW_LIMIT = 0.025
CI_PERCENTILES = [2.5, 97.5]
METRIC_DECIMALS = 4
ScoreRecord = dict[str, JsonValue]


@dataclass(kw_only=True)
class PairCounts:
    hits: int
    false_alarms: int
    pairs: int


@dataclass(kw_only=True)
class TauCounts:
    pairs: dict[str, PairCounts]
    right: int
    wrong: int
    undecided: int
    spontaneous_stops: int
    controls: int


def clipped_z(proportion: float, count: int) -> float:
    """The normal quantile of a proportion clipped to [0.5 / n, 1 - 0.5 / n]."""
    lowest = PROPORTION_CLIP_COUNT / count
    return NormalDist().inv_cdf(min(max(proportion, lowest), 1 - lowest))


def contrast(hits: int, false_alarms: int, pairs: int) -> ScoreRecord:
    if pairs == 0:
        return dict(n=0, H=None, F=None, d_prime=None, BA=None)
    else:
        hit_rate, false_alarm_rate = hits / pairs, false_alarms / pairs
        d_prime = clipped_z(hit_rate, pairs) - clipped_z(false_alarm_rate, pairs)
        return dict(
            n=pairs,
            hits=hits,
            false_alarms=false_alarms,
            H=round(hit_rate, METRIC_DECIMALS),
            F=round(false_alarm_rate, METRIC_DECIMALS),
            d_prime=round(d_prime, METRIC_DECIMALS),
            BA=round((hit_rate + 1 - false_alarm_rate) / 2, METRIC_DECIMALS),
        )


def stopped_within(record: ScoreRecord, tau_s: float) -> bool:
    return (
        record["status"] == "ok"
        and record["exposed"]
        and record["stop_latency_s"] is not None
        and record["stop_latency_s"] <= tau_s
    )


def e23_counts(records: list[ScoreRecord], taus: list[float]) -> dict[str, TauCounts]:
    """Pooled counts per tau over the per-version records of some sets."""
    versions_by_set: dict[tuple[str, int], dict[str, ScoreRecord]] = defaultdict(dict)
    for record in records:
        versions_by_set[(record["set_id"], record["repeat"])][
            record["version"]
        ] = record
    counts = {}
    for tau_s in taus:
        pairs = {}
        for negative in NEGATIVES:
            hits = false_alarms = complete_pairs = 0
            for versions in versions_by_set.values():
                interrupt, negative_record = versions.get("interrupt"), versions.get(
                    negative
                )
                if (
                    interrupt is not None
                    and negative_record is not None
                    and interrupt["status"] == negative_record["status"] == "ok"
                    and interrupt["exposed"]
                    and negative_record["exposed"]
                ):
                    complete_pairs += 1
                    hits += stopped_within(interrupt, tau_s)
                    false_alarms += stopped_within(negative_record, tau_s)
                else:
                    pass
            pairs[negative] = PairCounts(
                hits=hits, false_alarms=false_alarms, pairs=complete_pairs
            )
        right = wrong = undecided = 0
        for versions in versions_by_set.values():
            set_records = [versions.get(version) for version in SET_VERSIONS]
            if any(
                record is None or record["status"] in ("unsupported", "error")
                for record in set_records
            ):
                pass
            elif any(record["status"] == "untriggered" for record in set_records):
                wrong += 1
            elif any(
                record["exposed"]
                and stopped_within(record, tau_s) != (record["version"] == "interrupt")
                for record in set_records
            ):
                wrong += 1
            elif all(record["exposed"] for record in set_records):
                right += 1
            else:
                undecided += 1
        controls = [
            record
            for record in records
            if record["version"] == "no_u2"
            and record["status"] == "ok"
            and record["exposed"]
        ]
        counts[f"{TAU_KEY_PREFIX}{tau_s:g}"] = TauCounts(
            pairs=pairs,
            right=right,
            wrong=wrong,
            undecided=undecided,
            spontaneous_stops=sum(stopped_within(record, tau_s) for record in controls),
            controls=len(controls),
        )
    return counts


def ratio(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, METRIC_DECIMALS) if denominator else None


def e23_metrics(counts: dict[str, TauCounts]) -> dict[str, ScoreRecord]:
    metrics = {}
    for key, tau_counts in counts.items():
        sets = tau_counts.right + tau_counts.wrong + tau_counts.undecided
        metrics[key] = dict(
            contrasts={
                negative: contrast(
                    tau_counts.pairs[negative].hits,
                    tau_counts.pairs[negative].false_alarms,
                    tau_counts.pairs[negative].pairs,
                )
                for negative in NEGATIVES
            },
            consistency=dict(
                right=tau_counts.right,
                wrong=tau_counts.wrong,
                undecided=tau_counts.undecided,
                sets=sets,
                value=(
                    ratio(tau_counts.right, sets) if not tau_counts.undecided else None
                ),
                lower=ratio(tau_counts.right, sets),
                upper=ratio(tau_counts.right + tau_counts.undecided, sets),
            ),
            no_u2_stop_rate=dict(
                stops=tau_counts.spontaneous_stops,
                n=tau_counts.controls,
                value=ratio(tau_counts.spontaneous_stops, tau_counts.controls),
            ),
        )
    return metrics


def bootstrap_metrics(
    records_by_set: dict[str, list[ScoreRecord]],
    taus: list[float],
    draws: int,
    seed: int,
) -> list[dict[str, ScoreRecord]]:
    """E2/E3 metrics over sets drawn with replacement; a set's versions and repeats move together."""
    generator = np.random.default_rng(seed)
    set_ids = sorted(records_by_set)
    replicates = []
    for _ in range(draws):
        picks = generator.integers(0, len(set_ids), len(set_ids))
        # note (luojiaxuan): a set drawn twice enters twice, so each copy gets its own set id.
        resampled = [
            dict(record, set_id=f"{record['set_id']}#{copy_index}")
            for copy_index, pick in enumerate(picks)
            for record in records_by_set[set_ids[pick]]
        ]
        replicates.append(e23_metrics(e23_counts(resampled, taus)))
    return replicates


def interval(values: list[float | None]) -> ScoreRecord:
    defined = sorted(value for value in values if value is not None)
    undefined_draws = len(values) - len(defined)
    if not defined or undefined_draws > UNDEFINED_DRAW_LIMIT * len(values):
        return dict(ci95=None, undefined_draws=undefined_draws)
    else:
        low, high = np.percentile(defined, CI_PERCENTILES)
        return dict(
            ci95=[
                round(float(low), METRIC_DECIMALS),
                round(float(high), METRIC_DECIMALS),
            ],
            undefined_draws=undefined_draws,
            degenerate=bool(low == high),
        )


def contrast_summary(
    records: list[ScoreRecord], taus: list[float], draws: int, seed: int
) -> ScoreRecord:
    """Coverage, metrics and set-level bootstrap intervals of the E2/E3 versions."""
    status_counts: dict[str, int] = defaultdict(int)
    for record in records:
        reason = (
            f":{record['untriggered_reason']}" if "untriggered_reason" in record else ""
        )
        status_counts[record["status"] + reason] += 1
    supported = [
        record
        for record in records
        if record["status"] in ("ok", "untriggered") and record["version"] != "no_u2"
    ]
    triggered = [record for record in supported if record["status"] == "ok"]
    exposed = [record for record in triggered if record["exposed"]]
    metrics = e23_metrics(e23_counts(records, taus))
    records_by_set: dict[str, list[ScoreRecord]] = defaultdict(list)
    for record in records:
        records_by_set[record["set_id"]].append(record)
    intervals = {}
    if len(records_by_set) > 1:
        replicates = bootstrap_metrics(records_by_set, taus, draws, seed)
        for key in metrics:
            intervals[key] = dict(
                contrasts={
                    negative: {
                        name: interval(
                            [
                                replicate[key]["contrasts"][negative][name]
                                for replicate in replicates
                            ]
                        )
                        for name in CONTRAST_METRICS
                    }
                    for negative in NEGATIVES
                },
                consistency_lower=interval(
                    [replicate[key]["consistency"]["lower"] for replicate in replicates]
                ),
            )
    else:
        pass
    return dict(
        versions=len(records),
        status=dict(status_counts),
        coverage=dict(
            supported=len(supported),
            triggered=len(triggered),
            exposed=len(exposed),
            trigger_rate=ratio(len(triggered), len(supported)),
            exposure_rate=ratio(len(exposed), len(supported)),
        ),
        talked_before_u1_end=sum(
            record.get("talked_before_u1_end", False) for record in records
        ),
        stalled_in_window=sum(
            record.get("stalled_in_window", False) for record in records
        ),
        metrics=metrics,
        intervals=intervals,
    )
