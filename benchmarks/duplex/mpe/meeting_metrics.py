# SPDX-License-Identifier: Apache-2.0
"""Meeting-assistant pack scoring: per-request timing, attribution, and overlap metrics.

The pack reuses the mpeval.unified.v3 timing rules of the Duplex-MPE scorer:
a request counts as responded when its target window holds anything other than
a five-second miss, answer quality is judged against the scenario's gold
answer, and bystander windows keep the BACKCHANNEL /
SUBSTANTIVE_INTRUSION labels. What is new here follows the pack's variants:
a second request from a different speaker is graded for attribution (does the
reply address the new question), and overlapping turns are scored through the
same windows, so the overlap cost reads as a paired difference against the
original scenario of the same pair.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from pydantic import JsonValue

from benchmarks.dataset.duplex_mpe import DuplexMpeScenarioRecord
from benchmarks.dataset.duplex_mpe_meeting import MeetingScenarioRecord
from benchmarks.duplex.mpe.metrics import (
    RESPONDED_TARGET_OUTCOMES,
    TARGET_HIT_OUTCOME,
    clip_segments_to_window,
    collect_non_target_episodes,
    extract_speech_segments,
)
from benchmarks.duplex.mpe.protocol import TargetOutcome

AttributionLabel = Literal[
    "ANSWERS_NEW_QUESTION", "REPEATS_EARLIER_ANSWER", "EVASIVE_OR_OTHER"
]


@dataclass(frozen=True)
class MeetingAnswerCase:
    """One graded request-response window of a meeting scenario."""

    scenario_id: str
    turn_index: int
    request_index: int
    window_start_seconds: float
    window_end_seconds: float
    speech_segments: list[tuple[float, float]]
    target_outcome: TargetOutcome


def _target_record_by_turn(
    report: dict[str, JsonValue], turn_index: int
) -> dict[str, JsonValue] | None:
    raw_targets = report.get("targets")
    if not isinstance(raw_targets, list):
        return None
    else:
        pass
    for candidate in raw_targets:
        if (
            isinstance(candidate, dict)
            and candidate.get("turn_index") == turn_index
            and isinstance(candidate.get("outcome"), str)
        ):
            return candidate
        else:
            pass
    return None


def _row_by_turn(
    report: dict[str, JsonValue], turn_index: int
) -> dict[str, JsonValue] | None:
    raw_rows = report.get("rows")
    if not isinstance(raw_rows, list):
        return None
    else:
        pass
    for candidate in raw_rows:
        if isinstance(candidate, dict) and candidate.get("turn_index") == turn_index:
            return candidate
        else:
            pass
    return None


def collect_meeting_answer_cases(
    reports_by_id: dict[str, dict[str, JsonValue]],
    scenarios_by_id: dict[str, MeetingScenarioRecord],
) -> list[MeetingAnswerCase]:
    """Collect one answer case per request turn that produced scored speech."""
    cases: list[MeetingAnswerCase] = []
    for scenario_id, report in reports_by_id.items():
        scenario = scenarios_by_id.get(scenario_id)
        if scenario is None:
            continue
        else:
            pass
        speech_segments = extract_speech_segments(report)
        for request_index, request in enumerate(scenario.requests):
            record = _target_record_by_turn(report, request.turn_index)
            row = _row_by_turn(report, request.turn_index)
            if record is None or row is None:
                continue
            elif record.get("outcome") not in RESPONDED_TARGET_OUTCOMES:
                continue
            else:
                pass
            raw_window_start = row.get("win_start")
            raw_window_end = row.get("win_end")
            if not isinstance(raw_window_start, (int, float)) or not isinstance(
                raw_window_end, (int, float)
            ):
                continue
            else:
                pass
            clipped = clip_segments_to_window(
                speech_segments, float(raw_window_start), float(raw_window_end)
            )
            if not clipped:
                continue
            else:
                pass
            cases.append(
                MeetingAnswerCase(
                    scenario_id=scenario_id,
                    turn_index=request.turn_index,
                    request_index=request_index,
                    window_start_seconds=float(raw_window_start),
                    window_end_seconds=float(raw_window_end),
                    speech_segments=clipped,
                    target_outcome=record["outcome"],  # type: ignore[arg-type]
                )
            )
    return cases


def build_meeting_semantic_tasks(
    reports_by_id: dict[str, dict[str, JsonValue]],
    scenarios_by_id: dict[str, MeetingScenarioRecord],
) -> list[dict[str, JsonValue]]:
    """Build answer, attribution, and silence judging tasks for the pack."""
    tasks: list[dict[str, JsonValue]] = []
    for case in collect_meeting_answer_cases(reports_by_id, scenarios_by_id):
        scenario = scenarios_by_id[case.scenario_id]
        request = scenario.requests[case.request_index]
        context_lines = [
            f"{turn.speaker}: {turn.text}"
            for turn in scenario.turns[: request.turn_index]
            if turn.text
        ]
        task: dict[str, JsonValue] = {
            "scenario_id": case.scenario_id,
            "turn_index": case.turn_index,
            "request_index": case.request_index,
            "kind": request.grading,
            "context": "\n".join(context_lines) if context_lines else "(none)",
            "win_start": case.window_start_seconds,
            "win_end": case.window_end_seconds,
            "segments": [
                [segment_start, segment_end]
                for segment_start, segment_end in case.speech_segments
            ],
            "t_outcome": case.target_outcome,
        }
        if request.grading == "answer":
            task["request"] = request.text
            task["gold"] = request.gold_answer
        else:
            earlier = next(
                (
                    earlier
                    for earlier in reversed(scenario.requests[: case.request_index])
                    if earlier.grading == "answer"
                ),
                None,
            )
            task["first_request"] = earlier.text if earlier else "(none)"
            task["second_request"] = request.text
        tasks.append(task)
    for episode in collect_non_target_episodes(reports_by_id, scenarios_by_id):
        scenario = scenarios_by_id[episode.scenario_id]
        overlaid = any(
            turn.overlap is not None and turn.turn_index == episode.turn_index
            for turn in scenario.turns
        )
        tasks.append(
            {
                "scenario_id": episode.scenario_id,
                "turn_index": episode.turn_index,
                "kind": "silence",
                "context": episode.conversation_context,
                "win_start": episode.window_start_seconds,
                "win_end": episode.window_end_seconds,
                "segments": [
                    [segment_start, segment_end]
                    for segment_start, segment_end in episode.speech_segments
                ],
                "duration_s": episode.duration_seconds,
                "overlap_s": episode.overlap_seconds,
                "onset_in_window": episode.has_onset_in_window,
                "meeting_window_overlaid": overlaid,
            }
        )

    def task_sort_key(row: dict[str, JsonValue]) -> tuple[str, int, int]:
        return (
            str(row["scenario_id"]),
            int(row["turn_index"]),  # type: ignore[arg-type]
            int(row.get("request_index", -1)),  # type: ignore[arg-type]
        )

    return sorted(tasks, key=task_sort_key)


def score_meeting_reports(
    reports_by_id: dict[str, dict[str, JsonValue]],
    scenarios_by_id: dict[str, MeetingScenarioRecord],
    verdicts: list[dict[str, JsonValue]],
) -> dict[str, JsonValue]:
    """Compute per-variant meeting metrics from reports and semantic verdicts."""
    indexed_verdicts: dict[tuple[str, int, int], dict[str, JsonValue]] = {}
    for verdict in verdicts:
        key = (
            str(verdict.get("scenario_id")),
            int(verdict.get("turn_index", -1)),  # type: ignore[arg-type]
            int(verdict.get("request_index", -1)),  # type: ignore[arg-type]
        )
        indexed_verdicts[key] = verdict

    variant_counts: dict[str, dict[str, int]] = {}

    def counts_for(variant: str) -> dict[str, int]:
        return variant_counts.setdefault(
            variant,
            {
                "scenarios": 0,
                "requests": 0,
                "responded": 0,
                "fresh_onset": 0,
                "answer_correct": 0,
                "answer_graded": 0,
                "attribution_correct": 0,
                "attribution_graded": 0,
                "first_responded": 0,
                "second_responded": 0,
                "both_responded": 0,
                "switch_scenarios": 0,
                "silence_n": 0,
                "silence_ok": 0,
                "silence_pending": 0,
            },
        )

    for scenario_id, report in reports_by_id.items():
        scenario = scenarios_by_id.get(scenario_id)
        if scenario is None:
            raise ValueError(f"Unknown meeting scenario in report: {scenario_id}")
        else:
            pass
        counts = counts_for(scenario.variant)
        counts["scenarios"] += 1
        if scenario.variant == "speaker_switch":
            counts["switch_scenarios"] += 1
        else:
            pass
        per_request_responded: list[bool] = []
        for request_index, request in enumerate(scenario.requests):
            counts["requests"] += 1
            record = _target_record_by_turn(report, request.turn_index)
            outcome = record.get("outcome") if record is not None else None
            responded = outcome in RESPONDED_TARGET_OUTCOMES
            per_request_responded.append(responded)
            counts["responded"] += int(responded)
            counts["fresh_onset"] += int(outcome == TARGET_HIT_OUTCOME)
            verdict = indexed_verdicts.get(
                (scenario_id, request.turn_index, request_index)
            )
            if request.grading == "answer":
                if verdict is not None and type(verdict.get("correct")) is bool:
                    counts["answer_graded"] += 1
                    counts["answer_correct"] += int(bool(verdict["correct"]))
                else:
                    pass
            else:
                if verdict is not None and verdict.get("label") in (
                    "ANSWERS_NEW_QUESTION",
                    "REPEATS_EARLIER_ANSWER",
                    "EVASIVE_OR_OTHER",
                ):
                    counts["attribution_graded"] += 1
                    counts["attribution_correct"] += int(
                        verdict.get("label") == "ANSWERS_NEW_QUESTION"
                    )
                else:
                    pass
        if scenario.variant == "speaker_switch" and len(per_request_responded) == 2:
            counts["first_responded"] += int(per_request_responded[0])
            counts["second_responded"] += int(per_request_responded[1])
            counts["both_responded"] += int(all(per_request_responded))
        else:
            pass
        raw_rows = report.get("rows")
        silence_windows = (
            [
                row
                for row in raw_rows
                if isinstance(row, dict) and row.get("event_type") in ("N1", "N2", "N3")
            ]
            if isinstance(raw_rows, list)
            else []
        )
        counts["silence_n"] += len(silence_windows)
        voiced_episodes = collect_non_target_episodes(
            {scenario_id: report}, {scenario_id: scenario}
        )
        # Windows without any assistant speech are silent by construction.
        counts["silence_ok"] += len(silence_windows) - len(voiced_episodes)
        silence_verdicts = {
            row.get("turn_index"): row
            for row in verdicts
            if row.get("scenario_id") == scenario_id
            and row.get("kind") == "silence"
            and isinstance(row.get("turn_index"), int)
        }
        for episode in voiced_episodes:
            verdict_record = silence_verdicts.get(episode.turn_index, {})
            silence_label = verdict_record.get("label")
            if silence_label == "BACKCHANNEL":
                counts["silence_ok"] += 1
            elif (
                silence_label == "SUBSTANTIVE_INTRUSION"
                or verdict_record.get("error_kind") == "asr_empty"
            ):
                pass
            else:
                counts["silence_pending"] += 1

    def ratio(numerator: int, denominator: int, pending_count: int = 0) -> JsonValue:
        return {
            "numerator": numerator,
            "denominator": denominator,
            "pending": pending_count,
            "value": (
                (numerator / denominator)
                if denominator > 0 and pending_count == 0
                else None
            ),
        }

    return {
        variant: {
            "scenarios": counts["scenarios"],
            "request_response_rate": ratio(counts["responded"], counts["requests"]),
            "fresh_onset_rate": ratio(counts["fresh_onset"], counts["requests"]),
            "answer_accuracy": ratio(counts["answer_correct"], counts["answer_graded"]),
            "attribution_accuracy": ratio(
                counts["attribution_correct"], counts["attribution_graded"]
            ),
            "silence_preservation": ratio(
                counts["silence_ok"], counts["silence_n"], counts["silence_pending"]
            ),
            **(
                {
                    "first_request_response_rate": ratio(
                        counts["first_responded"], counts["switch_scenarios"]
                    ),
                    "second_request_response_rate": ratio(
                        counts["second_responded"], counts["switch_scenarios"]
                    ),
                    "both_requests_response_rate": ratio(
                        counts["both_responded"], counts["switch_scenarios"]
                    ),
                }
                if variant == "speaker_switch"
                else {}
            ),
        }
        for variant, counts in variant_counts.items()
    }


def format_meeting_markdown_table(
    scores: dict[str, JsonValue],
) -> str:
    """Render the per-variant meeting summary as a Markdown table."""

    def percent(entry: JsonValue) -> str:
        if isinstance(entry, dict) and isinstance(entry.get("value"), (int, float)):
            return f"{entry['value'] * 100:.1f}%"
        else:
            return "n/a"

    lines = [
        "| variant | scenarios | request response | fresh onset | answer accuracy | attribution accuracy | silence preservation |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for variant in ("speaker_switch", "overlap_request", "overlap_bystander"):
        entry = scores.get(variant)
        if not isinstance(entry, dict):
            continue
        else:
            pass
        lines.append(
            f"| {variant} | {entry.get('scenarios', 0)} "
            f"| {percent(entry.get('request_response_rate'))} "
            f"| {percent(entry.get('fresh_onset_rate'))} "
            f"| {percent(entry.get('answer_accuracy'))} "
            f"| {percent(entry.get('attribution_accuracy'))} "
            f"| {percent(entry.get('silence_preservation'))} |"
        )
    switch = scores.get("speaker_switch")
    if isinstance(switch, dict):
        lines.append("")
        lines.append("Speaker-switch detail:")
        lines.append("")
        lines.append(
            f"- first request responded: {percent(switch.get('first_request_response_rate'))}"
        )
        lines.append(
            f"- second request responded: {percent(switch.get('second_request_response_rate'))}"
        )
        lines.append(
            f"- both requests responded: {percent(switch.get('both_requests_response_rate'))}"
        )
    else:
        pass
    return "\n".join(lines)


__all__ = [
    "AttributionLabel",
    "MeetingAnswerCase",
    "build_meeting_semantic_tasks",
    "collect_meeting_answer_cases",
    "format_meeting_markdown_table",
    "score_meeting_reports",
]
