"""Duplex serving metrics: unit lag, reply latency, capacity and the sweep."""

import base64
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import JsonValue

from benchmarks.duplex.client import (
    ADMISSION_BACKOFF_S,
    ADMISSION_RETRIES,
    SEND_RECEIPTS_FILE,
)
from benchmarks.duplex.oracle import evaluate_trace
from benchmarks.duplex.serving import score_session, serving_report, summarize_level
from benchmarks.eval import benchmark_duplex_serving

# MiniCPM-o: 1000 ms units, 24 kHz output.
PROFILE = "minicpmo-native-pr2377"
# Qwen3-Omni behind server VAD: legacy protocol, 24 kHz output.
TURN_BASED_PROFILE = "qwen3-omni-half-duplex"
PLAYBACK_RESERVE_S = 0.3
START_S = 100.0
INPUT_S = 2.5
OUTPUT_SECOND = base64.b64encode(b"\x01\x00" * 24000).decode()
REJECTION_RESPONSE_SECONDS = 0.01


def record_session(
    variant_dir: Path,
    unit_done_s: list[float],
    *,
    input_s: float = INPUT_S,
    reply_unit: int = 1,
    reply_audio_unit: int = 1,
    reply_audio_s: list[float] | None = None,
    reply_pcm: list[bytes] | None = None,
    reply_created_s: float | None = None,
    is_legacy: bool = False,
    rejected_updates: int = 0,
    http_denied: bool = False,
    is_admission_rejected: bool = False,
    start_s: float = START_S,
) -> Path:
    """Write a paced 80 ms session from start_s whose unit k completes at unit_done_s[k].

    A legacy reply carries no unit metadata and uses the legacy audio event name.
    """
    variant_dir.mkdir(parents=True)
    if is_admission_rejected:
        assert not unit_done_s and reply_audio_s is None
        rejected_updates = ADMISSION_RETRIES + 1 - int(http_denied)
    else:
        pass
    packets = math.ceil(input_s * 1000 / 80)
    (variant_dir / "input.pcm").write_bytes(b"\x00\x00" * round(input_s * 16000))
    (variant_dir / SEND_RECEIPTS_FILE).write_text(
        json.dumps(
            {
                "appends": [
                    {
                        "event_id": f"input{seq}",
                        "seq": seq,
                        "start_s": start_s + seq * 0.08,
                        "completed_s": start_s + seq * 0.08,
                    }
                    for seq in range(0 if is_admission_rejected else packets)
                ]
            }
        )
    )
    records: list[dict[str, JsonValue]] = []

    def add(time_s: float, direction: str, event_type: str, **event: JsonValue) -> None:
        records.append(
            {
                "direction": direction,
                "time_s": time_s,
                "event": {
                    "type": event_type,
                    "event_id": f"event_{len(records)}",
                    **event,
                },
            }
        )

    def media(unit: int) -> dict[str, JsonValue]:
        return {
            "unit_id": f"unit_{unit}",
            "media_time": {
                "t_start_ms": unit * 1000.0,
                "duration_ms": min(1000.0, input_s * 1000 - unit * 1000),
            },
        }

    attempt_interval_s = ADMISSION_BACKOFF_S + REJECTION_RESPONSE_SECONDS
    first_update_s = start_s - rejected_updates * attempt_interval_s
    if http_denied:
        add(
            first_update_s - ADMISSION_BACKOFF_S - 2 * REJECTION_RESPONSE_SECONDS,
            "admission",
            "connection_denied",
            http_status=503,
            attempt=1,
        )
    else:
        pass
    if is_admission_rejected:
        add(
            first_update_s - REJECTION_RESPONSE_SECONDS,
            "receive",
            "session.created",
            session={"id": "rejected_session"},
        )
    else:
        pass
    for attempt in range(rejected_updates):
        sent_s = first_update_s + attempt * attempt_interval_s
        add(sent_s, "send", "session.update", session={"output_modalities": ["audio"]})
        add(
            sent_s + REJECTION_RESPONSE_SECONDS,
            "receive",
            "error",
            sglang={"fatal": False},
            error={
                "code": "admission_rejected",
                "event_id": records[-1]["event"]["event_id"],
            },
        )
    if is_admission_rejected:
        close_s = records[-1]["time_s"] + REJECTION_RESPONSE_SECONDS
        add(close_s, "send", "session.close")
        add(
            close_s + REJECTION_RESPONSE_SECONDS,
            "receive",
            "session.closed",
            client_event_id=records[-1]["event"]["event_id"],
            reason="client_closed",
        )
    else:
        add(start_s + input_s, "send", "sglang.input_audio.end")
    for unit, done_s in enumerate(unit_done_s):
        add(
            done_s,
            "receive",
            "sglang.unit.done",
            unit_id=f"unit_{unit}",
            sglang=media(unit),
        )
    if reply_audio_s is not None:
        add(
            reply_audio_s[0] if reply_created_s is None else reply_created_s,
            "receive",
            "response.created",
            response={"id": "response0", "status": "in_progress"},
            **({} if is_legacy else {"sglang": media(reply_unit)}),
        )
        for index, arrival_s in enumerate(reply_audio_s):
            add(
                arrival_s,
                "receive",
                "response.audio.delta" if is_legacy else "response.output_audio.delta",
                response_id="response0",
                delta=(
                    OUTPUT_SECOND
                    if reply_pcm is None
                    else base64.b64encode(reply_pcm[index]).decode()
                ),
                **({} if is_legacy else {"sglang": media(reply_audio_unit)}),
            )
    else:
        pass
    records.sort(key=lambda record: record["time_s"])
    (variant_dir / "continuous.jsonl").write_text(
        "".join(json.dumps(record) + "\n" for record in records)
    )
    return variant_dir


def record_run(
    run_dir: Path,
    concurrency: int,
    sessions: list[tuple[str, list[float]]],
    *,
    admission_denials: int = 0,
    profile: str = PROFILE,
    reply_audio_s: list[float] | None = None,
    reply_pcm: list[bytes] | None = None,
    rejected_updates: int = 0,
    rejected_session_index: int | None = None,
    start_s: list[float] | None = None,
) -> Path:
    """Write a complete recording whose sessions are (status, unit_done_s) pairs, each from its start_s."""
    samples = []
    for index, (status, unit_done_s) in enumerate(sessions):
        is_admission_rejected = index == rejected_session_index
        directory = f"samples/{index}/input"
        record_session(
            run_dir / directory,
            unit_done_s,
            reply_audio_s=reply_audio_s,
            reply_pcm=reply_pcm,
            is_legacy=profile == TURN_BASED_PROFILE,
            rejected_updates=rejected_updates,
            http_denied=index < admission_denials,
            is_admission_rejected=is_admission_rejected,
            start_s=START_S if start_s is None else start_s[index],
        )
        variant_state = {"directory": directory, "status": status}
        if is_admission_rejected:
            assert status == "fail"
            variant_state["failure_kind"] = "admission_rejected"
        else:
            pass
        samples.append({"variants": {"input": variant_state}})
    (run_dir / "manifest.json").write_text(
        json.dumps({"kind": "full-duplex-bench-v1.0", "profile": profile})
    )
    (run_dir / "run.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "load": {
                    "concurrency": concurrency,
                    "input_pacing_violations": 0,
                    "variants_with_admission_denials": admission_denials,
                },
                "samples": samples,
            }
        )
    )
    return run_dir


ON_TIME = [101.16, 102.12, 102.7]


def test_unit_lag_counts_a_late_unit_and_waits_for_input_end(tmp_path: Path) -> None:
    # Unit 0 completes with packet 12 (100.96), unit 1 with packet 24 (101.92); the
    # padded 500 ms unit 2 waits for the input end at 102.5, not packet 31 (102.48).
    session = score_session(
        record_session(tmp_path / "session", [101.16, 103.0, 103.1]),
        PROFILE,
        PLAYBACK_RESERVE_S,
    )

    assert session["units_expected"] == 3
    assert session["units_done"] == 3
    assert session["unit_lag_s"] == pytest.approx([0.2, 1.08, 0.6])
    assert session["units_missed"] == 1


def test_unit_without_receipt_is_missed(tmp_path: Path) -> None:
    session = score_session(
        record_session(tmp_path / "session", [101.16, 102.12]),
        PROFILE,
        PLAYBACK_RESERVE_S,
    )

    assert session["units_done"] == 2
    assert session["units_missed"] == 1


@pytest.mark.parametrize(
    ("input_s", "unit_done_s", "unit_lags_s", "units_missed"),
    [
        (2.0, [101.16, 102.12, 102.2], [0.2, 0.2], 0),
        (2.0, [102.0, 102.12, 102.2], [1.04, 0.2], 1),
        (2.0, [101.16, 102.12, 104.0], [0.2, 0.2], 0),
        (2.5, [101.16, 102.12, 102.7], [0.2, 0.2, 0.2], 0),
    ],
    ids=["empty-eos", "late-unit", "late-empty-eos", "partial-unit"],
)
def test_unit_lag_excludes_empty_eos_but_counts_partial_unit(
    tmp_path: Path,
    input_s: float,
    unit_done_s: list[float],
    unit_lags_s: list[float],
    units_missed: int,
) -> None:
    session = score_session(
        record_session(tmp_path / "session", unit_done_s, input_s=input_s),
        PROFILE,
        PLAYBACK_RESERVE_S,
    )

    assert session["units_missed"] == units_missed
    assert session["units_expected"] == len(unit_lags_s)
    assert session["units_done"] == len(unit_lags_s)
    assert session["unit_lag_s"] == pytest.approx(unit_lags_s)


@pytest.mark.parametrize(
    ("playback_reserve_s", "underrun_s"), [(0.0, 0.2), (0.08, 0.12), (0.3, 0.0)]
)
def test_reply_latency_underrun_and_real_time_factor(
    tmp_path: Path, playback_reserve_s: float, underrun_s: float
) -> None:
    session = score_session(
        record_session(
            tmp_path / "session",
            [101.16, 103.0, 103.1],
            reply_audio_s=[103.0, 104.2],
        ),
        PROFILE,
        playback_reserve_s,
    )

    (reply,) = session["replies"]
    assert reply["first_audio_latency_s"] == pytest.approx(1.08)
    assert reply["units_before_first_audio"] == 0
    assert reply["audio_s"] == pytest.approx(2.0)
    assert reply["underrun_s"] == pytest.approx(underrun_s)
    assert reply["startup_buffer_needed_s"] == pytest.approx(0.2)
    assert reply["real_time_factor"] == pytest.approx(1.2)


def pcm(silent_s: float, audible_s: float) -> bytes:
    return b"\x00\x00" * round(silent_s * 24000) + b"\x01\x00" * round(
        audible_s * 24000
    )


@pytest.mark.parametrize(
    ("reply_pcm", "first_audio_latency_s"),
    [
        pytest.param(
            [pcm(0.84, 0.16), pcm(0.0, 1.0)], 1.92, id="silent-head-of-first-chunk"
        ),
        pytest.param(
            [pcm(1.0, 0.0), pcm(0.0, 1.0)],
            2.28,
            id="silent-first-chunk-then-late-chunk",
        ),
        pytest.param([pcm(1.0, 0.0), pcm(1.0, 0.0)], None, id="all-silent-reply"),
    ],
)
def test_first_audio_is_the_first_audible_sample(
    tmp_path: Path, reply_pcm: list[bytes], first_audio_latency_s: float | None
) -> None:
    session = score_session(
        record_session(
            tmp_path / "session",
            [101.16, 103.0, 103.1],
            reply_audio_s=[103.0, 104.2],
            reply_pcm=reply_pcm,
        ),
        PROFILE,
        PLAYBACK_RESERVE_S,
    )

    (reply,) = session["replies"]
    assert reply["first_audio_latency_s"] == pytest.approx(first_audio_latency_s)
    assert reply["audio_s"] == pytest.approx(2.0)


def test_level_leaves_a_silent_reply_out_of_first_audio(tmp_path: Path) -> None:
    level = summarize_level(
        record_run(
            tmp_path / "run",
            1,
            [("pass", [101.16, 103.0, 103.1])],
            reply_audio_s=[103.0],
            reply_pcm=[pcm(1.0, 0.0)],
        ),
        PLAYBACK_RESERVE_S,
    )

    assert level["replies"] == 1
    assert level["first_audio_latency_s"]["count"] == 0
    assert level["first_audio_latency_s"]["p90"] is None


def test_reply_latency_starts_at_the_unit_with_the_first_audio(tmp_path: Path) -> None:
    session = score_session(
        record_session(
            tmp_path / "session",
            [101.16, 102.12, 102.7],
            reply_audio_unit=2,
            reply_audio_s=[102.7],
        ),
        PROFILE,
        PLAYBACK_RESERVE_S,
    )

    (reply,) = session["replies"]
    assert reply["first_audio_latency_s"] == pytest.approx(0.2)
    assert reply["units_before_first_audio"] == 1
    assert reply["real_time_factor"] is None


def test_level_counts_every_unit_of_a_failed_session_as_missed(tmp_path: Path) -> None:
    level = summarize_level(
        record_run(tmp_path / "run", 2, [("pass", ON_TIME), ("fail", [101.16])]),
        PLAYBACK_RESERVE_S,
    )

    assert level["sessions_failed"] == 1
    assert level["units_expected"] == 6
    assert level["units_missed"] == 3
    assert level["unit_lag_s"]["count"] == 3
    # Spans 101.16-102.7 and 101.16-102.5 over 1.54 s.
    assert level["mean_open_sessions"] == pytest.approx(2.88 / 1.54)
    assert level["real_time_factor"] is None
    assert level["unmet_targets"] == [
        "no failed sessions",
        "unit miss rate at most 1%",
    ]


def test_level_counts_rejected_sessions_apart_from_failures(tmp_path: Path) -> None:
    """Final rejection used to inflate unit misses alongside runtime failures."""
    run_dir = record_run(
        tmp_path / "run",
        3,
        [("pass", ON_TIME), ("fail", []), ("fail", [101.16])],
        rejected_updates=2,
        rejected_session_index=1,
    )
    run_path = run_dir / "run.json"
    run = json.loads(run_path.read_text())
    run["samples"][2]["variants"]["input"]["failure_kind"] = "runtime"
    run_path.write_text(json.dumps(run))
    report = serving_report(
        [run_dir],
        PLAYBACK_RESERVE_S,
    )
    level = report["levels"][0]
    header, _, row = benchmark_duplex_serving.format_table(report).splitlines()[:3]
    cells = dict(
        zip(
            [cell.strip() for cell in header.split("|")],
            [cell.strip() for cell in row.split("|")],
        )
    )

    assert level["sessions_failed"] == 1
    assert level["sessions_rejected"] == 1
    assert level["sessions_with_admission_events"] == 3
    assert level["sessions_with_admission_rejections"] == 3
    assert "admission_rejections" not in level
    assert level["admission_denial_events"] == 8
    assert level["units_expected"] == 6
    assert level["units_missed"] == 3
    assert level["unit_miss_rate"] == 0.5
    assert cells["rejected"] == "1"
    assert cells["affected"] == "3"
    assert cells["denial events"] == "8"
    assert level["unmet_targets"] == [
        "no failed sessions",
        "no admission rejections",
        "unit miss rate at most 1%",
    ]

    rejected_dir = run_dir / run["samples"][1]["variants"]["input"]["directory"]
    assert json.loads((rejected_dir / SEND_RECEIPTS_FILE).read_text())["appends"] == []
    rejected_trace = [
        json.loads(line)
        for line in (rejected_dir / "continuous.jsonl").read_text().splitlines()
    ]
    assert not any(
        record["event"]["type"]
        in ("input_audio_buffer.append", "sglang.input_audio.end")
        for record in rejected_trace
    )
    verdict = evaluate_trace(
        rejected_trace, profile=PROFILE, max_admission_attempts=ADMISSION_RETRIES
    )
    assert verdict["failure_kind"] == "admission_rejected", verdict
    assert verdict["metrics"]["admission_rejections"] == ADMISSION_RETRIES + 1


@pytest.mark.parametrize("has_admitted_session", [False, True])
def test_rejection_fails_targets_without_counting_unit_misses(
    tmp_path: Path, has_admitted_session: bool
) -> None:
    """Rejected sessions used to contribute units even when none were admitted."""
    sessions = (
        [("pass", ON_TIME), ("fail", [])] if has_admitted_session else [("fail", [])]
    )
    run_dir = record_run(
        tmp_path / "run",
        len(sessions),
        sessions,
        rejected_session_index=len(sessions) - 1,
    )
    report = serving_report([run_dir], PLAYBACK_RESERVE_S)
    level = report["levels"][0]
    assert level["sessions"] == len(sessions)
    assert level["sessions_failed"] == 0
    assert level["sessions_rejected"] == 1
    assert level["units_expected"] == (3 if has_admitted_session else 0)
    assert level["units_missed"] == 0
    assert level["unit_miss_rate"] == (0.0 if has_admitted_session else None)
    assert level["unmet_targets"] == ["no admission rejections"]
    assert report["max_concurrency_meeting_targets"] is None
    header, _, row = benchmark_duplex_serving.format_table(report).splitlines()[:3]
    cells = dict(
        zip(
            [cell.strip() for cell in header.split("|")],
            [cell.strip() for cell in row.split("|")],
        )
    )
    assert cells["unit miss"] == ("0.0%" if has_admitted_session else "-")


@pytest.mark.parametrize(
    ("saved_counts", "valid_rows"), [(False, True), (True, True), (True, False)]
)
def test_failed_trace_with_bad_rows_preserves_report(
    tmp_path: Path, saved_counts: bool, valid_rows: bool
) -> None:
    """A malformed trace row used to abort reporting an already failed session."""
    run_dir = record_run(tmp_path / "run", 1, [("error", [])], rejected_updates=1)
    run_path = run_dir / "run.json"
    run = json.loads(run_path.read_text())
    variant = run["samples"][0]["variants"]["input"]
    variant["failure_kind"] = "runtime"
    if saved_counts:
        variant["admission"] = {"admission_denials": 2, "admission_rejections": 3}
    else:
        pass
    run_path.write_text(json.dumps(run))
    trace_path = run_dir / variant["directory"] / "continuous.jsonl"
    with trace_path.open("a" if valid_rows else "w") as trace_file:
        trace_file.write('{"direction":\n')
    report = serving_report([run_dir], PLAYBACK_RESERVE_S)
    level = report["levels"][0]
    assert level["sessions"] == 1
    assert level["sessions_failed"] == 1
    assert level["sessions_with_admission_events"] == 1
    assert level["http_admission_denial_events"] == (2 if saved_counts else 0)
    assert level["session_admission_rejection_events"] == (3 if saved_counts else 1)
    assert level["units_expected"] == level["units_missed"] == 3
    table = benchmark_duplex_serving.format_table(report)
    if valid_rows:
        assert level["mean_open_sessions"] == 1
    else:
        assert level["mean_open_sessions"] is None
        assert "| 1 | - | 1/1 |" in table


def test_failed_session_uses_trace_when_admission_counts_are_unavailable(
    tmp_path: Path,
) -> None:
    run_dir = record_run(tmp_path / "run", 1, [("error", [])], rejected_updates=1)
    run_path = run_dir / "run.json"
    run = json.loads(run_path.read_text())
    variant = run["samples"][0]["variants"]["input"]
    variant.update(failure_kind="runtime", admission=None)
    run_path.write_text(json.dumps(run))

    level = summarize_level(run_dir, PLAYBACK_RESERVE_S)
    assert level["sessions_failed"] == 1
    assert level["session_admission_rejection_events"] == 1


def test_level_splits_unit_lag_by_another_sessions_join(tmp_path: Path) -> None:
    # The second session's first unit is served from 101.96 to 102.4. The first
    # session's unit 1 (101.92 to 103.0) overlaps it and its unit 2 (102.5 to 103.1)
    # does not; neither session's own first unit is in either group.
    level = summarize_level(
        record_run(
            tmp_path / "run",
            2,
            [("pass", [101.16, 103.0, 103.1]), ("pass", [102.4, 103.12, 103.7])],
            start_s=[START_S, START_S + 1.0],
        ),
        PLAYBACK_RESERVE_S,
    )

    assert level["units_during_join"] == 1
    assert level["units_missed_during_join"] == 1
    assert level["unit_lag_during_join_s"]["max"] == pytest.approx(1.08)
    assert level["unit_lag_outside_join_s"]["count"] == 3
    assert level["unit_lag_outside_join_s"]["max"] == pytest.approx(0.6)
    assert level["first_unit_lag_s"]["count"] == 2
    assert level["first_unit_lag_s"]["max"] == pytest.approx(0.44)
    assert level["unit_lag_s"]["count"] == 6


def test_a_session_alone_has_no_units_during_a_join(tmp_path: Path) -> None:
    level = summarize_level(
        record_run(tmp_path / "run", 1, [("pass", [101.16, 103.0, 103.1])]),
        PLAYBACK_RESERVE_S,
    )

    assert level["units_during_join"] == 0
    assert level["units_missed_during_join"] == 0
    assert level["unit_lag_during_join_s"]["p50"] is None
    assert level["unit_lag_outside_join_s"]["count"] == 2
    assert level["first_unit_lag_s"]["p50"] == pytest.approx(0.2)


def test_sessions_that_join_together_count_each_others_later_units(
    tmp_path: Path,
) -> None:
    # Both first units are served from 100.96 to 102.0, past each session's unit 1
    # becoming ready at 101.92.
    level = summarize_level(
        record_run(
            tmp_path / "run",
            2,
            [("pass", [102.0, 102.12, 102.7]), ("pass", [102.0, 102.12, 102.7])],
        ),
        PLAYBACK_RESERVE_S,
    )

    assert level["units_during_join"] == 2
    assert level["unit_lag_during_join_s"]["max"] == pytest.approx(0.2)
    assert level["unit_lag_outside_join_s"]["count"] == 2


def test_table_shows_join_lag_for_native_levels_only(tmp_path: Path) -> None:
    native = serving_report(
        [
            record_run(
                tmp_path / "native",
                2,
                [("pass", [101.16, 103.0, 103.1]), ("pass", [102.4, 103.12, 103.7])],
                start_s=[START_S, START_S + 1.0],
            )
        ],
        PLAYBACK_RESERVE_S,
    )
    turn_based = serving_report(
        [
            record_run(
                tmp_path / "turn-based",
                1,
                [("pass", [])],
                profile=TURN_BASED_PROFILE,
                reply_audio_s=[103.0, 104.2],
            )
        ],
        PLAYBACK_RESERVE_S,
    )

    native_table = benchmark_duplex_serving.format_table(native)
    turn_based_table = benchmark_duplex_serving.format_table(turn_based)

    header, _, native_row = native_table.splitlines()[:3]
    cells = [cell.strip() for cell in native_row.split("|")]
    columns = [cell.strip() for cell in header.split("|")]
    assert cells[columns.index("join lag p50 / p90 / p99 (ms)")] == "1080 / 1080 / 1080"
    assert cells[columns.index("join miss")] == "1/1"
    turn_based_cells = [
        cell.strip() for cell in turn_based_table.splitlines()[2].split("|")
    ]
    assert (
        turn_based_cells[columns.index("join lag p50 / p90 / p99 (ms)")] == "- / - / -"
    )
    assert turn_based_cells[columns.index("join miss")] == "-"


def test_capacity_is_the_level_below_the_first_unmet_target(tmp_path: Path) -> None:
    passing = [("pass", ON_TIME)]
    report = serving_report(
        [
            record_run(tmp_path / "c4", 4, passing, admission_denials=1),
            record_run(tmp_path / "c1", 1, passing),
            record_run(tmp_path / "c2", 2, passing),
        ],
        PLAYBACK_RESERVE_S,
    )

    assert [level["concurrency"] for level in report["levels"]] == [1, 2, 4]
    assert report["levels"][2]["unmet_targets"] == ["no admission denials"]
    assert report["max_concurrency_meeting_targets"] == 2
    assert report["capacity_bounded"] is True


def test_capacity_is_unbounded_when_every_level_meets_the_targets(
    tmp_path: Path,
) -> None:
    report = serving_report(
        [record_run(tmp_path / "c1", 1, [("pass", ON_TIME)])], PLAYBACK_RESERVE_S
    )

    assert report["max_concurrency_meeting_targets"] == 1
    assert report["capacity_bounded"] is False


def test_turn_based_reply_starts_at_response_created(tmp_path: Path) -> None:
    # The unit receipt held until the reply ends is not a serving lag.
    session = score_session(
        record_session(
            tmp_path / "session",
            [104.9],
            reply_created_s=102.6,
            reply_audio_s=[102.8, 103.0],
            is_legacy=True,
        ),
        TURN_BASED_PROFILE,
        PLAYBACK_RESERVE_S,
    )

    assert session["units_missed"] is None
    assert session["unit_lag_s"] == []
    (reply,) = session["replies"]
    assert reply["first_audio_latency_s"] == pytest.approx(0.2)
    assert reply["units_before_first_audio"] is None
    assert reply["real_time_factor"] == pytest.approx(0.2)
    assert reply["startup_buffer_needed_s"] == 0.0


def test_turn_based_level_is_judged_by_reply_real_time_factor(tmp_path: Path) -> None:
    level = summarize_level(
        record_run(
            tmp_path / "run",
            1,
            [("pass", [])],
            profile=TURN_BASED_PROFILE,
            reply_audio_s=[102.8, 104.0],
        ),
        PLAYBACK_RESERVE_S,
    )

    assert level["unit_miss_rate"] is None
    assert level["real_time_factor"]["p90"] == pytest.approx(1.2)
    assert level["unmet_targets"] == ["reply real-time factor p90 below 1"]


@pytest.mark.parametrize("dataset", ["v1.0", "v1.5"])
def test_sweep_records_every_level_then_reports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dataset: str
) -> None:
    recorder_calls: list[list[str]] = []

    def fake_recorder(argv: list[str]) -> int:
        recorder_calls.append(argv)
        concurrency = int(argv[argv.index("--concurrency") + 1])
        record_run(
            Path(argv[argv.index("--output") + 1]), concurrency, [("pass", ON_TIME)]
        )
        return 1

    monkeypatch.setattr(
        f"{benchmark_duplex_serving.RECORDERS[dataset]}.main", fake_recorder
    )
    sweep_dir = tmp_path / "sweep"
    code = benchmark_duplex_serving.main(
        ["sweep", "--dataset", dataset, "--concurrency", "2,1"]
        + [
            "--output",
            str(sweep_dir),
            "--",
            "--url",
            "ws://server",
            "--profile",
            PROFILE,
        ]
    )

    assert code == 0
    assert recorder_calls == [
        ["record", "--url", "ws://server", "--profile", PROFILE]
        + ["--concurrency", str(concurrency)]
        + ["--output", str(sweep_dir / f"concurrency-{concurrency}")]
        for concurrency in (1, 2)
    ]
    report = json.loads((sweep_dir / "serving.json").read_text())
    assert [level["concurrency"] for level in report["levels"]] == [1, 2]
    assert (sweep_dir / "SERVING.md").read_text().startswith("| N |")


def test_sweep_refuses_recorder_options_it_sets(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        benchmark_duplex_serving.main(
            ["sweep", "--dataset", "v1.5", "--concurrency", "1"]
            + ["--output", str(tmp_path / "sweep"), "--", "--concurrency=4"]
        )
    assert not (tmp_path / "sweep").exists()


def test_v15_sweep_does_not_load_v10_scoring_dependencies(tmp_path: Path) -> None:
    process = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from benchmarks.eval.benchmark_duplex_serving import main

try:
    main([
        "sweep", "--dataset", "v1.5", "--concurrency", "1",
        "--output", sys.argv[1], "--", "--help",
    ])
except SystemExit as exception:
    assert exception.code == 0
else:
    raise AssertionError("The selected recorder did not handle --help")

assert "benchmarks.eval.benchmark_duplex_v15" in sys.modules
for module in ("benchmarks.eval.benchmark_duplex_v10", "silero_vad", "torch"):
    assert module not in sys.modules, f"Unused scoring dependency loaded: {module}"
""",
            str(tmp_path / "sweep"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert process.returncode == 0, process.stderr
