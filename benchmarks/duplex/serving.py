# SPDX-License-Identifier: Apache-2.0
"""Client-observed serving timing of recorded duplex sessions."""

from __future__ import annotations

import base64
import itertools
import json
import math
from pathlib import Path

import numpy as np
from pydantic import JsonValue

from benchmarks.duplex.client import PACKET_MS, SAMPLE_RATE, SEND_RECEIPTS_FILE
from benchmarks.duplex.oracle_models import (
    MediaTime,
    TraceRecord,
    WireEvent,
    is_admission_rejection,
)
from benchmarks.duplex.profiles import PROFILES, ProfileName
from benchmarks.duplex.reference_capture import read_trace
from benchmarks.duplex.run_artifacts import load_run
from benchmarks.duplex.v15_audio import AUDIO_DELTA, LEGACY_AUDIO_DELTA

INPUT_BYTES_PER_MS = SAMPLE_RATE * 2 / 1000
# note (jeffro): a not_exercised session kept the protocol; its model output just
# never overlapped the input, so its timing is complete and it is scored.
SCORED_STATUSES = ("pass", "not_exercised")
FAILED_STATUSES = ("fail", "error")
MAX_UNIT_MISS_RATE = 0.01
# note (jeffro): a turn-based server sends no unit receipt tied to generation, so it
# keeps up when its replies stream at least as fast as they play.
MAX_REPLY_REAL_TIME_FACTOR = 1.0


def input_units(variant_dir: Path, unit_ms: int) -> int:
    """Units the session's input fills, counting the padded last one."""
    input_ms = (variant_dir / "input.pcm").stat().st_size / INPUT_BYTES_PER_MS
    return math.ceil(input_ms / unit_ms)


def quantiles(values: list[float]) -> dict[str, JsonValue]:
    return {
        "count": len(values),
        **{
            f"p{percent}": float(np.percentile(values, percent)) if values else None
            for percent in (50, 90, 99)
        },
        "max": max(values, default=None),
    }


def score_session(
    variant_dir: Path, profile: ProfileName, playback_reserve_s: float
) -> dict[str, JsonValue]:
    """Compute 'Unit lag', 'deadline misses' and 'per-reply audio timing' as the client saw them."""
    unit_ms = PROFILES[profile].native_unit_ms
    output_sample_rate = PROFILES[profile].output_sample_rate
    is_native = PROFILES[profile].protocol == "native"
    packet_completed_s = {
        receipt["seq"]: receipt["completed_s"]
        for receipt in json.loads((variant_dir / SEND_RECEIPTS_FILE).read_text())[
            "appends"
        ]
    }
    records = [
        TraceRecord.model_validate(json.loads(line))
        for line in (variant_dir / "continuous.jsonl").read_text().splitlines()
    ]
    input_end_s = next(
        (
            record.time_s
            for record in records
            if record.direction == "send"
            and record.event["type"] == "sglang.input_audio.end"
        ),
        None,
    )

    def unit_media_time(event: WireEvent) -> MediaTime:
        if event.sglang.media_time is None:
            raise ValueError(f"{variant_dir}: {event.type} has no media time")
        else:
            return event.sglang.media_time

    # note (jeffro): lag starts when the server has all of a unit's input: when the
    # client finished sending the packet holding the unit's last audio or, for the
    # short last unit that the server fills with silence, when it sent the input end.
    def ready_s(media_time: MediaTime) -> float:
        end_ms = media_time.t_start_ms + media_time.duration_ms
        packet_ready_s = packet_completed_s[math.ceil(end_ms / PACKET_MS) - 1]
        if media_time.duration_ms >= unit_ms:
            return packet_ready_s
        elif input_end_s is None:
            raise ValueError(f"{variant_dir}: a padded unit finished before input end")
        else:
            return max(packet_ready_s, input_end_s)

    unit_lags_s: list[float] = []
    first_unit_span_s: tuple[float, float] | None = None
    later_unit_spans_s: list[tuple[float, float]] = []
    reply_created_s: dict[str, float] = {}
    reply_opening_unit: dict[str, MediaTime] = {}
    reply_first_audio_unit: dict[str, MediaTime] = {}
    reply_chunks: dict[str, list[tuple[float, float, float]]] = {}
    for record in (record for record in records if record.direction == "receive"):
        event = WireEvent.model_validate(record.event)
        if event.type == "sglang.unit.done" and is_native:
            media_time = unit_media_time(event)
            if media_time.duration_ms > 0:
                unit_ready_s = ready_s(media_time)
                unit_lags_s.append(record.time_s - unit_ready_s)
                if media_time.t_start_ms == 0:
                    first_unit_span_s = (unit_ready_s, record.time_s)
                else:
                    later_unit_spans_s.append((unit_ready_s, record.time_s))
            else:
                pass
        elif event.type == "response.created":
            assert event.response is not None
            reply_created_s[event.response.id] = record.time_s
            if is_native:
                reply_opening_unit[event.response.id] = unit_media_time(event)
            else:
                pass
        elif event.type in (AUDIO_DELTA, LEGACY_AUDIO_DELTA):
            assert event.response_id is not None and event.delta is not None
            if is_native:
                reply_first_audio_unit.setdefault(
                    event.response_id, unit_media_time(event)
                )
            else:
                pass
            samples = np.frombuffer(base64.b64decode(event.delta), dtype="<i2")
            audible = np.flatnonzero(samples)
            reply_chunks.setdefault(event.response_id, []).append(
                (
                    record.time_s,
                    samples.size / output_sample_rate,
                    (audible[0] if audible.size else samples.size) / output_sample_rate,
                )
            )
        else:
            pass

    replies: list[dict[str, JsonValue]] = []
    for response_id, chunks in reply_chunks.items():
        # note (jeffro): the simulated player starts a reply playback_reserve_s after
        # its first audio arrives.
        playback_s = chunks[0][0] + playback_reserve_s
        underrun_s = 0.0
        unbuffered_start_s = chunks[0][0]
        startup_buffer_needed_s = 0.0
        for arrival_s, audio_s, _ in chunks:
            underrun_s += max(0.0, arrival_s - playback_s)
            playback_s = max(playback_s, arrival_s) + audio_s
            startup_buffer_needed_s = max(
                startup_buffer_needed_s, arrival_s - unbuffered_start_s
            )
            unbuffered_start_s += audio_s
        # Note (wenyao): leading zero samples are silence, so a reply's audio starts at
        # its first nonzero sample on a player that starts at the first arrival.
        audible_s = None
        heard_s = chunks[0][0]
        for arrival_s, audio_s, silent_s in chunks:
            heard_s = max(heard_s, arrival_s)
            if silent_s < audio_s:
                audible_s = heard_s + silent_s
                break
            else:
                heard_s += audio_s
        # note (jeffro): the last chunk's own playback is not part of the generation
        # time, so the factor covers the audio that arrived before it.
        streamed_audio_s = sum(audio_s for _, audio_s, _ in chunks[:-1])
        if is_native:
            first_audio_unit = reply_first_audio_unit[response_id]
            # note (jeffro): a reply's first text can come one unit before its first audio,
            # Latency starts at the unit carrying the first audio, so that unit is not counted as serving time.
            reply_ready_s = ready_s(first_audio_unit)
            units_before_first_audio = round(
                (
                    first_audio_unit.t_start_ms
                    - reply_opening_unit[response_id].t_start_ms
                )
                / unit_ms
            )
        else:
            # note (jeffro): response.created arrives with the server's end of turn,
            # or at the input end when the server flushes an open turn.
            reply_ready_s = reply_created_s[response_id]
            units_before_first_audio = None
        replies.append(
            {
                "response_id": response_id,
                "first_audio_latency_s": (
                    None if audible_s is None else audible_s - reply_ready_s
                ),
                "units_before_first_audio": units_before_first_audio,
                "audio_s": sum(audio_s for _, audio_s, _ in chunks),
                "underrun_s": underrun_s,
                "startup_buffer_needed_s": startup_buffer_needed_s,
                "real_time_factor": (
                    (chunks[-1][0] - chunks[0][0]) / streamed_audio_s
                    if len(chunks) > 1
                    else None
                ),
            }
        )

    units_expected = input_units(variant_dir, unit_ms) if is_native else None
    return {
        "unit_ms": unit_ms,
        "units_expected": units_expected,
        "units_done": len(unit_lags_s) if is_native else None,
        "units_missed": (
            units_expected
            - len(unit_lags_s)
            + sum(lag_s > unit_ms / 1000 for lag_s in unit_lags_s)
            if is_native
            else None
        ),
        "unit_lag_s": unit_lags_s,
        "first_unit_span_s": first_unit_span_s,
        "later_unit_spans_s": later_unit_spans_s,
        "replies": replies,
    }


def split_unit_lags_by_join(
    sessions: list[dict[str, JsonValue]],
) -> tuple[list[float], list[float]]:
    """Unit lags served while another session's first unit was, and the other unit lags.

    A session's first unit carries the work of joining, such as its prompt prefill, and is in neither list.
    """
    spans_s = np.array(
        [span_s for session in sessions for span_s in session["later_unit_spans_s"]],
        dtype=float,
    ).reshape(-1, 2)
    owners = np.array(
        [
            index
            for index, session in enumerate(sessions)
            for _ in session["later_unit_spans_s"]
        ],
        dtype=int,
    )
    is_during_join = np.zeros(len(spans_s), dtype=bool)
    for index, session in enumerate(sessions):
        join_span_s = session["first_unit_span_s"]
        if join_span_s is None:
            continue
        else:
            join_ready_s, join_done_s = join_span_s
        is_during_join |= (
            (owners != index)
            & (spans_s[:, 0] < join_done_s)
            & (join_ready_s < spans_s[:, 1])
        )
    lags_s = spans_s[:, 1] - spans_s[:, 0]
    return lags_s[is_during_join].tolist(), lags_s[~is_during_join].tolist()


def summarize_level(run_dir: Path, playback_reserve_s: float) -> dict[str, JsonValue]:
    """Pool every attempted session of one recording, made at one concurrency."""
    manifest, run, _ = load_run(run_dir)
    if run["status"] != "complete":
        raise ValueError(f"{run_dir} is not a complete recording")
    else:
        pass
    profile = manifest["profile"]
    unit_ms = PROFILES[profile].native_unit_ms
    is_native = PROFILES[profile].protocol == "native"
    attempted = [
        variant_state
        for sample in run["samples"]
        for variant_state in sample["variants"].values()
        if variant_state["status"] in SCORED_STATUSES + FAILED_STATUSES
    ]
    sessions = [
        score_session(run_dir / variant_state["directory"], profile, playback_reserve_s)
        for variant_state in attempted
        if variant_state["status"] in SCORED_STATUSES
    ]
    failed_variants = [
        variant_state
        for variant_state in attempted
        if variant_state["status"] in FAILED_STATUSES
        and variant_state.get("failure_kind") != "admission_rejected"
    ]
    # note (jeffro): every unit of a session that broke off is missed, so a failure
    # cannot lower the miss rate.
    failed_units = sum(
        input_units(run_dir / variant_state["directory"], unit_ms)
        for variant_state in failed_variants
    )
    trace_spans_s: list[tuple[float, float]] = []
    sessions_with_admission_events = 0
    sessions_with_http_denials = 0
    sessions_with_admission_rejections = 0
    http_admission_denial_events = session_admission_rejection_events = 0
    for variant_state in attempted:
        variant_dir = run_dir / variant_state["directory"]
        admission = variant_state.get("admission")
        trace_start_s: float | None = None
        trace_end_s: float | None = None
        http_denials = session_rejections = 0
        with (variant_dir / "continuous.jsonl").open(encoding="utf-8") as trace_file:
            for capture in read_trace(trace_file):
                if capture.row is None:
                    continue
                else:
                    record = capture.row
                if trace_start_s is None:
                    trace_start_s = record.time_s
                else:
                    pass
                trace_end_s = record.time_s
                if admission is None:
                    http_denials += record.direction == "admission"
                    session_rejections += (
                        record.direction == "receive"
                        and is_admission_rejection(record.event)
                    )
                else:
                    pass
        if admission is not None:
            http_denials = admission["admission_denials"]
            session_rejections = admission["admission_rejections"]
        else:
            pass
        if trace_start_s is not None:
            assert trace_end_s is not None
            trace_spans_s.append((trace_start_s, trace_end_s))
        else:
            pass
        http_admission_denial_events += http_denials
        session_admission_rejection_events += session_rejections
        sessions_with_admission_events += bool(http_denials or session_rejections)
        sessions_with_http_denials += bool(http_denials)
        sessions_with_admission_rejections += bool(session_rejections)
    replies = [reply for session in sessions for reply in session["replies"]]
    load = run["load"]
    sessions_failed = len(failed_variants)
    sessions_rejected = sum(
        variant_state.get("failure_kind") == "admission_rejected"
        for variant_state in attempted
    )
    # note (jeffro): a native reply comes out one unit per input unit, so its
    # real-time factor tracks the input pace.
    real_time_factor = (
        None
        if is_native
        else quantiles(
            [
                reply["real_time_factor"]
                for reply in replies
                if reply["real_time_factor"] is not None
            ]
        )
    )
    if is_native:
        units_expected = failed_units + sum(
            session["units_expected"] for session in sessions
        )
        units_missed = failed_units + sum(
            session["units_missed"] for session in sessions
        )
        unit_miss_rate = units_missed / units_expected if units_expected else None
        pacing_target = (
            f"unit miss rate at most {MAX_UNIT_MISS_RATE:.0%}",
            unit_miss_rate is not None and unit_miss_rate > MAX_UNIT_MISS_RATE,
        )
        join_lags_s, steady_lags_s = split_unit_lags_by_join(sessions)
        units_during_join = len(join_lags_s)
        units_missed_during_join = sum(lag_s > unit_ms / 1000 for lag_s in join_lags_s)
    else:
        units_expected = units_missed = unit_miss_rate = None
        join_lags_s = steady_lags_s = []
        units_during_join = units_missed_during_join = None
        pacing_target = (
            f"reply real-time factor p90 below {MAX_REPLY_REAL_TIME_FACTOR:g}",
            real_time_factor["p90"] is None
            or real_time_factor["p90"] >= MAX_REPLY_REAL_TIME_FACTOR,
        )
    elapsed_s = max((end_s for _, end_s in trace_spans_s), default=0.0) - min(
        (start_s for start_s, _ in trace_spans_s), default=0.0
    )
    return {
        "run": str(run_dir),
        "profile": profile,
        "concurrency": load["concurrency"],
        # note (jeffro): sessions start as slots free up, so the first and last ones
        # of a recording run with fewer neighbours than the concurrency.
        "mean_open_sessions": (
            sum(end_s - start_s for start_s, end_s in trace_spans_s) / elapsed_s
            if elapsed_s > 0
            else None
        ),
        "sessions": len(attempted),
        "sessions_failed": sessions_failed,
        "admission_denials": sessions_with_http_denials,
        "sessions_rejected": sessions_rejected,
        "sessions_with_admission_events": sessions_with_admission_events,
        "sessions_with_admission_rejections": sessions_with_admission_rejections,
        "http_admission_denial_events": http_admission_denial_events,
        "session_admission_rejection_events": session_admission_rejection_events,
        "admission_denial_events": http_admission_denial_events
        + session_admission_rejection_events,
        "input_pacing_violations": load["input_pacing_violations"],
        "units_expected": units_expected,
        "units_missed": units_missed,
        "unit_miss_rate": unit_miss_rate,
        "unit_lag_s": quantiles(
            [lag_s for session in sessions for lag_s in session["unit_lag_s"]]
        ),
        "first_unit_lag_s": quantiles(
            [
                session["first_unit_span_s"][1] - session["first_unit_span_s"][0]
                for session in sessions
                if session["first_unit_span_s"] is not None
            ]
        ),
        "units_during_join": units_during_join,
        "units_missed_during_join": units_missed_during_join,
        "unit_lag_during_join_s": quantiles(join_lags_s),
        "unit_lag_outside_join_s": quantiles(steady_lags_s),
        "replies": len(replies),
        "replies_with_audio_after_text": (
            sum(reply["units_before_first_audio"] > 0 for reply in replies)
            if is_native
            else None
        ),
        "first_audio_latency_s": quantiles(
            [
                reply["first_audio_latency_s"]
                for reply in replies
                if reply["first_audio_latency_s"] is not None
            ]
        ),
        "startup_buffer_needed_s": quantiles(
            [reply["startup_buffer_needed_s"] for reply in replies]
        ),
        "playback_reserve_s": playback_reserve_s,
        "replies_with_underrun": sum(reply["underrun_s"] > 0 for reply in replies),
        "underrun_s": sum(reply["underrun_s"] for reply in replies),
        "real_time_factor": real_time_factor,
        "unmet_targets": [
            target
            for target, is_unmet in (
                ("no failed sessions", sessions_failed > 0),
                ("no admission denials", sessions_with_http_denials > 0),
                ("no admission rejections", sessions_with_admission_rejections > 0),
                ("no input pacing violations", load["input_pacing_violations"] > 0),
                pacing_target,
            )
            if is_unmet
        ],
    }


def serving_report(
    run_dirs: list[Path], playback_reserve_s: float
) -> dict[str, JsonValue]:
    """Concurrency levels of one system and the highest one that meets the targets."""
    levels = sorted(
        (summarize_level(run_dir, playback_reserve_s) for run_dir in run_dirs),
        key=lambda level: level["concurrency"],
    )
    concurrencies = [level["concurrency"] for level in levels]
    if len({level["profile"] for level in levels}) != 1:
        raise ValueError("every recording must use the same profile")
    elif len(set(concurrencies)) != len(concurrencies):
        raise ValueError(f"each concurrency needs one recording, got {concurrencies}")
    else:
        pass
    meeting = list(
        itertools.takewhile(lambda level: not level["unmet_targets"], levels)
    )
    return {
        "levels": levels,
        "max_concurrency_meeting_targets": (
            meeting[-1]["concurrency"] if meeting else None
        ),
        # note (jeffro): when the highest recorded level still meets the targets,
        # the capacity is at least that level and a higher one must be recorded.
        "capacity_bounded": len(meeting) < len(levels),
    }
